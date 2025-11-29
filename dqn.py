import time
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
import yaml
import onnx
import gymnasium as gym
from env import MinesweeperEnv
MAX_ROWS = 10
MAX_COLS = 10

class MinesweeperNet(nn.Module):
    def __init__(self, rows=MAX_ROWS, cols=MAX_COLS):
        super().__init__()
        self.rows = rows
        self.cols = cols
        self.input_dim = 3  # Revealed, Flagged, Counts
        self.action_dim = 2 * rows * cols
        
        # CNN preserves spatial dimensions
        self.net = nn.Sequential(
            nn.Conv2d(self.input_dim, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * rows * cols, self.action_dim)
        )

    def forward(self, x, mask=None):
        # x: (Batch, 3, H, W)
        q_values = self.net(x)
        
        if mask is not None:
            # mask: (Batch, Action_Dim)
            # Set invalid actions to -1e9
            q_values = q_values.masked_fill(~mask.bool(), -1e9)
            
        return q_values

class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0
    
    def push(self, state, action, reward, next_state, done, mask, next_mask):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done, mask, next_mask)
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done, mask, next_mask = zip(*batch)
        return (
            np.array(state),
            np.array(action),
            np.array(reward, dtype=np.float32),
            np.array(next_state),
            np.array(done, dtype=np.float32),
            np.array(mask),
            np.array(next_mask)
        )
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, env, config):
        self.env = env
        self.config = config
        self.env_rows = env.rows
        self.env_cols = env.cols
        
        # Network always uses MAX dimensions
        self.rows = MAX_ROWS
        self.cols = MAX_COLS
        
        # Check for MPS (Apple Silicon) or CUDA
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
            
        print(f"Using device: {self.device}")

        self.policy_net = MinesweeperNet(self.rows, self.cols).to(self.device)
        self.target_net = MinesweeperNet(self.rows, self.cols).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=config['train']['learning_rate'])
        self.memory = ReplayBuffer(config['train']['buffer_size'])
        
        self.batch_size = config['train']['batch_size']
        self.gamma = config['train']['gamma']
        self.epsilon = config['train']['epsilon_start']
        self.epsilon_end = config['train']['epsilon_end']
        self.epsilon_decay = config['train']['epsilon_decay']
        self.target_update_freq = config['train']['target_update_freq']
        
        self.update_every = config['train'].get('update_every', 4)
        self.steps_done = 0
        self.global_steps = 0

    def pad_state(self, state):
        # Pad state from (Batch, 3, env_rows, env_cols) to (Batch, 3, MAX_ROWS, MAX_COLS)
        # OR (3, env_rows, env_cols) to (3, MAX_ROWS, MAX_COLS)
        
        if state.shape[-2:] == (self.rows, self.cols):
            return state
            
        is_batch = state.ndim == 4
        if not is_batch:
            state = state[np.newaxis, ...]
            
        b, c, h, w = state.shape
        
        # Initialize with "revealed" (channel 0 = 1) to mask out actions in padded area
        padded = np.zeros((b, c, self.rows, self.cols), dtype=state.dtype)
        padded[:, 0, :, :] = 1 # Mark all as revealed (invalid to click)
        padded[:, 1, :, :] = 0 # Mark as not flagged
        padded[:, 2, :, :] = -1 # Counts
        
        # Copy actual state
        # We assume top-left alignment
        padded[:, :, :h, :w] = state
        
        if not is_batch:
            return padded[0]
        return padded

    def map_action_to_env(self, action_net):
        # Convert network action (0..199) to env action (0..2*env_rows*env_cols)
        # action_net is int or array of ints
        
        scalar = np.isscalar(action_net)
        if scalar:
            action_net = np.array([action_net])
            
        actions_env = []
        for a in action_net:
            is_flag = a >= (self.rows * self.cols)
            idx = a % (self.rows * self.cols)
            r, c = divmod(idx, self.cols)
            
            if r >= self.env_rows or c >= self.env_cols:
                # This should be masked out, but just in case
                actions_env.append(0) 
            else:
                flat_idx = r * self.env_cols + c
                if is_flag:
                    actions_env.append(flat_idx + (self.env_rows * self.env_cols))
                else:
                    actions_env.append(flat_idx)
                    
        if scalar:
            return actions_env[0]
        return np.array(actions_env)

    def get_valid_mask(self, state):
        # state: (Batch, 3, H, W) or (3, H, W)
        if state.ndim == 3:
            state = state[np.newaxis, ...]
            
        revealed = state[:, 0, :, :]
        flagged = state[:, 1, :, :]
        
        # Valid reveals: Not revealed AND Not flagged
        valid_reveals = ((revealed == 0) & (flagged == 0)).reshape(state.shape[0], -1)
        # Valid flags: Any unrevealed cell that is NOT already flagged (ban unflagging)
        valid_flags = ((revealed == 0) & (flagged == 0)).reshape(state.shape[0], -1)
        
        return np.concatenate([valid_reveals, valid_flags], axis=1)

    def select_action(self, state, mask):
        # state: (Batch, 3, H, W)
        # mask: (Batch, Action_Dim)
        batch_size = state.shape[0]
        
        if random.random() < self.epsilon:
            actions = []
            for i in range(batch_size):
                valid_indices = np.where(mask[i])[0]
                if len(valid_indices) == 0:
                    actions.append(0) # Should not happen if check is done before
                else:
                    actions.append(np.random.choice(valid_indices))
            return np.array(actions)
        else:
            with torch.no_grad():
                state_t = torch.FloatTensor(state).to(self.device)
                mask_t = torch.BoolTensor(mask).to(self.device)
                q_values = self.policy_net(state_t, mask_t)
                return q_values.argmax(1).cpu().numpy()

    def step(self, state, action, reward, next_state, done, mask, next_mask):
        # Handle batch of transitions
        # state: (B, 3, H, W)
        # action: (B,)
        # reward: (B,)
        # next_state: (B, 3, H, W)
        # done: (B,)
        # mask: (B, Action_Dim)
        # next_mask: (B, Action_Dim)
        
        batch_size = len(state)
        for i in range(batch_size):
            self.memory.push(state[i], action[i], reward[i], next_state[i], done[i], mask[i], next_mask[i])
        
        # Learn every UPDATE_EVERY time steps.
        # We count steps as number of transitions pushed? Or number of env steps?
        # Let's count env steps.
        self.steps_done = (self.steps_done + 1) % self.update_every
        if self.steps_done == 0:
            self.update()

    def update(self):
        if len(self.memory) < self.batch_size:
            return
        
        state, action, reward, next_state, done, mask, next_mask = self.memory.sample(self.batch_size)
        
        state_t = torch.FloatTensor(state).to(self.device)
        action_t = torch.LongTensor(action).unsqueeze(1).to(self.device)
        reward_t = torch.FloatTensor(reward).unsqueeze(1).to(self.device)
        next_state_t = torch.FloatTensor(next_state).to(self.device)
        done_t = torch.FloatTensor(done).unsqueeze(1).to(self.device)
        mask_t = torch.BoolTensor(mask).to(self.device)
        next_mask_t = torch.BoolTensor(next_mask).to(self.device)
        
        # Q(s, a)
        q_values = self.policy_net(state_t, mask_t)
        current_q = q_values.gather(1, action_t)
        
        # Max Q(s', a')
        # Double DQN Logic
        with torch.no_grad():
            # Select action using policy net
            next_actions = self.policy_net(next_state_t, next_mask_t).argmax(1).unsqueeze(1)
            # Evaluate action using target net
            next_q_values = self.target_net(next_state_t, next_mask_t)
            next_q_value = next_q_values.gather(1, next_actions)
            
            target_q = reward_t + (1 - done_t) * self.gamma * next_q_value
            
        # Huber Loss (SmoothL1Loss) for stability
        loss = nn.SmoothL1Loss()(current_q, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient Clipping
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        
        self.optimizer.step()
        
        # Update epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        # Update target net
        self.global_steps += 1
        if self.global_steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

    def export_onnx(self, path):
        # Move to CPU for export to ensure compatibility
        original_device = self.device
        cpu_device = torch.device("cpu")
        self.policy_net.to(cpu_device)
        
        dummy_input = torch.randn(1, 3, self.rows, self.cols).to(cpu_device)
        dummy_mask = torch.ones(1, 2 * self.rows * self.cols, dtype=torch.bool).to(cpu_device)
        
        # Suppress warnings for export
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                self.policy_net,
                (dummy_input, dummy_mask),
                path,
                export_params=True,
                opset_version=18,
                do_constant_folding=True,
                input_names=['input', 'mask'],
                output_names=['output'],
                dynamic_axes={'input': {0: 'batch_size'}, 'mask': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
            )
        
        # Move back to original device
        self.policy_net.to(original_device)
        print(f"Model exported to {path}")

    def load_onnx_weights(self, onnx_path):
        print(f"Loading weights from ONNX model: {onnx_path}")
        onnx_model = onnx.load(onnx_path)
        
        # Get PyTorch state dict
        state_dict = self.policy_net.state_dict()
        
        # Extract initializers from ONNX graph
        initializers = {t.name: onnx.numpy_helper.to_array(t) for t in onnx_model.graph.initializer}
        
        # Attempt to map ONNX weights to PyTorch weights
        # This is heuristic-based since names might differ
        
        mapped_weights = 0
        
        # Get list of PyTorch parameters
        pyt_params = list(state_dict.keys())
        # Get list of ONNX initializers
        onnx_params = list(initializers.keys())
        
        # Filter out auxiliary ONNX params if any (like constants)
        # We assume the order of learnable parameters is preserved in export/import
        # if we iterate through layers.
        
        # Let's try to match by shape
        used_onnx_params = set()
        
        for name, param in state_dict.items():
            param_shape = tuple(param.shape)
            found = False
            
            # 1. Try exact name match (unlikely if exported with default names)
            if name in initializers:
                val = initializers[name]
                if tuple(val.shape) == param_shape:
                    state_dict[name] = torch.from_numpy(val.copy()).to(self.device)
                    used_onnx_params.add(name)
                    mapped_weights += 1
                    found = True
            
            # 2. Try matching by shape and sequence
            if not found:
                for onnx_name in onnx_params:
                    if onnx_name in used_onnx_params:
                        continue
                    
                    val = initializers[onnx_name]
                    if tuple(val.shape) == param_shape:
                        # Found a candidate
                        # To be safer, we could check if names share some substrings, 
                        # but for this simple sequential model, shape matching usually works 
                        # if layers are unique enough.
                        # However, we have multiple Conv2d(64, 64) so shapes are identical.
                        # We must rely on order.
                        pass
        
        # Fallback: Sequential matching
        # Flatten both lists and match one-by-one
        
        sorted_onnx_params = sorted(initializers.keys()) # Sorting might not be correct order
        # Better: Iterate graph nodes to find initializers in order? Too complex.
        # Let's trust that we can just match by iterating keys if they are somewhat ordered.
        
        # Actually, let's just try to match strictly by shape sequence
        # This assumes the iteration order of state_dict matches the "logical" order
        # and that we can find corresponding ONNX params.
        
        # Let's try a simpler approach:
        # Iterate over state_dict, and for each param, find the first unused ONNX param with matching shape.
        # This works if the order is preserved.
        
        print("Mapping weights by shape...")
        used_onnx_params = set()
        matched_count = 0
        
        for name, param in state_dict.items():
            shape = tuple(param.shape)
            
            # Find first unused ONNX param with same shape
            # We iterate onnx_params in the order they appear in the list (which is usually graph order)
            match = None
            for onnx_name in onnx_params:
                if onnx_name in used_onnx_params:
                    continue
                val = initializers[onnx_name]
                if tuple(val.shape) == shape:
                    match = onnx_name
                    break
            
            if match:
                val = initializers[match]
                state_dict[name] = torch.from_numpy(val.copy()).to(self.device)
                used_onnx_params.add(match)
                matched_count += 1
                # print(f"Mapped {match} -> {name} {shape}")
            else:
                print(f"WARNING: Could not find match for {name} {shape}")
                
        self.policy_net.load_state_dict(state_dict)
        self.target_net.load_state_dict(state_dict)
        print(f"Successfully loaded {matched_count}/{len(state_dict)} layers from ONNX.")

    # ... (update, export_onnx, load_onnx_weights remain same) ...

def make_env(rows, cols, mines, seed, rewards=None):
    def _init():
        env = MinesweeperEnv(rows, cols, mines, seed, rewards=rewards)
        return env
    return _init

def train_dqn(env_factory, config, init_model_path=None, num_envs=1):
    # env_factory is a function that returns an env, or we create vector env here
    
    rewards = config.get('rewards', None)
    
    # Create vectorized environment
    if num_envs > 1:
        envs = gym.vector.SyncVectorEnv([
            make_env(config['env']['rows'], config['env']['cols'], config['env']['mines'], seed=i, rewards=rewards)
            for i in range(num_envs)
        ])
    else:
        # Wrap single env in vector env for consistent API
        envs = gym.vector.SyncVectorEnv([
            make_env(config['env']['rows'], config['env']['cols'], config['env']['mines'], seed=42, rewards=rewards)
        ])

    # We need a dummy env to get dimensions for agent init
    dummy_env = MinesweeperEnv(config['env']['rows'], config['env']['cols'], config['env']['mines'], rewards=rewards)
    agent = DQNAgent(dummy_env, config)
    
    if init_model_path:
        agent.load_onnx_weights(init_model_path)
        
    episodes = config['train']['episodes']
    # Adjust episodes because we run num_envs in parallel
    # Total updates = episodes * steps_per_episode
    # We will run for 'episodes' iterations of the vector env? 
    # Or 'episodes' total completed games?
    # Let's run for a fixed number of total steps or approximate episodes.
    # If user asks for 10000 episodes, and we have 4 envs, we should run 2500 steps?
    # No, usually 'episodes' means total episodes.
    
    total_episodes_done = 0
    start_time = time.time()
    
    state, _ = envs.reset()
    # Pad state for agent
    padded_state = agent.pad_state(state)
    mask = agent.get_valid_mask(padded_state)
    
    # Metrics
    episode_rewards = np.zeros(num_envs)
    episode_steps = np.zeros(num_envs)
    recent_rewards = deque(maxlen=100)
    recent_steps = deque(maxlen=100)
    
    while total_episodes_done < episodes:
        # Select action using padded state
        action_net = agent.select_action(padded_state, mask)
        
        # Convert to env action
        action_env = agent.map_action_to_env(action_net)
        
        next_state, reward, done, truncated, infos = envs.step(action_env)
        
        # Pad next state
        padded_next_state = agent.pad_state(next_state)
        next_mask = agent.get_valid_mask(padded_next_state)
        
        # Handle "final_observation" for done envs
        real_next_state = padded_next_state.copy()
        real_next_mask = next_mask.copy()
        
        if "final_observation" in infos:
            for i, has_final in enumerate(infos["_final_observation"]):
                if has_final:
                    final_obs = infos["final_observation"][i]
                    padded_final_obs = agent.pad_state(final_obs)
                    real_next_state[i] = padded_final_obs
                    real_next_mask[i] = agent.get_valid_mask(padded_final_obs[np.newaxis, ...])[0]
        
        # Store TRANSITION with NETWORK actions and PADDED states
        agent.step(padded_state, action_net, reward, real_next_state, done, mask, real_next_mask)
        
        state = next_state
        padded_state = padded_next_state
        mask = next_mask
        
        episode_rewards += reward
        episode_steps += 1
        
        # Update stats for done envs
        for i in range(num_envs):
            if done[i]:
                total_episodes_done += 1
                recent_rewards.append(episode_rewards[i])
                recent_steps.append(episode_steps[i])
                episode_rewards[i] = 0
                episode_steps[i] = 0
                
                if total_episodes_done % config['train']['log_interval'] == 0:
                    avg_reward = np.mean(recent_rewards) if recent_rewards else 0
                    avg_steps = np.mean(recent_steps) if recent_steps else 0
                    elapsed = time.time() - start_time
                    print(f"Episode {total_episodes_done}/{episodes}, Avg Reward: {avg_reward:.2f}, Avg Steps: {avg_steps:.1f}, Epsilon: {agent.epsilon:.2f}, Time: {elapsed:.2f}s")

    agent.export_onnx(config['train']['save_path'])
    envs.close()

