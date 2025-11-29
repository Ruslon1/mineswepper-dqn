import gymnasium as gym
from gymnasium import spaces
import numpy as np
from game import MinesweeperGame

class MinesweeperEnv(gym.Env):
    metadata = {"render_modes": ["human", "ansi", "none"], "render_fps": 4}

    def __init__(self, rows=10, cols=10, mines=10, seed=None, rewards=None):
        self.rows = rows
        self.cols = cols
        self.mines = mines
        self.rewards = rewards
        self.game = MinesweeperGame(rows, cols, mines, seed, rewards=rewards)
        self.max_steps = rows * cols * 2  # Prevent infinite loops
        self.steps_count = 0
        
        # Observation space: (3, rows, cols)
        # Channel 0: Revealed (0/1)
        # Channel 1: Flagged (0/1)
        # Channel 2: Counts (-1 to 8)
        self.observation_space = spaces.Box(
            low=-1, high=8, shape=(3, rows, cols), dtype=np.int8
        )
        
        # Action space: 0 to 2*rows*cols - 1
        # 0..HW-1: Reveal
        # HW..2HW-1: Flag
        self.action_space = spaces.Discrete(2 * rows * cols)
        
        self.render_mode = "none"

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.game.reset(seed=seed)
        self.steps_count = 0
        return obs, {}

    def step(self, action):
        obs, reward, done, info = self.game.step(action)
        self.steps_count += 1
        
        # Step penalty to encourage speed and discourage flag toggling
        if not done:
            step_penalty = self.rewards['step_penalty'] if self.rewards else -0.1
            reward += step_penalty
            
        # Check for truncation (time limit)
        truncated = False
        if self.steps_count >= self.max_steps:
            truncated = True
            done = True
        
        return obs, reward, done, truncated, info

    def render(self):
        if self.render_mode == "ansi" or self.render_mode == "human":
            return self.game.render_ansi()
        return None
        
    def close(self):
        pass
