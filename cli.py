import argparse
import time
import numpy as np
import yaml
from env import MinesweeperEnv
from agents import RandomAgent, run_episode

def main():
    parser = argparse.ArgumentParser(description="Minesweeper RL Environment CLI")
    parser.add_argument("--rows", type=int, default=10, help="Grid rows")
    parser.add_argument("--cols", type=int, default=10, help="Grid cols")
    parser.add_argument("--mines", type=int, default=10, help="Number of mines")
    parser.add_argument("--seed", type=int, default=None, help="Random seed")
    parser.add_argument("--episodes", type=int, default=1, help="Number of episodes to run")
    parser.add_argument("--render", action="store_true", help="Render game to stdout")
    parser.add_argument("--mode", type=str, default="play", choices=["play", "train", "inference"], help="Mode")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--model", type=str, default="minesweeper.onnx", help="Path to ONNX model")
    
    parser.add_argument("--resume", type=str, default=None, help="Path to ONNX model to resume training from")
    parser.add_argument("--gui", action="store_true", help="Enable GUI visualization")
    parser.add_argument("--num-envs", type=int, default=1, help="Number of parallel environments for training")
    
    args = parser.parse_args()
    
    # Load config if available
    config = {}
    try:
        with open(args.config, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        pass

    # Override config with args if provided
    rows = args.rows if args.rows != 10 else config.get('env', {}).get('rows', 10)
    cols = args.cols if args.cols != 10 else config.get('env', {}).get('cols', 10)
    mines = args.mines if args.mines != 10 else config.get('env', {}).get('mines', 10)
    # Seed logic:
    # 1. CLI arg always takes precedence
    # 2. If no CLI arg:
    #    - Train mode: Use config seed (reproducibility)
    #    - Inference/Play mode: Use None (random)
    if args.seed is not None:
        seed = args.seed
    elif args.mode == 'train':
        seed = config.get('env', {}).get('seed', None)
    else:
        seed = None
    
    rewards = config.get('rewards', None)
    env = MinesweeperEnv(rows=rows, cols=cols, mines=mines, seed=seed, rewards=rewards)
    
    gui = None
    if args.gui:
        from gui import MinesweeperGUI
        gui = MinesweeperGUI(env)
    
    print(f"Environment Config: {rows}x{cols} grid, {mines} mines")
    print(f"Observation Space: {env.observation_space.shape} (Channels, Rows, Cols)")
    print(f"Action Space: {env.action_space.n} (Discrete)")
    
    if args.mode == "train":
        from dqn import train_dqn
        # Update config with CLI args if needed
        config['env']['rows'] = rows
        config['env']['cols'] = cols
        config['env']['mines'] = mines
        if args.episodes != 1:
            config['train']['episodes'] = args.episodes
            
        print("Starting DQN training...")
        if args.resume:
            print(f"Resuming from {args.resume}...")
        train_dqn(None, config, init_model_path=args.resume, num_envs=args.num_envs)
        
    elif args.mode == "inference":
        from inference import OnnxAgent
        print(f"Loading model from {args.model}...")
        agent = OnnxAgent(args.model)
        
        wins = 0
        rewards = []
        
        for i in range(args.episodes):
            ep_seed = seed + i if seed is not None else None
            env.reset(seed=ep_seed)
            reward, steps, info = run_episode(env, agent, render=args.render, gui=gui)
            rewards.append(reward)
            if info.get('won'): wins += 1
            
            if args.render:
                print(f"Episode {i+1}: {'WON' if info.get('won') else 'LOST'}, Reward: {reward:.2f}, Steps: {steps}")
                
        print(f"\nSummary:")
        print(f"Episodes: {args.episodes}")
        print(f"Win Rate: {wins/args.episodes:.2%}")
        print(f"Mean Reward: {np.mean(rewards):.2f}")
        
    elif args.mode == "play":
        agent = RandomAgent(env)
        wins = 0
        rewards = []
        
        start_time = time.time()
        
        for i in range(args.episodes):
            # Seed each episode deterministically if a master seed is provided
            ep_seed = seed + i if seed is not None else None
            env.reset(seed=ep_seed)
            
            reward, steps, info = run_episode(env, agent, render=args.render, gui=gui)
            rewards.append(reward)
            
            if info.get('won', False):
                wins += 1
                
            if args.render:
                print(f"Episode {i+1}: {'WON' if info.get('won') else 'LOST'}, Reward: {reward:.2f}, Steps: {steps}")
                
        duration = time.time() - start_time
        print(f"\nSummary:")
        print(f"Episodes: {args.episodes}")
        print(f"Win Rate: {wins/args.episodes:.2%}")
        print(f"Mean Reward: {np.mean(rewards):.2f}")
        print(f"Std Reward: {np.std(rewards):.2f}")
        print(f"Total Time: {duration:.4f}s")
        print(f"FPS: {np.sum([r for r in rewards]) / duration if duration > 0 else 0:.2f} (approx)")

if __name__ == "__main__":
    main()
