import numpy as np

class RandomAgent:
    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        
    def predict(self, obs):
        # Simple random agent that tries to pick valid moves
        # For Minesweeper, a valid move is revealing an unrevealed cell
        # or flagging/unflagging.
        
        # To be smarter than pure random, we should avoid revealing already revealed cells.
        # Observation channel 0 is revealed mask.
        
        revealed = obs[0].astype(bool)
        rows, cols = revealed.shape
        
        # Valid reveal actions: indices where revealed is False
        valid_reveals = np.where(~revealed.flatten())[0]
        
        # Valid flag actions: any cell can be flagged/unflagged (indices + rows*cols)
        # But usually we only flag unrevealed cells.
        valid_flags = np.where(~revealed.flatten())[0] + (rows * cols)
        
        # Combine valid actions
        valid_actions = np.concatenate([valid_reveals, valid_flags])
        
        if len(valid_actions) > 0:
            return np.random.choice(valid_actions)
        else:
            # Fallback (shouldn't happen unless game over)
            return self.action_space.sample()

def run_episode(env, agent, render=False, gui=None):
    obs, _ = env.reset()
    done = False
    total_reward = 0
    steps = 0
    
    if render:
        print(env.render())
        
    if gui:
        gui.render()
        gui.wait(500) # Initial pause
        
    while not done:
        if gui:
            if not gui.handle_events():
                break # Quit if window closed
                
        action = agent.predict(obs)
        obs, reward, done, truncated, info = env.step(action)
        total_reward += reward
        steps += 1
        
        if render:
            print(f"\nStep {steps}, Action: {action}, Reward: {reward:.2f}")
            print(env.render())
            
        if gui:
            gui.render()
            gui.wait(100) # Delay between steps
            
    if gui:
        gui.wait(1000) # Pause at end of game
            
    return total_reward, steps, info
