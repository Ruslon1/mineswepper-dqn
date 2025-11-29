# Minesweeper RL Environment

A clean, minimal Minesweeper game engine and RL-ready environment API focused on rapid development and headless operation.

## Features

- **Fast & Headless**: Optimized for RL training loops.
- **Gymnasium Compatible**: Standard `Env` API.
- **Deterministic**: Full control over seeding.
- **Minimal Dependencies**: Only `numpy` and `gymnasium`.

## Installation

1. Create a virtual environment:
```bash
python3 -m venv venv
```

2. Activate the virtual environment:
```bash
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install numpy gymnasium torch torchvision onnx onnxruntime onnxscript pyyaml
```

## Usage

**Note:** Always ensure your virtual environment is activated (`source venv/bin/activate`) before running commands.

### CLI

Run a random agent for 100 episodes:
```bash
python cli.py --episodes 100 --mode play
```

Run a single episode with ASCII rendering:
```bash
python cli.py --episodes 1 --render
```

Train (mock loop):
```bash
python cli.py --episodes 1000 --mode train
```

### Python API

```python
import gymnasium as gym
from env import MinesweeperEnv
from agents import RandomAgent

# Create environment
env = MinesweeperEnv(rows=10, cols=10, mines=10, seed=42)

# Create agent
agent = RandomAgent(env)

# Run episode
obs, _ = env.reset()
done = False
while not done:
    action = agent.predict(obs)
    obs, reward, done, truncated, info = env.step(action)
    
    if done:
        print(f"Game Over. Won: {info.get('won')}")
```

## Environment Details

### Observation Space
Box(3, rows, cols), dtype=int8
- Channel 0: Revealed mask (0=hidden, 1=revealed)
- Channel 1: Flagged mask (0=no, 1=flagged)
- Channel 2: Neighbor counts (-1=unknown, 0-8=count)

### Action Space
Discrete(2 * rows * cols)
- `0` to `rows*cols - 1`: Reveal cell `i`
- `rows*cols` to `2*rows*cols - 1`: Flag/Unflag cell `i`

### Rewards
- Step: -0.1
- Reveal Safe: +5.0 * (number of revealed cells)
- Reveal Mine: -15
- Flag Cell: -6
- Win: +50
