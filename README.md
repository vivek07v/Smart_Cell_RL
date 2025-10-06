# SmartCellRL

Reinforcement Learning for Adaptive Power Control in Multi-Cell Massive MIMO Networks

## Overview

SmartCellRL applies advanced deep reinforcement learning algorithms (R2D2, DQN, and PPO) to dynamically allocate power in massive MIMO wireless systems, optimizing data throughput while reducing interference and power consumption.

## Environment

- **7 cells**, each with **32 antennas**  
- **10 users** per cell  
- **Enhanced State**: [Power level, SINR, Sum rate, Interference, Mobility factor, Traffic load, Channel age]  
- **Action**: Discrete power levels (0–23 dBm)  
- **Advanced Reward**: Multi-objective optimization balancing throughput, power efficiency, interference, mobility, and fairness  

## Algorithms Implemented

- **PPO** (stable but slower) - Optimized with enhanced network architecture
- **DQN** (fast but less stable) - Enhanced with Double DQN and Dueling DQN
- **R2D2-like** (best performance and stability) - DQN with attention mechanisms

## Installation

### Prerequisites

- Python 3.9
- Ray RLlib
- PyTorch
- NumPy, SciPy

### Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd SmartCellRL

# Create virtual environment
conda create -n smartcellrl python=3.9
conda activate smartcellrl

# Install dependencies
pip install -r requirements.txt
```

## Project Structure

```
SmartCellRL/
├── README.md                    # Project documentation
├── requirements.txt             # Dependencies
├── algorithm_configs.py         # Enhanced algorithm configurations
├── run.ipynb                    # Jupyter notebook for training
├── network/                     # Core environment module
│   ├── __init__.py
│   ├── environment.py          # SmartCell environment
│   └── network_utils.py        # Utility functions
└── visualizations/              # Results and visualizations
    ├── results_dashboard.html   # Interactive dashboard
    ├── results_showcase.py      # Analysis script
    ├── SmartCellRL_Performance_Analysis.png
    └── SmartCellRL_Environment_Analysis.png
```

## Usage

### Basic Environment Setup

```python
import gymnasium as gym
from network import SmartCellEnv
import numpy as np

# Register and create the environment
gym.register(id="SmartCell-v0", entry_point=SmartCellEnv)

env = gym.make(
    "SmartCell-v0",
    N=7,          # Number of cells
    M=32,         # Number of antennas per cell
    K=10,         # Number of users per cell
    Ns=10,        # Number of channel samples
    min_P=-20,    # Minimum power (dBm)
    max_P=23,     # Maximum power (dBm)
    num_P=10,     # Number of power levels
    dtype=np.float32
)

# Example usage
state = env.reset()
for _ in range(100):
    action = env.action_space.sample()
    next_state, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        state = env.reset()
    else:
        state = next_state
```

### Training Agents

```python
import ray
from ray import air, tune
from ray.tune.registry import get_trainable_cls

# Initialize Ray
ray.init()

# Training configuration
config = (
    get_trainable_cls("R2D2")
    .get_default_config()
    .environment("SmartCell-v0")
    .framework("torch")
    .resources(num_gpus=1)
)

# Start training
results = tune.Tuner(
    "R2D2",
    param_space=config.to_dict(),
    run_config=air.RunConfig(stop={"timesteps_total": 100000}, local_dir="./results"),
).fit()
```

## Results

The enhanced algorithms achieved improved performance with the complex environment:

- **R2D2-like**: Best overall performance with attention mechanisms
- **DQN**: Fast convergence with Double DQN and Dueling DQN enhancements
- **PPO**: Stable learning with optimized network architecture

All algorithms successfully learned to:
- Optimize power allocation across multiple cells
- Minimize interference while maximizing throughput
- Balance data rate with power consumption efficiency
- Adapt to dynamic channel conditions and user mobility
- Handle time-varying traffic patterns

## Key Features

- **Multi-cell interference modeling**: Realistic channel conditions with inter-cell interference
- **Dynamic channel conditions**: Channel aging and mobility effects
- **User mobility simulation**: Random walk mobility model with speed variations
- **Traffic pattern modeling**: Time-varying traffic demands and load balancing
- **Advanced reward shaping**: Multi-objective optimization with fairness and stability bonuses
- **Adaptive power control**: Dynamic power allocation based on channel state
- **Energy efficiency**: Reward function balances throughput with power consumption
- **Scalable architecture**: Supports varying numbers of cells, antennas, and users

## Future Work

- Add A3C or SAC for continuous power control  
- Extend to multi-agent RL for decentralized base station coordination
- Implement federated learning for distributed optimization
- Add support for heterogeneous networks (macro/micro cells)
- Implement curriculum learning for progressive training
- Add more sophisticated mobility models

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature requests.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

**Vivek Vignesh** - SmartCellRL Developer
