# Maze Exploration with Reinforcement Learning

This repository contains implementations of reinforcement learning algorithms for solving maze navigation problems. The project demonstrates two different approaches: Deep Q-Network (DQN) and Q-Learning with Q-Tables.

## 🎯 Project Overview

The maze exploration project implements a custom Gymnasium environment where an agent must navigate through a 10x10 maze to reach the goal position. The agent learns optimal navigation strategies using reinforcement learning algorithms.

## 📁 Project Structure

```
Maze Exploration/
├── DQN/                           # Deep Q-Network Implementation
│   ├── MazeEnvEasy10x10.py       # DQN maze environment and training
│   ├── models/                    # Trained model files
│   │   └── dqn_maze_easy.zip     # Pre-trained DQN model
│   ├── plots/                     # Training visualization plots
│   │   ├── training_analysis_easy.png
│   │   └── training_analysis_easyv1.png
│   └── training_analysis_easy.png # Training progress plots
├── Q-Table/                       # Q-Learning Implementation
│   ├── MazeEnvQLearning.py       # Q-Learning maze environment
│   └── QTable_plots_Maze/        # Q-Learning training plots
│       └── q_learning_training_progress.png
├── maze_validator.py             # Maze validation and solver utilities
├── template.py                   # Custom environment template
└── README.md                     # This file
```

## 🚀 Features

### Environment Specifications
- **Maze Size**: 10x10 grid
- **Actions**: 4 discrete actions (Up, Down, Left, Right)
- **Observation Space**: Agent's current position (x, y coordinates)
- **Goal**: Navigate from start position (0,0) to goal position (9,9)
- **Reward Structure**: 
  - +10 for reaching the goal
  - -1 for each step taken
  - -5 for hitting walls
  - -0.1 for revisiting cells

### Implemented Algorithms

#### 1. Deep Q-Network (DQN)
- **File**: `DQN/MazeEnvEasy10x10.py`
- **Framework**: Stable Baselines3
- **Features**:
  - Neural network-based Q-function approximation
  - Experience replay buffer
  - Target network for stable training
  - Training callbacks for monitoring progress
  - Model saving and loading capabilities

#### 2. Q-Learning with Q-Table
- **File**: `Q-Table/MazeEnvQLearning.py`
- **Features**:
  - Tabular Q-learning implementation
  - Epsilon-greedy exploration strategy
  - Learning rate scheduling
  - Training progress visualization

## 🛠️ Installation & Setup

### Prerequisites
```bash
pip install gymnasium
pip install stable-baselines3
pip install numpy
pip install matplotlib
```

### Dependencies
- Python 3.8+
- Gymnasium (OpenAI Gym successor)
- Stable Baselines3
- NumPy
- Matplotlib

## 📖 Usage

### Running DQN Training
```python
# Navigate to DQN directory
cd DQN/

# Run the training script
python MazeEnvEasy10x10.py
```

### Running Q-Learning Training
```python
# Navigate to Q-Table directory
cd Q-Table/

# Run the Q-Learning script
python MazeEnvQLearning.py
```

### Using Pre-trained Models
```python
from stable_baselines3 import DQN

# Load pre-trained model
model = DQN.load("models/dqn_maze_easy.zip")

# Evaluate the model
from stable_baselines3.common.evaluation import evaluate_policy
mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=10)
```

## 🎮 Environment Details

### Maze Layout
The maze is a 10x10 grid where:
- `0` represents walkable paths
- `1` represents walls/obstacles
- Agent starts at position (0,0)
- Goal is at position (9,9)

### Action Space
- `0`: Move Up
- `1`: Move Down  
- `2`: Move Left
- `3`: Move Right

### Observation Space
- 2D coordinate vector representing agent's current position
- Bounds: [0, 0] to [9, 9]

## 📊 Training Results

The project includes training analysis plots showing:
- Episode rewards over time
- Training loss curves
- Success rate progression
- Exploration vs exploitation balance

## 🔧 Customization

### Modifying Maze Layout
Edit the maze array in the environment class:
```python
self.maze = np.array([
    [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 1, 1, 1, 1, 0],
    # ... rest of maze layout
])
```

### Adjusting Hyperparameters
- **Learning Rate**: Modify `learning_rate` parameter
- **Exploration**: Adjust `epsilon` values for exploration
- **Training Episodes**: Change `total_timesteps` parameter
- **Reward Structure**: Modify reward values in the `step()` method

## 🧪 Maze Validation

The `maze_validator.py` file contains utilities for:
- Validating maze solvability
- Finding optimal paths using algorithms like A*
- Testing maze connectivity

## 📝 Template Usage

The `template.py` file provides a skeleton for creating custom Gymnasium environments, useful for extending the project with new environments or algorithms.

## 🤝 Contributing

Feel free to contribute by:
- Adding new maze layouts
- Implementing additional RL algorithms
- Improving visualization tools
- Optimizing training performance

## 📄 License

This project is open source and available under the MIT License.

## 🎓 Learning Resources

This project serves as an educational resource for understanding:
- Reinforcement Learning fundamentals
- Gymnasium environment development
- Deep Q-Networks and Q-Learning
- Stable Baselines3 framework usage
- Maze navigation problems

---

**Happy Learning! 🎯**
