# Maze Exploration with Reinforcement Learning

This repository contains comprehensive implementations of reinforcement learning algorithms for solving maze navigation problems. The project demonstrates multiple approaches including Deep Q-Network (DQN), Proximal Policy Optimization (PPO), and Q-Learning with Q-Tables across different maze sizes.

## 🎯 Project Overview

The maze exploration project implements custom Gymnasium environments where an agent must navigate through mazes of varying complexity (5x5, 10x10, and 50x50) to reach the goal position. The project includes comparative analysis of different RL algorithms, complete with training visualizations, performance metrics, and trained models.

## 📁 Project Structure

```
Maze Exploration/
├── DQN/                                      # Basic DQN Implementation (10x10)
│   ├── MazeEnvEasy10x10.py                  # DQN maze environment and training
│   ├── models/                               # Trained model files
│   │   └── dqn_maze_easy.zip                # Pre-trained DQN model
│   └── plots/                                # Training visualization plots
│       ├── training_analysis_easy.png
│       └── training_analysis_easyv1.png
├── Q-Table/                                  # Basic Q-Learning Implementation
│   ├── MazeEnvQLearning.py                  # Q-Learning maze environment (10x10)
│   ├── maze_validator.py                    # Maze validation and solver utilities
│   └── QTable_plots_Maze/                   # Q-Learning training plots
│       └── q_learning_training_progress.png
├── DQN_PPO_QLearning_BigMaze_Planning_Comparison/  # Comprehensive Algorithm Comparison
│   ├── MazeEnvEasyDQN.py                    # DQN implementation (50x50)
│   ├── MazeEnvEasyPPO.py                    # PPO implementation (50x50)
│   ├── MazeEnvEasyQlearning5x5.py           # Q-Learning (5x5 maze)
│   ├── MazeEnvEasyQlearning50x50.py         # Q-Learning (50x50 maze)
│   └── inference/                            # Trained models and results
│       ├── DQN_Maze_Agent.zip               # Trained DQN model
│       ├── PPO_Maze_Agent.zip               # Trained PPO model
│       ├── QTable_Final_Optimal.pkl         # Q-Table for 5x5 maze
│       ├── QTable_50x50_Final_Optimal.pkl   # Q-Table for 50x50 maze
│       ├── DQN_Maze_Agent_*.png             # DQN visualizations
│       ├── PPO_Maze_Agent_*.png             # PPO visualizations
│       ├── Q_Learning_Maze_Agent_*.png      # Q-Learning visualizations (5x5)
│       ├── Q_Learning_50x50_Maze_Agent_*.png # Q-Learning visualizations (50x50)
│       ├── Q_Values_*.png                   # Q-value heatmaps
│       ├── q_value_visualizer.py            # Q-value visualization tool
│       ├── q_value_arrow_visualizer.py      # Arrow-based Q-value viz
│       └── *_training_time_log.txt          # Training time logs
├── template.py                              # Custom environment template
└── README.md                                # This file
```

## 🚀 Features

### Environment Specifications
- **Maze Sizes**: Multiple complexity levels
  - 5x5 grid (simple maze for Q-Learning)
  - 10x10 grid (moderate complexity)
  - 50x50 grid (large-scale maze)
- **Actions**: 4 discrete actions (Up, Down, Left, Right)
- **Observation Space**: Agent's current position (x, y coordinates)
- **Goal**: Navigate from start position to goal position
- **Reward Structure**: 
  - +10 for reaching the goal
  - -1 for each step taken
  - -5 for hitting walls
  - -0.1 for revisiting cells

### Implemented Algorithms

#### 1. Deep Q-Network (DQN)
- **Files**: 
  - `DQN/MazeEnvEasy10x10.py` (10x10 maze)
  - `DQN_PPO_QLearning_BigMaze_Planning_Comparison/MazeEnvEasyDQN.py` (50x50 maze)
- **Framework**: Stable Baselines3
- **Features**:
  - Neural network-based Q-function approximation
  - Experience replay buffer
  - Target network for stable training
  - Training callbacks with episode tracking
  - Model parameter counting and analysis
  - Comprehensive visualization of training progress
  - Final optimal path visualization

#### 2. Proximal Policy Optimization (PPO)
- **File**: `DQN_PPO_QLearning_BigMaze_Planning_Comparison/MazeEnvEasyPPO.py`
- **Framework**: Stable Baselines3
- **Features**:
  - Policy gradient method with clipped objective
  - Actor-critic architecture
  - Robust training on large 50x50 mazes
  - Episode-by-episode tracking
  - Model complexity analysis
  - Training metrics and visualizations

#### 3. Q-Learning with Q-Table
- **Files**: 
  - `Q-Table/MazeEnvQLearning.py` (10x10 maze)
  - `DQN_PPO_QLearning_BigMaze_Planning_Comparison/MazeEnvEasyQlearning5x5.py` (5x5 maze)
  - `DQN_PPO_QLearning_BigMaze_Planning_Comparison/MazeEnvEasyQlearning50x50.py` (50x50 maze)
- **Features**:
  - Tabular Q-learning implementation
  - Epsilon-greedy exploration strategy with decay
  - Learning rate scheduling
  - Q-value heatmap visualizations
  - Arrow-based action policy visualization
  - Q-table export (both .pkl and .txt formats)
  - Training progress tracking and plotting

### Algorithm Comparison Suite
The `DQN_PPO_QLearning_BigMaze_Planning_Comparison` directory provides a comprehensive framework for comparing all three algorithms on the same large-scale 50x50 maze, including:
- Side-by-side performance metrics
- Training time comparisons
- Model complexity analysis
- Optimal path visualizations
- Episode reward progressions

## 🛠️ Installation & Setup

### Prerequisites
```bash
pip install gymnasium
pip install stable-baselines3[extra]
pip install numpy
pip install matplotlib
pip install pickle5  # For loading saved Q-tables
```

### Dependencies
- Python 3.8+
- Gymnasium (OpenAI Gym successor)
- Stable Baselines3 (with extra dependencies)
- NumPy
- Matplotlib
- Pickle (for Q-table serialization)

## 📖 Usage

### Basic Implementations (10x10 Maze)

#### Running DQN Training
```bash
cd DQN/
python MazeEnvEasy10x10.py
```

#### Running Q-Learning Training
```bash
cd Q-Table/
python MazeEnvQLearning.py
```

### Advanced Implementations (Large-Scale Mazes)

#### Running DQN on 50x50 Maze
```bash
cd DQN_PPO_QLearning_BigMaze_Planning_Comparison/
python MazeEnvEasyDQN.py
```

#### Running PPO on 50x50 Maze
```bash
cd DQN_PPO_QLearning_BigMaze_Planning_Comparison/
python MazeEnvEasyPPO.py
```

#### Running Q-Learning on 5x5 Maze
```bash
cd DQN_PPO_QLearning_BigMaze_Planning_Comparison/
python MazeEnvEasyQlearning5x5.py
```

#### Running Q-Learning on 50x50 Maze
```bash
cd DQN_PPO_QLearning_BigMaze_Planning_Comparison/
python MazeEnvEasyQlearning50x50.py
```

### Using Pre-trained Models

#### Loading DQN/PPO Models
```python
from stable_baselines3 import DQN, PPO

# Load pre-trained DQN model
dqn_model = DQN.load("DQN_PPO_QLearning_BigMaze_Planning_Comparison/inference/DQN_Maze_Agent.zip")

# Load pre-trained PPO model
ppo_model = PPO.load("DQN_PPO_QLearning_BigMaze_Planning_Comparison/inference/PPO_Maze_Agent.zip")

# Evaluate the model
from stable_baselines3.common.evaluation import evaluate_policy
mean_reward, std_reward = evaluate_policy(dqn_model, env, n_eval_episodes=10)
```

#### Loading Q-Tables
```python
import pickle

# Load Q-table for 5x5 maze
with open('DQN_PPO_QLearning_BigMaze_Planning_Comparison/inference/QTable_Final_Optimal.pkl', 'rb') as f:
    q_table_5x5 = pickle.load(f)

# Load Q-table for 50x50 maze
with open('DQN_PPO_QLearning_BigMaze_Planning_Comparison/inference/QTable_50x50_Final_Optimal.pkl', 'rb') as f:
    q_table_50x50 = pickle.load(f)
```

### Visualizing Q-Values
```bash
cd DQN_PPO_QLearning_BigMaze_Planning_Comparison/inference/

# Run Q-value visualizer
python q_value_visualizer.py

# Run arrow-based visualizer
python q_value_arrow_visualizer.py
```

## 🎮 Environment Details

### Maze Layouts
Mazes are grid-based environments where:
- `0` represents walkable paths
- `1` represents walls/obstacles
- Agent starts at position (0,0)
- Goal is at the bottom-right corner

**Available Maze Sizes:**
- **5x5**: Simple maze for baseline Q-Learning experiments
- **10x10**: Moderate complexity for initial testing
- **50x50**: Large-scale maze to demonstrate scalability and compare algorithms

### Action Space
- `0`: Move Up
- `1`: Move Down  
- `2`: Move Left
- `3`: Move Right

### Observation Space
- 2D coordinate vector representing agent's current position
- Bounds vary based on maze size:
  - 5x5: [0, 0] to [4, 4]
  - 10x10: [0, 0] to [9, 9]
  - 50x50: [0, 0] to [49, 49]

## 📊 Training Results & Visualizations

The project includes comprehensive training analysis and visualizations:

### Performance Metrics
- **Episode Rewards Progression**: Track how agents improve over training
- **Training Time Logs**: Detailed timing information for each algorithm
- **Final Optimal Paths**: Visualization of learned navigation strategies
- **Model Parameter Counts**: Analysis of model complexity

### Available Visualizations

#### DQN Visualizations
- Training rewards progression over episodes
- Final optimal path through the maze
- Model parameter count analysis

#### PPO Visualizations
- Training rewards progression over episodes
- Final optimal path through the maze
- Model parameter count analysis

#### Q-Learning Visualizations
- Training rewards progression over episodes
- Final optimal path through the maze
- Q-value heatmaps showing learned values
- Arrow-based policy visualization showing action preferences
- Model parameter count (Q-table size) comparison

### Comparison Analysis
The project enables direct comparison between:
- **Sample Efficiency**: Episodes needed to reach optimal performance
- **Training Time**: Computational cost of each algorithm
- **Memory Footprint**: Model size and parameter counts
- **Final Performance**: Quality of learned policies
- **Scalability**: Performance on different maze sizes (5x5, 10x10, 50x50)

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

#### DQN Hyperparameters
```python
model = DQN(
    "MlpPolicy",
    env,
    learning_rate=1e-3,          # Learning rate for optimizer
    buffer_size=50000,           # Size of replay buffer
    learning_starts=1000,        # Steps before training starts
    batch_size=32,               # Batch size for training
    gamma=0.99,                  # Discount factor
    target_update_interval=500,  # Target network update frequency
    exploration_fraction=0.1,    # Fraction of training for exploration
    exploration_final_eps=0.05   # Final exploration rate
)
```

#### PPO Hyperparameters
```python
model = PPO(
    "MlpPolicy",
    env,
    learning_rate=3e-4,     # Learning rate
    n_steps=2048,           # Steps per update
    batch_size=64,          # Batch size
    n_epochs=10,            # Optimization epochs per update
    gamma=0.99,             # Discount factor
    gae_lambda=0.95,        # GAE parameter
    clip_range=0.2          # PPO clipping parameter
)
```

#### Q-Learning Hyperparameters
```python
alpha = 0.1           # Learning rate
gamma = 0.99          # Discount factor
epsilon_start = 1.0   # Initial exploration rate
epsilon_end = 0.01    # Final exploration rate
epsilon_decay = 0.995 # Exploration decay rate
```

### Adjusting Reward Structure
Modify reward values in the `step()` method:
```python
def step(self, action):
    # ... movement logic ...
    
    if reached_goal:
        reward = 10  # Goal reward
    elif hit_wall:
        reward = -5  # Wall penalty
    elif revisited_cell:
        reward = -0.1  # Revisit penalty
    else:
        reward = -1  # Step penalty
```

### Changing Maze Size
To create a different maze size, modify the `MAZE_SIZE` constant:
```python
MAZE_SIZE = (50, 50)  # Change to desired size
```

## 🧪 Maze Validation

The `Q-Table/maze_validator.py` file contains utilities for:
- Validating maze solvability using pathfinding algorithms
- Finding optimal paths using backtracking and search algorithms
- Testing maze connectivity
- Analyzing maze structure and complexity

### Using Maze Validator
```python
from maze_validator import MazeSolver

solver = MazeSolver()
paths = solver.find_all_paths(0, 0, [], visited)
print(f"Found {len(paths)} valid paths through the maze")
```

## 📝 Template Usage

The `template.py` file provides a skeleton for creating custom Gymnasium environments, useful for extending the project with new environments or algorithms.

## 🤝 Contributing

Feel free to contribute by:
- Adding new maze layouts and complexity levels
- Implementing additional RL algorithms (A3C, SAC, TD3, etc.)
- Improving visualization tools and analysis methods
- Optimizing training performance and hyperparameters
- Adding more comparison metrics
- Extending to 3D mazes or different obstacle types
- Creating interactive visualization tools

## 📄 License

This project is open source and available under the MIT License.

## 🎓 Learning Resources

This project serves as an educational resource for understanding:
- **Reinforcement Learning Fundamentals**: Value functions, policies, and rewards
- **Gymnasium Environment Development**: Custom environment creation and integration
- **Deep Q-Networks (DQN)**: Experience replay, target networks, and neural Q-learning
- **Proximal Policy Optimization (PPO)**: Policy gradient methods and actor-critic architectures
- **Q-Learning**: Tabular methods and epsilon-greedy exploration
- **Stable Baselines3 Framework**: Training, evaluation, and model management
- **Algorithm Comparison**: Understanding trade-offs between different RL approaches
- **Scalability Analysis**: How algorithms perform on problems of varying complexity
- **Visualization Techniques**: Q-value heatmaps, policy visualization, and training metrics

## 🔍 Key Insights from the Project

### Algorithm Strengths
- **Q-Learning**: Excellent for small state spaces, interpretable Q-values, no neural network overhead
- **DQN**: Scales to larger state spaces, handles continuous observations, stable with experience replay
- **PPO**: Robust policy learning, good sample efficiency, works well with complex reward structures

### Performance Considerations
- **Memory**: Q-tables grow quadratically with maze size; neural networks have fixed size
- **Training Time**: Q-Learning is faster for small mazes; deep learning methods scale better
- **Sample Efficiency**: Varies based on hyperparameters and maze complexity
- **Generalization**: Neural approaches may generalize better to unseen maze configurations

---

## 📊 Project Highlights

✅ **3 RL Algorithms** implemented and compared  
✅ **3 Maze Sizes** (5x5, 10x10, 50x50) for scalability testing  
✅ **Comprehensive Visualizations** including Q-value heatmaps and optimal paths  
✅ **Pre-trained Models** ready for inference and evaluation  
✅ **Detailed Training Metrics** with episode-by-episode tracking  
✅ **Modular Code Structure** for easy experimentation and extension  

---

**Happy Learning! 🎯🚀**
