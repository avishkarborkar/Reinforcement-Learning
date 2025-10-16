import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt
import os
from stable_baselines3.common.callbacks import BaseCallback


N_DISCRETE_ACTIONS = 4
MAZE_SIZE = (10, 10)
seed = 42 #Random Seed

# Callback to track training metrics
class TrainingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.episode_count = 0
        
    def _on_step(self) -> bool:
        # Track episode rewards and lengths
        if 'episode' in self.locals['infos'][0]:
            ep_info = self.locals['infos'][0]['episode']
            self.episode_rewards.append(ep_info['r'])
            self.episode_lengths.append(ep_info['l'])
            self.episode_count += 1
            
        # Track training loss
        if 'loss' in self.locals:
            self.losses.append(self.locals['loss'])
            
        return True

class MazeEnv(gym.Env):
    def __init__(self, maze_size: tuple[int, int] = MAZE_SIZE):
        self.action_space = spaces.Discrete(N_DISCRETE_ACTIONS)
        self.observation_space = spaces.Box(low = np.array([0, 0]), high = np.array([maze_size[0]-1, maze_size[1]-1]), shape = (2,), dtype = np.int64)
        self.maze_size = maze_size
        self.max_steps = 100  
        self.current_step = 0
        self.goal_position = (9, 9)  
        self.visited_cells = set((0, 0))
        
        self.maze = np.array([
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 0, 1, 1, 1, 1, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 0, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 0, 1, 1, 0, 1, 1, 1, 1, 0],
            [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 1, 1, 0, 1, 1, 1, 0],
            [0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 1, 1, 0, 1, 1, 0],
        ])

        self.agent_position = (0, 0)
        self.reset()
        
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.current_step = 0
        self.agent_position = (0, 0)
        self.visited_cells = set((0, 0))
        return self._get_obs(), {}

    def step(self, action):
        self.current_step += 1
        
        #Max Steps
        if self.current_step >= self.max_steps:
            observation = self._get_obs()
            reward = -1.0
            done = True
            truncated = True
            info = {'reason': 'max_steps_reached'}
            return observation, reward, done, truncated, info
        
        new_x = self.agent_position[0]
        new_y = self.agent_position[1]

        if action == 0:
            new_x -= 1
        elif action == 1:
            new_x += 1
        elif action == 2:
            new_y -= 1
        elif action == 3:
            new_y += 1

        #Boundary Hit
        if new_x < 0 or new_x >= self.maze_size[0] or new_y < 0 or new_y >= self.maze_size[1]:
            observation = self._get_obs()
            reward = -0.5
            done = False
            truncated = False
            info = {'reason': 'boundary_hit'}
            return observation, reward, done, truncated, info
        
        #Obstacle Hit
        if self.maze[new_x, new_y] == 1:
            observation = self._get_obs()
            reward = -0.75
            done = False
            truncated = False
            info = {'reason': 'obstacle_hit'}
            return observation, reward, done, truncated, info

        # Successful move - update position
        self.agent_position = (new_x, new_y)

        #Goal Reached
        if self.agent_position == self.goal_position:
            observation = self._get_obs()
            reward = 10.0
            done = True
            truncated = False
            info = {'reason': 'goal_reached'}
            return observation, reward, done, truncated, info
        
        # Check visited cells for normal moves
        if self.agent_position in self.visited_cells:
            reward = -0.5  # Penalty for revisiting
        else:
            reward = -0.05  # Normal move
            self.visited_cells.add(self.agent_position)
        
        observation = self._get_obs()
        done = False
        truncated = False
        info = {'reason': 'step_taken'}
        return observation, reward, done, truncated, info

    def render(self):
        print(f'Agent: {self.agent_position}, Goal: {self.goal_position}')

    def close(self):
        pass
        

    def _get_obs(self):
        return np.array([self.agent_position[0], self.agent_position[1]], dtype=np.int64)

    def get_optimal_path(self, model, max_steps=100):
        """Get the optimal path from the trained model"""
        obs, _ = self.reset()
        path = [self.agent_position]
        total_reward = 0
        
        for step in range(max_steps):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = self.step(action)
            path.append(self.agent_position)
            total_reward += reward
            
            if done:
                break
                
        return path, total_reward, info.get('reason', 'unknown')

def visualize_training_and_path():
    """Create comprehensive visualizations"""
    # Create output directory
    output_dir = "DQN_Maze20x20"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create environment
    env = MazeEnv()
    if check_env(env) == None:
        print("Environment is valid")
    else:
        print("Environment is invalid")
    
    # Create callback to track training
    callback = TrainingCallback()
    
    # Create and train model
    model = DQN(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=0.001,
        buffer_size=100000,
        learning_starts=10000,
        batch_size=64,
        train_freq=4,
        target_update_interval=1000,
        exploration_fraction=0.3,
        exploration_initial_eps=1.0,
        exploration_final_eps=0.05
    )
    
    print("Starting training...")
    model.learn(total_timesteps=2000000, callback=callback)
    
    # Evaluate the model
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)
    print(f"Mean reward: {mean_reward} +/- {std_reward}")
    
    # Save the model
    model.save(os.path.join(output_dir, "dqn_maze_easy"))
    
    # Get optimal path
    print("Finding optimal path...")
    path, path_reward, end_reason = env.get_optimal_path(model)
    
    # Create visualizations
    fig = plt.figure(figsize=(20, 12))
    
    # 1. Training Progress - Episode Rewards
    plt.subplot(2, 3, 1)
    if callback.episode_rewards:
        # Smooth the rewards for better visualization
        window_size = min(50, len(callback.episode_rewards) // 10)
        if window_size > 1:
            smoothed_rewards = np.convolve(callback.episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(smoothed_rewards, 'b-', linewidth=2, label=f'Smoothed (window={window_size})')
        plt.plot(callback.episode_rewards, 'b-', alpha=0.3, label='Raw rewards')
        plt.title('Training Progress - Episode Rewards', fontsize=14, fontweight='bold')
        plt.xlabel('Episode')
        plt.ylabel('Total Reward')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # 2. Training Progress - Episode Lengths
    plt.subplot(2, 3, 2)
    if callback.episode_lengths:
        window_size = min(50, len(callback.episode_lengths) // 10)
        if window_size > 1:
            smoothed_lengths = np.convolve(callback.episode_lengths, np.ones(window_size)/window_size, mode='valid')
            plt.plot(smoothed_lengths, 'r-', linewidth=2, label=f'Smoothed (window={window_size})')
        plt.plot(callback.episode_lengths, 'r-', alpha=0.3, label='Raw lengths')
        plt.title('Training Progress - Episode Lengths', fontsize=14, fontweight='bold')
        plt.xlabel('Episode')
        plt.ylabel('Steps per Episode')
        plt.legend()
        plt.grid(True, alpha=0.3)
    
    # 3. Training Loss (if available)
    plt.subplot(2, 3, 3)
    if callback.losses:
        plt.plot(callback.losses, 'g-', linewidth=1)
        plt.title('Training Loss', fontsize=14, fontweight='bold')
        plt.xlabel('Training Step')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)
    else:
        plt.text(0.5, 0.5, 'Loss data not available', ha='center', va='center', transform=plt.gca().transAxes)
        plt.title('Training Loss', fontsize=14, fontweight='bold')
    
    # 4. Maze with Optimal Path
    plt.subplot(2, 3, 4)
    maze_display = env.maze.copy()
    
    # Mark the path
    for i, pos in enumerate(path):
        if i == 0:  # Start position
            maze_display[pos[0], pos[1]] = 2  # Green for start
        elif i == len(path) - 1:  # End position
            maze_display[pos[0], pos[1]] = 3  # Red for end
        else:  # Path
            maze_display[pos[0], pos[1]] = 4  # Blue for path
    
    # Create custom colormap
    colors = ['white', 'black', 'green', 'red', 'blue']
    cmap = plt.matplotlib.colors.ListedColormap(colors)
    
    plt.imshow(maze_display, cmap=cmap, interpolation='nearest')
    plt.title(f'Optimal Path Found\nPath Length: {len(path)} steps\nTotal Reward: {path_reward:.2f}\nEnd Reason: {end_reason}', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Y Coordinate')
    plt.ylabel('X Coordinate')
    
    # Add legend
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
        plt.Rectangle((0,0),1,1, facecolor='black', label='Wall'),
        plt.Rectangle((0,0),1,1, facecolor='green', label='Start'),
        plt.Rectangle((0,0),1,1, facecolor='red', label='Goal'),
        plt.Rectangle((0,0),1,1, facecolor='blue', label='Path')
    ]
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1))
    
    # 5. Path Visualization with Arrows
    plt.subplot(2, 3, 5)
    plt.imshow(env.maze, cmap='gray', interpolation='nearest')
    
    # Draw path with arrows
    for i in range(len(path) - 1):
        start = path[i]
        end = path[i + 1]
        
        # Convert to display coordinates (flip y-axis)
        start_display = (start[1], start[0])
        end_display = (end[1], end[0])
        
        # Draw arrow
        plt.arrow(start_display[0], start_display[1], 
                 end_display[0] - start_display[0], 
                 end_display[1] - start_display[1],
                 head_width=0.3, head_length=0.2, fc='red', ec='red', alpha=0.7)
    
    # Mark start and end
    plt.plot(path[0][1], path[0][0], 'go', markersize=10, label='Start')
    plt.plot(path[-1][1], path[-1][0], 'ro', markersize=10, label='Goal')
    
    plt.title('Path with Direction Arrows', fontsize=14, fontweight='bold')
    plt.xlabel('Y Coordinate')
    plt.ylabel('X Coordinate')
    plt.legend()
    
    # 6. Training Summary
    plt.subplot(2, 3, 6)
    plt.axis('off')
    
    # Create summary text
    summary_text = f"""
    TRAINING SUMMARY
    ================
    
    Environment: 20x20 Maze
    Algorithm: DQN (Deep Q-Network)
    
    Training Episodes: {len(callback.episode_rewards)}
    Total Timesteps: 1,000,000
    
    Final Performance:
    • Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}
    • Optimal Path Length: {len(path)} steps
    • Path Reward: {path_reward:.2f}
    • Success Rate: {'✓ Goal Reached' if end_reason == 'goal_reached' else '✗ ' + end_reason}
    
    Training Progress:
    • Initial Avg Reward: {np.mean(callback.episode_rewards[:100]):.2f}
    • Final Avg Reward: {np.mean(callback.episode_rewards[-100:]):.2f}
    • Improvement: {np.mean(callback.episode_rewards[-100:]) - np.mean(callback.episode_rewards[:100]):.2f}
    
    Model Parameters:
    • Learning Rate: 0.001
    • Buffer Size: 100,000
    • Batch Size: 64
    • Exploration: 30% → 5%
    """
    
    plt.text(0.05, 0.95, summary_text, transform=plt.gca().transAxes, 
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_analysis_easy.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print path coordinates
    print(f"\n{'='*50}")
    print("OPTIMAL PATH COORDINATES:")
    print(f"{'='*50}")
    for i, pos in enumerate(path):
        print(f"Step {i:2d}: ({pos[0]:2d}, {pos[1]:2d})")
    print(f"{'='*50}")
    print(f"Total steps: {len(path)}")
    print(f"Total reward: {path_reward:.2f}")
    print(f"End reason: {end_reason}")
    
    return model, path, callback

# Run the complete training and visualization
if __name__ == "__main__":
    model, optimal_path, training_data = visualize_training_and_path()

        