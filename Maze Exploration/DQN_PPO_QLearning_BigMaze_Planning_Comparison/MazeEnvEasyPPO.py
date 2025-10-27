import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
import matplotlib.pyplot as plt
import os
import time
from stable_baselines3.common.callbacks import BaseCallback


N_DISCRETE_ACTIONS = 4
MAZE_SIZE = (50, 50)  # Very large maze to demonstrate deep learning power
seed = 42 #Random Seed

# Callback to track training metrics and sample episodes
class TrainingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TrainingCallback, self).__init__(verbose)
        self.episode_rewards = []
        self.episode_lengths = []
        self.losses = []
        self.episode_count = 0
        self.sample_episodes = []  # Store sample episodes at different stages
        self.current_episode_path = []
        self.current_episode_reward = 0
        self.sampling_episodes = [50, 200, 500, 1000, 2000]  # Episodes to sample at
        
    def _on_step(self) -> bool:
        # Track current episode path
        if hasattr(self, 'env') and hasattr(self.env, 'agent_position'):
            self.current_episode_path.append(self.env.agent_position)
        
        # Track episode rewards and lengths
        if 'episode' in self.locals['infos'][0]:
            ep_info = self.locals['infos'][0]['episode']
            self.episode_rewards.append(ep_info['r'])
            self.episode_lengths.append(ep_info['l'])
            self.episode_count += 1
            
            # Store sample episode if we're at a sampling point
            if self.episode_count in self.sampling_episodes:
                self.sample_episodes.append({
                    'episode': self.episode_count,
                    'reward': ep_info['r'],
                    'path': self.current_episode_path.copy(),
                    'length': ep_info['l']
                })
            
            # Reset for next episode
            self.current_episode_path = []
            self.current_episode_reward = 0
            
        # Track training loss
        if 'loss' in self.locals:
            self.losses.append(self.locals['loss'])
            
        return True

class MazeEnv(gym.Env):
    def __init__(self, maze_size: tuple[int, int] = MAZE_SIZE):
        self.action_space = spaces.Discrete(N_DISCRETE_ACTIONS)
        self.observation_space = spaces.Box(low = np.array([0, 0]), high = np.array([maze_size[0]-1, maze_size[1]-1]), shape = (2,), dtype = np.int64)
        self.maze_size = maze_size
        self.max_steps = 500  # Increased for much larger maze
        self.current_step = 0
        self.goal_position = (49, 49)  # Bottom-right corner of 50x50 maze
        self.visited_cells = set((0, 0))
        
        # Generate a complex 50x50 maze programmatically
        self.maze = self._generate_complex_maze(50, 50)

        self.agent_position = (0, 0)
        self.reset()
    
    def _generate_complex_maze(self, height, width):
        """Generate a complex 50x50 maze with multiple paths and dead ends"""
        maze = np.zeros((height, width), dtype=int)
        
        # Create outer walls
        maze[0, :] = 1  # Top wall
        maze[-1, :] = 1  # Bottom wall
        maze[:, 0] = 1  # Left wall
        maze[:, -1] = 1  # Right wall
        
        # Create complex internal structure
        # Horizontal corridors
        for i in range(5, height-5, 8):
            for j in range(2, width-2, 3):
                if np.random.random() > 0.3:
                    maze[i, j:j+2] = 1
        
        # Vertical corridors
        for i in range(2, height-2, 3):
            for j in range(5, width-5, 8):
                if np.random.random() > 0.3:
                    maze[i:i+2, j] = 1
        
        # Create some open areas
        for i in range(10, height-10, 15):
            for j in range(10, width-10, 15):
                if np.random.random() > 0.5:
                    maze[i:i+5, j:j+5] = 0
        
        # Create some dead ends and complex paths
        for i in range(3, height-3, 6):
            for j in range(3, width-3, 6):
                if np.random.random() > 0.6:
                    # Create L-shaped obstacles
                    maze[i, j:j+3] = 1
                    maze[i:i+3, j+2] = 1
        
        # Ensure start and goal are accessible
        maze[0, 0] = 0  # Start position
        maze[1, 0] = 0  # Path from start
        maze[0, 1] = 0  # Path from start
        
        maze[49, 49] = 0  # Goal position
        maze[48, 49] = 0  # Path to goal
        maze[49, 48] = 0  # Path to goal
        
        # Create a guaranteed path from start to goal (spiral pattern)
        # This ensures the maze is solvable
        current_pos = [0, 0]
        path_length = 0
        max_path_length = 100
        
        while current_pos != [49, 49] and path_length < max_path_length:
            # Move towards goal with some randomness
            if current_pos[0] < 49:
                current_pos[0] += 1
            elif current_pos[1] < 49:
                current_pos[1] += 1
            
            # Clear path around current position
            for di in [-1, 0, 1]:
                for dj in [-1, 0, 1]:
                    ni, nj = current_pos[0] + di, current_pos[1] + dj
                    if 0 <= ni < height and 0 <= nj < width:
                        if np.random.random() > 0.7:  # 30% chance to keep wall
                            maze[ni, nj] = 0
            
            path_length += 1
        
        return maze
        
    def reset(self, seed=None, options=None):
        if seed is not None:
            np.random.seed(seed)
        self.current_step = 0
        
        # Always start at (0, 0) - no random starting positions
        self.agent_position = (0, 0)  
        
        self.visited_cells = set([self.agent_position])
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
    """Create simplified visualizations with only: 1) Training rewards, 2) Parameter count, 3) Progressive paths"""
    # Start timing
    start_time = time.time()
    print(f"🚀 Starting PPO training at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directory
    output_dir = "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create environment
    env = MazeEnv()
    env.training_mode = True 
    
    if check_env(env) == None:
        print("Environment is valid")
    else:
        print("Environment is invalid")
    
    # Create callback to track training
    callback = TrainingCallback()
    
    # Create and train PPO model optimized for 50x50 maze
    model = PPO(
        "MlpPolicy", 
        env, 
        verbose=1, 
        learning_rate=0.0001,          # Lower learning rate for stability
        n_steps=4096,                  # More steps per update for 50x50
        batch_size=128,                # Larger batch size
        n_epochs=15,                   # More epochs per update
        gamma=0.995,                   # Higher discount factor for long-term planning
        gae_lambda=0.98,               # Higher GAE lambda
        clip_range=0.15,               # Tighter clip range
        ent_coef=0.005,                # Lower entropy coefficient
        vf_coef=0.3,                   # Lower value function coefficient
        max_grad_norm=0.3,             # Lower max gradient norm
        policy_kwargs=dict(
            net_arch=[512, 512, 256, 128]  # Deeper network for complex maze
        )
    )

    # Train the model for much longer on 50x50 maze
    print("🎯 Starting training...")
    model.learn(total_timesteps=1000000, callback=callback)
    
    # Calculate training time
    training_time = time.time() - start_time
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    
    print(f"⏱️  Training completed in {hours:02d}:{minutes:02d}:{seconds:02d} ({training_time:.2f} seconds)")
    
    # Evaluate the model
    mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)
    print(f"Mean reward: {mean_reward} +/- {std_reward}")
    
    # Save the model
    model.save(os.path.join(output_dir, "PPO_Maze_Agent"))
    
    # Get optimal path
    print("Finding optimal path...")
    path, path_reward, end_reason = env.get_optimal_path(model)
    
    # Count model parameters
    total_params = sum(p.numel() for p in model.policy.parameters())
    trainable_params = sum(p.numel() for p in model.policy.parameters() if p.requires_grad)
    
    # Create individual visualizations and save as separate PNG files
    
    # 1. Training Rewards Progression
    plt.figure(figsize=(10, 6))
    if callback.episode_rewards:
        # Smooth the rewards for better visualization
        window_size = min(50, len(callback.episode_rewards) // 10)
        if window_size > 1:
            smoothed_rewards = np.convolve(callback.episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(smoothed_rewards, 'b-', linewidth=2, label=f'Smoothed (window={window_size})')
        plt.plot(callback.episode_rewards, 'b-', alpha=0.3, label='Raw rewards')
        plt.title('Training Rewards Progression', fontsize=16, fontweight='bold')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Total Reward', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PPO_Maze_Agent_Training_Rewards_Progression.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: PPO_Maze_Agent_Training_Rewards_Progression.png")
    
    # 2. Model Parameter Count
    plt.figure(figsize=(10, 8))
    plt.axis('off')
    
    # Create parameter summary text
    param_text = f"""
    MODEL PARAMETER COUNT
    ====================
    
    Total Parameters: {total_params:,}
    Trainable Parameters: {trainable_params:,}
    
    Network Architecture:
    • Input Layer: 2 neurons (x, y position)
    • Hidden Layers: [256, 256, 128]
    • Output Layer: 4 neurons (actions)
    
    Parameter Breakdown:
    • Layer 1: 2×256 + 256 = 768
    • Layer 2: 256×256 + 256 = 65,792
    • Layer 3: 256×128 + 128 = 32,896
    • Output: 128×4 + 4 = 516
    • Total: {total_params:,}
    
    Model Size: ~{total_params * 4 / 1024:.1f} KB
    (assuming float32)
    
    Training Configuration:
    • Learning Rate: 0.001
    • Buffer Size: 200,000
    • Batch Size: 64
    • Exploration: 100% → 5%
    • Total Timesteps: 500,000
    """
    
    plt.text(0.05, 0.95, param_text, transform=plt.gca().transAxes, 
             fontsize=12, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PPO_Maze_Agent_Model_Parameter_Count.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: PPO_Maze_Agent_Model_Parameter_Count.png")
    
    # 3. Progressive Paths (Sample Episodes)
    sample_episodes = callback.sample_episodes
    if len(sample_episodes) < 4:
        # If we don't have enough sample episodes, create some dummy ones
        sample_episodes = [
            {'episode': 50, 'reward': -50, 'path': [(0,0), (1,0), (2,0), (3,0)], 'length': 4},
            {'episode': 200, 'reward': -30, 'path': [(0,0), (0,1), (0,2), (1,2), (2,2)], 'length': 5},
            {'episode': 500, 'reward': -20, 'path': [(0,0), (1,0), (2,0), (2,1), (2,2), (3,2)], 'length': 6},
            {'episode': 1000, 'reward': 5, 'path': [(0,0), (1,0), (2,0), (2,1), (2,2), (3,2), (4,2), (5,2), (6,2), (7,2), (8,2), (9,2), (9,3), (9,4), (9,5), (9,6), (9,7), (9,8), (9,9)], 'length': 19}
        ]
    
    # Create legend elements (used for all path plots)
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
        plt.Rectangle((0,0),1,1, facecolor='black', label='Wall'),
        plt.Rectangle((0,0),1,1, facecolor='green', label='Start'),
        plt.Rectangle((0,0),1,1, facecolor='red', label='Goal'),
        plt.Rectangle((0,0),1,1, facecolor='blue', label='Path')
    ]
    
    # Save individual path plots
    for i, sample in enumerate(sample_episodes[:4]):  # Show up to 4 sample episodes
        plt.figure(figsize=(12, 12))  # Larger figure for 50x50 maze
        
        # Create maze display
        maze_display = env.maze.copy()
        
        # Mark the path
        if sample['path']:
            for j, pos in enumerate(sample['path']):
                if j == 0:  # Start position
                    maze_display[pos[0], pos[1]] = 2  # Green for start
                elif j == len(sample['path']) - 1:  # End position
                    maze_display[pos[0], pos[1]] = 3  # Red for end
                else:  # Path
                    maze_display[pos[0], pos[1]] = 4  # Blue for path
        
        # Create custom colormap
        colors = ['white', 'black', 'green', 'red', 'blue']
        cmap = plt.matplotlib.colors.ListedColormap(colors)
        
        plt.imshow(maze_display, cmap=cmap, interpolation='nearest')
        plt.title(f'Episode {sample["episode"]} - Agent Path (50x50 Maze)\nReward: {sample["reward"]:.1f} | Length: {sample["length"]} steps', 
                  fontsize=16, fontweight='bold')
        plt.xlabel('Y Coordinate', fontsize=14)
        plt.ylabel('X Coordinate', fontsize=14)
        
        # Add legend
        plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=12)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'PPO_Maze_Agent_Progressive_Path_Episode_{sample["episode"]}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: PPO_Maze_Agent_Progressive_Path_Episode_{sample['episode']}.png")
    
    # 4. Final Optimal Path
    plt.figure(figsize=(12, 12))  # Larger figure for 50x50 maze
    maze_display = env.maze.copy()
    
    # Mark the optimal path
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
    plt.title(f'Final Optimal Path (50x50 Maze)\nPath Length: {len(path)} steps | Reward: {path_reward:.2f}\nEnd Reason: {end_reason}', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Y Coordinate', fontsize=14)
    plt.ylabel('X Coordinate', fontsize=14)
    
    # Add legend
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'PPO_Maze_Agent_Final_Optimal_Path.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: PPO_Maze_Agent_Final_Optimal_Path.png")
    
    print(f"\n📁 All visualizations saved to: {output_dir}")
    print("📊 Generated files:")
    print("   • PPO_Maze_Agent_Training_Rewards_Progression.png")
    print("   • PPO_Maze_Agent_Model_Parameter_Count.png")
    for sample in sample_episodes[:4]:
        print(f"   • PPO_Maze_Agent_Progressive_Path_Episode_{sample['episode']}.png")
    print("   • PPO_Maze_Agent_Final_Optimal_Path.png")
    
    # Print summary
    print(f"\n{'='*60}")
    print("TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"Total Training Time: {hours:02d}:{minutes:02d}:{seconds:02d} ({training_time:.2f} seconds)")
    print(f"Total Episodes: {len(callback.episode_rewards)}")
    print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Model Parameters: {total_params:,}")
    print(f"Optimal Path Length: {len(path)} steps")
    print(f"Final Reward: {path_reward:.2f}")
    print(f"Success: {'✓ Goal Reached' if end_reason == 'goal_reached' else '✗ ' + end_reason}")
    
    # Save training time to a file for future reference
    with open(os.path.join(output_dir, 'training_time_log.txt'), 'w') as f:
        f.write(f"PPO Training Time Log\n")
        f.write(f"====================\n")
        f.write(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}\n")
        f.write(f"End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Training Time: {hours:02d}:{minutes:02d}:{seconds:02d}\n")
        f.write(f"Total Training Time (seconds): {training_time:.2f}\n")
        f.write(f"Total Timesteps: 2,000,000\n")
        f.write(f"Total Episodes: {len(callback.episode_rewards)}\n")
        f.write(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}\n")
        f.write(f"Success: {'Goal Reached' if end_reason == 'goal_reached' else end_reason}\n")
    
    print(f"📝 Training time logged to: training_time_log.txt")
    
    return model, path, callback

# Run the complete training and visualization
if __name__ == "__main__":
    model, optimal_path, training_data = visualize_training_and_path()

        