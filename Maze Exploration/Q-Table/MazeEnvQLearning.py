import gymnasium as gym
import numpy as np
from gymnasium import spaces
from stable_baselines3.common.env_checker import check_env
import random
import matplotlib.pyplot as plt
import os


N_DISCRETE_ACTIONS = 4
MAZE_SIZE = (10, 10)
seed = 42 #Random Seed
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
            [0, 1, 0, 1, 1, 1, 1, 1, 1, 0],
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
            reward = -0.25  # Penalty for revisiting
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


class QLearning:
    def __init__(self, env, learning_rate=0.1, discount_factor=0.95, epsilon=1.0, 
                 epsilon_decay=0.995, epsilon_min=0.01, seed=42):
        self.env = env
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Initialize Q-table
        # Q-table dimensions: [maze_size[0], maze_size[1], num_actions]
        self.q_table = np.zeros((env.maze_size[0], env.maze_size[1], N_DISCRETE_ACTIONS))
        
        # Set random seed
        np.random.seed(seed)
        random.seed(seed)
        
        # Training statistics
        self.episode_rewards = []
        self.episode_lengths = []
        
    def get_state_key(self, observation):
        """Convert observation to state key for Q-table"""
        return tuple(observation)
    
    def choose_action(self, state, training=True):
        """Choose action using epsilon-greedy policy"""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, N_DISCRETE_ACTIONS)
        else:
            return np.argmax(self.q_table[state[0], state[1]])
    
    def update_q_table(self, state, action, reward, next_state, done):
        """Update Q-table using Q-learning update rule"""
        current_q = self.q_table[state[0], state[1], action]
        
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state[0], next_state[1]])
        
        # Q-learning update rule
        self.q_table[state[0], state[1], action] = current_q + self.learning_rate * (target_q - current_q)
    
    def train(self, total_episodes=10000, max_steps_per_episode=100, verbose=True):
        """Train the Q-learning agent"""
        print(f"Starting Q-learning training for {total_episodes} episodes...")
        
        for episode in range(total_episodes):
            state, _ = self.env.reset()
            state = self.get_state_key(state)
            total_reward = 0
            steps = 0
            
            for step in range(max_steps_per_episode):
                action = self.choose_action(state, training=True)
                observation, reward, done, truncated, info = self.env.step(action)
                next_state = self.get_state_key(observation)
                
                # Update Q-table
                self.update_q_table(state, action, reward, next_state, done or truncated)
                
                state = next_state
                total_reward += reward
                steps += 1
                
                if done or truncated:
                    break
            
            # Decay epsilon
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
            
            # Store statistics
            self.episode_rewards.append(total_reward)
            self.episode_lengths.append(steps)
            
            # Print progress
            if verbose and (episode + 1) % 1000 == 0:
                avg_reward = np.mean(self.episode_rewards[-1000:])
                avg_length = np.mean(self.episode_lengths[-1000:])
                print(f"Episode {episode + 1}: Avg Reward = {avg_reward:.2f}, Avg Length = {avg_length:.2f}, Epsilon = {self.epsilon:.3f}")
        
        print("Training completed!")
        return self.episode_rewards, self.episode_lengths
    
    def evaluate(self, n_episodes=100, max_steps_per_episode=100):
        """Evaluate the trained Q-learning agent"""
        print(f"Evaluating Q-learning agent for {n_episodes} episodes...")
        
        episode_rewards = []
        episode_lengths = []
        success_count = 0
        
        for episode in range(n_episodes):
            state, _ = self.env.reset()
            state = self.get_state_key(state)
            total_reward = 0
            steps = 0
            
            for step in range(max_steps_per_episode):
                action = self.choose_action(state, training=False)  # No exploration during evaluation
                observation, reward, done, truncated, info = self.env.step(action)
                next_state = self.get_state_key(observation)
                
                state = next_state
                total_reward += reward
                steps += 1
                
                if done:
                    if info.get('reason') == 'goal_reached':
                        success_count += 1
                    break
                elif truncated:
                    break
            
            episode_rewards.append(total_reward)
            episode_lengths.append(steps)
        
        mean_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        success_rate = success_count / n_episodes
        
        print(f"Evaluation Results:")
        print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
        print(f"Success rate: {success_rate:.2%}")
        print(f"Average episode length: {np.mean(episode_lengths):.2f}")
        
        return mean_reward, std_reward, success_rate
    
    def save(self, filename):
        """Save the Q-table"""
        np.save(filename, self.q_table)
        print(f"Q-table saved to {filename}.npy")
    
    def load(self, filename):
        """Load the Q-table"""
        self.q_table = np.load(filename)
        print(f"Q-table loaded from {filename}.npy")


# Create environment and validate
MazeEnv = MazeEnv()
if check_env(MazeEnv) == None:
    print("Environment is valid")
else:
    print("Environment is invalid")

# Create Q-learning agent
q_agent = QLearning(MazeEnv, learning_rate=0.1, discount_factor=0.95, 
                   epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01, seed=seed)

# Train the Q-learning agent
print("Starting Q-learning training...")
episode_rewards, episode_lengths = q_agent.train(total_episodes=10000, max_steps_per_episode=100)

# Evaluate the trained agent
mean_reward, std_reward, success_rate = q_agent.evaluate(n_episodes=100)

# Save the Q-table
q_agent.save("q_learning_maze")

# Create plots directory
plots_dir = "QTable_plots_Maze"
os.makedirs(plots_dir, exist_ok=True)

# Plot training progress
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(episode_rewards)
plt.title('Episode Rewards During Training')
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(episode_lengths)
plt.title('Episode Lengths During Training')
plt.xlabel('Episode')
plt.ylabel('Steps per Episode')
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(plots_dir, 'q_learning_training_progress.png'))
plt.close()  # Close the figure to free memory

print(f"\nFinal Results:")
print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
print(f"Success rate: {success_rate:.2%}")
print(f"Plots saved in '{plots_dir}' folder")

