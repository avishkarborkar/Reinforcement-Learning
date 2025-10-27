#!/usr/bin/env python3
"""
Q-Value Visualization Script for Q-Learning Maze Agent

This script visualizes Q-values from Q-learning training episodes.
It can read both text (.txt) and pickle (.pkl) Q-table formats and create
comprehensive visualizations including heatmaps, action-specific plots,
and training progression comparisons.

Usage:
    python q_value_visualizer.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import pickle
import os
import re
from typing import Dict, Tuple, List, Optional
import argparse

class QValueVisualizer:
    def __init__(self, maze_size: Tuple[int, int] = (50, 50)):
        """
        Initialize the Q-value visualizer
        
        Args:
            maze_size: Tuple of (height, width) for the maze
        """
        self.maze_size = maze_size
        self.action_names = ['Up', 'Down', 'Left', 'Right']
        self.action_colors = ['red', 'blue', 'green', 'orange']
        
    def load_q_table_text(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Load Q-table from text file
        
        Args:
            filename: Path to the text file
            
        Returns:
            Dictionary mapping (x, y) -> [q_values for 4 actions]
        """
        q_table = {}
        
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            # Parse lines like: State ( 0, 0): [ -0.5150,  -0.7174,  -0.5461,   0.9136]
            match = re.match(r'State \(\s*(\d+),\s*(\d+)\): \[(.*)\]', line.strip())
            if match:
                x, y = int(match.group(1)), int(match.group(2))
                q_values_str = match.group(3)
                q_values = [float(val.strip()) for val in q_values_str.split(',')]
                q_table[(x, y)] = np.array(q_values)
                
        return q_table
    
    def load_q_table_pickle(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Load Q-table from pickle file
        
        Args:
            filename: Path to the pickle file
            
        Returns:
            Dictionary mapping (x, y) -> [q_values for 4 actions]
        """
        with open(filename, 'rb') as f:
            q_table_raw = pickle.load(f)
            
        # Convert numpy int64 keys to regular int tuples
        q_table = {}
        for key, values in q_table_raw.items():
            if isinstance(key, tuple) and len(key) == 2:
                x, y = int(key[0]), int(key[1])
                q_table[(x, y)] = np.array(values)
                
        return q_table
    
    def load_q_table(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """
        Load Q-table from file (auto-detect format)
        
        Args:
            filename: Path to the Q-table file
            
        Returns:
            Dictionary mapping (x, y) -> [q_values for 4 actions]
        """
        if filename.endswith('.txt'):
            return self.load_q_table_text(filename)
        elif filename.endswith('.pkl'):
            return self.load_q_table_pickle(filename)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
    
    def create_q_value_heatmap(self, q_table: Dict[Tuple[int, int], np.ndarray], 
                             action_idx: int, title: str, filename: str):
        """
        Create a heatmap for Q-values of a specific action
        
        Args:
            q_table: Q-table dictionary
            action_idx: Index of action (0=Up, 1=Down, 2=Left, 3=Right)
            title: Title for the plot
            filename: Output filename
        """
        # Create matrix for heatmap
        heatmap = np.full(self.maze_size, np.nan)
        
        for (x, y), q_values in q_table.items():
            if 0 <= x < self.maze_size[0] and 0 <= y < self.maze_size[1]:
                heatmap[x, y] = q_values[action_idx]
        
        plt.figure(figsize=(12, 10))
        
        # Create heatmap
        im = plt.imshow(heatmap, cmap='RdYlBu_r', aspect='equal')
        
        # Add colorbar
        cbar = plt.colorbar(im, shrink=0.8)
        cbar.set_label(f'Q-Value for {self.action_names[action_idx]}', fontsize=12)
        
        # Customize plot
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Y Coordinate', fontsize=12)
        plt.ylabel('X Coordinate', fontsize=12)
        
        # Add grid
        plt.grid(True, alpha=0.3)
        
        # Mark start and goal positions
        plt.scatter(0, 0, s=200, c='green', marker='s', label='Start', edgecolors='black', linewidth=2)
        plt.scatter(self.maze_size[1]-1, self.maze_size[0]-1, s=200, c='red', marker='s', 
                   label='Goal', edgecolors='black', linewidth=2)
        
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(filename)}")
    
    def create_max_q_value_heatmap(self, q_table: Dict[Tuple[int, int], np.ndarray], 
                                 title: str, filename: str):
        """
        Create a heatmap showing maximum Q-value at each position
        
        Args:
            q_table: Q-table dictionary
            title: Title for the plot
            filename: Output filename
        """
        # Create matrix for heatmap
        max_q_values = np.full(self.maze_size, np.nan)
        optimal_actions = np.full(self.maze_size, np.nan)
        
        for (x, y), q_values in q_table.items():
            if 0 <= x < self.maze_size[0] and 0 <= y < self.maze_size[1]:
                max_q_values[x, y] = np.max(q_values)
                optimal_actions[x, y] = np.argmax(q_values)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
        
        # Plot 1: Maximum Q-values
        im1 = ax1.imshow(max_q_values, cmap='viridis', aspect='equal')
        ax1.set_title('Maximum Q-Values', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Y Coordinate', fontsize=12)
        ax1.set_ylabel('X Coordinate', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar for max Q-values
        cbar1 = plt.colorbar(im1, ax=ax1, shrink=0.8)
        cbar1.set_label('Max Q-Value', fontsize=12)
        
        # Mark start and goal
        ax1.scatter(0, 0, s=200, c='green', marker='s', label='Start', edgecolors='black', linewidth=2)
        ax1.scatter(self.maze_size[1]-1, self.maze_size[0]-1, s=200, c='red', marker='s', 
                   label='Goal', edgecolors='black', linewidth=2)
        ax1.legend(fontsize=10)
        
        # Plot 2: Optimal actions
        im2 = ax2.imshow(optimal_actions, cmap='tab10', aspect='equal', vmin=0, vmax=3)
        ax2.set_title('Optimal Actions', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Y Coordinate', fontsize=12)
        ax2.set_ylabel('X Coordinate', fontsize=12)
        ax2.grid(True, alpha=0.3)
        
        # Add colorbar for optimal actions
        cbar2 = plt.colorbar(im2, ax=ax2, shrink=0.8)
        cbar2.set_label('Action', fontsize=12)
        cbar2.set_ticks([0, 1, 2, 3])
        cbar2.set_ticklabels(self.action_names)
        
        # Mark start and goal
        ax2.scatter(0, 0, s=200, c='green', marker='s', label='Start', edgecolors='black', linewidth=2)
        ax2.scatter(self.maze_size[1]-1, self.maze_size[0]-1, s=200, c='red', marker='s', 
                   label='Goal', edgecolors='black', linewidth=2)
        ax2.legend(fontsize=10)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(filename)}")
    
    def create_action_comparison(self, q_table: Dict[Tuple[int, int], np.ndarray], 
                               title: str, filename: str):
        """
        Create a 2x2 subplot showing Q-values for all actions
        
        Args:
            q_table: Q-table dictionary
            title: Title for the plot
            filename: Output filename
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        for action_idx in range(4):
            ax = axes[action_idx]
            
            # Create matrix for heatmap
            heatmap = np.full(self.maze_size, np.nan)
            
            for (x, y), q_values in q_table.items():
                if 0 <= x < self.maze_size[0] and 0 <= y < self.maze_size[1]:
                    heatmap[x, y] = q_values[action_idx]
            
            # Create heatmap
            im = ax.imshow(heatmap, cmap='RdYlBu_r', aspect='equal')
            
            # Customize subplot
            ax.set_title(f'{self.action_names[action_idx]} Action', fontsize=12, fontweight='bold')
            ax.set_xlabel('Y Coordinate', fontsize=10)
            ax.set_ylabel('X Coordinate', fontsize=10)
            ax.grid(True, alpha=0.3)
            
            # Add colorbar
            cbar = plt.colorbar(im, ax=ax, shrink=0.8)
            cbar.set_label('Q-Value', fontsize=10)
            
            # Mark start and goal
            ax.scatter(0, 0, s=100, c='green', marker='s', edgecolors='black', linewidth=1)
            ax.scatter(self.maze_size[1]-1, self.maze_size[0]-1, s=100, c='red', marker='s', 
                      edgecolors='black', linewidth=1)
        
        plt.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(filename)}")
    
    def create_training_progression(self, q_tables: List[Dict[Tuple[int, int], np.ndarray]], 
                                  episode_numbers: List[int], filename: str):
        """
        Create a comparison plot showing Q-value progression across training episodes
        
        Args:
            q_tables: List of Q-tables from different episodes
            episode_numbers: List of episode numbers corresponding to Q-tables
            filename: Output filename
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Calculate statistics for each episode
        max_q_values = []
        mean_q_values = []
        std_q_values = []
        total_states = []
        
        for q_table in q_tables:
            all_q_values = []
            for q_values in q_table.values():
                all_q_values.extend(q_values)
            
            max_q_values.append(np.max(all_q_values))
            mean_q_values.append(np.mean(all_q_values))
            std_q_values.append(np.std(all_q_values))
            total_states.append(len(q_table))
        
        # Plot 1: Maximum Q-values over episodes
        axes[0].plot(episode_numbers, max_q_values, 'b-o', linewidth=2, markersize=6)
        axes[0].set_title('Maximum Q-Values Over Episodes', fontsize=12, fontweight='bold')
        axes[0].set_xlabel('Episode', fontsize=10)
        axes[0].set_ylabel('Max Q-Value', fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Mean Q-values over episodes
        axes[1].plot(episode_numbers, mean_q_values, 'g-o', linewidth=2, markersize=6)
        axes[1].fill_between(episode_numbers, 
                           np.array(mean_q_values) - np.array(std_q_values),
                           np.array(mean_q_values) + np.array(std_q_values),
                           alpha=0.3, color='green')
        axes[1].set_title('Mean Q-Values Over Episodes', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Episode', fontsize=10)
        axes[1].set_ylabel('Mean Q-Value', fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Q-value standard deviation over episodes
        axes[2].plot(episode_numbers, std_q_values, 'r-o', linewidth=2, markersize=6)
        axes[2].set_title('Q-Value Standard Deviation Over Episodes', fontsize=12, fontweight='bold')
        axes[2].set_xlabel('Episode', fontsize=10)
        axes[2].set_ylabel('Std Q-Value', fontsize=10)
        axes[2].grid(True, alpha=0.3)
        
        # Plot 4: Number of explored states over episodes
        axes[3].plot(episode_numbers, total_states, 'm-o', linewidth=2, markersize=6)
        axes[3].set_title('Explored States Over Episodes', fontsize=12, fontweight='bold')
        axes[3].set_xlabel('Episode', fontsize=10)
        axes[3].set_ylabel('Number of States', fontsize=10)
        axes[3].grid(True, alpha=0.3)
        
        plt.suptitle('Q-Learning Training Progression Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(filename)}")
    
    def visualize_single_episode(self, q_table_file: str, output_dir: str):
        """
        Create comprehensive visualizations for a single episode
        
        Args:
            q_table_file: Path to Q-table file
            output_dir: Output directory for visualizations
        """
        print(f"📊 Visualizing Q-values from: {os.path.basename(q_table_file)}")
        
        # Load Q-table
        q_table = self.load_q_table(q_table_file)
        
        # Extract episode number from filename
        episode_match = re.search(r'Episode_(\d+)', q_table_file)
        episode_num = episode_match.group(1) if episode_match else "Unknown"
        
        # Create output filenames
        base_name = f"Q_Values_Episode_{episode_num}"
        
        # 1. Action-specific heatmaps
        for action_idx in range(4):
            filename = os.path.join(output_dir, f"{base_name}_{self.action_names[action_idx]}_Heatmap.png")
            title = f"Q-Values for {self.action_names[action_idx]} Action (Episode {episode_num})"
            self.create_q_value_heatmap(q_table, action_idx, title, filename)
        
        # 2. Maximum Q-values and optimal actions
        filename = os.path.join(output_dir, f"{base_name}_MaxQ_OptimalActions.png")
        title = f"Maximum Q-Values and Optimal Actions (Episode {episode_num})"
        self.create_max_q_value_heatmap(q_table, title, filename)
        
        # 3. All actions comparison
        filename = os.path.join(output_dir, f"{base_name}_AllActions_Comparison.png")
        title = f"Q-Values Comparison for All Actions (Episode {episode_num})"
        self.create_action_comparison(q_table, title, filename)
        
        print(f"✅ Completed visualizations for Episode {episode_num}")
    
    def visualize_multiple_episodes(self, q_table_files: List[str], output_dir: str):
        """
        Create visualizations comparing multiple episodes
        
        Args:
            q_table_files: List of Q-table file paths
            output_dir: Output directory for visualizations
        """
        print(f"📊 Visualizing Q-values from {len(q_table_files)} episodes")
        
        # Load all Q-tables
        q_tables = []
        episode_numbers = []
        
        for file_path in q_table_files:
            q_table = self.load_q_table(file_path)
            q_tables.append(q_table)
            
            # Extract episode number
            episode_match = re.search(r'Episode_(\d+)', file_path)
            episode_num = int(episode_match.group(1)) if episode_match else 0
            episode_numbers.append(episode_num)
        
        # Sort by episode number
        sorted_indices = np.argsort(episode_numbers)
        q_tables = [q_tables[i] for i in sorted_indices]
        episode_numbers = [episode_numbers[i] for i in sorted_indices]
        
        # Create training progression plot
        filename = os.path.join(output_dir, "Q_Values_Training_Progression.png")
        self.create_training_progression(q_tables, episode_numbers, filename)
        
        # Create individual visualizations for each episode
        for i, (q_table, episode_num) in enumerate(zip(q_tables, episode_numbers)):
            print(f"📊 Creating individual visualizations for Episode {episode_num}")
            
            base_name = f"Q_Values_Episode_{episode_num}"
            
            # Maximum Q-values and optimal actions
            filename = os.path.join(output_dir, f"{base_name}_MaxQ_OptimalActions.png")
            title = f"Maximum Q-Values and Optimal Actions (Episode {episode_num})"
            self.create_max_q_value_heatmap(q_table, title, filename)
        
        print(f"✅ Completed visualizations for {len(q_table_files)} episodes")


def main():
    """Main function to run the Q-value visualizer"""
    parser = argparse.ArgumentParser(description='Visualize Q-values from Q-learning training')
    parser.add_argument('--files', nargs='+', 
                       help='Q-table files to visualize (supports both .txt and .pkl)')
    parser.add_argument('--output-dir', default='.', 
                       help='Output directory for visualizations')
    parser.add_argument('--maze-size', nargs=2, type=int, default=[50, 50],
                       help='Maze size as height width (default: 50 50)')
    
    args = parser.parse_args()
    
    # Default files if none provided
    if not args.files:
        default_files = [
            "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference/QTable_Episode_500.txt",
            "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference/QTable_Episode_1000.pkl",
            "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference/QTable_Episode_1500.pkl",
            "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference/QTable_Episode_2000.pkl"
        ]
        args.files = [f for f in default_files if os.path.exists(f)]
    
    # Filter existing files
    existing_files = [f for f in args.files if os.path.exists(f)]
    
    if not existing_files:
        print("❌ No valid Q-table files found!")
        return
    
    print(f"🎯 Found {len(existing_files)} Q-table files to visualize")
    for file_path in existing_files:
        print(f"   • {os.path.basename(file_path)}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize visualizer
    visualizer = QValueVisualizer(maze_size=tuple(args.maze_size))
    
    # Create visualizations
    if len(existing_files) == 1:
        # Single episode visualization
        visualizer.visualize_single_episode(existing_files[0], args.output_dir)
    else:
        # Multiple episodes visualization
        visualizer.visualize_multiple_episodes(existing_files, args.output_dir)
        
        # Also create individual visualizations for each episode
        for file_path in existing_files:
            visualizer.visualize_single_episode(file_path, args.output_dir)
    
    print(f"\n🎉 All visualizations completed!")
    print(f"📁 Output directory: {args.output_dir}")
    print(f"📊 Generated visualizations:")
    
    # List generated files
    for file_path in existing_files:
        episode_match = re.search(r'Episode_(\d+)', file_path)
        episode_num = episode_match.group(1) if episode_match else "Unknown"
        print(f"   Episode {episode_num}:")
        print(f"     • Q_Values_Episode_{episode_num}_Up_Heatmap.png")
        print(f"     • Q_Values_Episode_{episode_num}_Down_Heatmap.png")
        print(f"     • Q_Values_Episode_{episode_num}_Left_Heatmap.png")
        print(f"     • Q_Values_Episode_{episode_num}_Right_Heatmap.png")
        print(f"     • Q_Values_Episode_{episode_num}_MaxQ_OptimalActions.png")
        print(f"     • Q_Values_Episode_{episode_num}_AllActions_Comparison.png")
    
    if len(existing_files) > 1:
        print(f"   Training Progression:")
        print(f"     • Q_Values_Training_Progression.png")


if __name__ == "__main__":
    main()

