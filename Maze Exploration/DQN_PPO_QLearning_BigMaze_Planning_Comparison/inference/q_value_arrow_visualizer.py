#!/usr/bin/env python3
"""
Simplified Q-Value Visualization Script - MaxQ with Arrows

This script creates a single visualization showing maximum Q-values as arrows
pointing in the direction of the optimal action at each position.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pickle
import os
import re
from typing import Dict, Tuple, List, Optional

class QValueArrowVisualizer:
    def __init__(self, maze_size: Tuple[int, int] = (10, 10)):
        """
        Initialize the Q-value arrow visualizer
        
        Args:
            maze_size: Tuple of (height, width) for the maze
        """
        self.maze_size = maze_size
        self.action_names = ['Up', 'Down', 'Left', 'Right']
        self.action_vectors = {
            0: (0, -1),   # Up
            1: (0, 1),   # Down  
            2: (-1, 0),  # Left
            3: (1, 0)    # Right
        }
        
    def load_q_table_text(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """Load Q-table from text file"""
        q_table = {}
        
        with open(filename, 'r') as f:
            lines = f.readlines()
            
        for line in lines:
            match = re.match(r'State \(\s*(\d+),\s*(\d+)\): \[(.*)\]', line.strip())
            if match:
                x, y = int(match.group(1)), int(match.group(2))
                q_values_str = match.group(3)
                q_values = [float(val.strip()) for val in q_values_str.split(',')]
                q_table[(x, y)] = np.array(q_values)
                
        return q_table
    
    def load_q_table_pickle(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """Load Q-table from pickle file"""
        with open(filename, 'rb') as f:
            q_table_raw = pickle.load(f)
            
        q_table = {}
        for key, values in q_table_raw.items():
            if isinstance(key, tuple) and len(key) == 2:
                x, y = int(key[0]), int(key[1])
                q_table[(x, y)] = np.array(values)
                
        return q_table
    
    def load_q_table(self, filename: str) -> Dict[Tuple[int, int], np.ndarray]:
        """Load Q-table from file (auto-detect format)"""
        if filename.endswith('.txt'):
            return self.load_q_table_text(filename)
        elif filename.endswith('.pkl'):
            return self.load_q_table_pickle(filename)
        else:
            raise ValueError(f"Unsupported file format: {filename}")
    
    def create_maxq_arrow_plot(self, q_table: Dict[Tuple[int, int], np.ndarray], 
                              title: str, filename: str):
        """
        Create a plot showing maximum Q-values as arrows pointing in optimal direction
        
        Args:
            q_table: Q-table dictionary
            title: Title for the plot
            filename: Output filename
        """
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Create grid for arrows
        max_q_values = np.full(self.maze_size, np.nan)
        optimal_actions = np.full(self.maze_size, np.nan)
        
        for (x, y), q_values in q_table.items():
            if 0 <= x < self.maze_size[0] and 0 <= y < self.maze_size[1]:
                max_q_values[x, y] = np.max(q_values)
                optimal_actions[x, y] = np.argmax(q_values)
        
        # Draw 10x10 grid world
        for i in range(self.maze_size[0] + 1):
            ax.axhline(y=i-0.5, color='black', linewidth=1)
        for j in range(self.maze_size[1] + 1):
            ax.axvline(x=j-0.5, color='black', linewidth=1)
        
        # First, fill all cells with black (walls) by default
        for x in range(self.maze_size[0]):
            for y in range(self.maze_size[1]):
                # Draw black rectangle for each cell (representing walls)
                rect = patches.Rectangle((y-0.5, x-0.5), 1, 1, 
                                       facecolor='black', edgecolor='black', linewidth=1)
                ax.add_patch(rect)
        
        # Draw arrows for each position - centered in each cell
        arrow_scale = 0.35  # Increased scale factor for bigger arrows
        
        for x in range(self.maze_size[0]):
            for y in range(self.maze_size[1]):
                if not np.isnan(optimal_actions[x, y]):
                    action = int(optimal_actions[x, y])
                    max_q = max_q_values[x, y]
                    
                    # Override the black cell with white background for accessible cells
                    rect = patches.Rectangle((y-0.5, x-0.5), 1, 1, 
                                           facecolor='white', edgecolor='black', linewidth=1)
                    ax.add_patch(rect)
                    
                    # Get arrow direction
                    dx, dy = self.action_vectors[action]
                    
                    # Arrow color based on Q-value magnitude
                    # Normalize Q-value for color intensity
                    q_normalized = (max_q - np.nanmin(max_q_values)) / (np.nanmax(max_q_values) - np.nanmin(max_q_values))
                    color_intensity = max(0.3, q_normalized)  # Minimum intensity for visibility
                    
                    # Center position in the grid cell
                    center_x = x
                    center_y = y
                    
                    # Draw bigger arrow
                    arrow = patches.FancyArrowPatch(
                        (center_y, center_x),  # Start position (centered in cell)
                        (center_y + dx * arrow_scale, center_x + dy * arrow_scale),  # End position
                        arrowstyle='->',
                        mutation_scale=40,  # Increased mutation scale for bigger arrows
                        color=plt.cm.viridis(color_intensity),
                        linewidth=3,  # Increased line width
                        alpha=0.9
                    )
                    ax.add_patch(arrow)
                    
                    # Add Q-value text (smaller and positioned to not interfere with arrows)
                    text_offset_x = 0.3 if dx == 0 else 0
                    text_offset_y = 0.3 if dy == 0 else 0
                    
                    ax.text(center_y + text_offset_x, center_x + text_offset_y, f'{max_q:.2f}', 
                           ha='center', va='center', fontsize=7, fontweight='bold', 
                           bbox=dict(boxstyle="round,pad=0.15", facecolor='white', alpha=0.8))
        
        # Set up the plot with proper grid world bounds
        ax.set_xlim(-0.5, self.maze_size[1] - 0.5)
        ax.set_ylim(-0.5, self.maze_size[0] - 0.5)
        ax.set_aspect('equal')
        
        # Add coordinate labels
        ax.set_xticks(range(self.maze_size[1]))
        ax.set_yticks(range(self.maze_size[0]))
        ax.set_xticklabels(range(self.maze_size[1]))
        ax.set_yticklabels(range(self.maze_size[0]))
        
        # Mark start and goal positions with bigger markers
        ax.scatter(0, 0, s=400, c='green', marker='s', label='Start', 
                  edgecolors='black', linewidth=3, zorder=10)
        ax.scatter(self.maze_size[1]-1, self.maze_size[0]-1, s=400, c='red', marker='s', 
                  label='Goal', edgecolors='black', linewidth=3, zorder=10)
        
        # Add legend for actions
        legend_elements = [
            plt.Line2D([0], [0], color='green', marker='s', linestyle='None', 
                      markersize=10, label='Start'),
            plt.Line2D([0], [0], color='red', marker='s', linestyle='None', 
                      markersize=10, label='Goal'),
            plt.Line2D([0], [0], color='black', marker='s', linestyle='None', 
                      markersize=8, label='Wall'),
            plt.Line2D([0], [0], color='blue', marker='^', linestyle='None', 
                      markersize=8, label='Up'),
            plt.Line2D([0], [0], color='blue', marker='v', linestyle='None', 
                      markersize=8, label='Down'),
            plt.Line2D([0], [0], color='blue', marker='<', linestyle='None', 
                      markersize=8, label='Left'),
            plt.Line2D([0], [0], color='blue', marker='>', linestyle='None', 
                      markersize=8, label='Right')
        ]
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=10)
        
        # Add colorbar
        sm = plt.cm.ScalarMappable(cmap=plt.cm.viridis, 
                                 norm=plt.Normalize(vmin=np.nanmin(max_q_values), 
                                                  vmax=np.nanmax(max_q_values)))
        sm.set_array([])
        cbar = plt.colorbar(sm, ax=ax, shrink=0.8)
        cbar.set_label('Max Q-Value', fontsize=12)
        
        # Customize plot
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Y Coordinate', fontsize=12)
        ax.set_ylabel('X Coordinate', fontsize=12)
        
        # Invert y-axis to match typical maze representation
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: {os.path.basename(filename)}")


def main():
    """Main function to create MaxQ arrow visualization"""
    # Find the file with the highest episode number
    inference_dir = "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference"
    
    # Look for Q-table files
    q_files = []
    for filename in os.listdir(inference_dir):
        if filename.startswith('QTable_Episode_') and (filename.endswith('.txt') or filename.endswith('.pkl')):
            # Extract episode number
            match = re.search(r'Episode_(\d+)', filename)
            if match:
                episode_num = int(match.group(1))
                q_files.append((episode_num, os.path.join(inference_dir, filename)))
    
    if not q_files:
        print("❌ No Q-table files found!")
        return
    
    # Sort by episode number and get the highest
    q_files.sort(key=lambda x: x[0])
    max_episode, max_file = q_files[-1]
    
    print(f"🎯 Using Q-table from Episode {max_episode}: {os.path.basename(max_file)}")
    
    # Initialize visualizer
    visualizer = QValueArrowVisualizer(maze_size=(10, 10))
    
    # Load Q-table
    q_table = visualizer.load_q_table(max_file)
    
    # Create arrow visualization
    title = f"Maximum Q-Values and Optimal Actions (Episode {max_episode})"
    filename = os.path.join(inference_dir, f"Q_Values_Episode_{max_episode}_MaxQ_Arrows.png")
    
    visualizer.create_maxq_arrow_plot(q_table, title, filename)
    
    print(f"\n🎉 Arrow visualization completed!")
    print(f"📁 Output file: {os.path.basename(filename)}")
    print(f"📊 Shows Q-values as arrows pointing in optimal direction")
    print(f"🎨 Arrow color intensity represents Q-value magnitude")


if __name__ == "__main__":
    main()
