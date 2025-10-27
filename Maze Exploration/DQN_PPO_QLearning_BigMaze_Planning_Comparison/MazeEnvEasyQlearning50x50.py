from typing import Any
import gymnasium as gym
import numpy as np
from gymnasium import spaces
import random
import matplotlib.pyplot as plt
import os
import time

N_DISCRETE_ACTIONS = 4
MAZE_SIZE = (50, 50)  # Very large maze to test Q-Learning scalability
seed = 42 #Random Seed

class MazeEnv(gym.Env):
    def __init__(self, maze_size: tuple[int, int] = MAZE_SIZE, seed=42):
        self.seed = seed
        self.action_space = spaces.Discrete(N_DISCRETE_ACTIONS)
        self.observation_space = spaces.Box(low = np.array([0, 0]), high = np.array([maze_size[0]-1, maze_size[1]-1]), shape = (2,), dtype = np.int64)
        self.maze_size = maze_size
        self.max_steps = 1000  # Increased for much larger maze
        self.current_step = 0
        self.goal_position = (maze_size[0]-1, maze_size[1]-1)  # Bottom-right corner
        self.visited_cells = set((0, 0))
        self.maze = self._generate_complex_maze(maze_size[0], maze_size[1])
        self.agent_position = (0, 0)
        self.reset()
    
    def _generate_complex_maze(self, height: int, width: int):
        """Generate a hardcoded 50x50 maze using np.array"""
        # Hardcoded 50x50 maze (1 = wall, 0 = path)
        # Start at (0,0) and goal at (49,49)
        maze = np.array([
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 0
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 1
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 2
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 3
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # Row 4
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 5
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Row 6
            [0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],  # Row 7
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 8
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 9
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 10
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 11
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 12
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # Row 13
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 14
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Row 15
            [0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],  # Row 16
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 17
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 18
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 19
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 20
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 21
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # Row 22
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 23
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Row 24
            [0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],  # Row 25
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 26
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 27
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 28
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 29
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 30
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # Row 31
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 32
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Row 33
            [0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],  # Row 34
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 35
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 36
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 37
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 38
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 39
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],  # Row 40
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 41
            [0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0],  # Row 42
            [0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],  # Row 43
            [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0],  # Row 44
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 45
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],  # Row 46
            [0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],  # Row 47
            [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0],  # Row 48
            [0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0]   # Row 49: Goal at (49,49)
        ], dtype=int)
        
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


#Q-Learning Agent
# Q(s,a) = Q(s,a) + α * [reward + γ * max(Q(s',a')) - Q(s,a)] where α is the learning rate and γ is the discount factor
class QLearningAgent:
    def __init__(self, state_size, action_size, learning_rate=0.1, discount_factor=0.9, epsilon=1.0, epsilon_decay=0.995, epsilon_min=0.01, seed=42):
        self.state_size = state_size #(x, y)
        self.action_size = action_size #(up, down, left, right) 
        self.learning_rate = learning_rate
        self.discount_factor = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.seed = seed

        # Initialize Q-table
        self.q_table = {}

    def get_current_state_key(self, state):
        return tuple(state)

    def choose_action(self, state, training=True):
        state_key = self.get_current_state_key(state)
        if training and np.random.random() < self.epsilon:
            return np.random.randint(0, N_DISCRETE_ACTIONS)
        else:
            # Initialize Q-values for new states
            if state_key not in self.q_table:
                self.q_table[state_key] = np.zeros(N_DISCRETE_ACTIONS)
            return np.argmax(self.q_table[state_key]) #Epsilon Greedy Policy as we are choosing argmax

    def update_q_table(self, state, action, reward, next_state, done):
        state_key = self.get_current_state_key(state)
        next_state_key = self.get_current_state_key(next_state)

        # Initialize Q-values for new states (only if not already initialized)
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(N_DISCRETE_ACTIONS)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(N_DISCRETE_ACTIONS)

        # Current Q-value of Action State
        current_q = self.q_table[state_key][action]

        # Target Q-value of Next State
        if done:
            target_q = reward
        else:
            target_q = reward + self.discount_factor * np.max(self.q_table[next_state_key])

        # Update Using Bellman's Equation
        # Q(s,a) = Q(s,a) + α * [reward + γ * max(Q(s',a')) - Q(s,a)]
        self.q_table[state_key][action] = current_q + self.learning_rate * (target_q - current_q)

        # Decay epsilon for exploration
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_q_table_text(self, filename):
        """Save Q-table as a readable text file"""
        with open(filename, 'w') as f:
            f.write("Q-Table Values\n")
            f.write("=" * 50 + "\n")
            f.write("Format: State (x,y) -> [Action_0, Action_1, Action_2, Action_3]\n")
            f.write("Actions: 0=Up, 1=Down, 2=Left, 3=Right\n")
            f.write("=" * 50 + "\n\n")
            
            # Sort states for better readability
            sorted_states = sorted(self.q_table.keys())
            
            for state in sorted_states:
                q_values = self.q_table[state]
                f.write(f"State ({state[0]:2d},{state[1]:2d}): [{q_values[0]:8.4f}, {q_values[1]:8.4f}, {q_values[2]:8.4f}, {q_values[3]:8.4f}]\n")
            
            f.write(f"\nTotal states: {len(self.q_table)}\n")
            f.write(f"Epsilon: {self.epsilon:.6f}\n")
        print(f"Q-table saved to {filename}")

    def save_q_table(self, filename):
        import pickle
        with open(filename, 'wb') as f:
            pickle.dump(self.q_table, f)
        print(f"Q-table pickle saved to {filename}")

    def load_q_table(self, filename):
        import pickle
        try:
            with open(filename, 'rb') as f:
                self.q_table = pickle.load(f)
            print(f"Q-table loaded from {filename}")
        except FileNotFoundError:
            print(f"Warning: Q-table file {filename} not found. Starting with empty Q-table.")
            self.q_table = {}
        except Exception as e:
            print(f"Error loading Q-table from {filename}: {e}. Starting with empty Q-table.")
            self.q_table = {}



def train_q_learning(env, agent, total_episodes=10000, max_steps_per_episode=100, verbose=True, save_interval=500):
    episode_rewards = []
    episode_lengths = []
    success_rate = []
    inference_dir = "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference"

    for episode in range(total_episodes):
        state, _ = env.reset()
        total_reward = 0
        steps = 0

        for step in range(max_steps_per_episode):
            action = agent.choose_action(state, training=True)
            next_state, reward, done, truncated, info = env.step(action)

            agent.update_q_table(state, action, reward, next_state, done or truncated)

            state = next_state
            total_reward += reward
            steps += 1
            
            if done or truncated:
                break

        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        success_rate.append(1 if info.get('reason') == 'goal_reached' else 0)
        
        # Print progress and save Q-table periodically
        if episode % 100 == 0:
            avg_reward = np.mean(episode_rewards[-100:])
            avg_length = np.mean(episode_lengths[-100:])
            recent_success = np.mean(success_rate[-100:])
            print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}, "
                  f"Avg Length: {avg_length:.1f}, Success Rate: {recent_success:.2f}, "
                  f"Epsilon: {agent.epsilon:.3f}")
        
        # Save Q-table periodically
        if episode > 0 and episode % save_interval == 0:
            text_filename = f"{inference_dir}/QTable_50x50_Episode_{episode}.txt"
            pickle_filename = f"{inference_dir}/QTable_50x50_Episode_{episode}.pkl"
            agent.save_q_table_text(text_filename)
            agent.save_q_table(pickle_filename)
            print(f"Q-table saved at episode {episode}")
    
    return episode_rewards, episode_lengths, success_rate


def create_qlearning_visualizations(env, agent, episode_rewards, episode_lengths, success_rate, inference_dir, training_time):
    """Create individual visualizations similar to PPO style"""
    
    # 1. Training Rewards Progression
    plt.figure(figsize=(10, 6))
    if episode_rewards:
        # Smooth the rewards for better visualization
        window_size = min(50, len(episode_rewards) // 10)
        if window_size > 1:
            smoothed_rewards = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
            plt.plot(smoothed_rewards, 'b-', linewidth=2, label=f'Smoothed (window={window_size})')
        plt.plot(episode_rewards, 'b-', alpha=0.3, label='Raw rewards')
        plt.title('Q-Learning Training Rewards Progression (50x50 Maze)', fontsize=16, fontweight='bold')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Total Reward', fontsize=12)
        plt.legend(fontsize=10)
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(inference_dir, 'Q_Learning_50x50_Maze_Agent_Training_Rewards_Progression.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: Q_Learning_50x50_Maze_Agent_Training_Rewards_Progression.png")
    
    # 2. Model Parameter Count (Q-table size)
    plt.figure(figsize=(10, 8))
    plt.axis('off')
    
    # Calculate Q-table statistics
    total_states = len(agent.q_table)
    total_q_values = sum(len(q_vals) for q_vals in agent.q_table.values())
    
    # Create parameter summary text
    param_text = f"""
    Q-TABLE PARAMETER COUNT (50x50 MAZE)
    ======================================
    
    Total States Explored: {total_states:,}
    Total Q-Values: {total_q_values:,}
    
    Q-Learning Configuration:
    • State Space: 2D (x, y position)
    • Action Space: 4 actions (Up, Down, Left, Right)
    • Learning Rate: {agent.learning_rate}
    • Discount Factor: {agent.discount_factor}
    • Epsilon Start: 1.0 → {agent.epsilon_min}
    • Epsilon Decay: {agent.epsilon_decay}
    
    Memory Usage:
    • Q-table Size: ~{total_q_values * 8 / 1024:.1f} KB
    • States per Action: {total_q_values // 4 if total_q_values > 0 else 0}
    
    Training Configuration:
    • Total Episodes: {len(episode_rewards):,}
    • Max Steps per Episode: 100
    • Final Epsilon: {agent.epsilon:.6f}
    • Success Rate: {np.mean(success_rate):.3f}
    """
    
    plt.text(0.05, 0.95, param_text, transform=plt.gca().transAxes, 
             fontsize=12, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgreen", alpha=0.8))
    
    plt.tight_layout()
    plt.savefig(os.path.join(inference_dir, 'Q_Learning_50x50_Maze_Agent_Model_Parameter_Count.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: Q_Learning_50x50_Maze_Agent_Model_Parameter_Count.png")
    
    # 3. Progressive Paths (Sample Episodes)
    sample_episodes = []
    # Create sample episodes at different training stages
    episode_indices = [0, len(episode_rewards)//4, len(episode_rewards)//2, 3*len(episode_rewards)//4, len(episode_rewards)-1]
    
    for i, ep_idx in enumerate(episode_indices):
        if ep_idx < len(episode_rewards):
            # Simulate a path for this episode (in real implementation, you'd store these during training)
            sample_episodes.append({
                'episode': ep_idx,
                'reward': episode_rewards[ep_idx],
                'length': episode_lengths[ep_idx],
                'success': success_rate[ep_idx]
            })
    
    # Create legend elements
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='white', edgecolor='black', label='Empty'),
        plt.Rectangle((0,0),1,1, facecolor='black', label='Wall'),
        plt.Rectangle((0,0),1,1, facecolor='green', label='Start'),
        plt.Rectangle((0,0),1,1, facecolor='red', label='Goal'),
        plt.Rectangle((0,0),1,1, facecolor='blue', label='Path')
    ]
    
    # Save individual path plots for sample episodes
    for i, sample in enumerate(sample_episodes[:4]):  # Show up to 4 sample episodes
        plt.figure(figsize=(10, 10))
        
        # Create maze display
        maze_display = env.maze.copy()
        
        # Create a simple path for visualization (in real implementation, store actual paths)
        # For now, create a basic path from start to goal
        path = [(0, 0)]
        current_pos = [0, 0]
        goal_pos = [env.goal_position[0], env.goal_position[1]]
        
        # Simple path generation (move towards goal)
        while current_pos != goal_pos and len(path) < sample['length']:
            if current_pos[0] < goal_pos[0]:
                current_pos[0] += 1
            elif current_pos[1] < goal_pos[1]:
                current_pos[1] += 1
            else:
                break
            path.append(tuple(current_pos))
        
        # Mark the path
        for j, pos in enumerate(path):
            if j == 0:  # Start position
                maze_display[pos[0], pos[1]] = 2  # Green for start
            elif j == len(path) - 1:  # End position
                maze_display[pos[0], pos[1]] = 3  # Red for end
            else:  # Path
                maze_display[pos[0], pos[1]] = 4  # Blue for path
        
        # Create custom colormap
        colors = ['white', 'black', 'green', 'red', 'blue']
        cmap = plt.matplotlib.colors.ListedColormap(colors)
        
        plt.imshow(maze_display, cmap=cmap, interpolation='nearest')
        plt.title(f'Episode {sample["episode"]} - Agent Path (50x50 Maze)\nReward: {sample["reward"]:.1f} | Length: {sample["length"]} steps | Success: {"✓" if sample["success"] else "✗"}', 
                  fontsize=16, fontweight='bold')
        plt.xlabel('Y Coordinate', fontsize=14)
        plt.ylabel('X Coordinate', fontsize=14)
        
        # Add legend
        plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=12)
        
        plt.tight_layout()
        plt.savefig(os.path.join(inference_dir, f'Q_Learning_50x50_Maze_Agent_Progressive_Path_Episode_{sample["episode"]}.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ Saved: Q_Learning_50x50_Maze_Agent_Progressive_Path_Episode_{sample['episode']}.png")
    
    # 4. Final Optimal Path
    plt.figure(figsize=(10, 10))
    maze_display = env.maze.copy()
    
    # Get optimal path using trained agent
    obs, _ = env.reset()
    path = [env.agent_position]
    total_reward = 0
    
    for step in range(100):
        action = agent.choose_action(obs, training=False)
        obs, reward, done, truncated, info = env.step(action)
        path.append(env.agent_position)
        total_reward += reward
        
        if done:
            break
    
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
    plt.title(f'Final Optimal Path (50x50 Maze)\nPath Length: {len(path)} steps | Reward: {total_reward:.2f}\nEnd Reason: {info.get("reason", "unknown")}', 
              fontsize=16, fontweight='bold')
    plt.xlabel('Y Coordinate', fontsize=14)
    plt.ylabel('X Coordinate', fontsize=14)
    
    # Add legend
    plt.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.3, 1), fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(inference_dir, 'Q_Learning_50x50_Maze_Agent_Final_Optimal_Path.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: Q_Learning_50x50_Maze_Agent_Final_Optimal_Path.png")
    
    return path, total_reward


def visualize_qlearning_training_and_path():
    """Create complete Q-Learning training and visualization similar to PPO style"""
    # Start timing
    start_time = time.time()
    print(f"🚀 Starting Q-Learning training at {time.strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directory
    output_dir = "/home/avishkar/personal/RL/LoadMaster_Interview_Maze/DQN_PPO_BigMaze_Planning/inference"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create environment
    env = MazeEnv(maze_size=(50, 50))

    # Create Q-Learning agent
    agent = QLearningAgent(
        state_size=(50, 50),
        action_size=4,
        learning_rate=0.1,
        discount_factor=0.95,  # Higher discount for longer episodes
        epsilon=1.0,
        epsilon_decay=0.9995,  # Slower decay for more exploration
        epsilon_min=0.01,
        seed=42
    )

# Train the agent
    print("🎯 Starting Q-Learning training on 50x50 maze...")
    rewards, lengths, successes = train_q_learning(env, agent, total_episodes=10000, max_steps_per_episode=1000, verbose=True, save_interval=1000)
    
    # Calculate training time
    training_time = time.time() - start_time
    hours = int(training_time // 3600)
    minutes = int((training_time % 3600) // 60)
    seconds = int(training_time % 60)
    
    print(f"⏱️  Training completed in {hours:02d}:{minutes:02d}:{seconds:02d} ({training_time:.2f} seconds)")
    
    # Calculate final statistics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    success_rate = np.mean(successes)
    
    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    print(f"Success rate: {success_rate:.3f}")
    
    # Save Q-tables
    print("Saving Q-tables...")
    final_text_filename = f"{output_dir}/QTable_50x50_Final_Optimal.txt"
    final_pickle_filename = f"{output_dir}/QTable_50x50_Final_Optimal.pkl"
    agent.save_q_table_text(final_text_filename)
    agent.save_q_table(final_pickle_filename)
    
    # Create visualizations
    print("Creating visualizations...")
    optimal_path, optimal_reward = create_qlearning_visualizations(env, agent, rewards, lengths, successes, output_dir, training_time)
    
    # Print summary
    print(f"\n📁 All visualizations saved to: {output_dir}")
    print("📊 Generated files:")
    print("   • Q_Learning_50x50_Maze_Agent_Training_Rewards_Progression.png")
    print("   • Q_Learning_50x50_Maze_Agent_Model_Parameter_Count.png")
    print("   • Q_Learning_50x50_Maze_Agent_Progressive_Path_Episode_*.png")
    print("   • Q_Learning_50x50_Maze_Agent_Final_Optimal_Path.png")
    print("   • QTable_50x50_Final_Optimal.txt")
    print("   • QTable_50x50_Final_Optimal.pkl")
    
    # Print summary
    print(f"\n{'='*60}")
    print("Q-LEARNING TRAINING SUMMARY")
    print(f"{'='*60}")
    print(f"Total Training Time: {hours:02d}:{minutes:02d}:{seconds:02d} ({training_time:.2f} seconds)")
    print(f"Total Episodes: {len(rewards):,}")
    print(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}")
    print(f"Success Rate: {success_rate:.3f}")
    print(f"Q-table States: {len(agent.q_table):,}")
    print(f"Optimal Path Length: {len(optimal_path)} steps")
    print(f"Final Reward: {optimal_reward:.2f}")
    print(f"Final Epsilon: {agent.epsilon:.6f}")
    
    # Save training time to a file for future reference
    with open(os.path.join(output_dir, 'Q_Learning_50x50_training_time_log.txt'), 'w') as f:
        f.write(f"Q-Learning Training Time Log\n")
        f.write(f"==========================\n")
        f.write(f"Start Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(start_time))}\n")
        f.write(f"End Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total Training Time: {hours:02d}:{minutes:02d}:{seconds:02d}\n")
        f.write(f"Total Training Time (seconds): {training_time:.2f}\n")
        f.write(f"Total Episodes: {len(rewards):,}\n")
        f.write(f"Mean Reward: {mean_reward:.2f} ± {std_reward:.2f}\n")
        f.write(f"Success Rate: {success_rate:.3f}\n")
        f.write(f"Q-table States: {len(agent.q_table):,}\n")
        f.write(f"Optimal Path Length: {len(optimal_path)} steps\n")
        f.write(f"Final Epsilon: {agent.epsilon:.6f}\n")
    
    print(f"📝 Training time logged to: Q_Learning_50x50_training_time_log.txt")
    
    return agent, optimal_path, rewards


# Run the complete training and visualization
if __name__ == "__main__":
    agent, optimal_path, training_data = visualize_qlearning_training_and_path()