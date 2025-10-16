import numpy as np

class MazeSolver:
    def __init__(self):
        self.maze = np.array([
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0],
            [0, 1, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 0],
            [0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
            [0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 0],
            [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 0, 0, 1, 0],
            [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0],
            [1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
            [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1],
            [1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 1, 0, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 0],
            [1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0],
            [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1, 0],
            [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 0],
            [1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        ])

        self.rows = len(self.maze)
        self.cols = len(self.maze[0])
        self.solutions = []
        
    def is_valid_move(self, x, y, visited):
        """Check if move is within bounds, not a wall, and not visited"""
        return (0 <= x < self.rows and 0 <= y < self.cols and 
                self.maze[x][y] == 0 and not visited[x][y])
    
    def find_all_paths(self, x, y, path, visited):
        """Find all paths using backtracking"""
        # If reached destination
        if x == self.rows - 1 and y == self.cols - 1:
            self.solutions.append(path.copy())
            return
        
        # Possible moves: right, down, left, up
        directions = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        
        for dx, dy in directions:
            new_x, new_y = x + dx, y + dy
            
            if self.is_valid_move(new_x, new_y, visited):
                # Mark as visited and add to path
                visited[new_x][new_y] = True
                path.append((new_x, new_y))
                
                # Recursively explore
                self.find_all_paths(new_x, new_y, path, visited)
                
                # Backtrack
                path.pop()
                visited[new_x][new_y] = False
    
    def solve(self):
        """Main method to solve the maze"""
        visited = [[False for _ in range(self.cols)] for _ in range(self.rows)]
        path = [(0, 0)]  # Start position
        visited[0][0] = True
        
        self.find_all_paths(0, 0, path, visited)
        return self.solutions
    
    def print_solutions(self):
        """Print all found solutions"""
        if not self.solutions:
            print("No paths found!")
            return
            
        print(f"Total paths found: {len(self.solutions)}\n")
        
        for i, path in enumerate(self.solutions, 1):
            print(f"Path {i} (Length: {len(path)}):")
            print(" → ".join(f"({x},{y})" for x, y in path))
            print()

# Solve the maze
solver = MazeSolver()
solutions = solver.solve()
solver.print_solutions()

def visualize_maze_with_path(maze, path=None):
    """Visualize the maze with a path highlighted"""
    rows, cols = len(maze), len(maze[0])
    
    print("Maze Visualization:")
    print("□ = Path, ■ = Wall, ★ = Path taken\n")
    
    for i in range(rows):
        for j in range(cols):
            if path and (i, j) in path:
                print("★ ", end="")
            elif maze[i][j] == 1:
                print("■ ", end="")
            else:
                print("□ ", end="")
        print()

# Visualize one sample path
if solutions:
    print("Sample path visualization:")
    visualize_maze_with_path(solver.maze, solutions[0])