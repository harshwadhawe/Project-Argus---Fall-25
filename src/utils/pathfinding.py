"""
A* Pathfinding Utility

Provides A* pathfinding algorithm for navigation with obstacles and elevation awareness.
"""

import heapq
import numpy as np
from typing import List, Tuple, Optional, Set


def manhattan_distance(pos1: Tuple[int, int], pos2: Tuple[int, int]) -> float:
    """Calculate Manhattan distance between two positions."""
    return abs(pos1[0] - pos2[0]) + abs(pos1[1] - pos2[1])


def astar_pathfinding(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    grid_size: int,
    obstacle_grid: Optional[np.ndarray] = None,
    elevation_grid: Optional[np.ndarray] = None,
    max_iterations: int = 10000
) -> Tuple[Optional[List[Tuple[int, int]]], float]:
    """
    A* pathfinding algorithm with obstacle and elevation awareness.
    
    Args:
        start: Starting position (x, y)
        goal: Goal position (x, y)
        grid_size: Size of the grid
        obstacle_grid: 2D numpy array, True = obstacle, False = free
        elevation_grid: 2D numpy array, elevation values in meters
        max_iterations: Maximum iterations to prevent infinite loops
        
    Returns:
        Tuple of (path, path_length):
        - path: List of positions from start to goal, or None if no path exists
        - path_length: Total path cost, or float('inf') if no path exists
    """
    # Check if start or goal is out of bounds
    if (start[0] < 0 or start[0] >= grid_size or start[1] < 0 or start[1] >= grid_size or
        goal[0] < 0 or goal[0] >= grid_size or goal[1] < 0 or goal[1] >= grid_size):
        return None, float('inf')
    
    # Check if start or goal is blocked by obstacle
    if obstacle_grid is not None:
        if obstacle_grid[start[1], start[0]] or obstacle_grid[goal[1], goal[0]]:
            return None, float('inf')
    
    # If start == goal, return trivial path
    if start == goal:
        return [start], 0.0
    
    # Priority queue: (f_cost, g_cost, position, path)
    open_set = [(0, 0, start, [start])]
    closed_set: Set[Tuple[int, int]] = set()
    
    # Cost tracking
    g_costs = {start: 0.0}
    
    # Possible moves (4-directional)
    moves = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right
    
    iterations = 0
    while open_set and iterations < max_iterations:
        iterations += 1
        
        # Get node with lowest f_cost
        f_cost, g_cost, current, path = heapq.heappop(open_set)
        
        # Skip if already processed
        if current in closed_set:
            continue
        
        closed_set.add(current)
        
        # Check if we reached the goal
        if current == goal:
            return path, g_cost
        
        # Explore neighbors
        for dx, dy in moves:
            neighbor = (current[0] + dx, current[1] + dy)
            
            # Check bounds
            if (neighbor[0] < 0 or neighbor[0] >= grid_size or
                neighbor[1] < 0 or neighbor[1] >= grid_size):
                continue
            
            # Check obstacles
            if obstacle_grid is not None:
                if obstacle_grid[neighbor[1], neighbor[0]]:
                    continue
            
            # Skip if already in closed set
            if neighbor in closed_set:
                continue
            
            # Calculate movement cost
            base_cost = 1.0  # Base movement cost
            
            # Add elevation cost if elevation grid exists
            elevation_cost = 0.0
            if elevation_grid is not None:
                current_elevation = elevation_grid[current[1], current[0]]
                neighbor_elevation = elevation_grid[neighbor[1], neighbor[0]]
                elevation_change = neighbor_elevation - current_elevation
                
                # Climbing costs more, descending costs less
                if elevation_change > 0:
                    elevation_cost = abs(elevation_change) * 0.1  # 10% per meter climbed
                else:
                    elevation_cost = abs(elevation_change) * 0.05  # 5% per meter descended
            
            move_cost = base_cost + elevation_cost
            
            # Calculate new g_cost
            new_g_cost = g_cost + move_cost
            
            # Check if we found a better path to this neighbor
            if neighbor not in g_costs or new_g_cost < g_costs[neighbor]:
                g_costs[neighbor] = new_g_cost
                
                # Calculate heuristic (Manhattan distance)
                h_cost = manhattan_distance(neighbor, goal)
                
                # f_cost = g_cost + h_cost
                f_cost = new_g_cost + h_cost
                
                # Add to open set
                new_path = path + [neighbor]
                heapq.heappush(open_set, (f_cost, new_g_cost, neighbor, new_path))
    
    # No path found
    return None, float('inf')


def get_path_distance(
    start: Tuple[int, int],
    goal: Tuple[int, int],
    grid_size: int,
    obstacle_grid: Optional[np.ndarray] = None,
    elevation_grid: Optional[np.ndarray] = None
) -> float:
    """
    Get the path distance between two points using A*.
    Returns the path cost (not just length) considering obstacles and elevation.
    
    Args:
        start: Starting position (x, y)
        goal: Goal position (x, y)
        grid_size: Size of the grid
        obstacle_grid: 2D numpy array, True = obstacle, False = free
        elevation_grid: 2D numpy array, elevation values in meters
        
    Returns:
        Path distance (cost), or float('inf') if no path exists
    """
    _, path_length = astar_pathfinding(start, goal, grid_size, obstacle_grid, elevation_grid)
    return path_length

