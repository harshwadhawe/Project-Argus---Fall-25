"""
Heuristic Agent

Rule-based agent that uses A* pathfinding for optimal navigation.
"""

import numpy as np
from src.base_agent import BaseAgent
from src.utils.pathfinding import astar_pathfinding


class HeuristicAgent(BaseAgent):
    """Heuristic agent that uses A* pathfinding for navigation.
    
    Strategy:
    - Uses A* pathfinding to find optimal path to nearest undiscovered survivor
    - Follows the path step-by-step
    - If all survivors discovered, returns to base
    - Falls back to simple heuristics if pathfinding unavailable
    """
    
    def __init__(self, agent_id, action_space, env=None):
        """Initialize the heuristic agent.
        
        Args:
            agent_id: Unique identifier for this agent
            action_space: The action space of the environment
            env: Optional environment reference for pathfinding
        """
        super().__init__(agent_id)
        self.action_space = action_space
        self.env = env
        self.current_path = []  # Current path to follow
        self.path_index = 0  # Current position in path
    
    def act(self, observation, training=False):
        """Choose action based on A* pathfinding or heuristics.
        
        Args:
            observation: Current observation from environment
            training: Whether in training mode (ignored for heuristic agent)
            
        Returns:
            action: Integer action (0-3)
        """
        # Try to use A* pathfinding if environment is available
        if self.env is not None:
            return self._act_with_pathfinding()
        else:
            # Fall back to simple heuristics based on observation
            return self._act_with_heuristics(observation)
    
    def _act_with_pathfinding(self):
        """Use A* pathfinding to navigate."""
        if self.env is None:
            return 0  # Default action
        
        agent_pos = self.env.agent_positions.get(self.agent_id)
        if agent_pos is None:
            return 0
        
        agent_pos_tuple = tuple(agent_pos)
        
        # Check if we need a new path
        if (len(self.current_path) == 0 or 
            self.path_index >= len(self.current_path) or
            agent_pos_tuple != self.current_path[self.path_index]):
            
            # Find nearest undiscovered survivor
            undiscovered = []
            for survivor_pos in self.env.survivor_positions:
                survivor_tuple = tuple(survivor_pos)
                if survivor_tuple not in self.env.discovered_survivors.get(self.agent_id, set()):
                    undiscovered.append(survivor_pos)
            
            if len(undiscovered) > 0:
                # Find nearest survivor
                nearest = None
                min_dist = float('inf')
                for survivor_pos in undiscovered:
                    dist = abs(agent_pos[0] - survivor_pos[0]) + abs(agent_pos[1] - survivor_pos[1])
                    if dist < min_dist:
                        min_dist = dist
                        nearest = survivor_pos
                
                # Get path to nearest survivor
                path, _ = astar_pathfinding(
                    agent_pos_tuple,
                    tuple(nearest),
                    self.env.grid_size,
                    self.env.obstacle_grid,
                    self.env.elevation_grid
                )
                
                if path and len(path) > 1:
                    self.current_path = path
                    self.path_index = 1  # Start from second element (first is current position)
                else:
                    # No path found, use Manhattan distance
                    return self._act_with_heuristics_from_position(agent_pos, nearest)
            else:
                # All survivors discovered, return to base
                path, _ = astar_pathfinding(
                    agent_pos_tuple,
                    tuple(self.env.charging_pad_position),
                    self.env.grid_size,
                    self.env.obstacle_grid,
                    self.env.elevation_grid
                )
                
                if path and len(path) > 1:
                    self.current_path = path
                    self.path_index = 1
                else:
                    return self._act_with_heuristics_from_position(agent_pos, self.env.charging_pad_position)
        
        # Follow current path
        if self.path_index < len(self.current_path):
            next_pos = self.current_path[self.path_index]
            dx = next_pos[0] - agent_pos[0]
            dy = next_pos[1] - agent_pos[1]
            
            # Determine action based on movement
            if dx == -1:
                return 2  # left
            elif dx == 1:
                return 3  # right
            elif dy == -1:
                return 0  # up
            elif dy == 1:
                return 1  # down
            else:
                # Already at target, move to next in path
                self.path_index += 1
                if self.path_index < len(self.current_path):
                    next_pos = self.current_path[self.path_index]
                    dx = next_pos[0] - agent_pos[0]
                    dy = next_pos[1] - agent_pos[1]
                    if dx == -1:
                        return 2
                    elif dx == 1:
                        return 3
                    elif dy == -1:
                        return 0
                    elif dy == 1:
                        return 1
        
        return 0  # Default: no-op
    
    def _act_with_heuristics_from_position(self, agent_pos, target_pos):
        """Use simple heuristics to move toward target."""
        dx = target_pos[0] - agent_pos[0]
        dy = target_pos[1] - agent_pos[1]
        
        # Prefer horizontal movement if equal
        if abs(dx) >= abs(dy):
            if dx > 0:
                return 3  # right
            elif dx < 0:
                return 2  # left
            else:
                # Move vertically
                if dy > 0:
                    return 1  # down
                else:
                    return 0  # up
        else:
            if dy > 0:
                return 1  # down
            elif dy < 0:
                return 0  # up
            else:
                # Move horizontally
                if dx > 0:
                    return 3  # right
                else:
                    return 2  # left
    
    def _act_with_heuristics(self, observation):
        """Fallback to simple heuristics based on observation."""
        # For backward compatibility with old observation format
        if len(observation) >= 4:
            val1, val2, val3, val4 = observation[0], observation[1], observation[2], observation[3]
            
            # Calculate vertical preference (up vs down)
            vertical_signal = val1 - val2  # Positive = prefer up, Negative = prefer down
            
            # Calculate horizontal preference (left vs right)
            horizontal_signal = val3 - val4  # Positive = prefer left, Negative = prefer right
            
            # Choose the axis with stronger signal
            if abs(vertical_signal) > abs(horizontal_signal):
                # Move vertically
                if vertical_signal > 0:
                    return 0  # Move up
                else:
                    return 1  # Move down
            else:
                # Move horizontally
                if horizontal_signal > 0:
                    return 2  # Move left
                else:
                    return 3  # Move right
        
        return 0  # Default action
    
    def learn(self, experience):
        """Heuristic agent doesn't learn.
        
        Args:
            experience: Tuple of (state, action, reward, next_state, done)
        """
        # Heuristic agent doesn't learn from experience
        pass
