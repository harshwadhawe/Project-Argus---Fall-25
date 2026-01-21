"""
Environment utilities.
"""

from env.simple_rescue import SimpleRescueEnv
from env.landscape_rescue import LandscapeRescueEnv
from env.coordinated_rescue import CoordinatedRescueEnv
from env.charging_rescue import ChargingRescueEnv
from config import GRID_SIZE


def create_environment(env_type, num_agents, grid_size=None):
    """Create environment based on type.
    
    Args:
        env_type: Environment type ("simple", "landscape", "coordinated", or "charging")
        num_agents: Number of agents
        grid_size: Grid size (defaults to GRID_SIZE from config)
        
    Returns:
        Environment object
    """
    grid_size = grid_size if grid_size is not None else GRID_SIZE
    if env_type == "simple":
        return SimpleRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "landscape":
        return LandscapeRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "coordinated":
        return CoordinatedRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "charging":
        return ChargingRescueEnv(num_agents=num_agents, grid_size=grid_size)
    else:
        raise ValueError(f"Unknown environment type: {env_type}. Must be 'simple', 'landscape', 'coordinated', or 'charging'")


def print_environment_info(env, num_agents=None):
    """Print environment information.
    
    Args:
        env: Environment object
        num_agents: Number of agents (optional)
    """
    print(f"📊 Environment Info:")
    print(f"   Grid size: {env.grid_size}x{env.grid_size}")
    print(f"   Observation space: {env.observation_space.shape}")
    print(f"   Action space: {env.action_space.n} actions")
    if num_agents is not None:
        print(f"   Number of agents: {num_agents}")

