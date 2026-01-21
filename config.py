"""
Project Argus Configuration

Central configuration file for environment and training parameters.
"""

# Environment Configuration
GRID_SIZE = 20  # Grid size for rescue environments (20x20)

# Training Configuration
DEFAULT_MAX_STEPS = 250  # Maximum steps per episode
DEFAULT_NUM_EPISODES = 1000  # Default number of training episodes

# Agent Configuration
DEFAULT_NUM_AGENTS_SIMPLE = 1  # Default agents for SimpleRescueEnv
DEFAULT_NUM_AGENTS_ENERGY = 3  # Default agents for EnergyRescueEnv

