"""
Configuration package for Project Argus
"""

# Re-export from config.py (root level file) to maintain compatibility
import sys
from pathlib import Path

# Import from parent config.py file
parent_dir = Path(__file__).parent.parent
config_file = parent_dir / 'config.py'

# Read and execute config.py to get GRID_SIZE, etc.
if config_file.exists():
    import importlib.util
    spec = importlib.util.spec_from_file_location("config_module", config_file)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    
    # Re-export
    GRID_SIZE = config_module.GRID_SIZE
    DEFAULT_MAX_STEPS = config_module.DEFAULT_MAX_STEPS
    DEFAULT_NUM_EPISODES = config_module.DEFAULT_NUM_EPISODES
    
    __all__ = ['GRID_SIZE', 'DEFAULT_MAX_STEPS', 'DEFAULT_NUM_EPISODES']

