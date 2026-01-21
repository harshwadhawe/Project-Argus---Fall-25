"""
Utility functions for Project Argus

Common utilities used across training scripts, evaluation, and demos.
"""

from src.utils.path_utils import setup_project_path, ensure_dir
from src.utils.plotting import smooth, plot_metric, plot_training_results_basic, plot_training_results_energy
from src.utils.training import print_training_header, print_agent_info, print_progress, print_training_summary, save_models
from src.utils.environment import create_environment, print_environment_info

__all__ = [
    'setup_project_path',
    'ensure_dir',
    'smooth',
    'plot_metric',
    'plot_training_results_basic',
    'plot_training_results_energy',
    'print_training_header',
    'print_agent_info',
    'print_progress',
    'print_training_summary',
    'save_models',
    'create_environment',
    'print_environment_info',
]

