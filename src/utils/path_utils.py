"""
Path and directory utilities.
"""

import os
import sys
from pathlib import Path


def setup_project_path():
    """Add project root to Python path.
    
    Returns:
        Path: Project root directory
    """
    project_root = Path(__file__).parent.parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    return project_root


def ensure_dir(directory):
    """Ensure a directory exists, create if it doesn't.
    
    Args:
        directory: Directory path (str or Path)
        
    Returns:
        Path: Directory path
    """
    dir_path = Path(directory)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path

