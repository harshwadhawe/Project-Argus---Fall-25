"""
Plotting utilities for training visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from src.utils.path_utils import ensure_dir


def smooth(data, window=10):
    """Smooth data using moving average.
    
    Args:
        data: List or array of data points
        window: Window size for moving average
        
    Returns:
        List of smoothed data points
    """
    if len(data) < window:
        return data
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1]))
    return smoothed


def plot_metric(ax, data, title, ylabel, window=20, alpha=0.3):
    """Plot a single metric on an axis.
    
    Args:
        ax: Matplotlib axis
        data: Data to plot
        title: Plot title
        ylabel: Y-axis label
        window: Smoothing window size
        alpha: Transparency for raw data
    """
    ax.plot(data, alpha=alpha, label='Episode', color='blue')
    if len(data) >= window:
        ax.plot(smooth(data, window), linewidth=2, label=f'Avg ({window} ep)', color='darkblue')
    ax.set_xlabel('Episode')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)


def plot_training_results_basic(metrics, save_path=None, model_name="ppo"):
    """Plot basic training results (rewards, rescued, length).
    
    Args:
        metrics: Dictionary with 'episode_rewards', 'survivors_rescued', 'episode_lengths'
        save_path: Path to save plot (default: results/{model_name}_training_results.png)
        model_name: Model name for default filename
    """
    if save_path is None:
        ensure_dir('results')
        save_path = f'results/{model_name}_training_results.png'
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    plot_metric(axes[0], metrics['episode_rewards'], 'Episode Rewards', 'Total Reward')
    plot_metric(axes[1], metrics['survivors_rescued'], 'Rescue Performance', 'Survivors Rescued')
    plot_metric(axes[2], metrics['episode_lengths'], 'Episode Length', 'Steps')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 Training plots saved to {save_path}")
    plt.close()


def plot_training_results_energy(metrics, save_path=None, model_name="ema_ppo"):
    """Plot training results with energy metrics.
    
    Args:
        metrics: Dictionary with training metrics including energy metrics
        save_path: Path to save plot (default: results/{model_name}_training_results.png)
        model_name: Model name for default filename
    """
    if save_path is None:
        ensure_dir('results')
        save_path = f'results/{model_name}_training_results.png'
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 8))
    
    # Row 1: Basic metrics
    plot_metric(axes[0, 0], metrics['episode_rewards'], 'Episode Rewards', 'Total Reward')
    plot_metric(axes[0, 1], metrics['survivors_rescued'], 'Rescue Performance', 'Survivors Rescued')
    plot_metric(axes[0, 2], metrics['episode_lengths'], 'Episode Length', 'Steps')
    
    # Row 2: Energy metrics
    if 'energy_efficiency' in metrics:
        plot_metric(axes[1, 0], metrics['energy_efficiency'], 'Energy Efficiency', 'Rescues per Unit Energy')
    
    if 'battery_utilization' in metrics:
        plot_metric(axes[1, 1], metrics['battery_utilization'], 'Battery Utilization', 'Battery Used')
    
    # Combined performance
    if 'survivors_rescued' in metrics and 'energy_efficiency' in metrics:
        axes[1, 2].plot(smooth(metrics['survivors_rescued'], 20), label='Rescued', linewidth=2)
        if len(metrics['energy_efficiency']) > 0:
            axes[1, 2].plot(
                smooth(metrics['energy_efficiency'], 20) * 10, 
                label='Efficiency × 10', 
                linewidth=2
            )
        axes[1, 2].set_xlabel('Episode')
        axes[1, 2].set_ylabel('Normalized Performance')
        axes[1, 2].set_title('Combined Performance')
        axes[1, 2].legend()
        axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"📊 Training plots saved to {save_path}")
    plt.close()

