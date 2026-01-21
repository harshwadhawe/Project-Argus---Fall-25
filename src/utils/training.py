"""
Training utilities for progress tracking and model management.
"""

import os
import numpy as np
from pathlib import Path
from src.utils.path_utils import ensure_dir


def print_training_header(title, env_name=None):
    """Print training header.
    
    Args:
        title: Training title
        env_name: Optional environment name
    """
    print(f"🚁 {title}")
    if env_name:
        print(f"   Environment: {env_name}")
    print("=" * 60)




def print_agent_info(obs_dim, action_dim, device, **kwargs):
    """Print agent information.
    
    Args:
        obs_dim: Observation dimension
        action_dim: Action dimension
        device: Device (CPU/GPU)
        **kwargs: Additional agent info to print (e.g., variant="DQN", hidden_size=128)
    """
    print(f"\n🤖 Agent Info:")
    print(f"   Observation dim: {obs_dim}")
    print(f"   Action dim: {action_dim}")
    print(f"   Device: {device}")
    for key, value in kwargs.items():
        # Format key nicely
        key_display = key.replace('_', ' ').title()
        print(f"   {key_display}: {value}")


def print_progress(episode, episode_rewards, episode_lengths, survivors_rescued, 
                   window=10, **extra_metrics):
    """Print training progress.
    
    Args:
        episode: Current episode number
        episode_rewards: List of episode rewards
        episode_lengths: List of episode lengths
        survivors_rescued: List of survivors rescued
        window: Window size for averaging
        **extra_metrics: Additional metrics to print
    """
    if len(episode_rewards) < window:
        return
    
    avg_reward = np.mean(episode_rewards[-window:])
    avg_length = np.mean(episode_lengths[-window:])
    avg_rescued = np.mean(survivors_rescued[-window:])
    
    metrics_str = f"Episode {episode:4d} | Reward: {avg_reward:7.2f} | Rescued: {avg_rescued:4.2f} | Steps: {avg_length:5.1f}"
    
    for key, value in extra_metrics.items():
        if isinstance(value, float):
            metrics_str += f" | {key.replace('_', ' ').title()}: {value:.3f}"
        else:
            metrics_str += f" | {key.replace('_', ' ').title()}: {value}"
    
    print(metrics_str)


def print_training_summary(metrics, window=100):
    """Print training summary statistics.
    
    Args:
        metrics: Dictionary of training metrics
        window: Window size for final statistics
    """
    print("\n📊 Final Training Statistics:")
    
    if 'episode_rewards' in metrics and len(metrics['episode_rewards']) >= window:
        avg_reward = np.mean(metrics['episode_rewards'][-window:])
        print(f"   Avg Reward (last {window}): {avg_reward:.2f}")
    
    if 'survivors_rescued' in metrics and len(metrics['survivors_rescued']) >= window:
        avg_rescued = np.mean(metrics['survivors_rescued'][-window:])
        print(f"   Avg Rescued (last {window}): {avg_rescued:.2f}")
    
    if 'episode_lengths' in metrics and len(metrics['episode_lengths']) >= window:
        avg_length = np.mean(metrics['episode_lengths'][-window:])
        print(f"   Avg Length (last {window}): {avg_length:.2f}")


def save_models(agents, episode, save_freq, model_prefix, env_type=None):
    """Save model checkpoints.
    
    Args:
        agents: Dictionary of agents or single agent
        episode: Current episode number
        save_freq: Save frequency
        model_prefix: Prefix for model filename
        env_type: Optional environment type for filename
    """
    if episode % save_freq != 0:
        return
    
    ensure_dir('models')
    
    # Handle both single agent and multi-agent cases
    if isinstance(agents, dict):
        for agent_id, agent in agents.items():
            if hasattr(agent, 'save'):
                if env_type:
                    agent.save(f'models/{model_prefix}_{env_type}_{agent_id}_ep{episode}.pt')
                else:
                    agent.save(f'models/{model_prefix}_{agent_id}_ep{episode}.pt')
    else:
        # Single agent case
        if hasattr(agents, 'save'):
            if env_type:
                agents.save(f'models/{model_prefix}_{env_type}_ep{episode}.pt')
            else:
                agents.save(f'models/{model_prefix}_ep{episode}.pt')
    
    print(f"   ✓ Models saved at episode {episode}")

