"""
Reward Validation and Monitoring Utilities

Provides tools to validate reward structures and detect reward exploitation.
"""

import numpy as np
import warnings
from typing import Dict, List, Tuple, Optional


class RewardValidator:
    """Validates reward structures to prevent exploitation."""
    
    def __init__(
        self,
        rescue_reward_threshold: float = 10.0,
        max_reward_without_rescue: float = 50.0,
        min_rescue_to_secondary_ratio: float = 10.0
    ):
        """
        Initialize reward validator.
        
        Args:
            rescue_reward_threshold: Minimum reward for rescue to be considered primary
            max_reward_without_rescue: Maximum allowed reward without any rescues
            min_rescue_to_secondary_ratio: Minimum ratio of rescue reward to secondary rewards
        """
        self.rescue_reward_threshold = rescue_reward_threshold
        self.max_reward_without_rescue = max_reward_without_rescue
        self.min_rescue_to_secondary_ratio = min_rescue_to_secondary_ratio
        
        # Tracking
        self.episode_rewards = []
        self.episode_rescues = []
        self.reward_components_history = []
    
    def validate_step_reward(
        self,
        reward: float,
        reward_components: Optional[Dict[str, float]] = None,
        rescued: bool = False
    ) -> Tuple[bool, List[str]]:
        """
        Validate a single step reward.
        
        Args:
            reward: Total reward for this step
            reward_components: Dict of reward components (optional)
            rescued: Whether a rescue occurred this step
            
        Returns:
            (is_valid, warnings): Tuple of validation result and warning messages
        """
        warnings_list = []
        is_valid = True
        
        # Check for high reward without rescue
        if reward > self.max_reward_without_rescue and not rescued:
            warnings_list.append(
                f"High reward ({reward:.2f}) without rescue - potential exploitation"
            )
            is_valid = False
        
        # Validate reward components if provided
        if reward_components:
            rescue_reward = reward_components.get('rescue', 0.0)
            other_rewards = sum(
                v for k, v in reward_components.items() 
                if k != 'rescue' and v > 0
            )
            
            # Check rescue reward dominance
            if rescue_reward > 0 and other_rewards > 0:
                ratio = rescue_reward / other_rewards
                if ratio < self.min_rescue_to_secondary_ratio:
                    warnings_list.append(
                        f"Rescue reward ({rescue_reward:.2f}) not dominant over "
                        f"secondary rewards ({other_rewards:.2f}), ratio: {ratio:.2f}"
                    )
                    is_valid = False
        
        return is_valid, warnings_list
    
    def validate_episode(
        self,
        total_reward: float,
        rescued_count: int,
        episode_length: int,
        reward_components: Optional[Dict[str, float]] = None
    ) -> Tuple[bool, List[str]]:
        """
        Validate an entire episode.
        
        Args:
            total_reward: Total reward for the episode
            rescued_count: Number of survivors rescued
            episode_length: Number of steps in episode
            reward_components: Dict of cumulative reward components (optional)
            
        Returns:
            (is_valid, warnings): Tuple of validation result and warning messages
        """
        warnings_list = []
        is_valid = True
        
        # Track for analysis
        self.episode_rewards.append(total_reward)
        self.episode_rescues.append(rescued_count)
        if reward_components:
            self.reward_components_history.append(reward_components)
        
        # Check reward-to-rescue ratio
        if rescued_count == 0:
            if total_reward > self.max_reward_without_rescue:
                warnings_list.append(
                    f"High episode reward ({total_reward:.2f}) with zero rescues - "
                    f"potential exploitation"
                )
                is_valid = False
        else:
            reward_per_rescue = total_reward / rescued_count
            if reward_per_rescue > 200.0:  # Arbitrary threshold
                warnings_list.append(
                    f"Very high reward per rescue ({reward_per_rescue:.2f}) - "
                    f"check reward structure"
                )
        
        # Validate reward components
        if reward_components:
            rescue_total = reward_components.get('rescue', 0.0)
            other_total = sum(
                v for k, v in reward_components.items() 
                if k != 'rescue'
            )
            
            if rescue_total > 0 and other_total > 0:
                ratio = rescue_total / abs(other_total) if other_total != 0 else float('inf')
                if ratio < self.min_rescue_to_secondary_ratio:
                    warnings_list.append(
                        f"Episode: Rescue rewards ({rescue_total:.2f}) not dominant "
                        f"over other rewards ({other_total:.2f}), ratio: {ratio:.2f}"
                    )
                    is_valid = False
        
        return is_valid, warnings_list
    
    def get_statistics(self) -> Dict[str, float]:
        """Get validation statistics."""
        if len(self.episode_rewards) == 0:
            return {}
        
        episodes_with_rescues = sum(1 for r in self.episode_rescues if r > 0)
        episodes_without_rescues = len(self.episode_rescues) - episodes_with_rescues
        
        avg_reward_with_rescue = np.mean([
            r for r, res in zip(self.episode_rewards, self.episode_rescues) if res > 0
        ]) if episodes_with_rescues > 0 else 0.0
        
        avg_reward_without_rescue = np.mean([
            r for r, res in zip(self.episode_rewards, self.episode_rescues) if res == 0
        ]) if episodes_without_rescues > 0 else 0.0
        
        return {
            'total_episodes': len(self.episode_rewards),
            'episodes_with_rescues': episodes_with_rescues,
            'episodes_without_rescues': episodes_without_rescues,
            'avg_reward_with_rescue': avg_reward_with_rescue,
            'avg_reward_without_rescue': avg_reward_without_rescue,
            'avg_reward': np.mean(self.episode_rewards),
            'avg_rescued': np.mean(self.episode_rescues),
            'reward_per_rescue': (
                np.mean(self.episode_rewards) / max(np.mean(self.episode_rescues), 1.0)
            )
        }
    
    def reset(self):
        """Reset tracking statistics."""
        self.episode_rewards = []
        self.episode_rescues = []
        self.reward_components_history = []


def validate_reward_structure(
    reward_components: Dict[str, float],
    rescued: bool = False
) -> Tuple[bool, List[str]]:
    """
    Quick validation of reward structure.
    
    Args:
        reward_components: Dict of reward components
        rescued: Whether a rescue occurred
        
    Returns:
        (is_valid, warnings): Validation result and warnings
    """
    validator = RewardValidator()
    total_reward = sum(reward_components.values())
    return validator.validate_step_reward(total_reward, reward_components, rescued)

