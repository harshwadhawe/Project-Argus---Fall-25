# Reward Design Framework

## Overview

This document establishes principles and guidelines for designing reward functions across all environments in Project Argus to prevent reward exploitation and ensure alignment with mission objectives.

## Core Principles

### 1. **Primary Objective Dominance**
- **Rescue rewards must dominate**: The reward for completing the primary objective (rescuing survivors) should be at least 10x larger than any other reward component
- **Formula**: `rescue_reward >= 10 * max(other_reward_components)`
- **Example**: If distance reward is +0.3, rescue reward should be at least +3.0 (preferably +20.0+)

### 2. **Reward Scaling and Normalization**
- All environments should have similar reward scales for comparable behaviors
- Use a **reward scale factor** to normalize rewards across environments
- **Target scale**: Primary rewards in range [10.0, 50.0], secondary rewards in range [0.1, 1.0]

### 3. **Reward Component Validation**
- Track reward components separately during training
- Validate that reward accumulation aligns with actual progress
- **Validation rule**: If `total_reward > 100` but `rescued_count == 0`, flag as potential exploitation

### 4. **Sparse vs Dense Rewards Balance**
- **Sparse rewards** (rescue): Large, infrequent, directly tied to objective
- **Dense rewards** (distance, coordination): Small, frequent, guide behavior
- **Ratio**: Sparse rewards should be 20-50x larger than dense rewards

### 5. **Reward Clipping and Bounds**
- All reward components should be bounded to prevent accumulation
- Use `np.clip(reward, min_val, max_val)` for all components
- **Recommended bounds**: 
  - Distance rewards: [-1.0, 1.0]
  - Coordination bonuses: [0.0, 1.0]
  - Time penalties: [-1.0, 0.0]

## Reward Structure Template

```python
def calculate_reward(self, agent, action, previous_state, current_state):
    """
    Calculate reward following the framework principles.
    
    Returns:
        reward: Total reward (should be in range [-10, 100] for normal episodes)
        reward_components: Dict of individual components for monitoring
    """
    reward = 0.0
    components = {}
    
    # 1. PRIMARY OBJECTIVE (Sparse, Large)
    if rescued_this_step:
        components['rescue'] = RESCUE_REWARD  # 20.0 - 50.0
        reward += components['rescue']
    
    # 2. PROGRESS REWARDS (Dense, Small)
    if distance_decreased:
        components['distance'] = np.clip(
            distance_reduction * DISTANCE_MULTIPLIER, 
            -1.0, 1.0
        )  # 0.1 - 0.3 multiplier
        reward += components['distance']
    
    # 3. COORDINATION BONUSES (Dense, Small)
    if following_assignment:
        components['coordination'] = np.clip(COORDINATION_BONUS, 0.0, 1.0)  # 0.1 - 0.5
        reward += components['coordination']
    
    # 4. PENALTIES (Bounded)
    if hovering:
        components['hovering_penalty'] = np.clip(HOVERING_PENALTY, -10.0, 0.0)
        reward += components['hovering_penalty']
    
    if time_penalty:
        components['time_penalty'] = np.clip(TIME_PENALTY, -1.0, 0.0)
        reward += components['time_penalty']
    
    # 5. VALIDATION
    if reward > 100 and not rescued_this_step:
        # Flag potential exploitation
        warnings.warn(f"High reward ({reward:.2f}) without rescue - potential exploitation")
    
    return reward, components
```

## Environment-Specific Guidelines

### Simple Environment
- **Rescue reward**: 10.0 - 20.0
- **Distance reward**: 0.1 per step closer
- **Time penalty**: -0.01 per step
- **Expected episode reward**: 10.0 - 30.0 (with 2-3 rescues)

### Coordinated Environment
- **Rescue reward (assigned)**: 20.0 - 50.0
- **Rescue reward (unassigned)**: 15.0 - 30.0
- **Distance reward**: 0.1 - 0.2 per step closer (REDUCE from 0.3)
- **Coordination bonus**: 0.1 - 0.2 (REDUCE from 0.2)
- **Move-away reward**: REMOVE or reduce to 0.01
- **Time penalty**: -0.1 - -0.5 (when near survivors)
- **Expected episode reward**: 30.0 - 100.0 (with 2-3 rescues)

### Energy Environment
- **Discovery reward**: 25.0 - 50.0
- **Reporting reward**: 15.0 - 30.0
- **Distance reward**: 0.1 - 0.15 per step closer
- **Energy efficiency bonus**: 0.1 - 0.5
- **Expected episode reward**: 50.0 - 150.0 (with discoveries and reporting)

### Landscape Environment
- **Discovery reward**: 15.0 - 30.0
- **Reporting reward**: 10.0 - 20.0
- **Distance reward**: 0.3 - 0.5 per step closer
- **Expected episode reward**: 30.0 - 80.0 (with discoveries)

## Reward Monitoring and Validation

### During Training
1. **Track reward components separately**
2. **Calculate reward-to-rescue ratio**: `total_reward / (rescued_count + 1)`
3. **Flag anomalies**: If ratio > 50 without rescues, investigate
4. **Monitor reward trends**: Rewards should increase with performance

### During Evaluation
1. **Validate reward alignment**: High rewards should correlate with high rescue counts
2. **Check for exploitation**: If rewards > 100 but rescues = 0, flag issue
3. **Compare across environments**: Similar behaviors should have similar rewards

## Implementation Checklist

When creating or modifying an environment:

- [ ] Primary objective reward is 10x larger than other components
- [ ] All reward components are bounded/clipped
- [ ] Reward components are tracked separately
- [ ] Expected episode reward range is documented
- [ ] Reward-to-rescue ratio is validated
- [ ] Rewards are normalized to similar scales across environments
- [ ] Dense rewards are 20-50x smaller than sparse rewards
- [ ] No reward accumulation without progress

## Anti-Exploitation Measures

1. **Reward Caps**: Limit total reward per step (e.g., max 10.0 per step without rescue)
2. **Progress Validation**: Only give distance rewards when actual progress is made
3. **Rescue Requirement**: Require at least one rescue to get positive episode reward
4. **Component Tracking**: Log all reward components to detect exploitation patterns

## Migration Guide

To fix existing environments:

1. **Identify reward components** and their magnitudes
2. **Scale primary rewards** to be 10x larger than secondary
3. **Reduce dense rewards** (distance, coordination) by 50-70%
4. **Add bounds/clipping** to all components
5. **Add reward component tracking**
6. **Validate** with test episodes
7. **Retrain** models with new reward structure

