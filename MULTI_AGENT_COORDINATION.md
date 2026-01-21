# Multi-Agent Coordination Enhancements

This document describes the enhanced multi-agent coordination features in Project Argus.

## Overview

The energy-aware rescue environment now includes sophisticated multi-agent coordination mechanisms that enable agents to work together efficiently, share survivor assignments, and strategically manage battery charging.

## Key Features

### 1. Intelligent Survivor Assignment

The environment automatically assigns survivors to agents using a balanced strategy that considers:

- **Distance**: Closer agents are preferred
- **Workload**: Agents with fewer assignments are preferred (load balancing)
- **Battery Level**: Agents with sufficient battery are preferred
- **Charging Status**: Agents currently charging are not assigned new survivors
- **Low Battery**: Agents with very low battery (<30%) are penalized

**Assignment Algorithm:**
```python
score = 0.4 * distance_score + 
        0.2 * workload_score + 
        0.2 * battery_score + 
        charging_penalty + 
        low_battery_penalty
```

Survivors are assigned to agents with the lowest scores (best assignments).

### 2. Charging Pad at (0,0)

The charging pad is located at position (0,0) and provides:

- **Battery Recharging**: 10% SOC increase per step when agent is on the pad
- **No Energy Consumption**: Agents consume no energy while charging
- **Strategic Rewards**: 
  - High reward (up to 1.0) when battery < 30%
  - Moderate reward (up to 0.5) when battery < 50%
  - Small reward (0.1) when battery < 80%
  - Bonus (0.2) for charging when no assigned survivors nearby (good timing)

### 3. Enhanced Coordination Rewards

Agents receive rewards for:

- **Following Assignments**: 
  - Base bonus (0.1 × number of assignments)
  - Progress bonus when moving towards assigned survivors (only when distance decreases)
  - Extra reward (5.0) when rescuing an assigned survivor (vs 10.0 base)
  
- **Team Coordination**:
  - Bonus when other agents also have assignments (team working together)
  - Higher distance rewards (0.15) for assigned survivors vs general (0.1)

### 4. Anti-Hovering Mechanisms

To prevent agents from hovering near survivors without completing rescues, the environment includes several mechanisms:

- **Proximity Penalties**:
  - **Distance 0**: Escalating penalty for hovering at the same position as an unrescued survivor
    - First step: -0.5
    - Second step: -1.0
    - Third+ steps: -2.0
  - **Distance 1**: Penalty after hovering for 2+ consecutive steps
    - Step 2: -0.2
    - Step 3+: -0.4

- **Rescue Opportunity Bonus**:
  - +0.5 bonus when agent reaches distance 0 from a survivor (encourages completing the rescue)

- **Progress Bonus Modification**:
  - Progress bonus (0.2 × distance improvement) only applies when actively moving closer to assigned survivors
  - Removed static proximity rewards that encouraged hovering

- **Increased Time Penalty**:
  - Normal time penalty: -0.005 per step
  - When within distance 1-2 of unrescued survivors: -0.05 per step (10x increase)
  - Discourages lingering near survivors without taking action

- **Hovering Counter Reset**:
  - Hovering counter resets to 0 after successful rescue
  - Hovering counter resets when agent moves away from survivors
  - Prevents penalties from accumulating incorrectly

These mechanisms ensure agents are incentivized to complete rescues quickly rather than hovering near survivors.

### 5. Observation Space

Each agent receives a rich observation including:

1. **Own State** (3D): Position (normalized), battery SOC
2. **Charging Pad** (2D): Relative position to charging pad
3. **All Survivors** (max_survivors × 2D): Relative positions of all unrescued survivors
4. **Survivor Assignments** (max_survivors × 1D): Which survivors this agent is assigned to
5. **Other Agents** ((num_agents-1) × 2D): Relative positions of other agents
6. **Other Agents' Assignments** ((num_agents-1) × max_survivors × 1D): Their assignments
7. **Energy Context** (3D): Energy cost, estimated energy to assigned survivor, battery warning
8. **Mission Progress** (2D): Rescue progress, total survivors

**Total Observation Dimension:**
```
3 + 2 + (max_survivors × 2) + max_survivors + ((num_agents-1) × 2) + 
((num_agents-1) × max_survivors) + 3 + 2
```

For 3 agents and 5 max survivors: **3 + 2 + 10 + 5 + 4 + 10 + 3 + 2 = 39D**

### 6. Dynamic Reassignment

Survivor assignments are recalculated:
- After each rescue (to redistribute remaining survivors)
- After each step (to adapt to changing conditions)

This ensures agents always have up-to-date assignments based on current positions and battery levels.

## Training Enhancements

### EMA-PPO Training

The training script now tracks and displays:

- **Coordination Rate**: Percentage of rescues that were assigned survivors
- **Average Assignments**: Average number of assignments per agent
- **Charging Events**: Number of times agents charged during training

Example output:
```
Episode 100 | Avg Reward: 45.2 | Avg Length: 78 | Rescued: 2.1
   Eff: 0.15 rescues/Wh | Batt: 0.35 | Coord: 0.85 | Assign: 1.2 | Charge: 12
```

### DQN Training

The training script displays:

- **Per-Agent Assignments**: Number of survivors assigned to each agent
- **Coordination Metrics**: Assignment distribution across agents

Example output:
```
   Per-agent assignments: drone_0: 1, drone_1: 1, drone_2: 0
```

## Usage

### Training Multi-Agent EMA-PPO

```bash
python src/training/train_ema_ppo.py
```

This trains 3 agents with full coordination support.

### Training Multi-Agent DQN

```bash
# Train DQN with 3 agents on energy environment
python src/training/train_dqn.py --env energy --variant dqn --episodes 1500 --agents 3
```

### Key Parameters

- **num_agents**: Number of agents (default: 3 for energy env)
- **max_survivors**: Maximum survivors to track (default: 5)
- **battery_capacity_wh**: Battery capacity (default: 300 Wh)
- **charging_rate**: SOC increase per step when charging (default: 0.1 = 10%)

## Expected Behavior

With proper training, agents should learn to:

1. **Coordinate**: Each agent focuses on their assigned survivors
2. **Balance Workload**: Workload is distributed evenly across agents
3. **Strategic Charging**: Agents charge when battery is low and no assignments nearby
4. **Avoid Conflicts**: Agents don't compete for the same survivors
5. **Team Efficiency**: Team works together to maximize rescue success

## Performance Metrics

Track these metrics to evaluate coordination:

- **Coordination Rate**: % of rescues that were assigned (target: >80%)
- **Assignment Balance**: Standard deviation of assignments (lower is better)
- **Charging Efficiency**: Charging events per episode (should be minimal but strategic)
- **Team Success Rate**: % of episodes where all survivors rescued (target: >40%)

## Technical Details

### Assignment Score Calculation

```python
# Distance component (normalized to 0-1)
dist_score = distance / (grid_size * 2)

# Workload component (0-1, lower is better)
workload_score = current_assignments / max_assignments

# Battery component (0-1, lower battery = higher score)
battery_score = 1.0 - soc

# Penalties
charging_penalty = 10.0 if charging else 0.0
low_battery_penalty = 5.0 if soc < 0.3 else 0.0

# Combined score
total_score = 0.4 * dist_score + 0.2 * workload_score + 0.2 * battery_score + 
              charging_penalty + low_battery_penalty
```

### Reward Structure

```python
# Base rescue reward
rescue_reward = 10.0

# Coordination bonus for assigned rescue
if survivor_idx in my_assignments:
    rescue_reward += 5.0

# Distance reward (higher for assigned survivors)
if assigned:
    distance_reward = (prev_dist - curr_dist) * 0.15
else:
    distance_reward = (prev_dist - curr_dist) * 0.1

# Coordination bonuses
coordination_bonus = 0.1 * len(my_assignments)
progress_bonus = 0.2 * (3 - dist_to_assigned) / 3  # if dist < 3
team_bonus = 0.05 * num_other_agents_with_assignments

# Charging rewards
if charging:
    if soc < 0.3:
        charging_reward = 1.0 * (0.3 - soc) / 0.3
    elif soc < 0.5:
        charging_reward = 0.5 * (0.5 - soc) / 0.2
    elif soc < 0.8:
        charging_reward = 0.1
    
    if min_assigned_dist > 5:
        charging_reward += 0.2  # Strategic timing bonus
```

## Future Enhancements

Potential improvements:

1. **Communication**: Direct agent-to-agent communication
2. **Negotiation**: Agents negotiate assignments
3. **Hierarchical**: Leader agent coordinates others
4. **Learning Assignments**: Agents learn optimal assignment strategies
5. **Multi-Charging Pads**: Multiple charging locations

## References

- See `env/energy_rescue.py` for implementation details
- See `src/training/train_ema_ppo.py` for training script
- See `src/training/train_dqn.py` for DQN training with coordination

