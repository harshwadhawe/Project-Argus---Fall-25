# Coordinated Environment Reward Improvements

## Problem Identified

Results showed **0% success rate** with **high rewards (44-53)** - classic reward exploitation:
- Models maximizing dense rewards without completing rescues
- Reward cap (5.0) was too high, allowing accumulation
- Dense rewards (distance, coordination) were still too large

## Improvements Made

### 1. Increased Primary Rewards (Rescue Dominance)
- **Rescue reward (assigned)**: 50.0 → **100.0** (2x increase)
- **Rescue reward (unassigned)**: 30.0 → **60.0** (2x increase)
- **Ratio**: Rescue reward is now 2000x larger than distance reward (100.0 / 0.05)

### 2. Reduced Dense Rewards (Prevent Accumulation)
- **Distance multiplier**: 0.1 → **0.05** (50% reduction)
- **Coordination bonus**: 0.1 → **0.05** (50% reduction)
- **Move-away reward**: 0.01 → **0.0** (removed - was exploitable)

### 3. Strengthened Penalties
- **Time penalty (base)**: -0.01 → **-0.02** (2x increase)
- **Time penalty (near)**: -0.3 → **-0.5** (67% increase)
- **Hovering penalty (dist 0)**: [-2.0, -5.0, -10.0] → **[-5.0, -10.0, -20.0]**
- **Hovering penalty (dist 1)**: [-2.0, -5.0, -10.0] → **[-3.0, -7.0, -15.0]**

### 4. Aggressive Reward Cap
- **Max reward per step (no rescue)**: 5.0 → **1.0** (80% reduction)
- **Maximum possible reward over 100 steps**: 500 → **100** (without rescue)
- With penalties, likely **negative or near-zero**

### 5. New Anti-Exploitation Mechanism
- **No-rescue penalty**: -0.1 per step after 20 steps without rescue
- Prevents agents from accumulating rewards indefinitely
- Escalates over time to force action

### 6. Exploration Penalties (NEW)
- **Revisit penalty**: -0.2 for returning to immediately previous cell
- **Idle penalty**: -0.3 for staying idle (position doesn't change)
- **Recent visit penalty**: -0.1 for revisiting any of last 3 positions
- **Memory**: Tracks last 3 positions per agent to prevent short loops
- **Reset on rescue**: Recent positions cleared after rescue (allows fresh exploration)
- **Benefits**: 
  - Forces agents to explore new routes
  - Prevents getting stuck in loops
  - **Prevents staying idle at same location** (total -0.5 penalty)
  - Encourages efficient pathfinding
  - Reduces repetitive back-and-forth movement
  - Handles boundary cases (hitting walls and staying idle)

## Expected Impact

### Before (Old Rewards)
- Max reward per step: 5.0
- Over 100 steps: ~500 max
- Result: 0% success, 44-53 reward

### After (New Rewards)
- Max reward per step: 1.0
- Over 100 steps: ~100 max (with penalties: negative)
- Expected: 20-50% success, rewards aligned with rescues

### Reward Analysis

**Without Rescue (per step)**:
- Distance reward: ~0.05 (if moving closer)
- Coordination bonus: ~0.05 (if following assignment)
- Time penalty: -0.02 (base)
- Time penalty (near): -0.5 (if near survivors)
- **Max per step**: 1.0 (capped)
- **Typical per step**: -0.4 to +0.1 (with penalties)

**With Rescue**:
- Rescue reward: 100.0 (assigned) or 60.0 (unassigned)
- **Dominates all other rewards**

## Implementation Details

### Files Modified
1. `config/reward_constants.py` - Updated all coordinated reward constants + exploration penalties
2. `env/coordinated_rescue.py` - Added no-rescue penalty tracking + position-based exploration penalties

### Key Changes in Code
- Added `steps_since_rescue` tracking per agent
- Applied escalating penalty after 20 steps without rescue
- Removed move-away reward (was exploitable)
- Strengthened all penalties
- Added `previous_positions` tracking per agent (for immediate revisit detection)
- Added `recent_positions` tracking per agent (for loop detection, last 3 positions)
- Applied revisit penalty when returning to previous cell
- Applied recent visit penalty when revisiting any of last 3 positions
- Clear recent positions after rescue to allow fresh exploration

## Next Steps

1. **Retrain Coordinated Models**:
   ```bash
   python train_all.py --dqn-coordinated --episodes 1500
   ```

2. **Expected Results After Retraining**:
   - Success rate: 20-50% (up from 0%)
   - Avg rescued: 1.0-2.0 (up from 0.00-0.03)
   - Avg reward: 30-150 (aligned with rescues, down from 44-53)
   - Avg length: 40-80 (down from 100.0)

3. **Monitor Training**:
   - Check if reward validator detects exploitation
   - Verify models learn rescue behavior
   - Ensure rewards correlate with rescues

## Validation

The new reward structure ensures:
- ✅ Rescue rewards dominate (100.0 vs 0.05 = 2000:1 ratio)
- ✅ Dense rewards are minimal (0.05 max per step)
- ✅ Reward cap prevents accumulation (1.0 max per step)
- ✅ Penalties outweigh rewards when not rescuing
- ✅ Escalating penalties force action

This should eliminate reward exploitation and force models to learn actual rescue behavior.

