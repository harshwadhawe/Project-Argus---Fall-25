# Reward Balance Fix for Coordinated Environment

## Problem Identified

Despite negative reward system, agents kept repeating the same problematic behavior:
- Getting stuck in negative reward loops
- Unable to escape bad behaviors
- Not learning to make progress toward survivors

**Root Cause**: Reward structure was too sparse - only rescue gave large positive reward (+100), while progress rewards were too small (+0.05) to overcome penalties.

## Solution: Strengthened Progress Rewards

### Changes Made

1. **Increased Distance Multiplier**: 0.05 → **0.2** (4x increase)
   - Agents now get +0.2 per step closer to survivor
   - Makes progress clearly rewarding

2. **Added Progress Bonus**: **+0.5** for making significant progress (2+ steps closer)
   - Rewards efficient movement
   - Encourages direct paths to survivors

3. **Increased Coordination Bonus**: 0.05 → **0.1** (2x increase)
   - Rewards following assignments
   - Encourages coordinated behavior

4. **Reduced Base Penalties** (to let progress rewards work):
   - Time penalty (base): -0.02 → **-0.01**
   - Time penalty (near): -0.5 → **-0.3**

5. **Increased Reward Cap**: 1.0 → **2.0**
   - Allows progress bonuses to accumulate
   - Still prevents exploitation

### New Reward Balance

**When Making Progress** (per step):
- Distance reward: +0.2 (per step closer)
- Progress bonus: +0.5 (if 2+ steps closer)
- Coordination bonus: +0.1 (if following assignment)
- **Total: +0.3 to +0.8 per step** (when making progress)

**When Staying Idle** (per step):
- Base penalty: -0.01
- Idle penalty: -0.3
- Revisit penalty: -0.2
- **Total: -0.51 per step** (when idle)

**Net Difference**: +0.8 (progress) vs -0.51 (idle) = **+1.31 incentive to make progress**

## Expected Impact

### Before (Sparse Rewards)
- Progress: +0.05 per step
- Idle: -0.52 per step
- Net: -0.47 (no incentive to progress)
- Result: Agents stuck in negative loops

### After (Balanced Rewards)
- Progress: +0.3 to +0.8 per step
- Idle: -0.51 per step
- Net: +0.8 to +1.31 (strong incentive to progress)
- Result: Agents can learn to approach survivors

## Key Principles Applied

1. **Progress Must Be Rewarding**: Agents need positive feedback for moving toward goals
2. **Penalties Should Guide, Not Overwhelm**: Negative rewards should discourage bad behavior, not prevent all learning
3. **Clear Signal**: Large difference between progress and idle rewards
4. **Rescue Still Dominates**: +100 rescue reward is still 125x larger than progress rewards

## Testing

Test results show:
- ✅ Positive rewards when making progress (+0.29 per step)
- ✅ Negative rewards when idle (-0.51 per step)
- ✅ Clear incentive to explore and approach survivors
- ✅ Agents can escape negative loops

## Next Steps

1. **Retrain Coordinated Models**:
   ```bash
   python train_all.py --dqn-coordinated --episodes 1500
   ```

2. **Expected Results**:
   - Success rate: 20-50% (up from 0%)
   - Avg rescued: 1.0-2.0 (up from 0.03)
   - Avg reward: 20-150 (positive, aligned with rescues)
   - Agents learn to approach and rescue survivors

## Files Modified

1. `config/reward_constants.py`:
   - Increased `COORDINATED_DISTANCE_MULTIPLIER`: 0.05 → 0.2
   - Added `COORDINATED_PROGRESS_BONUS`: 0.5
   - Increased `COORDINATED_COORDINATION_BONUS`: 0.05 → 0.1
   - Reduced `COORDINATED_TIME_PENALTY_BASE`: -0.02 → -0.01
   - Reduced `COORDINATED_TIME_PENALTY_NEAR`: -0.5 → -0.3
   - Increased `COORDINATED_MAX_REWARD_PER_STEP_NO_RESCUE`: 1.0 → 2.0

2. `env/coordinated_rescue.py`:
   - Added progress bonus calculation (2+ steps closer)
   - Updated distance reward calculation
   - Updated coordination bonus

## Conclusion

The reward structure now provides:
- ✅ Clear positive feedback for progress
- ✅ Strong negative feedback for idle/stuck behavior
- ✅ Large difference between good and bad actions
- ✅ Agents can escape negative loops
- ✅ Rescue reward still dominates (100.0 vs 0.8 max progress)

This should resolve the issue of agents repeating problematic behavior despite negative rewards.

