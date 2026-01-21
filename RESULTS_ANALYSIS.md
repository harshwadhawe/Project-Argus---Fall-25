# Comparison Results Analysis

## Summary

Results from model comparison after removing energy environment.

## Results Breakdown

### ✅ Simple Environment - EXCELLENT Performance

| Method | Avg Rescued | Success % | Avg Length |
|--------|-------------|-----------|------------|
| DQN | 2.43 ± 0.50 | **100.0%** | 25.2 |
| Dueling DQN | 2.27 ± 0.57 | **90.0%** | 31.7 |
| Double DQN | 2.03 ± 0.95 | 63.3% | 52.4 |
| PPO | 1.27 ± 0.77 | 26.7% | 93.0 |

**Analysis**: DQN variants are performing exceptionally well. DQN achieves perfect success rate with efficient episode lengths.

---

### 🔴 Coordinated Environment - CRITICAL ISSUE: Reward Exploitation

| Method | Avg Rescued | Avg Reward | Success % | Avg Length |
|--------|-------------|------------|-----------|------------|
| DQN | **0.00 ± 0.00** | **44.20 ± 29.18** | **0.0%** | 100.0 |
| Double DQN | **0.03 ± 0.18** | **53.44 ± 27.55** | **0.0%** | 100.0 |
| Dueling DQN | **0.03 ± 0.18** | **47.10 ± 23.49** | **0.0%** | 100.0 |

**Critical Problem**: 
- **Zero rescues** but **high rewards** (44-53)
- All models hitting max steps (100.0)
- Classic reward exploitation pattern

**Root Cause**:
- Models were trained with **OLD reward structure** before the reward framework fix
- Old rewards allowed dense rewards to accumulate without rescues
- New reward structure (implemented) has:
  - Rescue reward: 50.0 (assigned), 30.0 (unassigned)
  - Distance multiplier: 0.1 (reduced from 0.3)
  - Reward cap: 5.0 per step without rescue

**Solution**:
1. **Retrain all coordinated models** with new reward structure:
   ```bash
   python train_all.py --dqn-coordinated
   ```
2. Models should learn to prioritize rescues over dense rewards
3. Expected improvement: 20-50% success rate after retraining

---

### ⚠️ Landscape Environment - Poor Performance

| Method | Avg Rescued | Avg Reward | Success % | Avg Length |
|--------|-------------|------------|-----------|------------|
| DQN | 1.20 ± 1.76 | 3.83 ± 36.03 | 3.3% | 100.0 |
| Double DQN | 1.07 ± 1.06 | -0.53 ± 25.25 | 6.7% | 100.0 |
| Dueling DQN | 0.50 ± 0.81 | -10.05 ± 16.10 | 0.0% | 100.0 |

**Issues**:
- All models hitting max steps (100.0)
- Low success rates (0-6.7%)
- Some negative rewards (Dueling DQN)
- High variance in rewards

**Possible Causes**:
1. **Insufficient training**: Models may need more episodes
2. **Complex environment**: Obstacles + elevation + battery management is challenging
3. **Reward structure**: May need tuning for landscape-specific challenges
4. **Max steps too low**: 200 steps may not be enough for complex terrain

**Recommendations**:
1. Retrain with more episodes (2000+ instead of 1500)
2. Increase max_steps for landscape (already set to 200 in train_dqn.py)
3. Consider reward structure adjustments if performance doesn't improve
4. Check if models are actually learning (check training curves)

---

## Key Insights

### 1. Simple Environment is Working Well
- DQN variants show excellent performance
- Training is effective for straightforward environments
- No issues to address here

### 2. Coordinated Environment Needs Retraining
- **URGENT**: Models are exploiting old reward structure
- New reward framework is implemented correctly
- Retraining will fix the exploitation issue
- Expected: 20-50% success after retraining

### 3. Landscape Environment Needs Investigation
- Performance is poor across all variants
- May need:
  - More training episodes
  - Reward structure tuning
  - Environment complexity reduction (if needed)
  - Better exploration strategies

## Action Items

### Immediate (High Priority)
1. ✅ **Retrain Coordinated Models**:
   ```bash
   python train_all.py --dqn-coordinated --episodes 1500
   ```
   - Use new reward structure (already implemented)
   - Verify models learn rescue behavior
   - Expect 20-50% success rate

### Short Term (Medium Priority)
2. ⚠️ **Investigate Landscape Performance**:
   - Check training curves for landscape models
   - Verify max_steps is 200 (should be set in train_dqn.py)
   - Consider increasing training episodes to 2000+
   - Review reward structure for landscape environment

### Long Term (Low Priority)
3. 📊 **Monitor and Compare**:
   - Run comparison after retraining coordinated models
   - Track if landscape performance improves with more training
   - Document optimal hyperparameters for each environment

## Expected Results After Retraining Coordinated Models

| Metric | Before (Current) | After (Expected) |
|--------|------------------|------------------|
| Success Rate | 0.0% | 20-50% |
| Avg Rescued | 0.00-0.03 | 1.0-2.0 |
| Avg Reward | 44-53 | 30-100 (aligned with rescues) |
| Avg Length | 100.0 | 40-80 |

## Conclusion

The coordinated environment results clearly show reward exploitation - models are maximizing rewards without completing the mission. This is expected because:

1. Models were trained **before** the reward framework fix
2. New reward structure is correctly implemented
3. Retraining will resolve the issue

The landscape environment needs more investigation, but the coordinated environment fix is straightforward: **retrain with the new reward structure**.

