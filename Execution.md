# Project Argus - Execution Guide

Complete guide for setting up, training, and evaluating the Project Argus multi-agent rescue system.

## Table of Contents
1. [Quick Setup](#quick-setup)
2. [Training](#training)
3. [Evaluation](#evaluation)
4. [Demos](#demos)
5. [Configuration](#configuration)
6. [Troubleshooting](#troubleshooting)

---

## Quick Setup

### Install Dependencies
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install requirements
pip install -r requirements.txt
```

### macOS: Unbuffered Output
For real-time training progress on macOS:
```bash
# Option 1: Use -u flag
python -u src/training/train_ppo.py

# Option 2: Set environment variable
export PYTHONUNBUFFERED=1
python src/training/train_ppo.py
```

### Verify Installation
```bash
python -c "import torch, numpy, gymnasium, pettingzoo, streamlit; print('✓ All dependencies installed')"
```

---

## Training

### Quick Training (All Models)

**Train all models with a single command:**
```bash
# Quick test (50 episodes each)
python train_all.py --quick

# Train all models with default episodes
python train_all.py --all

# Train specific models
python train_all.py --ppo --ema-ppo
python train_all.py --dqn-simple
python train_all.py --dqn-energy

# Custom episodes
python train_all.py --all --episodes 2000
```

**Options:**
- `--all`: Train all models
- `--ppo`: Train PPO agent
- `--ema-ppo`: Train EMA-PPO agent
- `--dqn-simple`: Train all DQN variants on simple environment
- `--dqn-energy`: Train all DQN variants on energy environment
- `--episodes N`: Override default episodes for all models
- `--quick`: Quick test mode (50 episodes each)

---

### PPO Training

**Basic Training:**
```bash
python src/training/train_ppo.py
```

**Parameters** (edit `src/training/train_ppo.py`):
- `num_episodes`: 1000 (default), 2000+ (recommended for better performance)
- `max_steps`: 100 (optimal)
- `save_freq`: 100

**Expected Performance** (with optimal training):
- ~10-40% success rate, 1.0-1.5 avg rescued
- **Note**: PPO may need 2000+ episodes to reach 30%+ success rate

---

### EMA-PPO Training

**Basic Training:**
```bash
python src/training/train_ema_ppo.py
```

**Parameters** (edit `src/training/train_ema_ppo.py`):
- `num_episodes`: 1000 (default), 2000+ (recommended)
- `max_steps`: 100
- `batch_size`: 4 (default), 4-8 (optimal)
- `num_agents`: 3 (default)

**Expected Performance** (with optimal training):
- ~30-50% success rate, 1.4-1.8 avg rescued (harder environment with coordination)
- **Note**: EMA-PPO requires 2000+ episodes for good performance. With insufficient training, it may perform worse than random.

---

### DQN Training

**Vanilla DQN:**
```bash
python src/training/train_dqn.py --env simple --variant dqn --episodes 1500 --agents 1
```

**Double DQN:**
```bash
python src/training/train_dqn.py --env simple --variant double_dqn --episodes 1500 --agents 1
```

**Dueling DQN:**
```bash
python src/training/train_dqn.py --env simple --variant dueling_dqn --episodes 1500 --agents 1
```

**Multi-Agent DQN:**
```bash
# Train with multiple agents (e.g., 3 agents)
python src/training/train_dqn.py --env simple --variant dqn --episodes 1500 --agents 3

# Energy environment with 3 agents
python src/training/train_dqn.py --env energy --variant dqn --episodes 1000 --agents 3
```

**Command-Line Arguments:**
- `--env`: `simple` or `energy` (default: `simple`)
- `--variant`: `dqn`, `double_dqn`, or `dueling_dqn` (default: `dqn`)
- `--episodes`: Number of episodes (default: 1000, recommended: 2000+ for optimal performance)
- `--agents`: Number of agents (default: auto, 1 for simple, 3 for energy)

**Multi-Agent Features:**
- All agents train simultaneously
- Per-agent metrics tracked:
  - Rewards, Q-values, losses, epsilon
  - Rescued count, episode lengths, success rate
  - Energy consumption & battery usage (energy env)
- Progress output shows per-agent summaries every 10 episodes
- Each agent saves its own model: `{variant}_{env_type}_{agent_id}_final.pt`

**Expected Performance** (with optimal training, 2000+ episodes):

| Variant | Environment | Success % | Avg Rescued | Notes |
|---------|-------------|-----------|-------------|-------|
| **DQN** | Simple | 80-85% | 2.0-2.2 | **Best on simple env** |
| **Double DQN** | Simple | 45-55% | 1.5-1.7 | More stable, may need more training |
| **Dueling DQN** | Simple | 35-40% | 1.4-1.6 | Better value estimation, may need tuning |
| **DQN** | Energy | 45-55% | 1.2-1.4 | Multi-agent coordination |
| **Double DQN** | Energy | 40-50% | 1.2-1.4 | More stable |
| **Dueling DQN** | Energy | 65-75% | 1.7-1.9 | **Best on energy env** |

**Key Insights:**
- **DQN (vanilla)** performs best on simple environment (83% success rate)
- **Dueling DQN** performs best on energy environment (70% success rate)
- Energy environment is harder due to battery constraints and coordination requirements
- All variants benefit from 2000+ episodes for optimal performance

**Quick Test:**
```bash
python src/training/train_dqn.py --env simple --variant dqn --episodes 50 --agents 1
```

---

### Training Summary

| Model | Episodes | Max Steps | Multi-Agent | Notes |
|-------|----------|-----------|-------------|-------|
| **PPO** | 2000+ | 100 | No | Single agent baseline, needs extensive training |
| **EMA-PPO** | 2000+ | 100 | Yes (3) | Energy-aware, multi-agent, requires 2000+ episodes |
| **DQN** | 2000+ | 100 | Yes (1-N) | Best performer on simple env (83% success) |
| **Double DQN** | 2000+ | 100 | Yes (1-N) | More stable, may need more episodes |
| **Dueling DQN** | 2000+ | 100 | Yes (1-N) | **Best on energy env** (70% success) |

---

## Evaluation

### Comprehensive Model Comparison
```bash
python experiments/compare_models.py
```

Evaluates all trained models:
- Random Agent (baseline)
- PPO (Engineered Obs) - Simple environment
- DQN variants (Simple Env) - Vanilla, Double, Dueling
- DQN variants (Energy Env) - Vanilla, Double, Dueling with multi-agent coordination
- EMA-PPO (Enhanced + Energy) - Multi-agent with coordination and charging

Results include:
- Basic metrics: Avg Rescued, Avg Reward, Success %, Partial %, Avg Length
- Energy metrics: Energy Efficiency, Battery Utilization, Coordination Rate, Charging Events

Results saved to `experiments/comparison_results.csv`

### Check Trained Models
```bash
# List all models
ls -lh models/*.pt

# By type
ls -lh models/ppo_*.pt
ls -lh models/ema_ppo_*.pt
ls -lh models/dqn_*.pt
ls -lh models/double_dqn_*.pt
ls -lh models/dueling_dqn_*.pt

# By environment
ls -lh models/*_simple_*.pt
ls -lh models/*_energy_*.pt
```

---

## Demos

### Streamlit Demo (Interactive Web Interface)
```bash
streamlit run demo/streamlit_demo.py
```

Features:
- All agent types (Random, Heuristic, PPO, EMA-PPO, DQN variants)
- Both environment types (Simple, Energy)
- Real-time visualization
- Configurable grid size and number of agents

### Command-Line Demos
```bash
# Simple demo (random agent)
python demo/demo.py

# PPO demo (trained agent)
python demo/demo_ppo.py
```

---

## Configuration

### Grid Size
Grid size is centralized in `config.py`:
```python
GRID_SIZE = 15  # 15x15 grid (default)
```

To change grid size, edit `config.py`. All environments and training scripts will use the new size automatically.

### Model File Naming

**PPO:**
- `models/ppo_agent_ep{episode}.pt` - Checkpoints
- `models/ppo_agent_final.pt` - Final model

**EMA-PPO:**
- `models/ema_ppo_{agent_id}_ep{episode}.pt` - Checkpoints
- `models/ema_ppo_{agent_id}_final.pt` - Final models (one per agent)

**DQN:**
- `models/{variant}_{env_type}_{agent_id}_ep{episode}.pt` - Checkpoints
- `models/{variant}_{env_type}_{agent_id}_final.pt` - Final models (one per agent)

Examples:
- `dqn_simple_drone_0_final.pt` - Vanilla DQN, simple env, agent 0
- `double_dqn_energy_drone_2_final.pt` - Double DQN, energy env, agent 2

---

## Troubleshooting

### Model Dimension Mismatch
**Error**: `RuntimeError: size mismatch for network.0.weight`

**Solution**: Load models trained on the same environment:
- Simple env: `*_simple_*.pt` (4D observations)
- Energy env: `*_energy_*.pt` (~51D observations for 3 agents)

### Missing Models Warning
**Warning**: `⚠️ No trained model found`

**Solution**: Train the missing models using training commands above.

### Torch Warnings
**Warning**: `torch.classes raised: Tried to instantiate class '__path__._path'`

**Solution**: These warnings are harmless and are automatically suppressed in DQN training. They don't affect functionality.

### CUDA/GPU Issues
```bash
# Check CUDA availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

Models automatically use CPU if CUDA is unavailable.

---

## Cleanup

### Remove Generated Files
```bash
# Clean everything (with confirmation)
python cleanup.py --all

# Clean everything (no confirmation)
python cleanup.py --all --yes

# Clean specific types
python cleanup.py --models      # Remove all .pt files
python cleanup.py --plots        # Remove training plots
python cleanup.py --cache         # Remove __pycache__
python cleanup.py --experiments  # Remove CSV files
python cleanup.py --latex         # Remove LaTeX build files
```

### What Gets Cleaned
- **Models**: `models/*.pt`
- **Plots**: `results/*.png` and root `*.png`
- **Cache**: `__pycache__/` and `*.pyc`
- **Experiments**: `experiments/*.csv`
- **LaTeX**: `paper/*.aux`, `*.log`, etc.

---

## Quick Start Pipeline

### Complete Training Pipeline
```bash
# 1. Train PPO (baseline)
python src/training/train_ppo.py

# 2. Train EMA-PPO
python src/training/train_ema_ppo.py

# 3. Train DQN variants on simple environment
python src/training/train_dqn.py --env simple --variant dqn --episodes 2000 --agents 1
python src/training/train_dqn.py --env simple --variant double_dqn --episodes 2000 --agents 1
python src/training/train_dqn.py --env simple --variant dueling_dqn --episodes 2000 --agents 1

# 4. Train DQN variants on energy environment (multi-agent coordination)
python src/training/train_dqn.py --env energy --variant dqn --episodes 1500 --agents 3
python src/training/train_dqn.py --env energy --variant double_dqn --episodes 1500 --agents 3
python src/training/train_dqn.py --env energy --variant dueling_dqn --episodes 1500 --agents 3

# 5. Run comparison
python experiments/compare_models.py
```

### Minimal Test Run
```bash
# Quick test (50 episodes each)
python src/training/train_ppo.py  # Edit num_episodes=50 first
python src/training/train_dqn.py --env simple --variant dqn --episodes 50 --agents 1
python experiments/compare_models.py
```

---

## Notes

- **Training Time**: ~10-30 minutes per 1000 episodes (hardware dependent)
- **Model Storage**: `models/` directory (git-ignored)
- **Results**: Training plots in `results/` directory (git-ignored)
- **Comparison Results**: `experiments/comparison_results.csv`
- **Grid Size**: Configurable in `config.py` (default: 15x15)

### Performance Notes

Based on comparison results:
- **DQN (Simple)**: Achieves 83% success rate with 2000+ episodes
- **Dueling DQN (Energy)**: Achieves 70% success rate, best on energy environment
- **EMA-PPO**: Requires 2000+ episodes; insufficient training may result in worse-than-random performance
- **PPO**: Baseline model, typically achieves 10-40% success rate with 2000+ episodes

**Important**: Models trained with <1000 episodes may perform worse than random. Always train with 2000+ episodes for production use.

---

## Additional Resources

- `README.md` - Project overview
- `ANALYSIS_METHODOLOGY.md` - Detailed metrics and analysis methodology
- `paper/main.tex` - Detailed methodology (on hold)
