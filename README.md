# Project Argus 

*Optimizing drone efficiency for rescue operations through multi-agent reinforcement learning*

##  Project Overview

Project Argus aims to revolutionize emergency rescue operations by developing an intelligent multi-agent reinforcement learning system for drone swarm coordination. The project focuses on optimizing drone fleet efficiency during critical rescue missions, where time and resource management can mean the difference between life and death.

### Mission Statement

To create an advanced AI system that enables autonomous drone swarms to coordinate effectively during emergency rescue operations, maximizing search coverage, minimizing response time, and improving overall rescue success rates.

### Key Objectives

- **Autonomous Coordination**: Develop multi-agent RL algorithms for seamless drone collaboration
- **Optimal Resource Utilization**: Maximize battery life and search efficiency across the fleet
- **Real-time Adaptation**: Enable dynamic response to changing rescue scenarios and conditions
- **Scalable Solutions**: Support variable fleet sizes and diverse emergency situations
- **Performance Optimization**: Achieve superior rescue outcomes compared to traditional methods

##  Project Vision

In emergency situations such as natural disasters, missing person cases, or large-scale accidents, time is critical. Project Argus envisions a future where intelligent drone swarms can:

- Rapidly deploy and coordinate search patterns autonomously
- Adapt to environmental challenges and obstacles in real-time
- Communicate and share information efficiently across the fleet
- Optimize search coverage while managing energy constraints
- Provide actionable intelligence to human rescue teams

##  Technical Approach

This project leverages cutting-edge multi-agent reinforcement learning techniques to solve the complex coordination challenges inherent in drone-based rescue operations. The system simulates realistic rescue scenarios to train AI agents that can make intelligent decisions about:

- **Search Pattern Optimization**: Efficient navigation and survivor location
- **Resource Allocation**: Battery management and energy efficiency
- **Multi-Agent Coordination**: Intelligent survivor assignment and workload balancing
- **Strategic Charging**: Optimal use of charging pads for battery management
- **Dynamic Replanning**: Adaptation to changing rescue scenarios
- **Team Coordination**: Collaborative behavior for maximum rescue success

### Implemented Algorithms

- **PPO (Proximal Policy Optimization)**: Baseline policy-based algorithm
- **EMA-PPO (Enhanced Multi-Agent PPO)**: Energy-aware PPO with coordination features
- **DQN (Deep Q-Network)**: Value-based off-policy learning
- **Double DQN**: Reduces Q-value overestimation bias
- **Dueling DQN**: Separates value and advantage estimation

### Environments

- **SimpleRescueEnv**: Basic rescue environment (4D observations, single agent, 30x30 grid)
- **EnergyRescueEnv**: Energy-aware environment with:
  - Battery management and charging pad at center (15,15 for 30x30 grid)
  - Multi-agent coordination (3 agents)
  - Intelligent survivor assignment
  - ~51D observation space with coordination signals, obstacles, and elevation
  - 30x30 grid (configurable via `config.py`)

##  Current Status & Results

Project Argus has delivered:

- ✅ **Robust Multi-Agent RL Framework**: Multiple algorithms (PPO, EMA-PPO, DQN variants)
- ✅ **Comprehensive Simulation Environments**: Simple and energy-aware rescue environments
- ✅ **Performance Benchmarks**: 
  - DQN achieves 83% success rate on simple environment
  - Dueling DQN achieves 70% success rate on energy environment
  - Multi-agent coordination with intelligent survivor assignment
- ✅ **Energy Management**: Battery-aware agents with strategic charging
- ✅ **Coordination Features**: Survivor assignment, workload balancing, team coordination
- ✅ **Open-Source Implementation**: Full codebase with training, evaluation, and demo tools

### Key Features

- **Multi-Agent Coordination**: 3 agents work together with intelligent survivor assignment
- **Charging Pad**: Strategic battery recharging at location (0,0)
- **Energy Efficiency**: Physics-based energy calculations and battery management
- **Anti-Hovering Mechanisms**: Reward shaping to prevent agents from hovering near survivors without completing rescues
- **Comprehensive Evaluation**: Detailed metrics including coordination rate, charging events
- **Interactive Demo**: Streamlit web interface for visualization

##  Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Training
```bash
# Train all models
python train_all.py --all

# Train specific models
python train_all.py --ppo --ema-ppo
python train_all.py --dqn-simple
python train_all.py --dqn-energy
```

### Evaluation
```bash
# Compare all models
python experiments/compare_models.py
```

### Demo
```bash
# Interactive web interface
streamlit run demo/streamlit_demo.py
```

See `Execution.md` for detailed instructions.

##  Impact

This project demonstrates significant improvements in emergency response capabilities:

- ✅ **High Success Rates**: 70-83% success rate on rescue missions
- ✅ **Efficient Coordination**: Multi-agent teams coordinate effectively
- ✅ **Energy Management**: Strategic battery usage and charging
- ✅ **Scalable Solutions**: Supports variable fleet sizes and scenarios
- ✅ **Research Contributions**: Advances in MARL and autonomous systems

##  Documentation

- **Execution.md**: Complete guide for training, evaluation, and demos
- **ANALYSIS_METHODOLOGY.md**: Detailed metrics and analysis methodology
- **MULTI_AGENT_COORDINATION.md**: Multi-agent coordination features

---
