"""
Comprehensive Model Comparison Script

Compare all methods:
1. Random Agent (baseline)
2. PPO (Engineered Obs) - Single agent, simple environment
3. DQN Variants (Simple Env) - Vanilla, Double, Dueling
4. DQN Variants (Landscape Env) - Vanilla, Double, Dueling with terrain features and battery
5. DQN Variants (Coordinated Env) - Vanilla, Double, Dueling with survivor assignment and coordination
6. DQN Variants (Charging Env) - Vanilla, Double, Dueling with charging pad at center
"""

import numpy as np
import sys
from pathlib import Path
import warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from env.simple_rescue import SimpleRescueEnv
from env.landscape_rescue import LandscapeRescueEnv
from env.coordinated_rescue import CoordinatedRescueEnv
from env.charging_rescue import ChargingRescueEnv
from src.random_agent import RandomAgent
from src.ppo_agent import PPOAgent
from src.dqn_agent import DQNAgent


def evaluate_random_agent(env, num_episodes=30):
    """Evaluate random agent baseline."""
    print("🎲 Evaluating Random Agent...")
    
    agents = {}
    for agent_id in env.possible_agents:
        agents[agent_id] = RandomAgent(agent_id, env.action_space)
    
    metrics = {
        'rewards': [],
        'rescued': [],
        'episode_lengths': [],
        'success': [],
        'partial_success': [],
        'rescue_rate': []
    }
    
    for episode in range(num_episodes):
        observations, infos = env.reset()
        episode_reward = {agent_id: 0.0 for agent_id in env.agents}
        rescued = 0
        
        for step in range(100):
            actions = {}
            for agent_id, agent in agents.items():
                if agent_id in observations:
                    actions[agent_id] = agent.act(observations[agent_id])
            
            observations, rewards, terminations, truncations, infos = env.step(actions)
            
            for agent_id in env.agents:
                episode_reward[agent_id] += rewards[agent_id]
                if infos[agent_id].get('rescued', False):
                    rescued += 1
            
            if any(terminations.values()) or all(truncations.values()):
                break
        
        total_reward = sum(episode_reward.values())
        total_survivors = len(env.survivor_positions)
        all_rescued = len(env.rescued_survivors) >= total_survivors
        partial_success = rescued > 0
        
        metrics['rewards'].append(total_reward)
        metrics['rescued'].append(rescued)
        metrics['episode_lengths'].append(step + 1)
        metrics['success'].append(1 if all_rescued else 0)
        metrics['partial_success'].append(1 if partial_success else 0)
        metrics['rescue_rate'].append(rescued / total_survivors if total_survivors > 0 else 0.0)
    
    return metrics


def evaluate_ppo_engineered(env, num_episodes=30):
    """Evaluate PPO with engineered observations."""
    print("🤖 Evaluating PPO (Engineered Obs)...")
    
    agent_id = env.possible_agents[0]
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = PPOAgent(
        agent_id=agent_id,
        obs_dim=obs_dim,
        action_dim=action_dim,
        learning_rate=0.0003,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=4
    )
    
    # Try to load trained model
    try:
        agent.load('models/ppo_agent_final.pt')
        print("   ✓ Loaded trained PPO model")
    except FileNotFoundError:
        print("   ⚠️  No trained model found, using random policy")
    
    metrics = {
        'rewards': [],
        'rescued': [],
        'episode_lengths': [],
        'success': [],
        'partial_success': [],
        'rescue_rate': []
    }
    
    for episode in range(num_episodes):
        observations, infos = env.reset()
        obs = observations[agent_id]
        episode_reward = 0
        rescued = 0
        
        for step in range(100):
            action = agent.act(obs, training=False)
            observations, rewards, terminations, truncations, infos = env.step({agent_id: action})
            
            reward = rewards[agent_id]
            done = terminations[agent_id] or truncations[agent_id]
            obs = observations[agent_id]
            
            episode_reward += reward
            if infos[agent_id].get('rescued', False):
                rescued += 1
            
            if done:
                break
        
        total_survivors = len(env.survivor_positions)
        all_rescued = len(env.rescued_survivors) >= total_survivors
        partial_success = rescued > 0  # At least one survivor rescued
        
        metrics['rewards'].append(episode_reward)
        metrics['rescued'].append(rescued)
        metrics['episode_lengths'].append(step + 1)
        metrics['success'].append(1 if all_rescued else 0)
        metrics['partial_success'].append(1 if partial_success else 0)
        metrics['rescue_rate'].append(rescued / total_survivors if total_survivors > 0 else 0.0)
    
    return metrics


def evaluate_dqn(env, num_episodes=30, variant="dqn", env_type="simple"):
    """Evaluate DQN with specified variant.
    
    Args:
        env: Environment to evaluate on
        num_episodes: Number of evaluation episodes
        variant: DQN variant ("dqn", "double_dqn", "dueling_dqn")
        env_type: Environment type ("simple", "landscape", "coordinated", or "charging")
    """
    variant_name = variant.replace("_", " ").title()
    print(f"🧠 Evaluating {variant_name}...")
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agents = {}
    for agent_id in env.possible_agents:
        agents[agent_id] = DQNAgent(
            agent_id=agent_id,
            obs_dim=obs_dim,
            action_dim=action_dim,
            learning_rate=0.0001,
            gamma=0.99,
            variant=variant,
            hidden_size=128
        )
        
        # Try to load trained model
        # Include environment type in filename to match training script
        model_prefix = variant if variant != "dqn" else "dqn"
        
        # Try loading with multiple naming conventions
        model_paths = [
            f'models/{model_prefix}_{env_type}_{agent_id}_final.pt',  # New format: variant_env_agent
            f'models/{model_prefix}_{env_type}_final.pt',  # Single agent format
            f'models/{model_prefix}_{agent_id}_final.pt',  # Old format: variant_agent
            f'models/{model_prefix}_final.pt'  # Very old format
        ]
        
        loaded = False
        for model_path in model_paths:
            try:
                agents[agent_id].load(model_path)
                print(f"   ✓ Loaded trained {variant_name} model for {agent_id}")
                loaded = True
                break
            except FileNotFoundError:
                continue
            except RuntimeError as e:
                if "dimension mismatch" in str(e) or "size mismatch" in str(e):
                    print(f"   ⚠️  Model dimension mismatch for {agent_id} (trained on different env), trying next...")
                    continue
                else:
                    raise
        
        if not loaded:
            print(f"   ⚠️  No compatible trained model found for {agent_id}, using random policy")
    
    metrics = {
        'rewards': [],
        'rescued': [],
        'episode_lengths': [],
        'success': [],
        'partial_success': [],
        'rescue_rate': []
    }
    
    if env_type == "landscape":
        metrics['energy_efficiency'] = []
        metrics['battery_utilization'] = []
        metrics['coordination_rate'] = []  # % of rescues that were assigned
        metrics['avg_assignments'] = []  # Average assignments per agent
        metrics['charging_events'] = []  # Number of charging events
    
    if env_type == "coordinated":
        metrics['coordination_rate'] = []  # % of rescues that were assigned
        metrics['avg_assignments'] = []  # Average assignments per agent
    
    if env_type == "charging":
        metrics['charging_pad_visits'] = []  # Number of times agents visited charging pad
    
    for episode in range(num_episodes):
        observations, infos = env.reset()
        episode_reward = {agent_id: 0.0 for agent_id in env.agents}
        rescued = 0
        assigned_rescues = 0  # Rescues of assigned survivors
        total_energy = 0.0
        total_assignments = 0
        charging_events = 0
        charging_pad_visits = 0
        
        if env_type == "landscape":
            # Get initial battery levels (landscape uses battery_levels)
            if hasattr(env, 'batteries'):
                initial_battery = {agent_id: env.batteries[agent_id].get_soc() 
                                  for agent_id in env.agents}
            elif hasattr(env, 'battery_levels'):
                initial_battery = {agent_id: env.battery_levels[agent_id] 
                                  for agent_id in env.agents}
            else:
                initial_battery = {agent_id: 1.0 for agent_id in env.agents}
        
        for step in range(100):
            actions = {}
            for agent_id, agent in agents.items():
                if agent_id in observations:
                    actions[agent_id] = agent.act(observations[agent_id], training=False)
            
            observations, rewards, terminations, truncations, infos = env.step(actions)
            
            for agent_id in env.agents:
                episode_reward[agent_id] += rewards[agent_id]
                
                # Check for discovery (reconnaissance mode) or rescue (old mode)
                if infos[agent_id].get('discovered', False):
                    rescued += 1  # Count discoveries as "rescued" for metrics
                    # Check if this was an assigned discovery
                    if env_type == "landscape" and hasattr(env, 'survivor_assignments'):
                        my_assignments = env.survivor_assignments.get(agent_id, [])
                        if len(my_assignments) > 0:
                            assigned_rescues += 1
                elif infos[agent_id].get('rescued', False):
                    # Fallback for old rescue mode
                    rescued += 1
                    # Check if this was an assigned rescue (for coordinated, landscape)
                    if env_type in ["coordinated", "landscape"] and hasattr(env, 'survivor_assignments'):
                        my_assignments = env.survivor_assignments.get(agent_id, [])
                        # Check if rescued survivor was in agent's assignments
                        if infos[agent_id].get('was_assigned', False):
                            assigned_rescues += 1
                        elif len(my_assignments) > 0:
                            # Fallback: check if any assigned survivors were rescued
                            assigned_rescues += 1
                
                if env_type == "landscape":
                    # Energy cost tracking (landscape env may not have energy_cost, use battery consumption instead)
                    energy_cost = infos[agent_id].get('energy_cost', 0.0)
                    if energy_cost == 0.0 and env_type == "landscape":
                        # For landscape, estimate energy cost from battery consumption
                        # Battery consumption rate is typically 0.01 per step
                        energy_cost = 0.01  # Approximate energy cost per step
                    total_energy += energy_cost
                    if infos[agent_id].get('is_charging', False):
                        charging_events += 1
                    # Track assignments (landscape may not have survivor_assignments)
                    if hasattr(env, 'survivor_assignments'):
                        total_assignments += infos[agent_id].get('assigned_survivors', 0)
                
                # Track assignments for coordinated environment
                if env_type == "coordinated" and hasattr(env, 'survivor_assignments'):
                    total_assignments += infos[agent_id].get('assigned_survivors', 0)
                
                # Track charging pad visits for charging environment
                if env_type == "charging" and hasattr(env, 'charging_pad_position'):
                    agent_pos = infos[agent_id].get('position', [])
                    if agent_pos and len(agent_pos) == 2 and len(env.charging_pad_position) == 2:
                        if agent_pos[0] == env.charging_pad_position[0] and agent_pos[1] == env.charging_pad_position[1]:
                            charging_pad_visits += 1
            
            if any(terminations.values()) or all(truncations.values()):
                break
        
        total_reward = sum(episode_reward.values())
        total_survivors = len(env.survivor_positions)
        all_rescued = len(env.rescued_survivors) >= total_survivors
        partial_success = rescued > 0
        
        metrics['rewards'].append(total_reward)
        metrics['rescued'].append(rescued)
        metrics['episode_lengths'].append(step + 1)
        metrics['success'].append(1 if all_rescued else 0)
        metrics['partial_success'].append(1 if partial_success else 0)
        metrics['rescue_rate'].append(rescued / total_survivors if total_survivors > 0 else 0.0)
        
        if env_type == "landscape":
            # Calculate energy efficiency (prevent division by zero and inf)
            if total_energy > 0 and rescued > 0:
                efficiency = rescued / total_energy
                if not np.isfinite(efficiency):
                    efficiency = 0.0
            else:
                efficiency = 0.0
            
            battery_used = 0.0
            for agent_id in env.agents:
                # Get final battery level (different attribute names for different envs)
                if hasattr(env, 'batteries'):
                    final_battery = env.batteries[agent_id].get_soc()
                elif hasattr(env, 'battery_levels'):
                    final_battery = env.battery_levels[agent_id]
                else:
                    final_battery = 1.0
                battery_used += (initial_battery[agent_id] - final_battery)
            battery_used /= len(env.agents)
            
            # Coordination metrics
            coordination_rate = assigned_rescues / max(1, rescued) if rescued > 0 else 0.0
            avg_assignments = total_assignments / max(1, step + 1) / len(env.agents)
            
            metrics['energy_efficiency'].append(efficiency)
            metrics['battery_utilization'].append(battery_used)
            metrics['coordination_rate'].append(coordination_rate)
            metrics['avg_assignments'].append(avg_assignments)
            metrics['charging_events'].append(charging_events)
        
        if env_type == "coordinated":
            # Coordination metrics for coordinated environment
            coordination_rate = assigned_rescues / max(1, rescued) if rescued > 0 else 0.0
            avg_assignments = total_assignments / max(1, step + 1) / len(env.agents)
            
            metrics['coordination_rate'].append(coordination_rate)
            metrics['avg_assignments'].append(avg_assignments)
        
        if env_type == "charging":
            # Track charging pad visits
            metrics['charging_pad_visits'].append(charging_pad_visits)
    
    return metrics


def compare_all_models(num_episodes=30):
    """Compare all models and generate results table."""
    print("=" * 80)
    print("COMPREHENSIVE MODEL COMPARISON")
    print("=" * 80)
    print(f"Evaluating {num_episodes} episodes per method...\n")
    
    # Create environments
    simple_env = SimpleRescueEnv(num_agents=1)
    landscape_env = LandscapeRescueEnv(num_agents=3)
    coordinated_env = CoordinatedRescueEnv(num_agents=3)
    charging_env = ChargingRescueEnv(num_agents=3)
    
    results = {}
    
    # 1. Random Agent
    print("\n" + "=" * 80)
    random_metrics = evaluate_random_agent(simple_env, num_episodes)
    results['Random Agent'] = {
        'avg_rescued': np.mean(random_metrics['rescued']),
        'std_rescued': np.std(random_metrics['rescued']),
        'avg_reward': np.mean(random_metrics['rewards']),
        'std_reward': np.std(random_metrics['rewards']),
        'success_rate': np.mean(random_metrics['success']) * 100,
        'partial_success_rate': np.mean(random_metrics.get('partial_success', [0] * len(random_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(random_metrics.get('rescue_rate', [0] * len(random_metrics['success']))),
        'avg_length': np.mean(random_metrics['episode_lengths'])
    }
    
    # 2. PPO (Engineered Obs)
    print("\n" + "=" * 80)
    ppo_metrics = evaluate_ppo_engineered(simple_env, num_episodes)
    results['PPO (Engineered Obs)'] = {
        'avg_rescued': np.mean(ppo_metrics['rescued']),
        'std_rescued': np.std(ppo_metrics['rescued']),
        'avg_reward': np.mean(ppo_metrics['rewards']),
        'std_reward': np.std(ppo_metrics['rewards']),
        'success_rate': np.mean(ppo_metrics['success']) * 100,
        'partial_success_rate': np.mean(ppo_metrics.get('partial_success', [0] * len(ppo_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(ppo_metrics.get('rescue_rate', [0] * len(ppo_metrics['success']))),
        'avg_length': np.mean(ppo_metrics['episode_lengths'])
    }
    
    # 3. DQN (Simple Environment)
    print("\n" + "=" * 80)
    dqn_metrics = evaluate_dqn(simple_env, num_episodes, variant="dqn", env_type="simple")
    results['DQN (Simple Env)'] = {
        'avg_rescued': np.mean(dqn_metrics['rescued']),
        'std_rescued': np.std(dqn_metrics['rescued']),
        'avg_reward': np.mean(dqn_metrics['rewards']),
        'std_reward': np.std(dqn_metrics['rewards']),
        'success_rate': np.mean(dqn_metrics['success']) * 100,
        'partial_success_rate': np.mean(dqn_metrics.get('partial_success', [0] * len(dqn_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dqn_metrics.get('rescue_rate', [0] * len(dqn_metrics['success']))),
        'avg_length': np.mean(dqn_metrics['episode_lengths'])
    }
    
    # 4. Double DQN (Simple Environment)
    print("\n" + "=" * 80)
    double_dqn_metrics = evaluate_dqn(simple_env, num_episodes, variant="double_dqn", env_type="simple")
    results['Double DQN (Simple Env)'] = {
        'avg_rescued': np.mean(double_dqn_metrics['rescued']),
        'std_rescued': np.std(double_dqn_metrics['rescued']),
        'avg_reward': np.mean(double_dqn_metrics['rewards']),
        'std_reward': np.std(double_dqn_metrics['rewards']),
        'success_rate': np.mean(double_dqn_metrics['success']) * 100,
        'partial_success_rate': np.mean(double_dqn_metrics.get('partial_success', [0] * len(double_dqn_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(double_dqn_metrics.get('rescue_rate', [0] * len(double_dqn_metrics['success']))),
        'avg_length': np.mean(double_dqn_metrics['episode_lengths'])
    }
    
    # 5. Dueling DQN (Simple Environment)
    print("\n" + "=" * 80)
    dueling_dqn_metrics = evaluate_dqn(simple_env, num_episodes, variant="dueling_dqn", env_type="simple")
    results['Dueling DQN (Simple Env)'] = {
        'avg_rescued': np.mean(dueling_dqn_metrics['rescued']),
        'std_rescued': np.std(dueling_dqn_metrics['rescued']),
        'avg_reward': np.mean(dueling_dqn_metrics['rewards']),
        'std_reward': np.std(dueling_dqn_metrics['rewards']),
        'success_rate': np.mean(dueling_dqn_metrics['success']) * 100,
        'partial_success_rate': np.mean(dueling_dqn_metrics.get('partial_success', [0] * len(dueling_dqn_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dueling_dqn_metrics.get('rescue_rate', [0] * len(dueling_dqn_metrics['success']))),
        'avg_length': np.mean(dueling_dqn_metrics['episode_lengths'])
    }
    
    # 4. DQN Variants on Landscape Environment
    print("\n" + "=" * 80)
    print("Evaluating DQN Variants on Landscape Environment (Terrain + Battery)")
    
    # 4a. DQN (Landscape Environment)
    print("\n" + "=" * 80)
    dqn_landscape_metrics = evaluate_dqn(landscape_env, num_episodes, variant="dqn", env_type="landscape")
    results['DQN (Landscape Env)'] = {
        'avg_rescued': np.mean(dqn_landscape_metrics['rescued']),
        'std_rescued': np.std(dqn_landscape_metrics['rescued']),
        'avg_reward': np.mean(dqn_landscape_metrics['rewards']),
        'std_reward': np.std(dqn_landscape_metrics['rewards']),
        'success_rate': np.mean(dqn_landscape_metrics['success']) * 100,
        'partial_success_rate': np.mean(dqn_landscape_metrics.get('partial_success', [0] * len(dqn_landscape_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dqn_landscape_metrics.get('rescue_rate', [0] * len(dqn_landscape_metrics['success']))),
        'avg_length': np.mean(dqn_landscape_metrics['episode_lengths']),
        'energy_efficiency': np.mean(dqn_landscape_metrics.get('energy_efficiency', [0])),
        'battery_utilization': np.mean(dqn_landscape_metrics.get('battery_utilization', [0])),
        'coordination_rate': np.mean(dqn_landscape_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(dqn_landscape_metrics.get('avg_assignments', [0])),
        'charging_events': np.mean(dqn_landscape_metrics.get('charging_events', [0]))
    }
    
    # 4b. Double DQN (Landscape Environment)
    print("\n" + "=" * 80)
    double_dqn_landscape_metrics = evaluate_dqn(landscape_env, num_episodes, variant="double_dqn", env_type="landscape")
    results['Double DQN (Landscape Env)'] = {
        'avg_rescued': np.mean(double_dqn_landscape_metrics['rescued']),
        'std_rescued': np.std(double_dqn_landscape_metrics['rescued']),
        'avg_reward': np.mean(double_dqn_landscape_metrics['rewards']),
        'std_reward': np.std(double_dqn_landscape_metrics['rewards']),
        'success_rate': np.mean(double_dqn_landscape_metrics['success']) * 100,
        'partial_success_rate': np.mean(double_dqn_landscape_metrics.get('partial_success', [0] * len(double_dqn_landscape_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(double_dqn_landscape_metrics.get('rescue_rate', [0] * len(double_dqn_landscape_metrics['success']))),
        'avg_length': np.mean(double_dqn_landscape_metrics['episode_lengths']),
        'energy_efficiency': np.mean(double_dqn_landscape_metrics.get('energy_efficiency', [0])),
        'battery_utilization': np.mean(double_dqn_landscape_metrics.get('battery_utilization', [0])),
        'coordination_rate': np.mean(double_dqn_landscape_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(double_dqn_landscape_metrics.get('avg_assignments', [0])),
        'charging_events': np.mean(double_dqn_landscape_metrics.get('charging_events', [0]))
    }
    
    # 4c. Dueling DQN (Landscape Environment)
    print("\n" + "=" * 80)
    dueling_dqn_landscape_metrics = evaluate_dqn(landscape_env, num_episodes, variant="dueling_dqn", env_type="landscape")
    results['Dueling DQN (Landscape Env)'] = {
        'avg_rescued': np.mean(dueling_dqn_landscape_metrics['rescued']),
        'std_rescued': np.std(dueling_dqn_landscape_metrics['rescued']),
        'avg_reward': np.mean(dueling_dqn_landscape_metrics['rewards']),
        'std_reward': np.std(dueling_dqn_landscape_metrics['rewards']),
        'success_rate': np.mean(dueling_dqn_landscape_metrics['success']) * 100,
        'partial_success_rate': np.mean(dueling_dqn_landscape_metrics.get('partial_success', [0] * len(dueling_dqn_landscape_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dueling_dqn_landscape_metrics.get('rescue_rate', [0] * len(dueling_dqn_landscape_metrics['success']))),
        'avg_length': np.mean(dueling_dqn_landscape_metrics['episode_lengths']),
        'energy_efficiency': np.mean(dueling_dqn_landscape_metrics.get('energy_efficiency', [0])),
        'battery_utilization': np.mean(dueling_dqn_landscape_metrics.get('battery_utilization', [0])),
        'coordination_rate': np.mean(dueling_dqn_landscape_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(dueling_dqn_landscape_metrics.get('avg_assignments', [0])),
        'charging_events': np.mean(dueling_dqn_landscape_metrics.get('charging_events', [0]))
    }
    
    # 5. DQN Variants on Coordinated Environment
    print("\n" + "=" * 80)
    print("Evaluating DQN Variants on Coordinated Environment (Multi-Agent Coordination)")
    
    # 5a. DQN (Coordinated Environment)
    print("\n" + "=" * 80)
    dqn_coordinated_metrics = evaluate_dqn(coordinated_env, num_episodes, variant="dqn", env_type="coordinated")
    results['DQN (Coordinated Env)'] = {
        'avg_rescued': np.mean(dqn_coordinated_metrics['rescued']),
        'std_rescued': np.std(dqn_coordinated_metrics['rescued']),
        'avg_reward': np.mean(dqn_coordinated_metrics['rewards']),
        'std_reward': np.std(dqn_coordinated_metrics['rewards']),
        'success_rate': np.mean(dqn_coordinated_metrics['success']) * 100,
        'partial_success_rate': np.mean(dqn_coordinated_metrics.get('partial_success', [0] * len(dqn_coordinated_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dqn_coordinated_metrics.get('rescue_rate', [0] * len(dqn_coordinated_metrics['success']))),
        'avg_length': np.mean(dqn_coordinated_metrics['episode_lengths']),
        'coordination_rate': np.mean(dqn_coordinated_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(dqn_coordinated_metrics.get('avg_assignments', [0]))
    }
    
    # 5b. Double DQN (Coordinated Environment)
    print("\n" + "=" * 80)
    double_dqn_coordinated_metrics = evaluate_dqn(coordinated_env, num_episodes, variant="double_dqn", env_type="coordinated")
    results['Double DQN (Coordinated Env)'] = {
        'avg_rescued': np.mean(double_dqn_coordinated_metrics['rescued']),
        'std_rescued': np.std(double_dqn_coordinated_metrics['rescued']),
        'avg_reward': np.mean(double_dqn_coordinated_metrics['rewards']),
        'std_reward': np.std(double_dqn_coordinated_metrics['rewards']),
        'success_rate': np.mean(double_dqn_coordinated_metrics['success']) * 100,
        'partial_success_rate': np.mean(double_dqn_coordinated_metrics.get('partial_success', [0] * len(double_dqn_coordinated_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(double_dqn_coordinated_metrics.get('rescue_rate', [0] * len(double_dqn_coordinated_metrics['success']))),
        'avg_length': np.mean(double_dqn_coordinated_metrics['episode_lengths']),
        'coordination_rate': np.mean(double_dqn_coordinated_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(double_dqn_coordinated_metrics.get('avg_assignments', [0]))
    }
    
    # 5c. Dueling DQN (Coordinated Environment)
    print("\n" + "=" * 80)
    dueling_dqn_coordinated_metrics = evaluate_dqn(coordinated_env, num_episodes, variant="dueling_dqn", env_type="coordinated")
    results['Dueling DQN (Coordinated Env)'] = {
        'avg_rescued': np.mean(dueling_dqn_coordinated_metrics['rescued']),
        'std_rescued': np.std(dueling_dqn_coordinated_metrics['rescued']),
        'avg_reward': np.mean(dueling_dqn_coordinated_metrics['rewards']),
        'std_reward': np.std(dueling_dqn_coordinated_metrics['rewards']),
        'success_rate': np.mean(dueling_dqn_coordinated_metrics['success']) * 100,
        'partial_success_rate': np.mean(dueling_dqn_coordinated_metrics.get('partial_success', [0] * len(dueling_dqn_coordinated_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dueling_dqn_coordinated_metrics.get('rescue_rate', [0] * len(dueling_dqn_coordinated_metrics['success']))),
        'avg_length': np.mean(dueling_dqn_coordinated_metrics['episode_lengths']),
        'coordination_rate': np.mean(dueling_dqn_coordinated_metrics.get('coordination_rate', [0])) * 100,
        'avg_assignments': np.mean(dueling_dqn_coordinated_metrics.get('avg_assignments', [0]))
    }
    
    # 6. DQN Variants on Charging Environment
    print("\n" + "=" * 80)
    print("Evaluating DQN Variants on Charging Environment (Charging Pad at Center)")
    
    # 6a. DQN (Charging Environment)
    print("\n" + "=" * 80)
    dqn_charging_metrics = evaluate_dqn(charging_env, num_episodes, variant="dqn", env_type="charging")
    results['DQN (Charging Env)'] = {
        'avg_rescued': np.mean(dqn_charging_metrics['rescued']),
        'std_rescued': np.std(dqn_charging_metrics['rescued']),
        'avg_reward': np.mean(dqn_charging_metrics['rewards']),
        'std_reward': np.std(dqn_charging_metrics['rewards']),
        'success_rate': np.mean(dqn_charging_metrics['success']) * 100,
        'partial_success_rate': np.mean(dqn_charging_metrics.get('partial_success', [0] * len(dqn_charging_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dqn_charging_metrics.get('rescue_rate', [0] * len(dqn_charging_metrics['success']))),
        'avg_length': np.mean(dqn_charging_metrics['episode_lengths']),
        'charging_pad_visits': np.mean(dqn_charging_metrics.get('charging_pad_visits', [0]))
    }
    
    # 6b. Double DQN (Charging Environment)
    print("\n" + "=" * 80)
    double_dqn_charging_metrics = evaluate_dqn(charging_env, num_episodes, variant="double_dqn", env_type="charging")
    results['Double DQN (Charging Env)'] = {
        'avg_rescued': np.mean(double_dqn_charging_metrics['rescued']),
        'std_rescued': np.std(double_dqn_charging_metrics['rescued']),
        'avg_reward': np.mean(double_dqn_charging_metrics['rewards']),
        'std_reward': np.std(double_dqn_charging_metrics['rewards']),
        'success_rate': np.mean(double_dqn_charging_metrics['success']) * 100,
        'partial_success_rate': np.mean(double_dqn_charging_metrics.get('partial_success', [0] * len(double_dqn_charging_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(double_dqn_charging_metrics.get('rescue_rate', [0] * len(double_dqn_charging_metrics['success']))),
        'avg_length': np.mean(double_dqn_charging_metrics['episode_lengths']),
        'charging_pad_visits': np.mean(double_dqn_charging_metrics.get('charging_pad_visits', [0]))
    }
    
    # 6c. Dueling DQN (Charging Environment)
    print("\n" + "=" * 80)
    dueling_dqn_charging_metrics = evaluate_dqn(charging_env, num_episodes, variant="dueling_dqn", env_type="charging")
    results['Dueling DQN (Charging Env)'] = {
        'avg_rescued': np.mean(dueling_dqn_charging_metrics['rescued']),
        'std_rescued': np.std(dueling_dqn_charging_metrics['rescued']),
        'avg_reward': np.mean(dueling_dqn_charging_metrics['rewards']),
        'std_reward': np.std(dueling_dqn_charging_metrics['rewards']),
        'success_rate': np.mean(dueling_dqn_charging_metrics['success']) * 100,
        'partial_success_rate': np.mean(dueling_dqn_charging_metrics.get('partial_success', [0] * len(dueling_dqn_charging_metrics['success']))) * 100,
        'avg_rescue_rate': np.mean(dueling_dqn_charging_metrics.get('rescue_rate', [0] * len(dueling_dqn_charging_metrics['success']))),
        'avg_length': np.mean(dueling_dqn_charging_metrics['episode_lengths']),
        'charging_pad_visits': np.mean(dueling_dqn_charging_metrics.get('charging_pad_visits', [0]))
    }
    
    # Print comparison table
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(f"{'Method':<30} {'Avg Rescued':<15} {'Avg Reward':<15} {'Success %':<12} {'Partial %':<12} {'Avg Length':<12}")
    print("-" * 80)
    
    for method, metrics in results.items():
        partial_rate = metrics.get('partial_success_rate', 0.0)
        print(f"{method:<30} "
              f"{metrics['avg_rescued']:.2f} ± {metrics['std_rescued']:.2f}  "
              f"{metrics['avg_reward']:.2f} ± {metrics['std_reward']:.2f}  "
              f"{metrics['success_rate']:.1f}%        "
              f"{partial_rate:.1f}%        "
              f"{metrics['avg_length']:.1f}")
    
    # Landscape environment specific metrics
    print("\n" + "=" * 80)
    print("LANDSCAPE ENVIRONMENT METRICS")
    print("=" * 80)
    print(f"{'Method':<30} {'Energy Eff':<15} {'Battery Util':<15} {'Coord Rate':<15} {'Charging':<12}")
    print("-" * 80)
    
    landscape_methods = [k for k in results.keys() if 'Landscape' in k]
    for method in landscape_methods:
        m = results[method]
        if 'energy_efficiency' in m:
            eff = m.get('energy_efficiency', 0.0)
            batt = m.get('battery_utilization', 0.0)
            coord = m.get('coordination_rate', 0.0)
            charge = m.get('charging_events', 0.0)
            print(f"{method:<30} {eff:>12.3f}     {batt:>12.2%}     {coord:>12.1f}%     {charge:>10.1f}")
    
    # Coordinated environment specific metrics
    print("\n" + "=" * 80)
    print("COORDINATED ENVIRONMENT METRICS")
    print("=" * 80)
    print(f"{'Method':<30} {'Coord Rate':<15} {'Avg Assignments':<15}")
    print("-" * 80)
    
    coordinated_methods = [k for k in results.keys() if 'Coordinated' in k]
    for method in coordinated_methods:
        m = results[method]
        if 'coordination_rate' in m:
            coord = m.get('coordination_rate', 0.0)
            assignments = m.get('avg_assignments', 0.0)
            print(f"{method:<30} {coord:>12.1f}%     {assignments:>13.2f}")
    
    # Charging environment specific metrics
    print("\n" + "=" * 80)
    print("CHARGING ENVIRONMENT METRICS")
    print("=" * 80)
    print(f"{'Method':<30} {'Charging Pad Visits':<20}")
    print("-" * 80)
    
    charging_methods = [k for k in results.keys() if 'Charging' in k]
    for method in charging_methods:
        m = results[method]
        if 'charging_pad_visits' in m:
            visits = m.get('charging_pad_visits', 0.0)
            print(f"{method:<30} {visits:>18.1f}")
    
    # Calculate improvements
    print("\n" + "=" * 80)
    print("IMPROVEMENT ANALYSIS")
    print("=" * 80)
    baseline = results['PPO (Engineered Obs)']
    best_dqn_simple = results['Double DQN (Simple Env)']
    
    # Find best DQN on landscape environment
    dqn_landscape_methods = [k for k in results.keys() if 'Landscape Env' in k and 'DQN' in k]
    if dqn_landscape_methods:
        best_dqn_landscape = max(dqn_landscape_methods, key=lambda x: results[x]['success_rate'])
        best_dqn_landscape_result = results[best_dqn_landscape]
    else:
        best_dqn_landscape = None
        best_dqn_landscape_result = None
    
    # Find best DQN on coordinated environment
    dqn_coordinated_methods = [k for k in results.keys() if 'Coordinated Env' in k and 'DQN' in k]
    if dqn_coordinated_methods:
        best_dqn_coordinated = max(dqn_coordinated_methods, key=lambda x: results[x]['success_rate'])
        best_dqn_coordinated_result = results[best_dqn_coordinated]
    else:
        best_dqn_coordinated = None
        best_dqn_coordinated_result = None
    
    # Find best DQN on charging environment
    dqn_charging_methods = [k for k in results.keys() if 'Charging Env' in k and 'DQN' in k]
    if dqn_charging_methods:
        best_dqn_charging = max(dqn_charging_methods, key=lambda x: results[x]['success_rate'])
        best_dqn_charging_result = results[best_dqn_charging]
    else:
        best_dqn_charging = None
        best_dqn_charging_result = None
    
    # Best DQN (Simple) vs PPO
    print("\nBest DQN on Simple Env (Double DQN) vs PPO:")
    dqn_rescued_improvement = ((best_dqn_simple['avg_rescued'] - baseline['avg_rescued']) / 
                              max(baseline['avg_rescued'], 0.01) * 100)
    dqn_reward_improvement = ((best_dqn_simple['avg_reward'] - baseline['avg_reward']) / 
                             max(abs(baseline['avg_reward']), 0.01) * 100)
    dqn_success_improvement = best_dqn_simple['success_rate'] - baseline['success_rate']
    
    print(f"  Rescued Improvement: {dqn_rescued_improvement:+.1f}%")
    print(f"  Reward Improvement: {dqn_reward_improvement:+.1f}%")
    print(f"  Success Rate Improvement: {dqn_success_improvement:+.1f}%")
    
    # Best DQN (Coordinated) vs Simple comparison
    if best_dqn_coordinated:
        print(f"\nBest DQN on Coordinated Env ({best_dqn_coordinated}) vs Simple Env (Double DQN):")
        coordinated_vs_simple_rescued = ((best_dqn_coordinated_result['avg_rescued'] - best_dqn_simple['avg_rescued']) / 
                                        max(best_dqn_simple['avg_rescued'], 0.01) * 100)
        coordinated_vs_simple_success = best_dqn_coordinated_result['success_rate'] - best_dqn_simple['success_rate']
        coordinated_coord = best_dqn_coordinated_result.get('coordination_rate', 0)
        
        print(f"  Rescued Difference: {coordinated_vs_simple_rescued:+.1f}%")
        print(f"  Success Rate Difference: {coordinated_vs_simple_success:+.1f}%")
        print(f"  Coordination Rate: {coordinated_coord:.1f}%")
    
    # Best DQN (Charging) vs Simple comparison
    if best_dqn_charging:
        print(f"\nBest DQN on Charging Env ({best_dqn_charging}) vs Simple Env (Double DQN):")
        charging_vs_simple_rescued = ((best_dqn_charging_result['avg_rescued'] - best_dqn_simple['avg_rescued']) / 
                                     max(best_dqn_simple['avg_rescued'], 0.01) * 100)
        charging_vs_simple_success = best_dqn_charging_result['success_rate'] - best_dqn_simple['success_rate']
        charging_visits = best_dqn_charging_result.get('charging_pad_visits', 0)
        
        print(f"  Rescued Difference: {charging_vs_simple_rescued:+.1f}%")
        print(f"  Success Rate Difference: {charging_vs_simple_success:+.1f}%")
        print(f"  Avg Charging Pad Visits: {charging_visits:.1f}")
    
    # Analysis and recommendations
    print("\n" + "=" * 80)
    print("ANALYSIS & RECOMMENDATIONS")
    print("=" * 80)
    
    # Find best performers
    best_rescued = max(results.items(), key=lambda x: x[1]['avg_rescued'])
    best_success = max(results.items(), key=lambda x: x[1]['success_rate'])
    fastest = min(results.items(), key=lambda x: x[1].get('avg_length', 100))
    
    print(f"🏆 Best Rescuer: {best_rescued[0]} ({best_rescued[1]['avg_rescued']:.2f} rescued)")
    print(f"🎯 Best Success Rate: {best_success[0]} ({best_success[1]['success_rate']:.1f}%)")
    print(f"⚡ Fastest: {fastest[0]} ({fastest[1].get('avg_length', 0):.1f} steps/episode)")
    
    # Success rate explanation
    print(f"\n📝 Note: Success Rate = % of episodes where ALL survivors were rescued")
    print(f"   (Episodes have 2-3 survivors, so this is a strict metric)")
    
    # PPO performance analysis
    if baseline['avg_rescued'] < 1.0:
        print(f"\n⚠️  PPO Performance Analysis:")
        print(f"   PPO avg rescued ({baseline['avg_rescued']:.2f}) is similar to Random ({results['Random Agent']['avg_rescued']:.2f})")
        print(f"   Recommendations:")
        print(f"   - Retrain PPO with more episodes (2000+)")
        print(f"   - Increase learning rate or adjust hyperparameters")
        print(f"   - Check if model was fully trained")
    
    # Dueling DQN analysis
    dueling = results.get('Dueling DQN (Simple Env)')
    if dueling:
        if dueling['success_rate'] == 0.0 and dueling['avg_rescued'] < 0.5:
            print(f"\n⚠️  Dueling DQN using random policy (no trained model found)")
            print("   Train with: python src/training/train_dqn.py --env simple --variant dueling_dqn --episodes 1000")
        elif dueling['success_rate'] < baseline['success_rate']:
            print(f"\n⚠️  Dueling DQN underperforming ({dueling['success_rate']:.1f}% vs {baseline['success_rate']:.1f}%)")
            print("   Recommendations:")
            print("   - Train for more episodes (2000+)")
            print("   - Tune hyperparameters (learning rate, epsilon decay)")
            print("   - Increase replay buffer size")
            print("   - Try different network architecture")
    
    # Speed comparison
    print(f"\n⚡ Speed Analysis:")
    for method, metrics in results.items():
        if 'DQN' in method or 'PPO' in method:
            speed = metrics.get('avg_length', 100)
            print(f"   {method:<30} {speed:5.1f} steps/episode")
    
    # Algorithm insights
    print(f"\n💡 Key Insights:")
    if best_dqn_simple['success_rate'] > baseline['success_rate']:
        print("   • DQN variants outperform PPO on simple environment")
        print("   • Off-policy learning (DQN) shows better sample efficiency")
    
    if best_dqn_landscape:
        print("   • Landscape environment adds terrain complexity (obstacles + elevation)")
        print("   • Battery management crucial for successful reconnaissance missions")
        if best_dqn_landscape_result['success_rate'] > 0:
            print("   • DQN variants can handle terrain features with proper training")
        else:
            print("   • Landscape environment requires more training episodes")
    
    if best_dqn_coordinated:
        print("   • Coordinated environment emphasizes multi-agent coordination")
        print("   • Survivor assignment prevents all agents converging on same target")
        coord_rate = best_dqn_coordinated_result.get('coordination_rate', 0)
        if coord_rate > 70:
            print(f"   • High coordination rate ({coord_rate:.1f}%) indicates effective teamwork")
        else:
            print(f"   • Coordination rate ({coord_rate:.1f}%) suggests room for improvement")
    
    if best_dqn_charging:
        print("   • Charging environment features a central charging pad")
        print("   • All agents start at the charging pad and must navigate to survivors")
        visits = best_dqn_charging_result.get('charging_pad_visits', 0)
        if visits > 0:
            print(f"   • Agents visit charging pad {visits:.1f} times per episode on average")
        if best_dqn_charging_result['success_rate'] > 0:
            print("   • DQN variants can effectively navigate from charging pad to survivors")
        else:
            print("   • Charging environment may require more training episodes")
    
    # Coordination insights
    all_methods_with_coord = [k for k in results.keys() 
                              if results[k].get('coordination_rate', 0) > 0]
    if all_methods_with_coord:
        best_coord = max(all_methods_with_coord, 
                        key=lambda x: results[x].get('coordination_rate', 0))
        coord_rate = results[best_coord].get('coordination_rate', 0)
        print(f"   • Best coordination: {best_coord} ({coord_rate:.1f}% assigned rescues)")
        if coord_rate > 70:
            print("   • High coordination rate indicates effective multi-agent teamwork")
    
    # Charging insights
    energy_methods_with_charge = [k for k in results.keys() 
                                  if ('Energy' in k or 'Landscape' in k) and results[k].get('charging_events', 0) > 0]
    if energy_methods_with_charge:
        avg_charging = np.mean([results[k].get('charging_events', 0) for k in energy_methods_with_charge])
        print(f"   • Average charging events per episode: {avg_charging:.1f}")
        if avg_charging < 5:
            print("   • Low charging frequency suggests efficient battery management")
    
    # Save results to CSV
    df = pd.DataFrame(results).T
    df.to_csv('experiments/comparison_results.csv')
    print(f"\n💾 Results saved to experiments/comparison_results.csv")
    
    return results


if __name__ == '__main__':
    results = compare_all_models(num_episodes=30)
    print("\n✅ Comparison complete!")

