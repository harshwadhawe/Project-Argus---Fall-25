"""
DQN Training Script for Rescue Environments

Train DQN agents on either SimpleRescueEnv or EnergyRescueEnv.
Supports vanilla DQN, Double DQN, and Dueling DQN variants.
"""

import numpy as np
import torch
import sys
import warnings
from pathlib import Path

# Suppress PyTorch warnings about torch.classes
warnings.filterwarnings('ignore', message='.*torch.classes.*')

# Setup project path FIRST before any other imports
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils import (
    print_training_header,
    print_environment_info,
    print_agent_info,
    print_progress,
    print_training_summary,
    save_models,
    plot_training_results_basic,
    plot_training_results_energy,
    create_environment,
    ensure_dir,
)
from src.dqn_agent import DQNAgent
from src.utils.reward_validator import RewardValidator


def train_dqn(
    num_episodes=1000,
    max_steps=100,
    env_type="simple",  # "simple", "landscape", or "coordinated"
    variant="dqn",  # "dqn", "double_dqn", "dueling_dqn"
        num_agents=None,  # None = auto (1 for simple, 3 for others)
    save_freq=100,
    learning_rate=0.0001,
    batch_size=64,
    replay_buffer_size=10000,
    target_update_freq=100,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.995
):
    """
    Train DQN agent(s) on rescue environment.
    
    Args:
        num_episodes: Number of training episodes
        max_steps: Maximum steps per episode
        env_type: Environment type ("simple", "landscape", or "coordinated")
        variant: DQN variant ("dqn", "double_dqn", "dueling_dqn")
        num_agents: Number of agents (for multi-agent training)
        save_freq: How often to save the model
        learning_rate: Learning rate for optimizer
        batch_size: Batch size for training
        replay_buffer_size: Size of experience replay buffer
        target_update_freq: Frequency of target network updates
        epsilon_start: Initial epsilon for exploration
        epsilon_end: Final epsilon value
        epsilon_decay: Epsilon decay rate per episode
        
    Returns:
        agents: Dictionary of trained DQN agents
        metrics: Training metrics
    """
    env_name_map = {
    "simple": "Simple Rescue",
    "landscape": "Landscape-Aware Rescue",
    "coordinated": "Coordinated Rescue",
    "charging": "Charging-Pad Search & Rescue",  # NEW
    }
    env_name = env_name_map.get(env_type, "Rescue")
    variant_display = variant.replace("_", " ").title()
    print_training_header(f"{variant_display} Training on {env_name} Environment")
    
    # Auto-set num_agents if not specified
    if num_agents is None:
        num_agents = 1 if env_type == "simple" else 3
    
    # Increase max_steps for landscape environment (more complex with obstacles)
    if env_type == "landscape":
        max_steps = max(max_steps, 200)  # Landscape needs more steps due to obstacles

    # Adjust exploration schedule for coordinated env (harder, multi-agent)
    if env_type == "coordinated":
        # Keep more exploration in the tail
        if epsilon_end == 0.01:
            epsilon_end = 0.05

        # Slightly slower decay so agents have more time to discover rescues
        if epsilon_decay == 0.995:
            epsilon_decay = 0.997
    
    elif env_type == "charging":
        # Slightly slower decay than default, but not as slow as coordinated
        if epsilon_end == 0.01:
            epsilon_end = 0.05
        if epsilon_decay == 0.995:
            epsilon_decay = 0.998
    # Create environment
    env = create_environment(env_type, num_agents)
    
    print_environment_info(env, num_agents=num_agents)
    
    # Create DQN agents
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agents = {}
    for agent_id in env.possible_agents:
        agents[agent_id] = DQNAgent(
            agent_id=agent_id,
            obs_dim=obs_dim,
            action_dim=action_dim,
            learning_rate=learning_rate,
            gamma=0.995,
            epsilon_start=epsilon_start,
            epsilon_end=epsilon_end,
            epsilon_decay=epsilon_decay,
            replay_buffer_size=replay_buffer_size,
            batch_size=batch_size,
            target_update_freq=target_update_freq,
            variant=variant,
            hidden_size=128
        )
    
    print_agent_info(
        obs_dim,
        action_dim,
        agents[env.possible_agents[0]].device,
        variant=variant.upper(),
        hidden_size=128,
        batch_size=batch_size,
        replay_buffer=replay_buffer_size
    )
    
    # Training metrics (aggregated)
    episode_rewards = []
    episode_lengths = []
    survivors_rescued = []
    q_values = []  # Track Q-values for monitoring
    losses = []  # Track training losses
    
    # Per-agent metrics
    per_agent_rewards = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_q_values = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_losses = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_epsilon = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_rescued = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_episode_lengths = {agent_id: [] for agent_id in env.possible_agents}
    per_agent_success_rate = {agent_id: [] for agent_id in env.possible_agents}
    
    if env_type == "landscape":
        energy_efficiency = []
        battery_utilization = []
        per_agent_energy = {agent_id: [] for agent_id in env.possible_agents}
        per_agent_battery = {agent_id: [] for agent_id in env.possible_agents}
    
    print("\n🎓 Starting training...")
    print("=" * 60)
    
    # Initialize reward validator for monitoring
    reward_validator = RewardValidator()
    
    total_steps = 0
    
    for episode in range(num_episodes):
        # Reset environment
        observations, infos = env.reset()
        
        episode_reward = {agent_id: 0.0 for agent_id in env.agents}
        rescued = {agent_id: 0 for agent_id in env.agents}
        total_energy_consumed = 0.0
        total_battery_used = 0.0
        per_agent_energy_episode = {agent_id: 0.0 for agent_id in env.agents}
        per_agent_battery_episode = {agent_id: 0.0 for agent_id in env.agents}
        
        # Store initial states
        states = {agent_id: obs.copy() for agent_id, obs in observations.items()}
        episode_start_steps = {agent_id: 0 for agent_id in env.agents}
        
        for step in range(max_steps):
            # Get actions from all agents
            actions = {}
            for agent_id in env.agents:
                actions[agent_id] = agents[agent_id].act(observations[agent_id], training=True)
            
            # Step environment
            next_observations, rewards, terminations, truncations, next_infos = env.step(actions)
            for agent_id in env.agents:
                state = states[agent_id]
                action = actions[agent_id]
                reward = rewards[agent_id]
                next_state = next_observations[agent_id]
                done = terminations[agent_id] or truncations[agent_id]

                # --- SUCCESS-FOCUSED SHAPING (coordinated env only) ---
                if env_type == "coordinated" and done:
                    total_survivors = len(env.survivor_positions)
                    all_rescued_episode = (
                        total_survivors > 0 and
                        len(env.rescued_survivors) >= total_survivors
                    )
                    no_rescue_episode = (len(env.rescued_survivors) == 0)

                    # Mission completion bonus: directly pushes success %
                    if all_rescued_episode:
                        reward += 10.0   # you can tune to 10–30 if needed

                    # Optional: discourage episodes with zero rescues
                    elif no_rescue_episode:
                        reward -= 5.0    # small penalty so "some rescues" > "none"

                # Store transition (with shaped reward)
                agents[agent_id].store_transition(state, action, reward, next_state, done)

                # Learn (update Q-network)
                loss = agents[agent_id].learn()
                if loss is not None:
                    losses.append(loss)
                    per_agent_losses[agent_id].append(loss)
                
                # Track metrics
                episode_reward[agent_id] += reward
                total_steps += 1
                
                # Track Q-values occasionally
                if total_steps % 100 == 0:
                    with torch.no_grad():
                        obs_tensor = torch.FloatTensor(state).unsqueeze(0).to(agents[agent_id].device)
                        q_vals = agents[agent_id].q_network(obs_tensor)
                        max_q = q_vals.max().item()
                        q_values.append(max_q)
                        per_agent_q_values[agent_id].append(max_q)
                
                states[agent_id] = next_state
                observations[agent_id] = next_state
            
            # Track rescued survivors per agent and coordination metrics
            for agent_id in env.agents:
                if next_infos[agent_id].get('rescued', False):
                    rescued[agent_id] += 1
                
                # Validate step reward (optional, can be disabled for performance)
                if episode % 50 == 0:  # Validate every 50 episodes to avoid performance hit
                    step_reward = rewards[agent_id]
                    step_rescued = next_infos[agent_id].get('rescued', False)
                    is_valid, warnings = reward_validator.validate_step_reward(
                        step_reward, rescued=step_rescued
                    )
                    if warnings:
                        print(f"  ⚠️  Episode {episode}, Step {step}, Agent {agent_id}: {warnings[0]}")
            
            # Track energy metrics if using landscape environment
            if env_type == "landscape":
                for agent_id in env.agents:
                    if 'energy_cost' in next_infos[agent_id]:
                        energy_cost = next_infos[agent_id]['energy_cost']
                        total_energy_consumed += energy_cost
                        per_agent_energy_episode[agent_id] += energy_cost
                    if hasattr(env, 'batteries'):
                        battery = env.batteries[agent_id]
                        battery_used = (1.0 - battery.get_soc())
                        total_battery_used += battery_used
                        per_agent_battery_episode[agent_id] += battery_used
            
            # Check if all agents are done
            if all(terminations[agent_id] or truncations[agent_id] for agent_id in env.agents):
                break
        
        # Update epsilon for all agents and track per-agent metrics
        for agent_id in env.agents:
            agents[agent_id].update_epsilon()
            
            # Per-agent metrics
            per_agent_rewards[agent_id].append(episode_reward[agent_id])
            per_agent_rescued[agent_id].append(rescued[agent_id])
            per_agent_epsilon[agent_id].append(agents[agent_id].epsilon)
            per_agent_episode_lengths[agent_id].append(step + 1)
            
            # Track success rate (all survivors rescued in episode)
            total_survivors = len(env.survivor_positions)
            all_rescued = len(env.rescued_survivors) >= total_survivors
            per_agent_success_rate[agent_id].append(1.0 if all_rescued else 0.0)
        
        # Track aggregated metrics
        total_episode_reward = sum(episode_reward.values())
        total_rescued = sum(rescued.values())
        episode_rewards.append(total_episode_reward)
        episode_lengths.append(step + 1)
        survivors_rescued.append(total_rescued)
        
        # Validate episode rewards
        is_valid, warnings = reward_validator.validate_episode(
            total_episode_reward,
            total_rescued,
            step + 1
        )
        if warnings and (episode + 1) % 100 == 0:  # Report every 100 episodes
            print(f"  ⚠️  Episode {episode + 1} reward validation: {warnings[0]}")
        
        # Track per-agent energy metrics for landscape environment
        if env_type == "landscape":
            for agent_id in env.agents:
                per_agent_energy[agent_id].append(per_agent_energy_episode[agent_id])
                per_agent_battery[agent_id].append(per_agent_battery_episode[agent_id])
            
            if total_energy_consumed > 0:
                energy_efficiency.append(total_rescued / total_energy_consumed if total_energy_consumed > 0 else 0)
            else:
                energy_efficiency.append(0)
            battery_utilization.append(total_battery_used / len(env.agents))
        
        # Print progress
        if (episode + 1) % 10 == 0:
            avg_epsilon = np.mean([agents[a].epsilon for a in env.agents])
            extra_metrics = {'ε': avg_epsilon}
            
            if env_type == "landscape" and len(energy_efficiency) >= 10:
                avg_eff = np.mean(energy_efficiency[-10:])
                extra_metrics['Energy Eff'] = f"{avg_eff:.2f} rescues/Wh"
                
                # Add coordination metrics for coordinated environment
                if env_type == "coordinated" and hasattr(env, 'survivor_assignments'):
                    # Calculate average assignments per agent
                    avg_assignments = np.mean([
                        len(env.survivor_assignments.get(agent_id, []))
                        for agent_id in env.agents
                    ])
                    extra_metrics['Assign'] = f"{avg_assignments:.1f}"
                    
                    # Calculate coordination rate (assigned rescues / total rescues)
                    if total_rescued > 0:
                        # This is approximate - we'd need to track this per episode
                        pass
            
            print_progress(
                episode + 1,
                episode_rewards,
                episode_lengths,
                survivors_rescued,
                **extra_metrics
            )
            
            # Print per-agent summary if multiple agents
            if len(env.agents) > 1:
                print(f"   Per-agent rewards: {', '.join([f'{agent_id}: {episode_reward[agent_id]:.2f}' for agent_id in env.agents])}")
                print(f"   Per-agent rescued: {', '.join([f'{agent_id}: {rescued[agent_id]}' for agent_id in env.agents])}")
                print(f"   Per-agent epsilon: {', '.join([f'{agent_id}: {agents[agent_id].epsilon:.3f}' for agent_id in env.agents])}")
                
                # Print coordination info for energy environment
                if env_type == "energy" and hasattr(env, 'survivor_assignments'):
                    assignments_str = ', '.join([
                        f'{agent_id}: {len(env.survivor_assignments.get(agent_id, []))}'
                        for agent_id in env.agents
                    ])
                    print(f"   Per-agent assignments: {assignments_str}")
        
        # Save models periodically
        variant_prefix = variant if variant != "dqn" else "dqn"
        save_models(agents, episode + 1, save_freq, variant_prefix, env_type=env_type)
    
    # Print reward validation summary
    if (episode + 1) % 100 == 0 or episode == num_episodes - 1:
        stats = reward_validator.get_statistics()
        if stats:
            print("\n" + "=" * 60)
            print("REWARD VALIDATION SUMMARY")
            print("=" * 60)
            print(f"Total episodes validated: {stats['total_episodes']}")
            print(f"Episodes with rescues: {stats['episodes_with_rescues']} ({stats['episodes_with_rescues']/stats['total_episodes']*100:.1f}%)")
            print(f"Episodes without rescues: {stats['episodes_without_rescues']} ({stats['episodes_without_rescues']/stats['total_episodes']*100:.1f}%)")
            print(f"Avg reward with rescue: {stats['avg_reward_with_rescue']:.2f}")
            print(f"Avg reward without rescue: {stats['avg_reward_without_rescue']:.2f}")
            print(f"Reward per rescue: {stats['reward_per_rescue']:.2f}")
            if stats['avg_reward_without_rescue'] > 50.0:
                print("  ⚠️  High rewards without rescues - potential exploitation detected!")
            print("=" * 60)
    
    print("=" * 60)
    print("✅ Training complete!")
    
    # Save final models
    ensure_dir('models')
    variant_prefix = variant if variant != "dqn" else "dqn"
    for agent_id in env.agents:
        agents[agent_id].save(f'models/{variant_prefix}_{env_type}_{agent_id}_final.pt')
    print(f"💾 Final models saved to models/{variant_prefix}_{env_type}_*_final.pt")
    
    metrics = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'survivors_rescued': survivors_rescued,
        'q_values': q_values,
        'losses': losses,
        # Per-agent metrics
        'per_agent_rewards': per_agent_rewards,
        'per_agent_q_values': per_agent_q_values,
        'per_agent_losses': per_agent_losses,
        'per_agent_epsilon': per_agent_epsilon,
        'per_agent_rescued': per_agent_rescued,
        'per_agent_episode_lengths': per_agent_episode_lengths,
        'per_agent_success_rate': per_agent_success_rate,
    }
    
    if env_type in ["energy", "landscape"]:
        metrics['energy_efficiency'] = energy_efficiency
        metrics['battery_utilization'] = battery_utilization
        metrics['per_agent_energy'] = per_agent_energy
        metrics['per_agent_battery'] = per_agent_battery
    
    # Plot results
    model_name = f"{variant}_{env_type}"
    if env_type == "landscape":
        plot_training_results_energy(metrics, model_name=model_name)
    else:
        plot_training_results_basic(metrics, model_name=model_name)
    
    return agents, metrics


if __name__ == '__main__':
    # Check PyTorch availability
    if torch.cuda.is_available():
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("⚠️  Using CPU (training will be slower)\n")
    
    # Parse command line arguments or use defaults
    import argparse
    parser = argparse.ArgumentParser(description='Train DQN agent')
    parser.add_argument(
    '--env',
    type=str,
    default='simple',
    choices=['simple', 'landscape', 'coordinated', 'charging'],  # add 'charging'
    help='Environment type: simple, landscape, coordinated, or charging'
    )

    # parser.add_argument('--env', type=str, default='simple', choices=['simple', 'landscape', 'coordinated'],
    #                     help='Environment type: simple, landscape, or coordinated')
    parser.add_argument('--variant', type=str, default='dqn', choices=['dqn', 'double_dqn', 'dueling_dqn'],
                        help='DQN variant: dqn, double_dqn, or dueling_dqn')
    parser.add_argument('--episodes', type=int, default=1000, help='Number of training episodes')
    parser.add_argument('--agents', type=int, default=3, help='Number of agents')
    
    args = parser.parse_args()
    
    # Train agent
    agents, metrics = train_dqn(
        num_episodes=args.episodes,
        max_steps=100,
        env_type=args.env,
        variant=args.variant,
        num_agents=args.agents,
        save_freq=100
    )
    
    print(f"\n📊 Final Training Statistics:")
    print(f"   Avg Reward (last 100): {np.mean(metrics['episode_rewards'][-100:]):.2f}")
    print(f"   Avg Rescued (last 100): {np.mean(metrics['survivors_rescued'][-100:]):.2f}")
    print(f"   Avg Length (last 100): {np.mean(metrics['episode_lengths'][-100:]):.2f}")

