"""
EMA-PPO Training Script for Landscape Rescue Environment

Train EMA-PPO agents with batch collection and multi-agent coordination.
Works with landscape environment (battery, charging pad, reconnaissance).
"""

import numpy as np
import torch
import sys
from pathlib import Path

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
    plot_training_results_energy,
    ensure_dir,
)
from env.landscape_rescue import LandscapeRescueEnv
from src.ema_ppo_agent import EMAPPOPAgent


def train_ema_ppo(
    num_episodes=1000,
    max_steps=200,
    batch_size=4,
    save_freq=100,
    num_agents=3
):
    """
    Train EMA-PPO agent on landscape rescue environment.
    
    Args:
        num_episodes: Number of training episodes
        max_steps: Maximum steps per episode (increased for landscape complexity)
        batch_size: Number of episodes to collect before updating (batch collection)
        save_freq: How often to save the model
        num_agents: Number of agents (for multi-agent training)
        
    Returns:
        agents: Dictionary of trained EMA-PPO agents
        metrics: Training metrics
    """
    print_training_header("EMA-PPO Training on Landscape Rescue Environment")
    
    # Create environment
    env = LandscapeRescueEnv(num_agents=num_agents)
    
    print_environment_info(env, num_agents=num_agents)
    
    # Create EMA-PPO agents
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agents = {}
    for agent_id in env.possible_agents:
        agents[agent_id] = EMAPPOPAgent(
            agent_id=agent_id,
            obs_dim=obs_dim,
            action_dim=action_dim,
            learning_rate=0.0001,
            gamma=0.99,
            eps_clip=0.2,
            K_epochs=6,
            value_coef=0.5,
            entropy_coef=0.02,
            energy_coef=0.3,
            hidden_size=128
        )
    
    print_agent_info(
        obs_dim, 
        action_dim, 
        agents[env.possible_agents[0]].device,
        hidden_size=128,
        batch_size=f"{batch_size} episodes"
    )
    
    # Training metrics
    episode_rewards = []
    episode_lengths = []
    survivors_rescued = []
    energy_efficiency = []  # Rescues per unit energy
    battery_utilization = []  # Average battery used per episode
    
    print("\n🎓 Starting training...")
    print("=" * 60)
    
    batch_episodes = 0
    
    for episode in range(num_episodes):
        # Reset environment
        observations, infos = env.reset()
        
        episode_reward = {agent_id: 0.0 for agent_id in env.agents}
        rescued = 0
        total_energy_consumed = 0.0
        # Landscape env uses battery_levels (float), not batteries object
        if hasattr(env, 'batteries'):
            initial_battery = {agent_id: env.batteries[agent_id].get_soc() 
                              for agent_id in env.agents}
        elif hasattr(env, 'battery_levels'):
            initial_battery = {agent_id: env.battery_levels[agent_id] 
                              for agent_id in env.agents}
        else:
            initial_battery = {agent_id: 1.0 for agent_id in env.agents}
        
        # Coordination metrics
        total_assignments = 0
        assigned_rescues = 0  # Rescues of assigned survivors
        charging_events = 0
        
        for step in range(max_steps):
            # Get actions from all agents
            actions = {}
            for agent_id, agent in agents.items():
                if agent_id in observations:
                    actions[agent_id] = agent.act(observations[agent_id], training=True)
            
            # Step environment
            next_observations, rewards, terminations, truncations, next_infos = env.step(actions)
            
            # Store rewards and energy costs for all agents
            for agent_id, agent in agents.items():
                if agent_id in observations:
                    reward = rewards[agent_id]
                    done = terminations[agent_id] or truncations[agent_id]
                    energy_cost = next_infos[agent_id].get('energy_cost', 0.0)
                    
                    agent.store_reward(reward, done, energy_cost)
                    episode_reward[agent_id] += reward
                    
                    # Track coordination metrics
                    # Landscape env uses 'discovered' for reconnaissance mode
                    if next_infos[agent_id].get('discovered', False) or next_infos[agent_id].get('rescued', False):
                        rescued += 1
                        # Check if this was an assigned rescue (if assignments exist)
                        if hasattr(env, 'survivor_assignments'):
                            my_assignments = env.survivor_assignments.get(agent_id, [])
                            if len(my_assignments) > 0:
                                assigned_rescues += 1
                    
                    # Track charging
                    if next_infos[agent_id].get('is_charging', False):
                        charging_events += 1
                    
                    # Track assignments (if available)
                    if hasattr(env, 'survivor_assignments'):
                        total_assignments += next_infos[agent_id].get('assigned_survivors', 0)
                    
                    # Track energy cost (estimate if not present for landscape)
                    if energy_cost == 0.0:
                        # Estimate from battery consumption (landscape env)
                        energy_cost = 0.01  # Approximate per step
                    total_energy_consumed += energy_cost
            
            observations = next_observations
            
            # Check if all agents are done
            if any(terminations.values()) or all(truncations.values()):
                break
        
        # Calculate metrics
        total_episode_reward = sum(episode_reward.values())
        episode_rewards.append(total_episode_reward)
        episode_lengths.append(step + 1)
        survivors_rescued.append(rescued)
        
        # Energy efficiency: rescues per unit energy
        if total_energy_consumed > 0:
            efficiency = rescued / total_energy_consumed
        else:
            efficiency = 0.0
        energy_efficiency.append(efficiency)
        
        # Battery utilization: average battery used
        battery_used = 0.0
        for agent_id in env.agents:
            if hasattr(env, 'batteries'):
                final_battery = env.batteries[agent_id].get_soc()
            elif hasattr(env, 'battery_levels'):
                final_battery = env.battery_levels[agent_id]
            else:
                final_battery = 1.0
            battery_used += (initial_battery[agent_id] - final_battery)
        battery_utilization.append(battery_used / len(env.agents))
        
        batch_episodes += 1
        
        # Update policy after collecting batch
        if batch_episodes >= batch_size:
            for agent in agents.values():
                agent.learn()
            batch_episodes = 0
        
        # Print progress with coordination metrics
        if (episode + 1) % 10 == 0:
            avg_efficiency = np.mean(energy_efficiency[-10:]) if len(energy_efficiency) >= 10 else 0.0
            avg_battery = np.mean(battery_utilization[-10:]) if len(battery_utilization) >= 10 else 0.0
            
            # Calculate coordination metrics
            coordination_rate = assigned_rescues / max(1, rescued) if rescued > 0 else 0.0
            avg_assignments = total_assignments / max(1, step + 1) / len(env.agents)
            
            print_progress(
                episode + 1,
                episode_rewards,
                episode_lengths,
                survivors_rescued,
                Eff=avg_efficiency,
                Batt=avg_battery,
                Coord=f"{coordination_rate:.2f}",
                Assign=f"{avg_assignments:.1f}",
                Charge=charging_events
            )
            
            # Reset coordination metrics for next batch
            total_assignments = 0
            assigned_rescues = 0
            charging_events = 0
        
        # Save model periodically
        save_models(agents, episode + 1, save_freq, "ema_ppo")
    
    print("=" * 60)
    print("✅ Training complete!")
    
    # Save final models
    ensure_dir('models')
    for agent_id, agent in agents.items():
        agent.save(f'models/ema_ppo_{agent_id}_final.pt')
    print("💾 Final models saved")
    
    metrics = {
        'episode_rewards': episode_rewards,
        'episode_lengths': episode_lengths,
        'survivors_rescued': survivors_rescued,
        'energy_efficiency': energy_efficiency,
        'battery_utilization': battery_utilization
    }
    
    # Plot results
    plot_training_results_energy(metrics, model_name="ema_ppo")
    
    return agents, metrics


if __name__ == '__main__':
    # Check PyTorch availability
    if torch.cuda.is_available():
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("⚠️  Using CPU (training will be slower)\n")
    
    # Train agents
    agents, metrics = train_ema_ppo(
        num_episodes=1000,
        max_steps=100,
        batch_size=4,  # Collect 4 episodes before updating
        save_freq=100,
        num_agents=3
    )
    
    print("\n✅ EMA-PPO training complete!")
    print(f"   Final avg reward: {np.mean(metrics['episode_rewards'][-100:]):.2f}")
    print(f"   Final avg rescued: {np.mean(metrics['survivors_rescued'][-100:]):.2f}")
    print(f"   Final energy efficiency: {np.mean(metrics['energy_efficiency'][-100:]):.2f}")

