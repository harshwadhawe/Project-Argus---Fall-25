"""
Enhanced Streamlit visualizer for Project Argus

Interactive web-based visualization showcasing all trained models:
- Random Agent (baseline)
- Heuristic Agent
- PPO Agent
- EMA-PPO Agent
- DQN Variants (Vanilla, Double, Dueling)
"""

import streamlit as st
import numpy as np
import sys
import inspect
from pathlib import Path
import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.random_agent import RandomAgent
from src.heuristic_agent import HeuristicAgent
from src.ppo_agent import PPOAgent
from src.ema_ppo_agent import EMAPPOPAgent
from src.dqn_agent import DQNAgent
from env.simple_rescue import SimpleRescueEnv
from env.landscape_rescue import LandscapeRescueEnv
from env.coordinated_rescue import CoordinatedRescueEnv
from env.charging_rescue import ChargingRescueEnv 
from config import GRID_SIZE


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'env' not in st.session_state:
        st.session_state.env = None
        st.session_state.env_type = "simple"
        st.session_state.agent_type = "Random"
        st.session_state.agents = {}
        st.session_state.observations = None
        st.session_state.infos = None
        st.session_state.step_count = 0
        st.session_state.total_reward = 0
        st.session_state.done = False
        st.session_state.episode_history = []


def create_environment(env_type, num_agents, grid_size):
    """Create environment based on type."""
    if env_type == "simple":
        return SimpleRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "landscape":
        return LandscapeRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "coordinated":
        return CoordinatedRescueEnv(num_agents=num_agents, grid_size=grid_size)
    elif env_type == "charging":  # ← NEW
        return ChargingRescueEnv(num_agents=num_agents, grid_size=grid_size)
    else:
        raise ValueError(f"Unknown environment type: {env_type}")

def create_agents(agent_type, env):
    """Create agents based on selected type."""
    agents = {}
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    if agent_type == "Random":
        for agent_id in env.possible_agents:
            agents[agent_id] = RandomAgent(agent_id, env.action_space)
    
    elif agent_type == "Heuristic":
        for agent_id in env.possible_agents:
            agents[agent_id] = HeuristicAgent(agent_id, env.action_space)
    
    elif agent_type == "PPO":
        for agent_id in env.possible_agents:
            agents[agent_id] = PPOAgent(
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
                agents[agent_id].load('models/ppo_agent_final.pt')
            except (FileNotFoundError, RuntimeError):
                pass
    
    elif agent_type == "EMA-PPO":
        for agent_id in env.possible_agents:
            agents[agent_id] = EMAPPOPAgent(
                agent_id=agent_id,
                obs_dim=obs_dim,
                action_dim=action_dim,
                learning_rate=0.0001,
                gamma=0.99,
                eps_clip=0.2,
                K_epochs=6,
                hidden_size=128
            )
            # Try to load trained model
            try:
                agents[agent_id].load(f'models/ema_ppo_{agent_id}_final.pt')
            except (FileNotFoundError, RuntimeError):
                pass
    
    elif agent_type.startswith("DQN") or agent_type in ["DQN", "Double DQN", "Dueling DQN"]:
        # Map display name to variant
        variant_map = {
            "DQN": "dqn",
            "Double DQN": "double_dqn",
            "Dueling DQN": "dueling_dqn"
        }
        variant = variant_map.get(agent_type, "dqn")
        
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
            # Determine environment type string
            if isinstance(env, SimpleRescueEnv):
                env_type_str = "simple"
            elif isinstance(env, LandscapeRescueEnv):
                env_type_str = "landscape"
            elif isinstance(env, CoordinatedRescueEnv):
                env_type_str = "coordinated"
            elif isinstance(env, ChargingRescueEnv):              # ← NEW
                env_type_str = "charging"
            else:
                env_type_str = "simple"  # Default fallback
            model_prefix = variant if variant != "dqn" else "dqn"
            
            # Try multiple naming conventions (new format preferred)
            model_paths = [
                f'models/{model_prefix}_{env_type_str}_{agent_id}_final.pt',  # New format
                f'models/{model_prefix}_{env_type_str}_final.pt',  # Single agent format
                f'models/{model_prefix}_{agent_id}_final.pt',  # Old format
                f'models/{model_prefix}_final.pt'  # Very old format
            ]
            
            loaded = False
            for model_path in model_paths:
                try:
                    agents[agent_id].load(model_path)
                    loaded = True
                    break
                except (FileNotFoundError, RuntimeError) as e:
                    continue
            
            if not loaded:
                # Model not found - agent will use random policy
                pass
    
    return agents


def render_grid():
    """Render the grid in Streamlit using HTML/CSS."""
    env = st.session_state.env
    grid_size = env.grid_size
    
    # Create empty grid
    grid = [['⬜' for _ in range(grid_size)] for _ in range(grid_size)]
    
    # Place obstacles (if available)
    if hasattr(env, 'obstacle_grid') and env.obstacle_grid is not None:
        for y in range(grid_size):
            for x in range(grid_size):
                if env.obstacle_grid[y, x]:
                    grid[y][x] = '⬛'  # Obstacle
    
    # Place elevation indicators (use background colors or symbols)
    # For now, we'll use different symbols for high/low elevation
    if hasattr(env, 'elevation_grid') and env.elevation_grid is not None:
        elevation_mean = np.mean(env.elevation_grid)
        for y in range(grid_size):
            for x in range(grid_size):
                if not (hasattr(env, 'obstacle_grid') and env.obstacle_grid is not None and env.obstacle_grid[y, x]):
                    elevation = env.elevation_grid[y, x]
                    if elevation > elevation_mean + 20:
                        if grid[y][x] == '⬜':
                            grid[y][x] = '⛰️'  # High elevation
                    elif elevation < elevation_mean - 20:
                        if grid[y][x] == '⬜':
                            grid[y][x] = '🌊'  # Low elevation
    
    # Place charging pad (for energy/charging environment)
    if hasattr(env, 'charging_pad_position'):
        # charging_pad_position is [x, y], but grid is [row, col] = [y, x]
        pad_x, pad_y = env.charging_pad_position
        pad_row, pad_col = pad_y, pad_x
        # Overwrite obstacle/elevation with charging pad
        grid[pad_row][pad_col] = '🔋'
    
    # Place survivors (only undiscovered ones for reconnaissance mission)
    if hasattr(env, 'discovered_survivors'):
        # Reconnaissance mission: show undiscovered survivors
        all_survivors = env.survivor_positions
        for survivor_pos in all_survivors:
            row, col = survivor_pos
            # Check if discovered by any agent
            discovered = any(
                tuple(survivor_pos) in env.discovered_survivors.get(agent, set())
                for agent in env.agents
            )
            # Check if reported
            reported = tuple(survivor_pos) in env.reported_survivors
            
            if reported:
                # Reported survivor (mission complete for this one)
                if grid[row][col] not in ['🔋', '🔋⚡']:
                    grid[row][col] = '✅'
            elif discovered:
                # Discovered but not reported
                if grid[row][col] not in ['🔋', '🔋⚡']:
                    grid[row][col] = '🟡'
            else:
                # Undiscovered
                if grid[row][col] not in ['🔋', '🔋⚡', '⬛', '⛰️', '🌊']:
                    grid[row][col] = '🔴'
    else:
        # Old rescue mission: show unrescued survivors
        unrescued = [s for s in env.survivor_positions if s not in env.rescued_survivors]
        for survivor_pos in unrescued:
            row, col = survivor_pos
            # Don't overwrite charging pad or obstacles
            if grid[row][col] not in ['🔋', '🔋⚡', '⬛']:
                grid[row][col] = '🔴'
    
    # Place agents (overwrite if on same position as survivor or pad)
    agent_emojis = ['🔵', '🟢', '🟡', '🟣', '🟠', '⚪']
    for idx, agent_id in enumerate(env.agents):
        pos = env.agent_positions[agent_id]
        row, col = pos
        
        # Check if agent is on survivor (for reconnaissance: discovered but not reported)
        if hasattr(env, 'discovered_survivors'):
            on_survivor = False
            for survivor_pos in env.survivor_positions:
                if [row, col] == survivor_pos:
                    survivor_tuple = tuple(survivor_pos)
                    if survivor_tuple in env.discovered_survivors.get(agent_id, set()):
                        on_survivor = True
                        break
            if on_survivor:
                grid[row][col] = '⭐'  # Agent discovering survivor
            elif hasattr(env, 'charging_pad_position') and [col, row] == env.charging_pad_position:
                grid[row][col] = '🔋⚡'  # Charging pad with agent
            else:
                grid[row][col] = agent_emojis[idx % len(agent_emojis)]
        else:
            # Old rescue mission logic
            unrescued = [s for s in env.survivor_positions if s not in env.rescued_survivors]
            if [row, col] in unrescued:
                grid[row][col] = '⭐'
            elif hasattr(env, 'charging_pad_position') and [col, row] == env.charging_pad_position:
                grid[row][col] = '🔋⚡'  # Charging pad with agent
            else:
                grid[row][col] = agent_emojis[idx % len(agent_emojis)]
    
    # Build HTML table with responsive sizing
    # Adjust font and cell size based on grid size
    if grid_size <= 20:
        font_size = 32
        cell_size = 50
        header_font = 16
    elif grid_size <= 30:
        font_size = 24
        cell_size = 35
        header_font = 12
    else:
        font_size = 18
        cell_size = 25
        header_font = 10
    
    html = '<div style="display: flex; justify-content: center; margin: 20px 0; overflow-x: auto;">'
    html += f'<table style="border-collapse: collapse; font-size: {font_size}px;">'
    
    # Header row with column numbers
    html += f'<tr><td style="padding: 3px; text-align: center; font-size: {header_font}px;"></td>'
    for col in range(grid_size):
        html += f'<td style="padding: 3px; text-align: center; font-size: {header_font}px; font-weight: bold;">{col}</td>'
    html += '</tr>'
    
    # Grid rows
    for row_idx, row in enumerate(grid):
        html += '<tr>'
        # Row number
        html += f'<td style="padding: 3px; text-align: center; font-size: {header_font}px; font-weight: bold;">{row_idx}</td>'
        # Grid cells
        for cell in row:
            html += f'<td style="padding: 3px; text-align: center; border: 1px solid #ddd; width: {cell_size}px; height: {cell_size}px;">{cell}</td>'
        html += '</tr>'
    
    html += '</table></div>'
    
    return html


def take_step():
    """Execute one step in the simulation."""
    if st.session_state.done:
        return
    
    env = st.session_state.env
    agents = st.session_state.agents
    observations = st.session_state.observations
    
    # Get actions from agents
    actions = {}
    for agent_id, agent in agents.items():
        if agent_id in observations:
            # Check if agent's act method accepts 'training' parameter
            act_signature = inspect.signature(agent.act)
            if 'training' in act_signature.parameters:
                actions[agent_id] = agent.act(observations[agent_id], training=False)
            else:
                actions[agent_id] = agent.act(observations[agent_id])
    
    # Step environment
    observations, rewards, terminations, truncations, infos = env.step(actions)
    
    # Update session state
    st.session_state.observations = observations
    st.session_state.infos = infos
    st.session_state.step_count += 1
    total_step_reward = sum(rewards.values())
    st.session_state.total_reward += total_step_reward
    
    # Record step in history
    st.session_state.episode_history.append({
        'step': st.session_state.step_count,
        'reward': total_step_reward,
        'rescued': sum(1 for info in infos.values() if info.get('rescued', False))
    })
    
    # Check if done
    if any(terminations.values()) or all(truncations.values()):
        st.session_state.done = True


def reset_simulation():
    """Reset the simulation to initial state."""
    # Recreate environment if needed
    env_type = st.session_state.env_type
    num_agents = st.session_state.get('num_agents', 3)
    grid_size = st.session_state.get('grid_size', GRID_SIZE)
    
    st.session_state.env = create_environment(env_type, num_agents, grid_size)
    
    # Recreate agents with current type
    st.session_state.agents = create_agents(st.session_state.agent_type, st.session_state.env)
    st.session_state.observations, st.session_state.infos = st.session_state.env.reset()
    st.session_state.step_count = 0
    st.session_state.total_reward = 0
    st.session_state.done = False
    st.session_state.episode_history = []


def get_agent_info(agent_type):
    """Get information about the selected agent type."""
    info = {
        "Random": {
            "emoji": "🎲",
            "description": "Baseline agent that takes random actions",
            "trained": False
        },
        "Heuristic": {
            "emoji": "🧠",
            "description": "Rule-based agent using simple heuristics",
            "trained": False
        },
        "PPO": {
            "emoji": "🤖",
            "description": "Proximal Policy Optimization - On-policy actor-critic method",
            "trained": True,
            "env": "simple"
        },
        "EMA-PPO": {
            "emoji": "⚡",
            "description": "Multi-Agent PPO with coordination",
            "trained": True,
            "env": "both"
        },
        "DQN": {
            "emoji": "🧠",
            "description": "Deep Q-Network - Value-based off-policy method",
            "trained": True,
            "env": "both"
        },
        "Double DQN": {
            "emoji": "🎯",
            "description": "Double DQN - Reduces overestimation bias",
            "trained": True,
            "env": "both"
        },
        "Dueling DQN": {
            "emoji": "⚔️",
            "description": "Dueling DQN - Separates value and advantage estimation",
            "trained": True,
            "env": "both"
        }
    }
    return info.get(agent_type, {"emoji": "❓", "description": "Unknown agent", "trained": False})


def main():
    st.set_page_config(page_title="Project Argus - Model Showcase", page_icon="🚁", layout="wide")
    
    # Initialize session state
    initialize_session_state()
    
    # Title and description
    st.title("🚁 Project Argus - Model Showcase")
    st.markdown("**Interactive demonstration of all trained reinforcement learning models**")
    st.divider()
    
    # Sidebar configuration
    st.sidebar.header("⚙️ Configuration")
    
    # Environment selection
    env_options = ["simple", "landscape", "coordinated", "charging"]
    env_index_map = {"simple": 0, "landscape": 1, "coordinated": 2, "charging": 3}
    env_type = st.sidebar.selectbox(
        "Environment Type:",
        env_options,
        index=env_index_map.get(st.session_state.env_type, 0),
        help=(
            "Simple: Basic rescue mission. "
            "Landscape: Terrain features + battery management. "
            "Coordinated: Multi-agent rescue with survivor assignment. "
            "Charging: Search & rescue with central charging pad and exploration bonus."
        )
    )

    
    if env_type != st.session_state.env_type:
        st.session_state.env_type = env_type
        st.session_state.env = None
    
    # Agent selection - all agents available for both environments
    # Note: Some models are trained on specific environments, but can still be tested
    agent_options = [
        "Random", 
        "Heuristic", 
        "PPO", 
        "EMA-PPO",
        "DQN", 
        "Double DQN", 
        "Dueling DQN"
    ]
    
    agent_type = st.sidebar.selectbox(
        "Agent Type:",
        agent_options,
        index=agent_options.index(st.session_state.agent_type) if st.session_state.agent_type in agent_options else 0
    )
    
    # Environment parameters
    st.sidebar.subheader("Environment Parameters")
    # Default agents: 3 for landscape/coordinated, 1 for simple
    default_agents = 3 if env_type in ["landscape", "coordinated", "charging"] else 1
    num_agents = st.sidebar.slider("Number of Agents", 1, 5, default_agents)
    grid_size = st.sidebar.slider("Grid Size", 6, 30, GRID_SIZE)
    
    # Update session state
    st.session_state.num_agents = num_agents
    st.session_state.grid_size = grid_size
    
    # If agent type or environment changed, reset
    if agent_type != st.session_state.agent_type or st.session_state.env is None:
        st.session_state.agent_type = agent_type
        reset_simulation()
    
    # Initialize if needed
    if st.session_state.observations is None:
        reset_simulation()
    
    # Agent information
    agent_info = get_agent_info(agent_type)
    st.sidebar.divider()
    st.sidebar.subheader(f"{agent_info['emoji']} {agent_type} Agent")
    st.sidebar.markdown(f"*{agent_info['description']}*")
    
    if agent_info.get('trained', False):
        # Check if models are loaded
        models_loaded = []
        for agent_id, agent in st.session_state.agents.items():
            has_model = (
                hasattr(agent, 'policy') and agent.policy is not None
            ) or (
                hasattr(agent, 'q_network') and agent.q_network is not None
            )
            models_loaded.append(has_model)
        
        if all(models_loaded):
            model_status = "✅ Model loaded"
        elif any(models_loaded):
            model_status = "⚠️ Some models loaded"
        else:
            model_status = "⚠️ Using untrained policy"
            st.sidebar.warning(
                f"No trained model found for {agent_type} on {env_type} environment. "
                f"Agent will use random policy. Train the model first using train_all.py"
            )
        st.sidebar.markdown(f"**Status:** {model_status}")
        
        # Show environment compatibility
        env_compat = agent_info.get('env', 'unknown')
        if env_compat != env_type:
            st.sidebar.info(f"ℹ️ This model is trained on {env_compat} environment. Results may vary on {env_type} environment.")
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Mission Grid")
        grid_html = render_grid()
        st.markdown(grid_html, unsafe_allow_html=True)
        
        # Legend
        legend_items = [
            "🔵 🟢 🟡 🟣 🟠 ⚪ Drones",
        ]
        
        # Add reconnaissance mission items if available
        env = st.session_state.env
        if env is not None and hasattr(env, 'discovered_survivors'):
            legend_items.extend([
                "🔴 Undiscovered survivors",
                "🟡 Discovered (not reported)",
                "✅ Reported survivors",
                "⭐ Drone discovering survivor!"
            ])
        else:
            legend_items.extend([
                "🔴 Survivors",
                "⭐ Drone rescuing survivor!"
            ])
        
        legend_items.append("⬜ Empty space")
        
        # Add charging pad for landscape/coordinated/charging environments
        if env is not None and hasattr(env, 'charging_pad_position'):
            legend_items.append("🔋 Charging pad (base)")
            legend_items.append("🔋⚡ Agent on charging pad")
        
        # Add obstacles and elevation
        if env is not None and hasattr(env, 'obstacle_grid') and env.obstacle_grid is not None:
            legend_items.append("⬛ Obstacles")
        
        if env is not None and hasattr(env, 'elevation_grid') and env.elevation_grid is not None:
            legend_items.extend([
                "⛰️ High elevation",
                "🌊 Low elevation"
            ])
        
        st.markdown("**Legend:**\n" + "\n".join([f"- {item}" for item in legend_items]))
        
        # Episode history chart
        if len(st.session_state.episode_history) > 0:
            st.subheader("Episode Progress")
            import pandas as pd
            df = pd.DataFrame(st.session_state.episode_history)
            st.line_chart(df.set_index('step')['reward'], use_container_width=True)
    
    with col2:
        st.subheader("Mission Status")
        
        # Display metrics
        st.metric("Step", st.session_state.step_count)
        st.metric("Total Reward", f"{st.session_state.total_reward:.2f}")
        
        total_survivors = len(st.session_state.env.survivor_positions)
        rescued = len(st.session_state.env.rescued_survivors)
        st.metric("Survivors", f"{rescued}/{total_survivors} rescued")
        
        # Energy metrics (if landscape environment)
        if env_type == "landscape" and hasattr(st.session_state.env, 'battery_levels'):
            st.divider()
            st.subheader("Energy Status")
            for agent_id in st.session_state.env.agents:
                battery = st.session_state.env.battery_levels[agent_id]
                soc = battery
                is_charging = st.session_state.env.is_charging.get(agent_id, False) if hasattr(st.session_state.env, 'is_charging') else False
                charging_text = " 🔋 Charging" if is_charging else ""
                st.progress(soc, text=f"{agent_id}: {soc*100:.1f}%{charging_text}")
            
            # Show charging pad location
            if hasattr(st.session_state.env, 'charging_pad_position'):
                pad_pos = st.session_state.env.charging_pad_position
                st.caption(f"🔋 Charging pad at ({pad_pos[0]}, {pad_pos[1]})")
        
        # Charging environment specific metrics
        if env_type == "charging" and hasattr(st.session_state.env, 'charging_pad_position'):
            st.divider()
            st.subheader("Charging Environment Info")
            pad_pos = st.session_state.env.charging_pad_position
            st.caption(f"🔋 Charging pad at ({pad_pos[0]}, {pad_pos[1]})")
            
            # Show exploration coverage tracking if available
            if hasattr(st.session_state.env, 'global_visited'):
                st.markdown("**Exploration Coverage:**")
                total_cells = st.session_state.env.grid_size * st.session_state.env.grid_size
                global_visited_count = len(st.session_state.env.global_visited)
                coverage_pct = (global_visited_count / total_cells * 100) if total_cells > 0 else 0
                st.text(f"Team coverage: {global_visited_count}/{total_cells} cells ({coverage_pct:.1f}%)")
                
                if hasattr(st.session_state.env, 'agent_visited'):
                    st.markdown("**Per-Agent Coverage:**")
                    for agent_id in st.session_state.env.agents:
                        agent_visited_count = len(st.session_state.env.agent_visited.get(agent_id, set()))
                        st.text(f"{agent_id}: {agent_visited_count} cells explored")
            
            # Show step count
            if hasattr(st.session_state.env, 'step_count'):
                step_count = st.session_state.env.step_count
                st.caption(f"📊 Step: {step_count}")
        
        # Coordination info (if coordinated/landscape environment with assignments)
        if hasattr(st.session_state.env, 'survivor_assignments'):
            st.divider()
            st.subheader("Coordination")
            assignments = st.session_state.env.survivor_assignments
            for agent_id in st.session_state.env.agents:
                assigned = assignments.get(agent_id, [])
                if assigned:
                    st.text(f"{agent_id}: {len(assigned)} assigned")
                else:
                    st.text(f"{agent_id}: No assignments")
        
        st.divider()
        
        # Current agent info
        st.subheader("Current Agent")
        st.markdown(f"**{agent_info['emoji']} {agent_type}**")
        
        st.divider()
        
        # Drone positions and observations
        st.subheader("Drone Info")
        for idx, agent_id in enumerate(st.session_state.env.agents):
            pos = st.session_state.env.agent_positions[agent_id]
            
            # Check if this drone rescued anyone
            rescued_marker = ""
            if st.session_state.infos and agent_id in st.session_state.infos:
                if st.session_state.infos[agent_id].get('rescued', False):
                    rescued_marker = " 🎉"
            
            with st.expander(f"{agent_id}: ({pos[0]}, {pos[1]}){rescued_marker}"):
                if st.session_state.observations and agent_id in st.session_state.observations:
                    obs = st.session_state.observations[agent_id]
                    obs_str = ", ".join([f"{o:.3f}" for o in obs[:4]])
                    if len(obs) > 4:
                        obs_str += f", ... ({len(obs)}D)"
                    st.text(f"Observation: [{obs_str}]")
                    
                    if st.session_state.infos and agent_id in st.session_state.infos:
                        info = st.session_state.infos[agent_id]
                        if 'nearest_survivor_distance' in info:
                            st.text(f"Distance: {info['nearest_survivor_distance']:.2f}")
                        if 'energy_cost' in info:
                            st.text(f"Energy: {info['energy_cost']:.4f} Wh")
                        if 'battery_soc' in info:
                            st.text(f"Battery: {info['battery_soc']*100:.1f}%")
                        if 'is_charging' in info:
                            st.text(f"Charging: {'Yes' if info['is_charging'] else 'No'}")
                        if 'assigned_survivors' in info:
                            st.text(f"Assignments: {info['assigned_survivors']}")
                        if 'charging_pad_distance' in info:
                            st.text(f"To charging pad: {info['charging_pad_distance']:.1f}")
                        # Calculate distance to charging pad for charging environment if not in info
                        elif env_type == "charging" and hasattr(st.session_state.env, 'charging_pad_position'):
                            pad_pos = st.session_state.env.charging_pad_position
                            agent_pos = st.session_state.env.agent_positions[agent_id]
                            pad_dist = abs(agent_pos[0] - pad_pos[0]) + abs(agent_pos[1] - pad_pos[1])
                            st.text(f"To charging pad: {pad_dist:.1f}")
        
        st.divider()
        
        # Control buttons
        st.subheader("Controls")
        
        col_btn1, col_btn2 = st.columns(2)
        
        with col_btn1:
            if st.button("▶️ Next Step", disabled=st.session_state.done, use_container_width=True):
                take_step()
                st.rerun()
        
        with col_btn2:
            if st.button("🔄 Reset", use_container_width=True):
                reset_simulation()
                st.rerun()
        
        if st.session_state.done:
            st.success("✅ Mission Complete!")
            if rescued == total_survivors:
                st.balloons()
        
        # Auto-step option
        st.divider()
        auto_step = st.checkbox("Auto-step (0.5 sec delay)")
        if auto_step and not st.session_state.done:
            import time
            time.sleep(0.5)
            take_step()
            st.rerun()
        
        # Batch run option
        st.divider()
        if st.button("🏃 Run Full Episode", use_container_width=True):
            with st.spinner("Running episode..."):
                while not st.session_state.done:
                    take_step()
                st.rerun()
    
    # Model comparison section
    st.divider()
    st.subheader("📊 Model Information")
    
    col_info1, col_info2, col_info3 = st.columns(3)
    
    with col_info1:
        st.markdown("""
        **Policy-Based Methods:**
        - **PPO**: On-policy, stable learning (Simple env)
        - **EMA-PPO**: Multi-agent PPO with coordination
        """)
    
    with col_info2:
        st.markdown("""
        **Value-Based Methods:**
        - **DQN**: Standard Q-learning (Both envs)
        - **Double DQN**: Reduces overestimation (Both envs)
        - **Dueling DQN**: Better value estimation (Both envs)
        """)
    
    with col_info3:
        st.markdown("""
        **Baselines:**
        - **Random**: Random actions (Both envs)
        - **Heuristic**: Rule-based decisions (Both envs)
        """)
    
    # Training information
    st.markdown("---")
    st.markdown("""
    **💡 Training Models:**
    
    Train all models using:
    ```bash
    python train_all.py --all
    ```
    
    Or train specific models:
    ```bash
    python train_all.py --ppo --ema-ppo
    python train_all.py --dqn-simple --dqn-landscape
    ```
    
    See `Execution.md` for detailed training commands.
    """)


if __name__ == '__main__':
    main()
