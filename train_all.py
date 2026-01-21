#!/usr/bin/env python3
"""
Minimal Training Script for Project Argus

Train all models mentioned in Execution.md with a single command.
Supports quick test mode and selective training.
"""

import sys
import subprocess
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def run_command(cmd, description):
    """Run a training command and handle errors."""
    print(f"\n{'='*60}")
    print(f"🚀 {description}")
    print(f"{'='*60}")
    print(f"Command: {' '.join(cmd)}\n")
    
    try:
        result = subprocess.run(cmd, check=True, cwd=project_root)
        print(f"\n✅ {description} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} failed with exit code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠️  {description} interrupted by user")
        return False


def train_ppo(episodes=1000, quick=False):
    """Train PPO agent by calling training function directly."""
    if quick:
        episodes = 50
    
    try:
        from src.training.train_ppo import train_ppo as train_ppo_func
        import torch
        
        print(f"\n{'='*60}")
        print(f"🚀 PPO Training ({episodes} episodes)")
        print(f"{'='*60}\n")
        
        if torch.cuda.is_available():
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}\n")
        else:
            print("⚠️  Using CPU (training will be slower)\n")
        
        train_ppo_func(
            num_episodes=episodes,
            max_steps=100,
            update_freq=1,
            save_freq=100
        )
        print(f"\n✅ PPO Training ({episodes} episodes) completed successfully!")
        return True
    except Exception as e:
        print(f"\n❌ PPO Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def train_ema_ppo(episodes=1000, quick=False):
    """Train EMA-PPO agent by calling training function directly."""
    if quick:
        episodes = 50
    
    try:
        from src.training.train_ema_ppo import train_ema_ppo as train_ema_ppo_func
        import torch
        
        print(f"\n{'='*60}")
        print(f"🚀 EMA-PPO Training ({episodes} episodes)")
        print(f"{'='*60}\n")
        
        if torch.cuda.is_available():
            print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}\n")
        else:
            print("⚠️  Using CPU (training will be slower)\n")
        
        train_ema_ppo_func(
            num_episodes=episodes,
            max_steps=200,  # Increased for landscape environment complexity
            batch_size=4,
            save_freq=100,
            num_agents=3
        )
        print(f"\n✅ EMA-PPO Training ({episodes} episodes) completed successfully!")
        return True
    except Exception as e:
        print(f"\n❌ EMA-PPO Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def train_dqn_variants(env_type="simple", episodes=1500, quick=False, agents=None):
    """Train all DQN variants on specified environment."""
    if quick:
        episodes = 50
    
    if agents is None:
        # Use 3 agents for all environments (multi-agent support)
        agents = 3
    
    variants = ["dqn", "double_dqn", "dueling_dqn"]
    results = []
    
    for variant in variants:
        cmd = [
            "python", "src/training/train_dqn.py",
            "--env", env_type,
            "--variant", variant,
            "--episodes", str(episodes),
            "--agents", str(agents)
        ]
        success = run_command(
            cmd, 
            f"{variant.replace('_', ' ').title()} on {env_type} environment ({episodes} episodes, {agents} agents)"
        )
        results.append(success)
    
    return all(results)


def main():
    parser = argparse.ArgumentParser(
        description="Train all Project Argus models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test (50 episodes each)
  python train_all.py --quick
  
  # Train all models with default episodes
  python train_all.py --all
  
  # Train only PPO and EMA-PPO
  python train_all.py --ppo --ema-ppo
  
  # Train only DQN variants on simple environment (3 agents)
  python train_all.py --dqn-simple
  
  # Train only DQN variants on landscape environment (3 agents)
  python train_all.py --dqn-landscape
  
  # Train only DQN variants on coordinated environment (3 agents)
  python train_all.py --dqn-coordinated
  
  # Train only DQN variants on charging environment (3 agents)
  python train_all.py --dqn-charging
  
  # Custom episodes
  python train_all.py --all --episodes 2000
        """
    )
    
    # Model selection
    parser.add_argument("--all", action="store_true", 
                       help="Train all models")
    parser.add_argument("--ppo", action="store_true",
                       help="Train PPO agent")
    parser.add_argument("--ema-ppo", action="store_true",
                       help="Train EMA-PPO agent")
    parser.add_argument("--dqn-simple", action="store_true",
                       help="Train all DQN variants on simple environment")
    parser.add_argument("--dqn-landscape", action="store_true",
                       help="Train all DQN variants on landscape environment")
    parser.add_argument("--dqn-coordinated", action="store_true",
                       help="Train all DQN variants on coordinated environment")
    parser.add_argument("--dqn-charging", action="store_true",
                       help="Train all DQN variants on charging environment")
    
    # Training options
    parser.add_argument("--episodes", type=int, default=None,
                       help="Number of episodes (overrides defaults)")
    parser.add_argument("--quick", action="store_true",
                       help="Quick test mode (50 episodes each)")
    
    args = parser.parse_args()
    
    # If no specific models selected, show help
    if not any([args.all, args.ppo, args.ema_ppo, args.dqn_simple, args.dqn_landscape, args.dqn_coordinated, args.dqn_charging]):
        parser.print_help()
        print("\n⚠️  No models selected. Use --all to train all models or select specific ones.")
        return
    
    # Determine episodes (use optimal defaults based on comparison results)
    if args.episodes:
        ppo_episodes = args.episodes
        ema_ppo_episodes = args.episodes
        dqn_simple_episodes = args.episodes
    else:
        # Optimal episodes based on comparison results
        ppo_episodes = 2000  # PPO needs more episodes for good performance
        ema_ppo_episodes = 2000  # EMA-PPO requires extensive training
        dqn_simple_episodes = 2000  # DQN variants benefit from more training
        dqn_landscape_episodes = 1500  # Landscape env
        dqn_coordinated_episodes = 1500  # Coordinated env, similar to simple but with coordination
        dqn_charging_episodes = 1500  # Charging env
        
        if args.quick:
            ppo_episodes = 50
            ema_ppo_episodes = 50
            dqn_simple_episodes = 50
            dqn_landscape_episodes = 50
            dqn_coordinated_episodes = 50
            dqn_charging_episodes = 50
    
    print("="*60)
    print("🎓 Project Argus - Training All Models")
    print("="*60)
    print(f"Quick mode: {args.quick}")
    if args.episodes:
        print(f"Episodes: {args.episodes}")
    print()
    
    results = []
    
    # Train PPO
    if args.all or args.ppo:
        results.append(train_ppo(ppo_episodes, args.quick))
    
    # Train EMA-PPO
    if args.all or args.ema_ppo:
        results.append(train_ema_ppo(ema_ppo_episodes, args.quick))
    
    # Train DQN variants on simple environment
    if args.all or args.dqn_simple:
        results.append(train_dqn_variants("simple", dqn_simple_episodes, args.quick, agents=3))
    
    # Train DQN variants on landscape environment
    if args.all or args.dqn_landscape:
        results.append(train_dqn_variants("landscape", dqn_landscape_episodes, args.quick, agents=3))
    
    # Train DQN variants on coordinated environment
    if args.all or args.dqn_coordinated:
        results.append(train_dqn_variants("coordinated", dqn_coordinated_episodes, args.quick, agents=3))
    
    # Train DQN variants on charging environment
    if args.all or args.dqn_charging:
        results.append(train_dqn_variants("charging", dqn_charging_episodes, args.quick, agents=3))
    
    # Summary
    print("\n" + "="*60)
    print("📊 Training Summary")
    print("="*60)
    
    successful = sum(results)
    total = len(results)
    
    if successful == total:
        print(f"✅ All {total} training tasks completed successfully!")
    else:
        print(f"⚠️  {successful}/{total} training tasks completed successfully")
        print(f"❌ {total - successful} training task(s) failed")
    
    print("\n💡 Next steps:")
    print("   1. Check training plots in results/ directory")
    print("   2. Evaluate models: python experiments/compare_models.py")
    print("   3. Run demo: streamlit run demo/streamlit_demo.py")


if __name__ == "__main__":
    main()

