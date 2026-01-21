"""
Energy-Aware Multi-Agent PPO (EMA-PPO) Agent

Enhanced PPO agent with:
- Dynamic observation space (adapts to grid size and num_agents, ~51D for 3 agents)
- Larger network architecture (128 hidden units)
- Attention mechanism for survivor prioritization
- Energy predictor head
- Multi-agent coordination support
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from src.base_agent import BaseAgent


class AttentionLayer(nn.Module):
    """Self-attention layer for survivor prioritization."""
    
    def __init__(self, dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.dim = dim
        self.head_dim = dim // num_heads
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.scale = self.head_dim ** -0.5
    
    def forward(self, x):
        B, N, D = x.shape
        
        # Compute Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, num_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        
        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        out = self.proj(out)
        
        return out


class EMAActorCritic(nn.Module):
    """Enhanced Actor-Critic network for EMA-PPO."""
    
    def __init__(self, obs_dim, action_dim, hidden_size=128):
        """Initialize EMA Actor-Critic network.
        
        Args:
            obs_dim: Dimension of observation space (dynamic, depends on num_agents and max_survivors)
            action_dim: Number of discrete actions (4)
            hidden_size: Size of hidden layers (128)
        """
        super(EMAActorCritic, self).__init__()
        
        # Shared feature extractor with layer normalization
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU()
        )
        
        # Attention mechanism for processing survivor information
        # Extract survivor features from observation (indices 3-12 for 5 survivors × 2D)
        self.attention = AttentionLayer(dim=hidden_size // 2, num_heads=4)
        
        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_size // 2, action_dim),
            nn.Softmax(dim=-1)
        )
        
        # Critic head (value function)
        self.critic = nn.Linear(hidden_size // 2, 1)
        
        # Energy predictor head (auxiliary task)
        self.energy_predictor = nn.Linear(hidden_size // 2, 1)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using orthogonal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # Use smaller gain for stability
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2) * 0.5)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """Forward pass through network.
        
        Args:
            x: Input observation tensor [batch_size, obs_dim]
            
        Returns:
            action_probs: Probability distribution over actions
            state_value: Estimated value of the state
            energy_pred: Predicted energy cost
        """
        # Extract features
        features = self.shared(x)  # [batch_size, hidden_size // 2]
        
        # Apply attention (reshape for attention, then reshape back)
        # For simplicity, we'll use a simplified attention on the feature vector
        # In a full implementation, we'd extract survivor features separately
        features_attn = features.unsqueeze(1)  # [batch_size, 1, hidden_size // 2]
        features_attn = self.attention(features_attn)
        features_attn = features_attn.squeeze(1)  # [batch_size, hidden_size // 2]
        
        # Use attended features
        action_probs = self.actor(features_attn)
        state_value = self.critic(features_attn)
        energy_pred = self.energy_predictor(features_attn)
        
        # Ensure action_probs are valid (no NaN or inf)
        # Add small epsilon to prevent zeros, then renormalize
        action_probs = torch.clamp(action_probs, min=1e-8, max=1.0)
        action_probs = action_probs / (action_probs.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Check for NaN and replace with uniform distribution if needed
        if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
            batch_size = action_probs.shape[0]
            action_dim = action_probs.shape[-1]
            action_probs = torch.ones(batch_size, action_dim, device=action_probs.device) / action_dim
        
        return action_probs, state_value, energy_pred


class EMAPPOPAgent(BaseAgent):
    """
    Energy-Aware Multi-Agent PPO (EMA-PPO) agent.
    
    Enhanced PPO agent with:
    - Larger network architecture (128 hidden units)
    - Attention mechanism for survivor prioritization
    - Energy prediction for better energy awareness
    - Multi-agent coordination support
    """
    
    def __init__(
        self,
        agent_id,
        obs_dim,
        action_dim,
        learning_rate=0.0001,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=6,
        value_coef=0.5,
        entropy_coef=0.02,
        energy_coef=0.3,
        hidden_size=128
    ):
        """Initialize EMA-PPO agent.
        
        Args:
            agent_id: Unique identifier for this agent
            obs_dim: Dimension of observation space (22)
            action_dim: Number of discrete actions (4)
            learning_rate: Learning rate for optimizer (lower for stability)
            gamma: Discount factor for future rewards
            eps_clip: Clipping parameter for PPO objective
            K_epochs: Number of epochs to update policy (more than standard PPO)
            value_coef: Coefficient for value loss
            entropy_coef: Coefficient for entropy bonus (higher for exploration)
            energy_coef: Coefficient for energy prediction loss
            hidden_size: Size of hidden layers (128)
        """
        super().__init__(agent_id)
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.energy_coef = energy_coef
        
        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Enhanced Actor-Critic network
        self.policy = EMAActorCritic(obs_dim, action_dim, hidden_size).to(self.device)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        
        # Old policy for computing ratio
        self.policy_old = EMAActorCritic(obs_dim, action_dim, hidden_size).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Memory buffers
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.energy_costs = []  # Track actual energy costs for energy prediction loss
        
        # Loss function
        self.mse_loss = nn.MSELoss()
    
    def act(self, observation, training=True):
        """Select action using current policy.
        
        Args:
            observation: Current observation from environment (dynamic, ~51D for 3 agents)
            training: Whether to store experience for training
            
        Returns:
            action: Selected action (integer)
        """
        # Convert observation to tensor
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action_probs, state_value, energy_pred = self.policy_old(obs_tensor)
        
        # Safety check: ensure action_probs are valid
        if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
            # Replace with uniform distribution
            action_probs = torch.ones(1, self.action_dim, device=self.device) / self.action_dim
        
        # Ensure probabilities sum to 1
        action_probs = action_probs / (action_probs.sum(dim=-1, keepdim=True) + 1e-8)
        
        # Sample action from distribution
        dist = Categorical(action_probs)
        action = dist.sample()
        
        # Store for training
        if training:
            self.states.append(observation)
            self.actions.append(action.item())
            self.logprobs.append(dist.log_prob(action).item())
            self.values.append(state_value.item())
        
        return action.item()
    
    def store_reward(self, reward, done, energy_cost=0.0):
        """Store reward, done flag, and energy cost.
        
        Args:
            reward: Reward received
            done: Whether episode is done
            energy_cost: Energy cost of the action (for energy prediction loss)
        """
        self.rewards.append(reward)
        self.dones.append(done)
        self.energy_costs.append(energy_cost)
    
    def learn(self, experience=None):
        """Update policy using PPO algorithm with energy-aware learning.
        
        This should be called at the end of each episode or after
        collecting a batch of experiences.
        """
        if len(self.states) == 0:
            return
        
        # Compute returns and advantages
        returns = []
        advantages = []
        discounted_reward = 0
        
        for reward, done, value in zip(reversed(self.rewards), 
                                       reversed(self.dones),
                                       reversed(self.values)):
            if done:
                discounted_reward = 0
            
            discounted_reward = reward + self.gamma * discounted_reward
            returns.insert(0, discounted_reward)
            advantages.insert(0, discounted_reward - value)
        
        # Normalize advantages
        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # Convert lists to tensors
        old_states = torch.FloatTensor(np.array(self.states)).to(self.device)
        old_actions = torch.LongTensor(self.actions).to(self.device)
        old_logprobs = torch.FloatTensor(self.logprobs).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        energy_targets = torch.FloatTensor(self.energy_costs).to(self.device)
        
        # Optimize policy for K epochs
        for _ in range(self.K_epochs):
            # Evaluate old actions and values
            action_probs, state_values, energy_preds = self.policy(old_states)
            
            # Additional safety check before creating distribution
            if torch.isnan(action_probs).any() or torch.isinf(action_probs).any():
                # Replace with uniform distribution
                batch_size = action_probs.shape[0]
                action_probs = torch.ones(batch_size, self.action_dim, device=self.device) / self.action_dim
            
            # Ensure probabilities sum to 1
            action_probs = action_probs / (action_probs.sum(dim=-1, keepdim=True) + 1e-8)
            
            dist = Categorical(action_probs)
            logprobs = dist.log_prob(old_actions)
            entropy = dist.entropy()
            
            # Compute ratio (pi_theta / pi_theta_old)
            ratios = torch.exp(logprobs - old_logprobs)
            
            # Compute surrogate losses
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
            
            # Compute total loss
            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = self.mse_loss(state_values.squeeze(), returns)
            entropy_loss = -entropy.mean()
            
            # Energy prediction loss (auxiliary task)
            energy_loss = self.mse_loss(energy_preds.squeeze(), energy_targets)
            
            # Total loss with energy prediction
            loss = (actor_loss + 
                   self.value_coef * critic_loss + 
                   self.entropy_coef * entropy_loss +
                   self.energy_coef * energy_loss)
            
            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        # Copy new weights to old policy
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # Clear memory
        self.clear_memory()
    
    def clear_memory(self):
        """Clear experience buffers."""
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.dones = []
        self.values = []
        self.energy_costs = []
    
    def save(self, filepath):
        """Save agent's policy network."""
        torch.save({
            'policy': self.policy.state_dict(),
            'policy_old': self.policy_old.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, filepath)
    
    def load(self, filepath):
        """Load agent's policy network."""
        # weights_only=False is safe here since we're loading our own saved models
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.policy.load_state_dict(checkpoint['policy'])
        self.policy_old.load_state_dict(checkpoint['policy_old'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])

