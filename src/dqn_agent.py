"""
Deep Q-Network (DQN) Agent for Multi-Agent Rescue

Implements DQN and variants:
- Vanilla DQN: Standard Q-learning with experience replay
- Double DQN: Reduces overestimation bias
- Dueling DQN: Separates value and advantage estimation
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from src.base_agent import BaseAgent


class QNetwork(nn.Module):
    """Standard Q-Network for DQN."""
    
    def __init__(self, obs_dim, action_dim, hidden_size=128):
        """Initialize Q-Network.
        
        Args:
            obs_dim: Dimension of observation space
            action_dim: Number of discrete actions
            hidden_size: Size of hidden layers
        """
        super(QNetwork, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, action_dim)
        )
    
    def forward(self, x):
        """Forward pass through network.
        
        Returns:
            Q-values for each action
        """
        return self.network(x)


class DuelingQNetwork(nn.Module):
    """Dueling DQN architecture separating value and advantage."""
    
    def __init__(self, obs_dim, action_dim, hidden_size=128):
        """Initialize Dueling Q-Network.
        
        Args:
            obs_dim: Dimension of observation space
            action_dim: Number of discrete actions
            hidden_size: Size of hidden layers
        """
        super(DuelingQNetwork, self).__init__()
        
        # Shared feature extractor
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 64),
            nn.ReLU()
        )
        
        # Value stream: V(s)
        self.value_head = nn.Linear(64, 1)
        
        # Advantage stream: A(s,a)
        self.advantage_head = nn.Linear(64, action_dim)
    
    def forward(self, x):
        """Forward pass through network.
        
        Returns:
            Q-values: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        """
        features = self.shared(x)
        
        # Value: V(s)
        value = self.value_head(features)
        
        # Advantage: A(s,a)
        advantage = self.advantage_head(features)
        
        # Combine: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        # This ensures that advantage has zero mean
        q_values = value + (advantage - advantage.mean(dim=-1, keepdim=True))
        
        return q_values


class ReplayBuffer:
    """Experience replay buffer for DQN."""
    
    def __init__(self, capacity=10000):
        """Initialize replay buffer.
        
        Args:
            capacity: Maximum number of transitions to store
        """
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """Sample a batch of transitions.
        
        Args:
            batch_size: Number of transitions to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        batch = random.sample(self.buffer, batch_size)
        
        # Convert to numpy arrays first for better performance
        states = torch.FloatTensor(np.array([e[0] for e in batch]))
        actions = torch.LongTensor(np.array([e[1] for e in batch]))
        rewards = torch.FloatTensor(np.array([e[2] for e in batch]))
        next_states = torch.FloatTensor(np.array([e[3] for e in batch]))
        dones = torch.FloatTensor(np.array([e[4] for e in batch]))
        
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        """Return current size of buffer."""
        return len(self.buffer)


class DQNAgent(BaseAgent):
    """Deep Q-Network agent for learning optimal rescue strategies.
    
    DQN advantages:
    - Off-policy learning (can learn from old experiences)
    - Experience replay for sample efficiency
    - Stable learning with target network
    - Works well with discrete action spaces
    """
    
    def __init__(
        self,
        agent_id,
        obs_dim,
        action_dim,
        learning_rate=0.0001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        replay_buffer_size=10000,
        batch_size=64,
        target_update_freq=100,
        variant="dqn",  # "dqn", "double_dqn", "dueling_dqn"
        hidden_size=128
    ):
        """Initialize DQN agent.
        
        Args:
            agent_id: Unique identifier for this agent
            obs_dim: Dimension of observation space
            action_dim: Number of discrete actions
            learning_rate: Learning rate for optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial epsilon for epsilon-greedy exploration
            epsilon_end: Final epsilon value
            epsilon_decay: Epsilon decay rate per episode
            replay_buffer_size: Size of experience replay buffer
            batch_size: Batch size for training
            target_update_freq: Frequency of target network updates (in steps)
            variant: DQN variant ("dqn", "double_dqn", "dueling_dqn")
            hidden_size: Size of hidden layers
        """
        super().__init__(agent_id)
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.variant = variant
        self.steps = 0
        
        # Device setup
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Select network architecture
        if variant == "dueling_dqn":
            self.q_network = DuelingQNetwork(obs_dim, action_dim, hidden_size).to(self.device)
            self.target_network = DuelingQNetwork(obs_dim, action_dim, hidden_size).to(self.device)
        else:
            self.q_network = QNetwork(obs_dim, action_dim, hidden_size).to(self.device)
            self.target_network = QNetwork(obs_dim, action_dim, hidden_size).to(self.device)
        
        # Initialize target network with same weights as online network
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.target_network.eval()  # Target network in eval mode
        
        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Experience replay buffer
        self.replay_buffer = ReplayBuffer(replay_buffer_size)
        
        # Loss function
        self.loss_fn = nn.MSELoss()
    
    def act(self, observation, training=True):
        """Select an action using epsilon-greedy policy.
        
        Args:
            observation: Current state observation
            training: Whether agent is in training mode (affects epsilon)
            
        Returns:
            Selected action
        """
        if training and random.random() < self.epsilon:
            # Random exploration
            return random.randrange(self.action_dim)
        
        # Greedy action selection
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
            q_values = self.q_network(obs_tensor)
            action = q_values.argmax().item()
        
        return action
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store a transition in the replay buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def learn(self, experience=None):
        """Update Q-network using a batch from replay buffer.
        
        Args:
            experience: Optional batch of transitions (for compatibility with BaseAgent).
                       If None, samples from replay buffer.
            
        Returns:
            Loss value
        """
        # Need enough samples in buffer
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample batch if not provided
        if experience is None:
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        else:
            states, actions, rewards, next_states, dones = experience
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)
        
        # Current Q-values: Q(s, a)
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1))
        
        # Compute target Q-values
        with torch.no_grad():
            if self.variant == "double_dqn" or self.variant == "dueling_dqn":
                # Double DQN: use online network to select action, target network to evaluate
                next_actions = self.q_network(next_states).argmax(1, keepdim=True)
                next_q_values = self.target_network(next_states).gather(1, next_actions)
            else:
                # Vanilla DQN: use target network for both selection and evaluation
                next_q_values = self.target_network(next_states).max(1, keepdim=True)[0]
            
            # Target: r + γ * Q_target(s', a') * (1 - done)
            target_q_values = rewards.unsqueeze(1) + (self.gamma * next_q_values * (1 - dones.unsqueeze(1)))
        
        # Compute loss
        loss = self.loss_fn(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        # Update target network periodically
        self.steps += 1
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        return loss.item()
    
    def update_epsilon(self):
        """Decay epsilon for epsilon-greedy exploration."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def save(self, filepath):
        """Save agent's Q-network and target network.
        
        Args:
            filepath: Path to save model
        """
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'epsilon': self.epsilon,
            'variant': self.variant,
            'obs_dim': self.obs_dim,
            'action_dim': self.action_dim
        }, filepath)
    
    def load(self, filepath):
        """Load agent's Q-network and target network.
        
        Args:
            filepath: Path to load model from
            
        Raises:
            RuntimeError: If observation dimensions don't match
        """
        # weights_only=False is safe here since we're loading our own saved models
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        
        # Check if observation dimensions match
        saved_obs_dim = checkpoint.get('obs_dim')
        if saved_obs_dim is not None and saved_obs_dim != self.obs_dim:
            raise RuntimeError(
                f"Observation dimension mismatch: model was trained with obs_dim={saved_obs_dim}, "
                f"but agent expects obs_dim={self.obs_dim}. "
                f"Make sure you're loading a model trained on the same environment."
            )
        
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        # Set to eval mode for evaluation
        self.q_network.eval()
        self.target_network.eval()

