#!/usr/bin/env python3
"""
PyTorch-based PPO (Proximal Policy Optimization) strategy.

Cross-platform alternative to rl_mlx.py for x86 Linux/Windows.
Designed for CPU training on GitHub Actions runners.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import List, Dict, Optional
from dataclasses import dataclass
from .base import Strategy, MarketState, Action

# Use CPU by default (works everywhere, model is tiny)
DEVICE = torch.device("cpu")


@dataclass
class Experience:
    """Single experience tuple."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool
    log_prob: float
    value: float


class Actor(nn.Module):
    """Policy network: state -> action probabilities."""

    def __init__(self, input_dim: int = 18, hidden_size: int = 128, output_dim: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns action probabilities."""
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        logits = self.fc3(h)
        probs = F.softmax(logits, dim=-1)
        return probs


class Critic(nn.Module):
    """Value network: state -> expected return."""

    def __init__(self, input_dim: int = 18, hidden_size: int = 128):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass. Returns value estimate."""
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        value = self.fc3(h)
        return value


class RLStrategy(Strategy):
    """PPO-based strategy with actor-critic architecture using PyTorch."""

    def __init__(
        self,
        input_dim: int = 18,
        hidden_size: int = 128,
        lr_actor: float = 1e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coef: float = 0.10,
        value_coef: float = 0.5,
        max_grad_norm: float = 0.5,
        buffer_size: int = 512,
        batch_size: int = 64,
        n_epochs: int = 10,
        target_kl: float = 0.02,
    ):
        super().__init__("rl")
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.output_dim = 3  # BUY, HOLD, SELL

        # Hyperparameters
        self.lr_actor = lr_actor
        self.lr_critic = lr_critic
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_grad_norm = max_grad_norm
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.target_kl = target_kl

        # Networks
        self.actor = Actor(input_dim, hidden_size, self.output_dim).to(DEVICE)
        self.critic = Critic(input_dim, hidden_size).to(DEVICE)

        # Optimizers
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic)

        # Experience buffer
        self.experiences: List[Experience] = []

        # Running stats for reward normalization
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_count = 0

        # For storing last action's log prob and value
        self._last_log_prob = 0.0
        self._last_value = 0.0

    def act(self, state: MarketState) -> Action:
        """Select action using current policy."""
        features = state.to_features()
        features_t = torch.tensor(features.reshape(1, -1), dtype=torch.float32, device=DEVICE)

        with torch.no_grad():
            probs = self.actor(features_t)
            value = self.critic(features_t)

        probs_np = probs[0].cpu().numpy()
        value_np = float(value[0, 0].cpu().numpy())

        if self.training:
            # Sample from distribution
            action_idx = np.random.choice(self.output_dim, p=probs_np)
        else:
            # Greedy
            action_idx = int(np.argmax(probs_np))

        # Store for experience collection
        self._last_log_prob = float(np.log(probs_np[action_idx] + 1e-8))
        self._last_value = value_np

        return Action(action_idx)

    def store(self, state: MarketState, action: Action, reward: float,
              next_state: MarketState, done: bool):
        """Store experience for training."""
        # Update running reward stats for normalization
        self.reward_count += 1
        delta = reward - self.reward_mean
        self.reward_mean += delta / self.reward_count
        self.reward_std = np.sqrt(
            ((self.reward_count - 1) * self.reward_std**2 + delta * (reward - self.reward_mean))
            / max(1, self.reward_count)
        )

        # Normalize reward
        norm_reward = (reward - self.reward_mean) / (self.reward_std + 1e-8)

        exp = Experience(
            state=state.to_features(),
            action=action.value,
            reward=norm_reward,
            next_state=next_state.to_features(),
            done=done,
            log_prob=self._last_log_prob,
            value=self._last_value,
        )
        self.experiences.append(exp)

        # Limit buffer size
        if len(self.experiences) > self.buffer_size:
            self.experiences = self.experiences[-self.buffer_size:]

    def _compute_gae(self, rewards: np.ndarray, values: np.ndarray,
                     dones: np.ndarray, next_value: float) -> tuple:
        """Compute Generalized Advantage Estimation."""
        n = len(rewards)
        advantages = np.zeros(n)
        returns = np.zeros(n)

        gae = 0
        for t in reversed(range(n)):
            if t == n - 1:
                next_val = next_value
            else:
                next_val = values[t + 1]

            # TD error
            delta = rewards[t] + self.gamma * next_val * (1 - dones[t]) - values[t]

            # GAE
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * gae
            advantages[t] = gae
            returns[t] = advantages[t] + values[t]

        return advantages, returns

    def update(self) -> Optional[Dict[str, float]]:
        """Update policy using PPO."""
        if len(self.experiences) < self.buffer_size:
            return None

        # Convert experiences to arrays
        states = np.array([e.state for e in self.experiences], dtype=np.float32)
        actions = np.array([e.action for e in self.experiences], dtype=np.int64)
        rewards = np.array([e.reward for e in self.experiences], dtype=np.float32)
        dones = np.array([e.done for e in self.experiences], dtype=np.float32)
        old_log_probs = np.array([e.log_prob for e in self.experiences], dtype=np.float32)
        old_values = np.array([e.value for e in self.experiences], dtype=np.float32)

        # Compute next value for GAE
        next_state_t = torch.tensor(
            self.experiences[-1].next_state.reshape(1, -1),
            dtype=torch.float32,
            device=DEVICE
        )
        with torch.no_grad():
            next_value = float(self.critic(next_state_t)[0, 0].cpu().numpy())

        # Compute advantages and returns
        advantages, returns = self._compute_gae(rewards, old_values, dones, next_value)

        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to PyTorch tensors
        states_t = torch.tensor(states, dtype=torch.float32, device=DEVICE)
        actions_t = torch.tensor(actions, dtype=torch.int64, device=DEVICE)
        old_log_probs_t = torch.tensor(old_log_probs, dtype=torch.float32, device=DEVICE)
        advantages_t = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
        returns_t = torch.tensor(returns, dtype=torch.float32, device=DEVICE)
        old_values_t = torch.tensor(old_values, dtype=torch.float32, device=DEVICE)

        n_samples = len(self.experiences)
        all_metrics = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }

        # Multiple epochs over the data
        for epoch in range(self.n_epochs):
            # Shuffle indices
            indices = np.random.permutation(n_samples)

            epoch_kl = 0.0
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                batch_idx = indices[start:end]

                # Get batch
                batch_states = states_t[batch_idx]
                batch_actions = actions_t[batch_idx]
                batch_old_log_probs = old_log_probs_t[batch_idx]
                batch_advantages = advantages_t[batch_idx]
                batch_returns = returns_t[batch_idx]
                batch_old_values = old_values_t[batch_idx]

                # Forward pass - Actor
                probs = self.actor(batch_states)

                # Get log probs for taken actions
                selected_probs = probs[torch.arange(len(batch_actions)), batch_actions]
                log_probs = torch.log(selected_probs + 1e-8)

                # PPO clipped objective
                ratio = torch.exp(log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * batch_advantages
                policy_loss = -torch.mean(torch.minimum(surr1, surr2))

                # Entropy bonus (encourages exploration)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1)
                entropy_mean = torch.mean(entropy)
                actor_loss = policy_loss - self.entropy_coef * entropy_mean

                # Metrics
                with torch.no_grad():
                    approx_kl = torch.mean(batch_old_log_probs - log_probs)
                    clip_frac = torch.mean(
                        ((ratio < 1 - self.clip_epsilon) | (ratio > 1 + self.clip_epsilon)).float()
                    )

                # Update actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.max_grad_norm)
                self.actor_optimizer.step()

                # Forward pass - Critic
                values = self.critic(batch_states).squeeze()

                # Value loss with clipping (PPO2 style)
                values_clipped = batch_old_values + torch.clamp(
                    values - batch_old_values, -self.clip_epsilon, self.clip_epsilon
                )
                value_loss1 = (batch_returns - values) ** 2
                value_loss2 = (batch_returns - values_clipped) ** 2
                critic_loss = 0.5 * torch.mean(torch.maximum(value_loss1, value_loss2))

                # Update critic
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.max_grad_norm)
                self.critic_optimizer.step()

                # Record metrics
                all_metrics["policy_loss"].append(float(policy_loss.detach().cpu().numpy()))
                all_metrics["value_loss"].append(float(critic_loss.detach().cpu().numpy()))
                all_metrics["entropy"].append(float(entropy_mean.detach().cpu().numpy()))
                all_metrics["approx_kl"].append(float(approx_kl.cpu().numpy()))
                all_metrics["clip_fraction"].append(float(clip_frac.cpu().numpy()))

                epoch_kl += float(approx_kl.cpu().numpy())
                n_batches += 1

            # Early stopping on KL divergence
            avg_kl = epoch_kl / max(1, n_batches)
            if avg_kl > self.target_kl:
                print(f"  [RL] Early stop epoch {epoch}, KL={avg_kl:.4f}")
                break

        # Clear buffer after update
        self.experiences.clear()

        # Compute explained variance
        y_pred = old_values
        y_true = returns
        var_y = np.var(y_true)
        explained_var = 1 - np.var(y_true - y_pred) / (var_y + 1e-8) if var_y > 0 else 0.0

        return {
            "policy_loss": np.mean(all_metrics["policy_loss"]),
            "value_loss": np.mean(all_metrics["value_loss"]),
            "entropy": np.mean(all_metrics["entropy"]),
            "approx_kl": np.mean(all_metrics["approx_kl"]),
            "clip_fraction": np.mean(all_metrics["clip_fraction"]),
            "explained_variance": explained_var,
        }

    def reset(self):
        """Clear experience buffer."""
        self.experiences.clear()

    def save(self, path: str):
        """Save model and training state."""
        weights_path = path.replace(".npz", "") + ".safetensors"

        # Try safetensors first, fall back to torch.save
        try:
            from safetensors.torch import save_file
            state_dict = {}
            for name, param in self.actor.named_parameters():
                state_dict[f"actor.{name}"] = param.data
            for name, param in self.critic.named_parameters():
                state_dict[f"critic.{name}"] = param.data
            save_file(state_dict, weights_path)
        except ImportError:
            # Fall back to torch native format
            torch_path = path.replace(".npz", "") + ".pt"
            torch.save({
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
            }, torch_path)

        # Save stats separately
        stats_path = path.replace(".npz", "") + "_stats.npz"
        np.savez(
            stats_path,
            reward_mean=self.reward_mean,
            reward_std=self.reward_std,
            reward_count=self.reward_count,
        )

    def load(self, path: str):
        """Load model and training state."""
        weights_path = path.replace(".npz", "") + ".safetensors"
        torch_path = path.replace(".npz", "") + ".pt"

        # Try safetensors first
        try:
            from safetensors.torch import load_file
            state_dict = load_file(weights_path)

            # Extract actor and critic weights
            actor_dict = {}
            critic_dict = {}
            for key, value in state_dict.items():
                if key.startswith("actor."):
                    actor_dict[key.replace("actor.", "")] = value
                elif key.startswith("critic."):
                    critic_dict[key.replace("critic.", "")] = value

            self.actor.load_state_dict(actor_dict)
            self.critic.load_state_dict(critic_dict)
        except (ImportError, FileNotFoundError):
            # Fall back to torch native format
            import os
            if os.path.exists(torch_path):
                checkpoint = torch.load(torch_path, map_location=DEVICE)
                self.actor.load_state_dict(checkpoint["actor"])
                self.critic.load_state_dict(checkpoint["critic"])
            else:
                raise FileNotFoundError(f"No model found at {weights_path} or {torch_path}")

        # Load stats
        stats_path = path.replace(".npz", "") + "_stats.npz"
        stats = np.load(stats_path)
        self.reward_mean = float(stats["reward_mean"])
        self.reward_std = float(stats["reward_std"])
        self.reward_count = int(stats["reward_count"])
