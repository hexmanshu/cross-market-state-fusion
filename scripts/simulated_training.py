#!/usr/bin/env python3
"""
Simulated RL training for CI validation.

Uses synthetic market data to validate that the training loop works correctly
on x86 Linux (GitHub Actions runners). This does NOT produce a useful trading
model - it's purely for testing the training infrastructure.

Usage:
    python scripts/simulated_training.py --steps 1024 --output training.db
"""
import argparse
import sqlite3
import time
import numpy as np
from dataclasses import dataclass
from typing import Optional, Dict

# Add parent directory to path for imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from strategies.base import MarketState, Action


class SimulatedMarket:
    """Generates synthetic market states for training validation."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.step_count = 0
        self.prob = 0.5
        self.binance_price = 100_000.0  # BTC-like
        self.episode_length = 60  # ~15 min at 4 ticks/min
        self.prob_history = []

    def reset(self) -> MarketState:
        """Reset to new episode (new 15-min market)."""
        self.step_count = 0
        self.prob = 0.5 + self.rng.normal(0, 0.05)
        self.prob = np.clip(self.prob, 0.1, 0.9)
        self.binance_price = 100_000.0 * (1 + self.rng.normal(0, 0.02))
        self.prob_history = [self.prob]
        return self._get_state()

    def step(self, action: Action) -> tuple:
        """Execute action and return (next_state, reward, done)."""
        self.step_count += 1

        # Simulate price movement with momentum and mean reversion
        trend = 0.001 * np.sign(self.prob - 0.5)  # Mean revert to 0.5
        noise = self.rng.normal(0, 0.02)
        momentum = 0.3 * (self.prob - self.prob_history[-1]) if len(self.prob_history) > 1 else 0

        self.prob += noise + momentum - trend
        self.prob = np.clip(self.prob, 0.01, 0.99)
        self.prob_history.append(self.prob)

        # Binance price correlation
        self.binance_price *= (1 + self.rng.normal(0, 0.001))

        # Simple reward based on action and price direction
        prob_change = self.prob - self.prob_history[-2]
        if action == Action.BUY:
            reward = prob_change * 10  # Reward if prob went up
        elif action == Action.SELL:
            reward = -prob_change * 10  # Reward if prob went down
        else:
            reward = -0.001  # Small penalty for holding (encourage action)

        done = self.step_count >= self.episode_length
        if done:
            # Final resolution: did we end UP (>0.5) or DOWN (<0.5)?
            final_result = 1 if self.prob > 0.5 else 0
            reward += (final_result - 0.5) * 2  # Bonus/penalty for correct prediction

        return self._get_state(), reward, done

    def _get_state(self) -> MarketState:
        """Generate MarketState from current simulation."""
        time_remaining = max(0, 1 - self.step_count / self.episode_length)

        # Generate plausible order book state
        spread = self.rng.uniform(0.01, 0.05)
        mid = self.prob
        best_bid = mid - spread / 2
        best_ask = mid + spread / 2

        # Generate random but reasonable features
        return MarketState(
            asset="BTC-SIM",
            prob=self.prob,
            time_remaining=time_remaining,
            best_bid=best_bid,
            best_ask=best_ask,
            spread=spread,
            order_book_imbalance_l1=self.rng.uniform(-1, 1),
            order_book_imbalance_l5=self.rng.uniform(-1, 1),
            binance_price=self.binance_price,
            binance_change=self.rng.normal(0, 0.01),
            prob_history=list(self.prob_history[-50:]),  # Keep last 50
            has_position=False,
            position_side=None,
            position_pnl=0.0,
            returns_1m=self.rng.normal(0, 0.01),
            returns_5m=self.rng.normal(0, 0.02),
            returns_10m=self.rng.normal(0, 0.03),
            trade_flow_imbalance=self.rng.uniform(-1, 1),
            cvd=self.rng.normal(0, 100),
            cvd_acceleration=self.rng.normal(0, 10),
            trade_intensity=self.rng.exponential(2),
            large_trade_flag=float(self.rng.random() < 0.1),
            realized_vol_5m=self.rng.exponential(0.02),
            vol_expansion=self.rng.uniform(0.5, 2.0),
            vol_regime=self.rng.uniform(-1, 1),
            trend_regime=self.rng.uniform(-1, 1),
        )


class TrainingDatabase:
    """SQLite database for storing training metrics."""

    def __init__(self, path: str):
        self.conn = sqlite3.connect(path)
        self._create_tables()

    def _create_tables(self):
        """Create tables for training data."""
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS training_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                start_time TEXT NOT NULL,
                end_time TEXT,
                total_steps INTEGER,
                total_episodes INTEGER,
                total_updates INTEGER,
                final_reward_mean REAL,
                backend TEXT
            );

            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                episode_num INTEGER,
                steps INTEGER,
                total_reward REAL,
                final_prob REAL,
                timestamp TEXT,
                FOREIGN KEY (run_id) REFERENCES training_runs(id)
            );

            CREATE TABLE IF NOT EXISTS ppo_updates (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                update_num INTEGER,
                policy_loss REAL,
                value_loss REAL,
                entropy REAL,
                approx_kl REAL,
                clip_fraction REAL,
                explained_variance REAL,
                timestamp TEXT,
                FOREIGN KEY (run_id) REFERENCES training_runs(id)
            );

            CREATE TABLE IF NOT EXISTS step_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER,
                step_num INTEGER,
                action INTEGER,
                reward REAL,
                prob REAL,
                time_remaining REAL,
                timestamp TEXT,
                FOREIGN KEY (run_id) REFERENCES training_runs(id)
            );
        """)
        self.conn.commit()

    def start_run(self, backend: str) -> int:
        """Start a new training run, return run ID."""
        cursor = self.conn.execute(
            "INSERT INTO training_runs (start_time, backend) VALUES (datetime('now'), ?)",
            (backend,)
        )
        self.conn.commit()
        return cursor.lastrowid

    def log_episode(self, run_id: int, episode_num: int, steps: int,
                    total_reward: float, final_prob: float):
        """Log episode completion."""
        self.conn.execute(
            """INSERT INTO episodes (run_id, episode_num, steps, total_reward, final_prob, timestamp)
               VALUES (?, ?, ?, ?, ?, datetime('now'))""",
            (run_id, episode_num, steps, total_reward, final_prob)
        )
        self.conn.commit()

    def log_update(self, run_id: int, update_num: int, metrics: Dict[str, float]):
        """Log PPO update metrics."""
        self.conn.execute(
            """INSERT INTO ppo_updates
               (run_id, update_num, policy_loss, value_loss, entropy, approx_kl,
                clip_fraction, explained_variance, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, datetime('now'))""",
            (run_id, update_num, metrics.get("policy_loss", 0),
             metrics.get("value_loss", 0), metrics.get("entropy", 0),
             metrics.get("approx_kl", 0), metrics.get("clip_fraction", 0),
             metrics.get("explained_variance", 0))
        )
        self.conn.commit()

    def log_step_sample(self, run_id: int, step_num: int, action: int,
                        reward: float, prob: float, time_remaining: float):
        """Log a sample of steps (not all, to save space)."""
        self.conn.execute(
            """INSERT INTO step_samples
               (run_id, step_num, action, reward, prob, time_remaining, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, datetime('now'))""",
            (run_id, step_num, action, reward, prob, time_remaining)
        )
        self.conn.commit()

    def end_run(self, run_id: int, total_steps: int, total_episodes: int,
                total_updates: int, final_reward_mean: float):
        """Mark training run as complete."""
        self.conn.execute(
            """UPDATE training_runs
               SET end_time = datetime('now'),
                   total_steps = ?,
                   total_episodes = ?,
                   total_updates = ?,
                   final_reward_mean = ?
               WHERE id = ?""",
            (total_steps, total_episodes, total_updates, final_reward_mean, run_id)
        )
        self.conn.commit()

    def close(self):
        """Close database connection."""
        self.conn.close()


def main():
    parser = argparse.ArgumentParser(description="Simulated RL training for CI")
    parser.add_argument("--steps", type=int, default=1024,
                        help="Total training steps")
    parser.add_argument("--output", type=str, default="training_results.db",
                        help="Output SQLite database path")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    print(f"Starting simulated training: {args.steps} steps")
    print(f"Output database: {args.output}")

    # Import strategy (will auto-detect PyTorch on Linux)
    from strategies import _detect_rl_backend, _get_rl_strategy_class

    backend = _detect_rl_backend()
    print(f"Using RL backend: {backend}")

    RLStrategy = _get_rl_strategy_class()
    strategy = RLStrategy()
    strategy.train()

    # Initialize
    market = SimulatedMarket(seed=args.seed)
    db = TrainingDatabase(args.output)
    run_id = db.start_run(backend)

    # Training loop
    total_steps = 0
    total_episodes = 0
    total_updates = 0
    episode_rewards = []

    state = market.reset()
    episode_reward = 0
    episode_steps = 0

    start_time = time.time()

    while total_steps < args.steps:
        # Get action
        action = strategy.act(state)

        # Step environment
        next_state, reward, done = market.step(action)
        episode_reward += reward
        episode_steps += 1
        total_steps += 1

        # Store experience
        strategy.store(state, action, reward, next_state, done)

        # Log sample every 100 steps
        if total_steps % 100 == 0:
            db.log_step_sample(
                run_id, total_steps, action.value,
                reward, state.prob, state.time_remaining
            )

        # Try to update
        metrics = strategy.update()
        if metrics is not None:
            total_updates += 1
            db.log_update(run_id, total_updates, metrics)
            print(f"  Update {total_updates}: "
                  f"policy_loss={metrics['policy_loss']:.4f}, "
                  f"entropy={metrics['entropy']:.4f}, "
                  f"kl={metrics['approx_kl']:.4f}")

        state = next_state

        if done:
            total_episodes += 1
            episode_rewards.append(episode_reward)
            db.log_episode(run_id, total_episodes, episode_steps,
                           episode_reward, market.prob)

            if total_episodes % 10 == 0:
                avg_reward = np.mean(episode_rewards[-10:])
                elapsed = time.time() - start_time
                steps_per_sec = total_steps / elapsed
                print(f"Episode {total_episodes}: "
                      f"reward={episode_reward:.2f}, "
                      f"avg10={avg_reward:.2f}, "
                      f"steps={total_steps}, "
                      f"updates={total_updates}, "
                      f"speed={steps_per_sec:.1f} steps/s")

            # Reset for next episode
            state = market.reset()
            episode_reward = 0
            episode_steps = 0

    # Finalize
    final_reward_mean = np.mean(episode_rewards[-10:]) if episode_rewards else 0
    db.end_run(run_id, total_steps, total_episodes, total_updates, final_reward_mean)
    db.close()

    elapsed = time.time() - start_time
    print(f"\nTraining complete!")
    print(f"  Total steps: {total_steps}")
    print(f"  Total episodes: {total_episodes}")
    print(f"  Total PPO updates: {total_updates}")
    print(f"  Final avg reward: {final_reward_mean:.3f}")
    print(f"  Time: {elapsed:.1f}s ({total_steps/elapsed:.1f} steps/s)")
    print(f"  Database: {args.output}")


if __name__ == "__main__":
    main()
