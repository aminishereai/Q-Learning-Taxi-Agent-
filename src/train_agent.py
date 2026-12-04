"""Tabular Q-learning agent for Gymnasium's Taxi-v3.

Usage (from the repo root):
    python src/train_agent.py            # train, evaluate, save curve + Q-table
"""

from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")  # save plots without needing a display
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MEDIA_DIR = ROOT / "media"
# Gymnasium 1.4 renamed Taxi-v3 to Taxi-v4; use whichever this install provides.
ENV_ID = "Taxi-v4" if "Taxi-v4" in gym.registry else "Taxi-v3"


def train_taxi(episodes=5000, max_steps=200, lr=0.1, gamma=0.99,
               epsilon=1.0, epsilon_decay=0.999, epsilon_min=0.05, seed=0):
    """Train a Q-table with epsilon-greedy exploration. Returns (q_table, rewards_per_episode)."""
    env = gym.make(ENV_ID)
    rng = np.random.default_rng(seed)

    q_table = np.zeros((env.observation_space.n, env.action_space.n))
    rewards_per_episode = []

    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total_reward = 0

        for _ in range(max_steps):
            # epsilon-greedy action selection
            if rng.random() < epsilon:
                action = int(rng.integers(env.action_space.n))
            else:
                action = int(np.argmax(q_table[state]))

            new_state, reward, terminated, truncated, _ = env.step(action)

            # Q-learning update; a terminal state has no future value to bootstrap from
            future = 0.0 if terminated else np.max(q_table[new_state])
            q_table[state, action] += lr * (reward + gamma * future - q_table[state, action])

            total_reward += reward
            state = new_state
            if terminated or truncated:
                break

        epsilon = max(epsilon_min, epsilon * epsilon_decay)
        rewards_per_episode.append(total_reward)

        if (episode + 1) % 500 == 0:
            avg = np.mean(rewards_per_episode[-100:])
            print(f"Episode {episode + 1}/{episodes}  avg reward (last 100): {avg:7.2f}  epsilon: {epsilon:.3f}")

    env.close()
    return q_table, rewards_per_episode


def evaluate(q_table, episodes=1000, max_steps=200, seed=10_000):
    """Run the greedy policy (no exploration). Returns (success_rate, mean_reward, mean_steps)."""
    env = gym.make(ENV_ID)
    successes, rewards, steps = 0, [], []
    for episode in range(episodes):
        state, _ = env.reset(seed=seed + episode)
        total, step = 0, 0
        for step in range(1, max_steps + 1):
            state, reward, terminated, truncated, _ = env.step(int(np.argmax(q_table[state])))
            total += reward
            if terminated or truncated:
                break
        successes += int(terminated)
        rewards.append(total)
        steps.append(step)
    env.close()
    return successes / episodes, float(np.mean(rewards)), float(np.mean(steps))


def plot_curve(rewards, path, window=100):
    plt.figure(figsize=(10, 5))
    plt.plot(rewards, alpha=0.3, label="Reward per episode")
    moving = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.plot(range(window - 1, len(rewards)), moving, color="red", label=f"{window}-episode moving average")
    plt.xlabel("Episode")
    plt.ylabel("Total reward")
    plt.title(f"Q-learning on {ENV_ID}")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)


if __name__ == "__main__":
    q_table, rewards = train_taxi()

    success_rate, mean_reward, mean_steps = evaluate(q_table)
    print(f"\nGreedy policy over 1000 unseen episodes: success {success_rate:.1%}, "
          f"mean reward {mean_reward:.2f}, mean steps {mean_steps:.1f}")

    MEDIA_DIR.mkdir(exist_ok=True)
    plot_curve(rewards, MEDIA_DIR / "training_curve.png")
    np.save(ROOT / "q_table.npy", q_table)
    print(f"Saved {MEDIA_DIR / 'training_curve.png'} and q_table.npy")
