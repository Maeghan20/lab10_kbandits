"""Reusable implementation for the 10-armed bandit lab."""
from dataclasses import dataclass
import numpy as np


class KArmedBandit:
    """Stationary k-armed Gaussian bandit environment."""

    def __init__(self, k=10, seed=None, true_values=None):
        self.k = int(k)
        self.rng = np.random.default_rng(seed)
        if true_values is None:
            self.q_star = self.rng.normal(0.0, 1.0, self.k)
        else:
            values = np.asarray(true_values, dtype=float)
            if values.shape != (self.k,):
                raise ValueError(f"true_values must have shape ({self.k},)")
            self.q_star = values.copy()

    def pull(self, action):
        """Pull one arm and return a reward sampled from N(q*(a), 1)."""
        if not 0 <= int(action) < self.k:
            raise ValueError("action must be between 0 and k-1")
        return float(self.rng.normal(self.q_star[int(action)], 1.0))

    def optimal_action(self):
        """Return one randomly selected optimal arm if there is a tie."""
        best = np.flatnonzero(self.q_star == self.q_star.max())
        return int(self.rng.choice(best))


@dataclass
class BanditAgent:
    k: int = 10
    epsilon: float = 0.0
    seed: int = 0

    def __post_init__(self):
        if not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be between 0 and 1")
        self.rng = np.random.default_rng(self.seed)
        self.q_estimates = np.zeros(self.k, dtype=float)
        self.action_counts = np.zeros(self.k, dtype=int)

    def select_action(self):
        """Epsilon-greedy action selection with random tie-breaking."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.k))
        candidates = np.flatnonzero(self.q_estimates == self.q_estimates.max())
        return int(self.rng.choice(candidates))

    def update(self, action, reward):
        """Sample-average incremental update: Q <- Q + (R-Q)/N(a)."""
        self.action_counts[action] += 1
        n = self.action_counts[action]
        self.q_estimates[action] += (reward - self.q_estimates[action]) / n


def _random_argmax_rows(values, rng):
    """Random tie-breaking argmax for a 2-D array (one row per problem)."""
    maxima = values.max(axis=1, keepdims=True)
    ties = values == maxima
    scores = rng.random(values.shape)
    scores[~ties] = -1.0
    return scores.argmax(axis=1)


def run_stationary_experiment(n_problems=2000, steps=1000, k=10, seed=42):
    """Vectorized simulation of greedy and two epsilon-greedy agents."""
    master = np.random.default_rng(seed)
    q_star = master.normal(0.0, 1.0, size=(n_problems, k))
    optimal = q_star.argmax(axis=1)

    configs = [("Greedy (ε=0)", 0.0), ("ε-greedy (ε=0.01)", 0.01),
               ("ε-greedy (ε=0.1)", 0.1)]
    results = {}
    for agent_index, (name, epsilon) in enumerate(configs):
        rng = np.random.default_rng(seed + 1000 + agent_index)
        estimates = np.zeros((n_problems, k), dtype=float)
        counts = np.zeros((n_problems, k), dtype=np.int32)
        reward_curve = np.zeros(steps, dtype=float)
        optimal_curve = np.zeros(steps, dtype=float)

        for t in range(steps):
            explore = rng.random(n_problems) < epsilon
            actions = _random_argmax_rows(estimates, rng)
            random_actions = rng.integers(0, k, size=n_problems)
            actions[explore] = random_actions[explore]

            rows = np.arange(n_problems)
            rewards = rng.normal(q_star[rows, actions], 1.0)
            counts[rows, actions] += 1
            estimates[rows, actions] += (
                rewards - estimates[rows, actions]
            ) / counts[rows, actions]

            reward_curve[t] = rewards.mean()
            optimal_curve[t] = 100.0 * np.mean(actions == optimal)

        results[name] = {
            "average_reward": reward_curve,
            "optimal_action_pct": optimal_curve,
            "epsilon": epsilon,
        }
    return results


def run_nonstationary_comparison(n_problems=500, steps=1000, k=10,
                                 epsilon=0.1, alpha=0.1, seed=2026):
    """Self-learning extension: random-walk q*; compare sample average vs constant alpha."""
    master = np.random.default_rng(seed)
    initial = master.normal(0.0, 1.0, size=(n_problems, k))
    outputs = {}
    for label, constant_step in [
        ("Sample average", False),
        (f"Constant step size (α={alpha})", True),
    ]:
        rng = np.random.default_rng(seed + (1 if constant_step else 0))
        q_star = initial.copy()
        estimates = np.zeros((n_problems, k), dtype=float)
        counts = np.zeros((n_problems, k), dtype=np.int32)
        rewards_over_time = np.zeros(steps)
        optimal_over_time = np.zeros(steps)
        for t in range(steps):
            best = _random_argmax_rows(estimates, rng)
            explore = rng.random(n_problems) < epsilon
            random_actions = rng.integers(0, k, size=n_problems)
            actions = best
            actions[explore] = random_actions[explore]
            rows = np.arange(n_problems)
            rewards = rng.normal(q_star[rows, actions], 1.0)
            counts[rows, actions] += 1
            if constant_step:
                estimates[rows, actions] += alpha * (
                    rewards - estimates[rows, actions]
                )
            else:
                estimates[rows, actions] += (
                    rewards - estimates[rows, actions]
                ) / counts[rows, actions]
            rewards_over_time[t] = rewards.mean()
            optimal_over_time[t] = 100 * np.mean(
                actions == q_star.argmax(axis=1)
            )
            q_star += rng.normal(0.0, 0.01, size=q_star.shape)
        outputs[label] = {
            "average_reward": rewards_over_time,
            "optimal_action_pct": optimal_over_time,
        }
    return outputs
