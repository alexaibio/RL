"""
implements multiple bandit algorithms in one place, including:
  - ε-greedy
  - UCB (Upper Confidence Bound)
  - Gradient Bandits (with optional baseline)
  - Sample-averaged vs constant-step-size value updates
"""

import numpy as np
from tqdm import trange


class Bandit:
    # @k_arm:      N of arms
    # @epsilon:    probability for exploration in epsilon-greedy algorithm
    # @initial:    initial estimation for each action
    # @step_size:  constant step size for updating estimations
    # @sample_averages:   if True, use sample averages to update estimations instead of constant step size
    # @UCB_param:         if not None, use UCB algorithm to select action
    # @gradient:          if True, use gradient based bandit algorithm
    # @gradient_baseline: if True, use average reward as baseline for gradient based bandit algorithm

    def __init__(
            self, k_arm=10, epsilon=0., initial=0., step_size=0.1,
            sample_averages=False, UCB_param=None, gradient=False, gradient_baseline=False,
            true_reward=0.,      # Mean of the true reward distribution to be generated
            name=None
    ):
        self.k = k_arm
        self.step_size = step_size
        self.sample_averages = sample_averages
        self.indices = np.arange(self.k)
        self.time = 0
        self.UCB_param = UCB_param
        self.gradient = gradient
        self.gradient_baseline = gradient_baseline
        self.average_reward = 0
        self.true_reward = true_reward
        self.epsilon = epsilon
        self.initial = initial
        self.name = name or "Unnamed Bandit"
        print(f"Initialized Bandit: {self.name}")

    def reset(self):
        # generate a real reward for each action from Normal
        self.q_true = np.random.randn(self.k) + self.true_reward

        # set estimation for each action to initial
        self.q_estimation = np.zeros(self.k) + self.initial

        # reset # of chosen times for each action
        self.action_count = np.zeros(self.k)

        self.best_action = np.argmax(self.q_true)

        self.time = 0

    # chooses which action to take, depending on which algorithm is active (estimations are provided)
    def act(self):
        # default choice - an epsilon greedy, if epsilon is zero - go next
        if np.random.rand() < self.epsilon:
            return np.random.choice(self.indices)

        if self.UCB_param is not None:
            # добавляем к каждому estimation свой bonus
            UCB_estimation = self.q_estimation + self.UCB_param * np.sqrt(np.log(self.time + 1) / (self.action_count + 1e-5))

            # выбираем лучшую action
            q_best = np.max(UCB_estimation)
            return np.random.choice(np.where(UCB_estimation == q_best)[0])

        if self.gradient:
            exp_est = np.exp(self.q_estimation)     # q_estimation here is PREFERENCES H(a) not Q(a)
            self.action_prob = exp_est / np.sum(exp_est)    # softmax: probability of selecting action i.
            # randomly select an action (indices) according to distribution p
            return np.random.choice(self.indices, p=self.action_prob)

        q_best = np.max(self.q_estimation)      # default case: pure greedy

        # return one of the best actions (arms)
        return np.random.choice(np.where(self.q_estimation == q_best)[0])


    # take an action, update estimation for this action
    def step(self, action):
        # generate the reward under N(mean=real reward, var=1) for selected arm
        reward = np.random.randn() + self.q_true[action]

        # update time, count and average reward
        self.time += 1
        self.action_count[action] += 1
        self.average_reward += (reward - self.average_reward) / self.time

        if self.sample_averages:
            # update estimation using sample averages: Q(a) += (reward - Q(a)) / N(a)
            self.q_estimation[action] += (reward - self.q_estimation[action]) / self.action_count[action]
        elif self.gradient:
            # H(a) += α * (r - baseline) * (1 - π(a))
            # H(other) += α * (r - baseline) * (0 - π(other))
            one_hot = np.zeros(self.k)
            one_hot[action] = 1
            if self.gradient_baseline:
                baseline = self.average_reward
            else:
                baseline = 0
            self.q_estimation += self.step_size * (reward - baseline) * (one_hot - self.action_prob)
        else:
            # update estimation with constant step size - non stationary settings
            # Q(a) += α * (r - Q(a))
            self.q_estimation[action] += self.step_size * (reward - self.q_estimation[action])
        return reward


def simulate(runs, time, bandits):
    rewards = np.zeros((len(bandits), runs, time))
    best_action_counts = np.zeros(rewards.shape)

    for i, bandit in enumerate(bandits):
        for r in trange(runs):
            bandit.reset()      # for each run create a fresh bandit: generate q_true rewards, set initial estimations
            for t in range(time):
                action = bandit.act()           # выбираем action (arm) according to algorithm
                reward = bandit.step(action)    # update Value of Actions estimation, Q(a)
                rewards[i, r, t] = reward
                if action == bandit.best_action:
                    best_action_counts[i, r, t] = 1

    mean_best_action_counts = best_action_counts.mean(axis=1)
    mean_rewards = rewards.mean(axis=1)
    return mean_best_action_counts, mean_rewards


if __name__ == "__main__":
    bandit_configs = {
        # --- just with sample average ---
        "greedy": {
            "epsilon": 0,
            "sample_averages": True,
        },

        # --- Epsilon-Greedy with optimistic initial values (no sample average) ---
        # sample_averages=False is typically used for stationary problems with optimistic initial values to encourage early exploration.
        "epsilon_greedy_initial": {
            "epsilon": 0.1,
            "initial": 5,
            "sample_averages": False,
        },

        # --- Non-stationary problem: use constant step size ---
        # In stationary problems, we often use sample averages to estimate action values.
        # In non-stationary problems, we use a constant step size (like α = 0.1) to give more weight to recent rewards.
        "nonstationary_step": {
            "epsilon": 0.1,
            "step_size": 0.1,
            "sample_averages": False,
        },

        # --- UCB ---
        "ucb": {
            "epsilon": 0,
            "UCB_param": 2,
            "sample_averages": True,
        },

        # --- Gradient Bandit (no baseline) ---
        "gradient": {
            "gradient": True,
            "step_size": 0.1,
            "gradient_baseline": False,
        },

        # --- Gradient Bandit with baseline ---
        "gradient_baseline": {
            "gradient": True,
            "step_size": 0.4,
            "gradient_baseline": True,
        },
    }

    runs = 10
    time = 20
    bandit_name = 'gradient'
    bandits = [ Bandit(name=bandit_name, **bandit_configs[bandit_name]) ]

    best_action_counts, rewards = simulate(runs, time, bandits)


