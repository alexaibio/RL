from tqdm import tqdm
import numpy as np
from policy_definition import target_policy_player
from simulate_play import play

############ Monte Carlo Sample with On-Policy
def monte_carlo_on_policy(episodes):
    """
    Monte Carlo evaluation function - every-visit (not just first-visit).
    Run many simulated games.
    Estimates the Value Function of the fixed on-policy player strategy (evaluate or improve the policy you are actually using to generate episodes.)
    output:  a state-value function Vπ(s) for that policy.
    """

    # state space:  two 10×10 grids (remember, state= [usable Ace(0/1), player sum, dealer card]):
    #  - player dimension: sum from 12 to 21
    #  - dealer dimension: card number
    # usable ace is second dimension
    states_usable_ace = np.zeros((10, 10))          # keep total return
    states_no_usable_ace = np.zeros((10, 10))

    states_usable_ace_count = np.ones((10, 10))     # keep visit count
    states_no_usable_ace_count = np.ones((10, 10))

    for i in tqdm(range(0, episodes)):
        _, reward, player_trajectory = play(target_policy_player)

        # update estimates
        for (usable_ace, player_sum, dealer_card), _ in player_trajectory:
            player_sum -= 12    # Shift indices so they fit into 0–9 arrays
            dealer_card -= 1
            if usable_ace:
                states_usable_ace_count[player_sum, dealer_card] += 1
                states_usable_ace[player_sum, dealer_card] += reward
            else:
                states_no_usable_ace_count[player_sum, dealer_card] += 1
                states_no_usable_ace[player_sum, dealer_card] += reward

    # empirical estimate of the value function under the policy
    V_pi_S = states_usable_ace / states_usable_ace_count, states_no_usable_ace / states_no_usable_ace_count
    return V_pi_S


if __name__ == "__main__":
    episodes = 500  # number of episodes to sample

    ######## On-Policy evaluation
    values_usable, values_no_usable = monte_carlo_on_policy(episodes)

    # Show results (here just a small printout, but you could also plot them)
    print("\n=== State Values with Usable Ace ===")
    print(values_usable)

    print("\n=== State Values without Usable Ace ===")
    print(values_no_usable)