import numpy as np
from tqdm import tqdm

from policy_definition import (
    POLICY_PLAYER, POLICY_DEALER, ACTION_STAND,
    target_policy_player, behavior_policy_player, get_card, card_value
)

def initialize_player(initial_state=None):
    """
    Initialize the player's starting hand.
    If initial_state is given, return directly from it. Otherwise, keep hitting until reaching at least 12.
    """
    player_sum = 0
    usable_ace_player = False

    if initial_state is not None:
        usable_ace_player, player_sum, dealer_card1 = initial_state
        return usable_ace_player, player_sum, dealer_card1

    # Random start: hit until player_sum >= 12
    while player_sum < 12:
        card = get_card()
        player_sum += card_value(card)

        # If the sum goes over 21, it must be two aces (22) → downgrade one
        if player_sum > 21:
            assert player_sum == 22
            player_sum -= 10
        else:
            usable_ace_player = usable_ace_player or (card == 1)

    dealer_card1 = get_card()  # visible dealer card
    return usable_ace_player, player_sum, dealer_card1


def initialize_dealer(dealer_card1, initial_state=None):
    """
    Initialize the dealer's starting hand (two cards).
    """
    dealer_card2 = get_card()
    dealer_sum = card_value(dealer_card1) + card_value(dealer_card2)
    usable_ace_dealer = 1 in (dealer_card1, dealer_card2)

    # Adjust for double-ace (22 → 12)
    if dealer_sum > 21:
        assert dealer_sum == 22
        dealer_sum -= 10

    return dealer_sum, dealer_card2, usable_ace_dealer


def play(policy_player, initial_state:tuple=None, initial_action=None):
    """
    Simulate one play of
      - player (with target_policy_player)
      - with dealer (POLICY_DEALER)

    @inputs:
        - @policy_player: specify policy for player
        - @initial_state: [whether player has a usable Ace, sum of player's cards, one card of dealer]
        - @initial_action: the initial action

    @returns:
     - The initial state of the game (usable ace flag, player sum, dealer visible card)
     - reward: Game outcome for the player (+1, 0, -1)
     - player_trajectory: A list of (state, action) pairs for the player — used for Monte Carlo learning
    """


    # --- initialize player (and dealer's first card if initial_state not given)
    usable_ace_player, player_sum, dealer_card1 = initialize_player(initial_state)

    # --- initialize dealer fully (both cards, usable ace, sum)
    dealer_sum, dealer_card2, usable_ace_dealer = initialize_dealer(dealer_card1, initial_state)

    # --- initial game state
    state = [usable_ace_player, player_sum, dealer_card1]
    player_trajectory = []      # trajectory of player


    ########## game starts #########

    ##### 1 - player's turn
    while True:
        # 1 - get action according to policy
        if initial_action is not None:
            action = initial_action
            initial_action = None       # use initial status only once
        else:
            # or get action based on current sum
            action = policy_player(usable_ace_player, player_sum, dealer_card1)

        # track player's trajectory for importance sampling
        player_trajectory.append([(usable_ace_player, player_sum, dealer_card1), action])

        if action == ACTION_STAND:
            break

        # 2 - if hit, get new card
        card = get_card()

        # Adjust for Aces (convert to 1 if sum > 21)
        ace_count = int(usable_ace_player)
        if card == 1:
            ace_count += 1
        player_sum += card_value(card)

        while player_sum > 21 and ace_count:
            player_sum -= 10
            ace_count -= 1

        # player busts
        if player_sum > 21:
            return state, -1, player_trajectory

        assert player_sum <= 21
        usable_ace_player = (ace_count == 1)


    #### 2 - dealer's turn
    while True:
        # get action based on current sum
        action = POLICY_DEALER[dealer_sum]
        if action == ACTION_STAND:
            break

        # if hit, get a new card
        new_card = get_card()
        ace_count = int(usable_ace_dealer)
        if new_card == 1:
            ace_count += 1
        dealer_sum += card_value(new_card)

        # If the dealer has a usable ace, use it as 1 to avoid busting and continue.
        while dealer_sum > 21 and ace_count:
            dealer_sum -= 10
            ace_count -= 1
        # dealer busts
        if dealer_sum > 21:
            return state, 1, player_trajectory
        usable_ace_dealer = (ace_count == 1)

    # end of episode - win or loose
    assert player_sum <= 21 and dealer_sum <= 21
    if player_sum > dealer_sum:
        return state, 1, player_trajectory
    elif player_sum == dealer_sum:
        return state, 0, player_trajectory
    else:
        return state, -1, player_trajectory



if __name__ == "__main__":

    ##### Play one game
    # initial_state = (False, 15, 10)  #  (usable Ace, player sum, dealer card)

    state, reward, trajectory = play(policy_player=target_policy_player)

    print(f" Initial State (usable_ace, player_sum, dealer_card): {state}")
    print(f"    Game Outcome (1 = win, 0 = draw, -1 = loss): {reward}")

    print("\n Player Trajectory (state, action):")
    for step in trajectory:
        print(step)


