import numpy as np

# actions: hit or stand
ACTION_HIT = 0
ACTION_STAND = 1  #  "strike" in the book
ACTIONS = [ACTION_HIT, ACTION_STAND]

################ policy for player: what to do
# в зависимости от набранных очков - что делать
POLICY_PLAYER = np.zeros(22, dtype=np.int)

# если на руках меньше 12 - то всегда надо hit - так как перебрать невозможно
# дальеш полиси тоже аггресивная - всегда hit до 20
for i in range(12, 20):
    POLICY_PLAYER[i] = ACTION_HIT
POLICY_PLAYER[20] = ACTION_STAND
POLICY_PLAYER[21] = ACTION_STAND

# Target policy = the one we want to evaluate/improve (above).
# очень простая полиси - мы игнорируем usable_ace_player и dealer_card
def target_policy_player(usable_ace_player, player_sum, dealer_card):
    return POLICY_PLAYER[player_sum]


# Behavior policy = the one used to generate episodes during training.
# picks HIT or STAND at random with 50% probability
def behavior_policy_player(usable_ace_player, player_sum, dealer_card):
    if np.random.binomial(1, 0.5) == 1:
        return ACTION_STAND
    return ACTION_HIT


################### policy for dealer
POLICY_DEALER = np.zeros(22)

# dealer всегда hit до 17 - потом всегда stand - очень простая полиси
for i in range(12, 17):
    POLICY_DEALER[i] = ACTION_HIT
for i in range(17, 22):
    POLICY_DEALER[i] = ACTION_STAND

# get a new card: simulates drawing a random card
def get_card():
    card = np.random.randint(1, 14)   # get random card: 1 to 13 (Ace=1 to King=13)
    card = min(card, 10)                        # Face cards count as 10
    return card

# get the value of a card (11 for ace).
def card_value(card_id):
    return 11 if card_id == 1 else card_id
