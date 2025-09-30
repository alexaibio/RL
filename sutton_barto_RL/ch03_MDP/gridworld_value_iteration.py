import numpy as np


#### Grid World definition
WORLD_SIZE = 5
A_POS = [0, 1]
A_PRIME_POS = [4, 1]
B_POS = [0, 3]
B_PRIME_POS = [2, 3]
DISCOUNT = 0.9

TELEPORT_A_REWARD = 10
TELEPORT_B_REWARD = 5
OUT_OF_GRID_REWARD = -1
REGULAR_MOVE_REWARD = 0



# ACTION definition: left, up, right, down
ACTIONS = [np.array([0, -1]),   # move left - reduce "y" coordinate
           np.array([-1, 0]),   # move up
           np.array([0, 1]),    # move right
           np.array([1, 0])]    # mode down
ACTIONS_FIGS=[ '←', '↑', '→', '↓']

ACTION_PROB = 0.25


def _env_step_dynamic_function_deterministic(state, action):
    """
    one step of iterative Bellman equation solution
    with complete knowledge of environment - returns the exact next state and reward deterministically.
    """
    if state == A_POS:
        return A_PRIME_POS, TELEPORT_A_REWARD       # 10
    if state == B_POS:
        return B_PRIME_POS, TELEPORT_B_REWARD       # 5

    next_state = (np.array(state) + action).tolist()
    x, y = next_state

    if x < 0 or x >= WORLD_SIZE or y < 0 or y >= WORLD_SIZE:
        reward = OUT_OF_GRID_REWARD         # out of the grid move, -1
        next_state = state
    else:
        reward = REGULAR_MOVE_REWARD          # normal move, 0
    return next_state, reward


def calculate_state_value_uniform_policy():
    """
    It is a specific case of policy evaluation
    here
    - Deterministic environment ⇒ for each (s, a) there’s only one next state s' and one reward r
    - so deterministic function = 1 for one outcome, zero for others
    - here environment is not stochastic, it is deterministic!
    """
    value = np.zeros((WORLD_SIZE, WORLD_SIZE))

    while True:
        # keep iteration until convergence
        new_value = np.zeros_like(value)    # new zero array with same dimensions
        for i in range(WORLD_SIZE):
            for j in range(WORLD_SIZE):
                for action in ACTIONS:
                    (next_i, next_j), reward = _env_step_dynamic_function_deterministic([i, j], action)
                    # bellman equation
                    new_value[i, j] += ACTION_PROB * (reward + DISCOUNT * value[next_i, next_j])
        if np.sum(np.abs(value - new_value)) < 1e-4:
            #print new_value array
            break
        value = new_value

    print("Optimal State Values under Equiprobable Policy:\n")
    for i in range(WORLD_SIZE):
        for j in range(WORLD_SIZE):
            print(f"{value[i, j]:6.2f}", end=' ')
        print()

    return value


def policy_optimization():
    """
    policy optimization using Value Iteration - NOT POLICY evaluation!
    """
    value = np.zeros((WORLD_SIZE, WORLD_SIZE))
    while True:
        # keep iteration until convergence
        new_value = np.zeros_like(value)
        for i in range(WORLD_SIZE):
            for j in range(WORLD_SIZE):
                values = []
                for action in ACTIONS:
                    (next_i, next_j), reward = _env_step_dynamic_function_deterministic([i, j], action)
                    # value iteration - EXPECTED UPDATE - complete knowledge of environment
                    values.append(reward + DISCOUNT * value[next_i, next_j])

                # instead of summing up we choose max - improve the value estimates by Bellman optimality equation:
                new_value[i, j] = np.max(values)

        if np.sum(np.abs(new_value - value)) < 1e-4:
            break
        value = new_value

        # --- Step 2: extract Optimal Policy π*(s) ---
        policy = np.full((WORLD_SIZE, WORLD_SIZE), -1)  # -1 indicates undefined

        for i in range(WORLD_SIZE):
            for j in range(WORLD_SIZE):
                if [i, j] == A_POS or [i, j] == B_POS:
                    continue  # no policy needed at teleport positions because all actions are equal in reward

                # for every state
                best_action = None
                best_value = -np.inf
                for idx, action in enumerate(ACTIONS):
                    (next_i, next_j), reward = _env_step_dynamic_function_deterministic([i, j], action)    # get next state and reward
                    action_value = reward + DISCOUNT * value[next_i, next_j]
                    if action_value > best_value:
                        best_value = action_value
                        best_action = idx

                policy[i, j] = best_action      # keep the best action as policy

        # --- Print V* ---
        print("\nOptimal State Values (V*):\n")
        for i in range(WORLD_SIZE):
            for j in range(WORLD_SIZE):
                print(f"{value[i, j]:6.2f}", end=" ")
            print()

        # --- Print π*(s) using arrows ---
        print("\nDerived Optimal Policy (→ ↑ ← ↓):\n")
        for i in range(WORLD_SIZE):
            for j in range(WORLD_SIZE):
                if [i, j] == A_POS or [i, j] == B_POS:
                    print(" G ", end=" ")  # Goal or teleport
                else:
                    a_idx = policy[i, j]
                    print(f" {ACTIONS_FIGS[a_idx]} " if a_idx != -1 else " . ", end=" ")
            print()

        return value, policy


if __name__ == "__main__":

    # evaluate all state values for uniform policy
    optimal_values = calculate_state_value_uniform_policy()

    # policy optimization
    policy_optimization()

