import numpy as np

# Actions: ← ↑ → ↓
ACTIONS = [np.array([0, -1]),   # move coordinate to left
           np.array([-1, 0]),
           np.array([0, 1]),
           np.array([1, 0])]
ACTIONS_FIGS = ['←', '↑', '→', '↓']

# Rewards
DISCOUNT = 0.9
REWARD_GOAL = 10
REWARD_STEP = -0.04
REWARD_WALL = -1
REWARD_TRAP = -10

def create_maze_env():
    # 0 = empty, 1 = wall, 'G' = goal, 'T' = trap
    # object allows to mix integers and strings in numpy
    maze = np.array([
        [0,    0,    0,    0,   'G'],
        [0,    1,    1,    0,    1 ],
        [0,    0,    0,    0,    0 ],
        [0,    1,    0,    1,    0 ],
        [0,    0,   'T',   0,    0 ]
    ], dtype=object)

    rows, cols = maze.shape
    return maze, rows, cols


def _maze_env_step_dynamic_function_deterministic(state, action, maze: np.array, rows, cols):
    """
    Return new position and reward ofter moving from old state with action
    Complete knowledge about environment - know next step and reward at any time
    """
    i, j = state
    next_i, next_j = i + action[0], j + action[1]

    # if next position is inside maze
    if (0 <= next_i < rows and 0 <= next_j < cols):
        cell = maze[next_i, next_j]
        if cell == 1:
            return (i, j), REWARD_WALL      # stay at the same cell
        elif cell == 'G':
            return (next_i, next_j), REWARD_GOAL
        elif cell == 'T':
            return (next_i, next_j), REWARD_TRAP
        else:
            return (next_i, next_j), REWARD_STEP
    else:
        return (i, j), REWARD_WALL      # hit boundary, stay at the same cell


def value_iteration_maze_policy_optimization(maze, rows, cols):
    """
    Expected Update
    Complete environment
    """
    value = np.zeros((rows, cols))
    policy = np.full((rows, cols), -1)

    while True:
        new_value = np.copy(value)
        for i in range(rows):
            for j in range(cols):
                if maze[i, j] in [1, 'G', 'T']:
                    continue    # skip fixed states because we cannot stay there

                best_value = -np.inf
                # evaluate each action out of current state
                for idx, action in enumerate(ACTIONS):
                    (next_i, next_j), reward = _maze_env_step_dynamic_function_deterministic((i, j), action, maze, rows, cols)
                    # Expected Update rule
                    action_value = reward + DISCOUNT * value[next_i, next_j]

                    # save best action for policy
                    if action_value > best_value:
                        best_value = action_value
                        policy[i, j] = idx
                new_value[i, j] = best_value

        if np.sum(np.abs(new_value - value)) < 1e-4:
            break
        value = new_value

    return value, policy


def print_results(value, policy, maze):
    rows, cols = value.shape
    print("\nOptimal State Values (V*):\n")
    for i in range(rows):
        for j in range(cols):
            if maze[i, j] == 1:
                print("#####", end=" ")
            elif maze[i, j] == 'G':
                print(" GOL ", end=" ")
            elif maze[i, j] == 'T':
                print(" TRP ", end=" ")
            else:
                print(f"{value[i, j]:5.2f}", end=" ")
        print()

    print("\nOptimal Policy (→ ↑ ← ↓):\n")
    for i in range(rows):
        for j in range(cols):
            if maze[i, j] == 1:
                print("#####", end=" ")
            elif maze[i, j] == 'G':
                print("  G  ", end=" ")
            elif maze[i, j] == 'T':
                print("  X  ", end=" ")  # Trap cell
            else:
                a = policy[i, j]
                print(f"  {ACTIONS_FIGS[a]}  " if a != -1 else "  .  ", end=" ")
        print()


if __name__ == "__main__":
    maze, rows, cols = create_maze_env()
    value, policy = value_iteration_maze_policy_optimization(maze, rows, cols)
    print_results(value, policy, maze)


