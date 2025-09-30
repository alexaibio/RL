
import numpy as np
from scipy.stats import poisson


# maximum # of cars in each location
MAX_CARS = 5

# maximum # of cars to move during night
MAX_MOVE_OF_CARS = 2

lambda_RENTAL_REQUEST_FIRST_LOC = 3    # expectation for rental requests in first location
lambda_RENTAL_REQUEST_SECOND_LOC = 4   # expectation for rental requests in second location
RETURNS_FIRST_LOC = 3   # expectation for # of cars returned in first location
RETURNS_SECOND_LOC = 2  # expectation for # of cars returned in second location

DISCOUNT = 0.9

RENTAL_CREDIT = 10      # credit earned by a car
MOVE_CAR_COST = 2       # cost of moving a car


# all possible actions
actions = np.arange(-MAX_MOVE_OF_CARS, MAX_MOVE_OF_CARS + 1)

# An up bound for poisson distribution
# If n is greater than this value, then the probability of getting n is truncated to 0
POISSON_UPPER_BOUND = 5

# Probability for poisson distribution
# @lam: lambda should be less than 10 for this function
poisson_cache = dict()


def poisson_probability(n, lam):
    """
    Compute a poisson probability of n car's rental
      with memoization: trading memory for speed - since this prob must be computed many times
      we can cache it because poisson.pmf is deterministic
    """
    global poisson_cache
    key = n * 10 + lam
    if key not in poisson_cache:
        poisson_cache[key] = poisson.pmf(n, lam)
    return poisson_cache[key]


def expected_return__action_value_under_policy(state, action, state_value_matrix, constant_returned_cars):
    """
    Expected Return calculation
        q_pi(s,a) - action-value function under a fixed policy PI

    @state: [3,2] - first location, second location
    @action: +1 - moving cars 1->2
             -1 - moving cars 2->1
    @stateValue: state value matrix - NOTE it is MAX_CARS x MAX_CARS, do not confuse with transition matrix!
    @constant_returned_cars:  if set True, model is simplified such that the # of cars returned in daytime becomes constant
            rather than a random value from poisson distribution, which will reduce calculation time
            and leave the optimal policy/value state matrix almost the same
    """

    returns = 0.0                               # initialize total return for (s,a), accumulate here later
    returns -= MOVE_CAR_COST * abs(action)      # first contribution to return: cost for moving cars (if any)

    # moving cars
    NUM_OF_CARS_FIRST_LOC = min(state[0] - action, MAX_CARS)
    NUM_OF_CARS_SECOND_LOC = min(state[1] + action, MAX_CARS)

    # simulate all possible combinations of rental requests at the two locations - get probabilities
    for rental_request_first_loc in range(POISSON_UPPER_BOUND):
        for rental_request_second_loc in range(POISSON_UPPER_BOUND):
            # JOINT probability for current combination of rental requests P(r1) * P(r2)
            prob = (
                    poisson_probability(rental_request_first_loc, lambda_RENTAL_REQUEST_FIRST_LOC) *
                    poisson_probability(rental_request_second_loc, lambda_RENTAL_REQUEST_SECOND_LOC)
            )

            num_of_cars_first_loc = NUM_OF_CARS_FIRST_LOC
            num_of_cars_second_loc = NUM_OF_CARS_SECOND_LOC

            # valid rental requests should be less than actual # of de-facto cars
            valid_rental_first_loc = min(num_of_cars_first_loc, rental_request_first_loc)
            valid_rental_second_loc = min(num_of_cars_second_loc, rental_request_second_loc)

            # get credits for renting
            reward = (valid_rental_first_loc + valid_rental_second_loc) * RENTAL_CREDIT
            num_of_cars_first_loc -= valid_rental_first_loc
            num_of_cars_second_loc -= valid_rental_second_loc

            if constant_returned_cars:
                # deterministic returned cars: those cars can be used for renting tomorrow
                returned_cars_first_loc = RETURNS_FIRST_LOC
                returned_cars_second_loc = RETURNS_SECOND_LOC
                num_of_cars_first_loc = min(num_of_cars_first_loc + returned_cars_first_loc, MAX_CARS)
                num_of_cars_second_loc = min(num_of_cars_second_loc + returned_cars_second_loc, MAX_CARS)
                returns += prob * (reward + DISCOUNT * state_value_matrix[num_of_cars_first_loc, num_of_cars_second_loc])
            else:
                # probabilistic returned cars
                # accounting for all possible return scenarios, weighted by their probabilities.
                for returned_cars_first_loc in range(POISSON_UPPER_BOUND):
                    for returned_cars_second_loc in range(POISSON_UPPER_BOUND):
                        prob_return = (
                                poisson_probability(returned_cars_first_loc, RETURNS_FIRST_LOC) *
                                poisson_probability(returned_cars_second_loc, RETURNS_SECOND_LOC)
                        )
                        num_of_cars_first_loc_ = min(num_of_cars_first_loc + returned_cars_first_loc, MAX_CARS)
                        num_of_cars_second_loc_ = min(num_of_cars_second_loc + returned_cars_second_loc, MAX_CARS)

                        # multiply the return probability by the rental request probability (from earlier loop)
                        # to get the joint probability of this full sequence of events.
                        prob_ = prob_return * prob
                        returns += prob_ * (
                                reward + DISCOUNT * state_value_matrix[num_of_cars_first_loc_, num_of_cars_second_loc_]
                        )
    return returns


def policy_improvement(constant_returned_cars=True):
    V = np.zeros((MAX_CARS + 1, MAX_CARS + 1))
    PI = np.zeros(V.shape, dtype=np.int)

    iterations = 0

    while True:     # policy iteration loop (until the policy converges)

        ##### POLICY EVALUATION:  state-value function V(s) loop
        while True:
            old_V = V.copy()
            # update V for all states like (1,1)
            for i in range(MAX_CARS + 1):
                for j in range(MAX_CARS + 1):
                    new_state_value = expected_return__action_value_under_policy(
                        state=[i, j],
                        action=PI[i, j],
                        state_value_matrix=V,
                        constant_returned_cars=constant_returned_cars
                    )
                    V[i, j] = new_state_value
            max_value_change = abs(old_V - V).max()
            print('max value change {}'.format(max_value_change))
            if max_value_change < 1e-4:
                break
        #############  end of policy evaluation


        ######  policy improvement
        policy_stable = True        # exit condition
        for i in range(MAX_CARS + 1):
            for j in range(MAX_CARS + 1):
                old_action = PI[i, j]       # how many cars move overnight

                # test all action for their return, actions=[-2, -1, 0, 1, 2]
                action_returns = []
                for action in actions:
                    if (0 <= action <= i) or (-j <= action <= 0):
                        action_returns.append(
                            expected_return__action_value_under_policy([i, j], action, V, constant_returned_cars)
                        )
                    else:
                        action_returns.append(-np.inf)

                # pick the best action
                new_action = actions[np.argmax(action_returns)]
                PI[i, j] = new_action

                # exit condition
                if policy_stable and old_action != new_action:
                    policy_stable = False

        print('policy stable {}'.format(policy_stable))
        if policy_stable:
            break
        iterations += 1

    print("\nFinal policy (rows: loc1 cars 5→0, cols: loc2 cars 0→5)")
    print("     " + " ".join([f"{j:2d}" for j in range(MAX_CARS + 1)]))
    for i in reversed(range(MAX_CARS + 1)):
        line = f"{i:2d} | "
        for j in range(MAX_CARS + 1):
            action = PI[i, j]
            line += f"{action:2d} "
        print(line)


if __name__ == '__main__':
    policy_improvement(constant_returned_cars=False)