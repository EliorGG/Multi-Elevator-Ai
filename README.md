# Multi-Elevator AI Planning

This repository presents standalone implementations of the three assignments in the
multi-elevator planning series for Bar-Ilan University's **Introduction to
Artificial Intelligence (89-570)** course.

The course-provided simulator, starter, checker, GUI, random-instance, and PDF
files are omitted in accordance with academic-integrity and copyright
considerations. This package contains student solution logic and a separate,
original standard-library demonstration environment.

## Domain

The environment models a building containing elevators, passengers, and a finite
step horizon. Elevators have integer IDs, starting floors, reachable floor sets,
and weight capacities. Passenger locations are either `('floor', floor)` or
`('in', elevator_id)`.

The supported actions are:

- `MOVE{e,f}`: request elevator `e` to move to floor `f`.
- `ENTER{p,e}`: request passenger `p` to enter elevator `e`.
- `EXIT{p,e}`: request passenger `p` to exit elevator `e`.
- `RESET`: restore the initial state.

A `MOVE` can fail. An attempted passenger enter or exit can also fail. An exit
is a delivery when the elevator is at the passenger's goal floor and succeeds;
its reward is sampled from that passenger's reward distribution. Delivering the
last passenger also awards `get_goal_reward()`. Elevators cannot carry more than
their capacity, and a passenger is transferable only through a floor reachable
by both applicable elevators.

## Game API

Both stochastic controllers receive an API implementing these methods:

- `get_current_state()`, `get_initial_state()`
- `get_done()`, `get_current_steps()`, `get_max_steps()`
- `get_current_reward()`, `get_last_gained_reward()`
- `get_goal_reward()`
- `get_person_weight(pid)`, `get_person_goal(pid)`
- `get_capacities()`, `get_reachable()`
- `submit_next_action(action)`

The known-model MDP controller additionally queries
`get_elevator_action_prob()`, `get_person_action_prob()`, and
`get_person_reward()`. The Assignment 3 API omits those probability and reward
list methods and exposes only `get_last_gained_reward()` as an outcome signal.

## Assignment 1: A* elevator routing

**Location:** [`ex1_astar/ex1.py`](ex1_astar/ex1.py)

`ElevatorsProblem` converts the building description into a compact, hashable
state `(elevator_floors, person_locations)`. Elevator locations and passenger
locations use sorted tuple order. Passenger locations use a positive floor
number or `-(elevator_index + 1)` for a passenger inside an elevator.

Successor generation immediately emits a passenger exit when that passenger
reaches its goal. It otherwise generates useful elevator moves, enter actions,
and transfer-floor exits. It prunes moves to irrelevant floors, moves made
when full, entering when full or at an unsuitable floor, and re-entering people
already at their destination.

The `h_astar` heuristic combines:

1. Precomputed minimum enter/exit action counts derived from minimum elevator
   transfer distance (Floyd-Warshall over elevator-floor connectivity).
2. A lower bound of uncovered required floors, counting at least one move for
   every required floor not currently occupied by an elevator.
3. Capacity-based visit estimates for waiting passenger weight.

The first two components count distinct necessary actions under relaxed
capacity and simultaneous coordination assumptions. The capacity estimate
computes `ceil(waiting_weight / maximum_relevant_elevator_capacity)` and adds
only extra visits beyond elevators already positioned at that floor. These
relaxed lower bounds do not overestimate the remaining action cost, making
`h_astar` admissible for unit-cost A* in the assignment model.

## Assignment 2: known-model stochastic planning

**Location:** [`ex2_mdp/ex2.py`](ex2_mdp/ex2.py)

`Controller` implements iterative-deepening expectimax for the known
probabilistic MDP. It reads elevator and passenger success probabilities and
reward distributions once during construction, and represents belief-free
stochastic transitions as the direct probability-weighted outcomes of
`MOVE`, `ENTER`, and `EXIT`.

The search is bounded by the remaining episode horizon and a per-step time
budget. It caches state/depth evaluations and uses the following pruning:

- mandatory goal-floor exits,
- move and enter/exit relevance filtering,
- deterministic minimum-step dead-end pruning,
- memoized expectimax values,
- and a fractional-knapsack-style leaf heuristic.

The heuristic ranks unresolved passengers by average reward per expected
delivery cost. It then estimates the value obtainable within the remaining
horizon and extrapolates from the best observed reward rate. Transfer floors
and dynamic expected-distance matrices reduce the search branching and improve
distance estimates.

## Assignment 3: model-hidden online planning

**Location:** [`ex3_rl/ex3.py`](ex3_rl/ex3.py)

`Controller` is an online model-learning controller with hidden transition
probabilities and hidden reward lists. It compares the state before and after
the submitted action, and uses `get_last_gained_reward()` to learn from
successful deliveries.

It maintains success/failure counts for every elevator and passenger, plus
observed reward sums and counts. Beta-style Bayesian estimates are formed from
those counts with optimistic priors, while a shrinking reward bonus and
`sqrt(log(t) / n)` term provide uncertainty/exploitation behavior for unseen or
sparsely sampled passenger rewards. These estimates are recalculated after each
observed state.

The controller uses the learned probabilities and reward estimates to rebuild
expected-distance matrices and repeatedly applies expectimax search with
iterative deepening. It caps search depth for runtime safety and clears its
memoization table when the learned model changes. `RESET` is used as a legal
fallback action when the search or action set requires it.

## Quickstart

Python 3.9 or newer is sufficient. From this repository's directory, run:

```console
python demo.py
```

The demo uses a seeded standard-library simulator, prints the optimal sample
A* action sequence, and runs short sample episodes for both stochastic
controllers.
