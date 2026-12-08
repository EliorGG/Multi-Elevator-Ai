"""Small, independent demonstrations of the three elevator solutions."""

import heapq
import itertools
import random
import re
import time
from types import SimpleNamespace

from ex1_astar import ex1
from ex2_mdp import ex2
from ex3_rl import ex3


def astar(problem):
    """Return a shortest plan in the problem's generated graph and expansions."""
    counter = itertools.count()
    initial = problem.initial
    frontier = [(problem.h_astar(SimpleNamespace(state=initial)), 0,
                 next(counter), initial)]
    best_cost = {initial: 0}
    parent = {}
    expanded = 0
    while frontier:
        _, cost, _, state = heapq.heappop(frontier)
        if cost != best_cost[state]:
            continue
        if problem.goal_test(state):
            actions = []
            while state != initial:
                state, action = parent[state]
                actions.append(action)
            return list(reversed(actions)), cost, expanded
        expanded += 1
        for action, successor in problem.successor(state):
            new_cost = cost + 1
            if new_cost < best_cost.get(successor, float("inf")):
                best_cost[successor] = new_cost
                parent[successor] = (state, action)
                estimate = problem.h_astar(SimpleNamespace(state=successor))
                heapq.heappush(frontier, (new_cost + estimate, new_cost,
                                          next(counter), successor))
    raise ValueError("No plan found in the generated graph")


class GameAPI:
    """A seeded, finite-horizon simulator with the known-model API."""

    def __init__(self, seed=7, max_steps=14):
        self._random = random.Random(seed)
        self._max_steps = max_steps
        self._goal_reward = 20
        self._reachable = {0: frozenset((0, 1)), 1: frozenset((1, 2))}
        self._capacities = {0: 4, 1: 4}
        self._weights = {10: 2}
        self._goals = {10: 2}
        self._move_prob = {0: 0.85, 1: 0.85}
        self._person_prob = {10: 0.8}
        self._rewards = {10: (18, 24, 30)}
        self._initial = (((0, 0, 0), (1, 1, 0)),
                         ((10, ("floor", 0)),), 1)
        self._state = self._initial
        self._steps = 0
        self._reward = 0
        self._last_reward = 0
        self.deliveries = 0

    def get_current_state(self):
        return self._state

    def get_initial_state(self):
        return self._initial

    def get_done(self):
        return self._steps >= self._max_steps

    def get_current_steps(self):
        return self._steps

    def get_max_steps(self):
        return self._max_steps

    def get_current_reward(self):
        return self._reward

    def get_last_gained_reward(self):
        return self._last_reward

    def get_goal_reward(self):
        return self._goal_reward

    def get_elevator_action_prob(self, elevator):
        return self._move_prob[elevator]

    def get_person_action_prob(self, person):
        return self._person_prob[person]

    def get_person_weight(self, person):
        return self._weights[person]

    def get_person_goal(self, person):
        return self._goals[person]

    def get_person_reward(self, person):
        return self._rewards[person]

    def get_capacities(self):
        return self._capacities.copy()

    def get_reachable(self):
        return self._reachable.copy()

    def submit_next_action(self, action):
        if self.get_done():
            raise ValueError("The episode has already ended")
        if action == "RESET":
            self._state = self._initial
        else:
            match = re.fullmatch(r"(MOVE|ENTER|EXIT)\{(-?\d+),(-?\d+)\}", action)
            if match is None:
                raise ValueError(f"Invalid action: {action!r}")
            kind, first, second = match.group(1), int(match.group(2)), int(match.group(3))
            elevators, persons, remaining = self._state
            elevators, persons = list(elevators), list(persons)
            elevator_id = first if kind == "MOVE" else second
            e_index = next((i for i, e in enumerate(elevators) if e[0] == elevator_id), None)
            if e_index is None:
                raise ValueError(f"Unknown elevator: {elevator_id}")
            _, floor, load = elevators[e_index]
            gained = 0
            if kind == "MOVE":
                if second not in self._reachable[elevator_id]:
                    raise ValueError(f"Unreachable floor in {action}")
                if self._random.random() < self._move_prob[elevator_id]:
                    destination = second
                else:
                    alternatives = sorted({floor} | (self._reachable[elevator_id] - {second}))
                    destination = self._random.choice(alternatives)
                elevators[e_index] = (elevator_id, destination, load)
            else:
                person_id = first
                p_index = next((i for i, p in enumerate(persons) if p[0] == person_id), None)
                if p_index is None:
                    raise ValueError(f"Person is not in the current state: {person_id}")
                location = persons[p_index][1]
                weight = self._weights[person_id]
                if kind == "ENTER":
                    if location != ("floor", floor) or load + weight > self._capacities[elevator_id]:
                        raise ValueError(f"Illegal action: {action}")
                    if self._random.random() < self._person_prob[person_id]:
                        elevators[e_index] = (elevator_id, floor, load + weight)
                        persons[p_index] = (person_id, ("in", elevator_id))
                else:
                    if location != ("in", elevator_id):
                        raise ValueError(f"Illegal action: {action}")
                    if self._random.random() < self._person_prob[person_id]:
                        elevators[e_index] = (elevator_id, floor, load - weight)
                        if floor == self._goals[person_id]:
                            gained = self._random.choice(self._rewards[person_id])
                            persons.pop(p_index)
                            remaining -= 1
                            self.deliveries += 1
                            if remaining == 0:
                                gained += self._goal_reward
                        else:
                            persons[p_index] = (person_id, ("floor", floor))
            self._state = ((tuple(elevators), tuple(persons), remaining)
                           if remaining else self._initial)
            self._reward += gained
        self._last_reward = 0 if action == "RESET" else gained
        self._steps += 1


class HiddenModelAPI:
    """Expose only the RL assignment's observable methods to the controller."""

    _visible = frozenset((
        "get_current_state", "get_initial_state", "get_done", "get_current_steps",
        "get_max_steps", "get_current_reward", "get_last_gained_reward",
        "get_goal_reward", "get_person_weight", "get_person_goal",
        "get_capacities", "get_reachable", "submit_next_action",
    ))

    def __init__(self, game):
        self._game = game

    def __getattr__(self, name):
        if name not in self._visible:
            raise AttributeError(name)
        return getattr(self._game, name)


def run_episode(controller_class, hidden_model=False):
    game = GameAPI()
    api = HiddenModelAPI(game) if hidden_model else game
    controller = controller_class(api)
    actions = []
    while not game.get_done():
        # Keep the interactive demonstration fast, without changing the controllers.
        remaining = game.get_max_steps() - game.get_current_steps()
        controller.episode_start_time = time.perf_counter()
        controller.time_limit = 0.04 * remaining / 0.85
        action = controller.choose_next_action(api.get_current_state())
        game.submit_next_action(action)
        actions.append(action)
    print("  Actions:", ", ".join(actions))
    print(f"  Deliveries: {game.deliveries}; total reward: {game.get_current_reward()}")


def main():
    building = {
        "height": 2,
        "Elevators": {0: (0, (0, 1), 4), 1: (1, (1, 2), 4)},
        "Persons": {10: (0, 2, 2)},
    }
    problem = ex1.create_elevators_problem(building)
    actions, cost, expanded = astar(problem)
    print("Part 1: deterministic A*")
    print("  Actions:", ", ".join(actions))
    print(f"  Total cost: {cost}; expanded nodes: {expanded}")
    print("Part 2: known-model MDP")
    run_episode(ex2.Controller)
    print("Part 3: learned-model RL")
    run_episode(ex3.Controller, hidden_model=True)


if __name__ == "__main__":
    main()
