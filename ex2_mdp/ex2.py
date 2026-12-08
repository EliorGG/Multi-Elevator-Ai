"""
======================================================================
AI Usage Declaration
======================================================================
As per the assignment guidelines, I would like to declare the use of 
AI tools in the development of this solution:

1. Gemini Pro: 
   Used as an advisory tool for commenting, debugging, consulting on the relevance of 
   algorithmic ideas I have thought of, and seeking advice on efficient 
   Python implementations (e.g., selecting optimal data structures for 
   specific procedures to improve performance). I also used this model 
   to draft this AI usage statement based on my explanation of the usage.
======================================================================
"""

import time

class Timeout(Exception):
    """Exception raised to break out of the iterative deepening search when time is up."""
    pass

class Controller:
    """
    Controller class for the elevator environment.
    Utilizes Iterative Deepening Expectimax search with memoization, 
    action pruning, and a fractional knapsack-based heuristic.
    """
    def __init__(self, game):
        self.game = game
        self.max_steps = game.get_max_steps()
        self.initial_state = game.get_initial_state()
        self.goal_reward = game.get_goal_reward()

        self.reachable = game.get_reachable()
        self.capacities = game.get_capacities()

        self.weight = {}
        self.goal = {}
        self.p_enter = {}
        self.p_exit = {}
        self.avg_reward = {}
        self.p_move = {}

        # Collect all unique reachable floors across all elevators
        all_floors = set()
        for r in self.reachable.values():
            all_floors.update(r)

        for eid, _, _ in self.initial_state[0]:
            self.p_move[eid] = max(game.get_elevator_action_prob(eid), 1e-6)

        # Extract person attributes and calculate average rewards
        for pid, _ in self.initial_state[1]:
            self.weight[pid] = game.get_person_weight(pid)
            self.goal[pid] = game.get_person_goal(pid)
            # Protect against division by 0
            self.p_enter[pid] = max(game.get_person_action_prob(pid), 1e-6)
            self.p_exit[pid] = max(game.get_person_action_prob(pid), 1e-6)
            rewards = game.get_person_reward(pid)
            self.avg_reward[pid] = sum(rewards) / len(rewards)
            all_floors.add(self.goal[pid])

        # Pre-compute Expected Distances (D) using a Floyd-Warshall-like approach
        # This calculates the minimum expected cost (time/steps) to deliver each person to their goal.
        self.D = {}
        for pid in self.weight:
            D_p = {}
            p_goal = self.goal[pid]
            D_p[('floor', p_goal)] = 0.0

            # Iterate enough times to ensure paths through multiple elevators propagate
            for _ in range(len(all_floors) + 2):
                # Update expected costs from inside elevators
                for eid in self.p_move:
                    val = float('inf')
                    for f in self.reachable[eid]:
                        cost = 1.0 / self.p_exit[pid]
                        if f != p_goal:
                            cost += D_p.get(('floor', f), float('inf'))
                        if val > 1.0 / self.p_move[eid] + cost:
                            val = 1.0 / self.p_move[eid] + cost
                    cur = D_p.get(('in', eid), float('inf'))
                    if val < cur:
                        D_p[('in', eid)] = val

                # Update expected costs from waiting on floors
                for f in all_floors:
                    val = float('inf')
                    for eid in self.p_move:
                        if f in self.reachable[eid]:
                            cost = 1.0 / self.p_enter[pid] + D_p.get(('in', eid), float('inf'))
                            if cost < val:
                                val = cost
                    cur = D_p.get(('floor', f), float('inf'))
                    if val < cur:
                        D_p[('floor', f)] = val
            self.D[pid] = D_p

        # Calculate a global optimal reward rate (reward per step) to use in the heuristic
        max_single_rate = 0.0
        total_cost = 0.0
        total_rew = sum(self.avg_reward.values()) + self.goal_reward

        for pid, loc in self.initial_state[1]:
            c = self.get_dynamic_cost(pid, loc, self.initial_state[0])
            total_cost += c
            rate = self.avg_reward[pid] / (c + 1.0)
            if rate > max_single_rate:
                max_single_rate = rate

        all_rate = total_rew / (total_cost + 1.0)
        self.optimal_reward_rate = max(max_single_rate, all_rate)

        # Identify 'transfer floors' where multiple elevators can meet.
        # This allows us to prune MOVE actions to irrelevant floors.
        self.transfer_floors = set()
        elevs_list = list(self.initial_state[0])
        for i in range(len(elevs_list)):
            for j in range(i + 1, len(elevs_list)):
                floors_e1 = set(self.reachable[elevs_list[i][0]]).union({elevs_list[i][1]})
                floors_e2 = set(self.reachable[elevs_list[j][0]]).union({elevs_list[j][1]})
                self.transfer_floors.update(floors_e1.intersection(floors_e2))

        # Relevant floors include transfer floors, current starting locations, and goals
        self.relevant_floors = set(self.transfer_floors)
        for pid, loc in self.initial_state[1]:
            if loc[0] == 'floor':
                self.relevant_floors.add(loc[1])
            self.relevant_floors.add(self.goal[pid])

        # Pre-compute deterministic Minimum Distances (min_D) for pruning
        # Calculates the absolute minimum number of actions needed to deliver a person
        self.min_D = {}
        for pid in self.weight:
            min_D_p = {}
            p_goal = self.goal[pid]
            min_D_p[('floor', p_goal)] = 0

            for _ in range(len(all_floors) + 2):
                for eid in self.p_move:
                    val = float('inf')
                    for f in self.reachable[eid]:
                        val = min(val, 2 + min_D_p.get(('floor', f), float('inf')))
                    cur = min_D_p.get(('in', eid), float('inf'))
                    if val < cur:
                        min_D_p[('in', eid)] = val

                for f in all_floors:
                    val = float('inf')
                    for eid in self.p_move:
                        if f in self.reachable[eid]:
                            cost = 1 + min_D_p.get(('in', eid), float('inf'))
                            if cost < val:
                                val = cost
                    cur = min_D_p.get(('floor', f), float('inf'))
                    if val < cur:
                        min_D_p[('floor', f)] = val
            self.min_D[pid] = min_D_p

        # Memoization table to cache expectimax evaluations
        self.memo = {}

        # Global time tracking to adhere to submission limits
        self.episode_start_time = time.perf_counter()
        self.time_limit = 20.0 + 0.5 * self.max_steps

    def get_dynamic_cost(self, pid, p_loc, elevs):
        """
        Calculates the expected remaining cost (steps) to deliver a person based on 
        the current actual locations of elevators.
        """
        if p_loc[0] == 'floor':
            f = p_loc[1]
            best = float('inf')
            for eid, e_f, _ in elevs:
                if f in self.reachable[eid]:
                    # Cost = enter cost + expected transit cost
                    c = 1.0 / self.p_enter[pid] + self.D[pid].get(('in', eid), float('inf'))
                    # Add movement penalty if the elevator is not currently on the person's floor
                    if e_f != f:
                        c += 1.0 / self.p_move[eid]
                    if c < best:
                        best = c
            return best
        else:
            eid = p_loc[1]
            e_f = None
            for e_id, f, _ in elevs:
                if e_id == eid:
                    e_f = f
                    break
            if e_f == self.goal[pid]:
                return 1.0 / self.p_exit[pid]
            else:
                return self.D[pid].get(('in', eid), float('inf'))

    def heuristic(self, state, rem_horizon):
        """
        Evaluates the potential value of leaf nodes in the search tree.
        Operates similarly to a Fractional Knapsack greedy algorithm: 
        allocating remaining horizon to the most lucrative persons.
        """
        elevs, persons, rem = state
        items = []
        for pid, loc in persons:
            c = self.get_dynamic_cost(pid, loc, elevs)
            v = self.avg_reward[pid]
            if c != float('inf'):
                items.append((pid, loc, v, c))

        # Sort people by reward-to-cost ratio (descending)
        items.sort(key=lambda x: x[2] / x[3] if x[3] > 0 else float('inf'), reverse=True)
        
        val = 0.0
        rem_h = float(rem_horizon)
        
        used_elevs = set()

        for pid, loc, v, c in items:
            actual_c = c
            
            # Avoid double-charging movement/exit costs if people share the same elevator
            if loc[0] == 'in' and loc[1] in used_elevs:
                actual_c = 1.0 / self.p_exit[pid]
            
            if actual_c <= rem_h:
                # Fully "deliver" this person within the horizon budget
                val += v
                rem_h -= actual_c
                if loc[0] == 'in':
                    used_elevs.add(loc[1])
            else:
                # Fractionally "deliver" the last person that fits into the budget
                if actual_c > 0:
                    val += v * (rem_h / actual_c)
                rem_h = 0
                break

        # If we successfully delivered all remaining persons and still have horizon left,
        # add the final goal reward and estimate value for remaining steps
        if rem_h > 0 and len(items) == len(persons):
            val += self.goal_reward
            val += rem_h * self.optimal_reward_rate

        # Return max to ensure heuristic doesn't underestimate a generic continuous policy
        return max(val, float(rem_horizon) * self.optimal_reward_rate)

    def get_legal_actions(self, state):
        """
        Generates all legal and logically relevant actions for a given state, 
        aggressively pruning unhelpful moves to optimize branching factor.
        """
        elevs, persons, rem = state
        
        # 1. Immediate exit override: If someone is at their goal, MUST exit.
        # Collect ALL mandatory exits to avoid locking on a single person if the action fails.
        mandatory_exits = []

        for p_idx in range(len(persons)):
            pid, loc = persons[p_idx]
            if loc[0] == 'in':
                e_id = loc[1]
                e_f = None
                for e in elevs:
                    if e[0] == e_id:
                        e_f = e[1]
                        break
                if e_f == self.goal[pid]:
                    mandatory_exits.append(("EXIT", pid, e_id))
        
        # If there are people at their destination, force the algorithm to choose between exiting them
        if mandatory_exits:
            return mandatory_exits
            
        actions = [("RESET",)]
        
        active_floors = set(self.transfer_floors)
        for pid, loc in persons:
            if loc[0] == 'floor':
                active_floors.add(loc[1])
            active_floors.add(self.goal[pid])

        # 2. MOVE actions: Only allow moves to floors with waiting people, goals, or transfer hubs
        for e_id, cur_f, cur_w in elevs:
            for f in self.reachable[e_id]:
                if f != cur_f and f in active_floors:
                    actions.append(("MOVE", e_id, f))

        # 3. ENTER / EXIT actions
        for p_idx in range(len(persons)):
            pid, loc = persons[p_idx]
            if loc[0] == 'floor':
                f_p = loc[1]
                for e_id, cur_f, cur_w in elevs:
                    if cur_f == f_p and cur_w + self.weight[pid] <= self.capacities[e_id]:
                        actions.append(("ENTER", pid, e_id))
            
            elif loc[0] == 'in':
                e_id = loc[1]
                e_f = None
                for e in elevs:
                    if e[0] == e_id:
                        e_f = e[1]
                        break
                # Only exit if the current floor is a goal or a transfer hub
                if e_f in self.relevant_floors:
                    actions.append(("EXIT", pid, e_id))
                    
        return actions

    def get_transitions(self, state, action):
        """
        Computes the MDP transition dynamics for a given action.
        Returns a list of tuples: (probability, next_state, immediate_reward)
        """
        elevs, persons, rem = state
        if action[0] == "RESET":
            return [(1.0, self.initial_state, 0.0)]

        name = action[0]
        transitions = []

        if name == "MOVE":
            e_id, target_f = action[1], action[2]
            for i, (eid, cur_f, cur_w) in enumerate(elevs):
                if eid == e_id:
                    e_idx = i
                    break
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_move[e_id]

            # Success transition
            new_e_tuple = elevs[:e_idx] + ((e_id, target_f, cur_w),) + elevs[e_idx+1:]
            transitions.append((p_succ, (new_e_tuple, persons, rem), 0.0))

            # Failure transitions
            # chosen uniformly at random from {cur_f} U (reachable \ {target})
            fail_floors = set([cur_f]).union(set(self.reachable[e_id]) - set([target_f]))
            
            if fail_floors and p_succ < 1.0:
                p_fail_each = (1.0 - p_succ) / len(fail_floors)
                for f_fail in fail_floors:
                    fail_e = elevs[:e_idx] + ((e_id, f_fail, cur_w),) + elevs[e_idx+1:]
                    transitions.append((p_fail_each, (fail_e, persons, rem), 0.0))

        elif name == "ENTER":
            p_id, e_id = action[1], action[2]
            p_idx = None
            for i, p in enumerate(persons):
                if p[0] == p_id:
                    p_idx = i
                    break
            e_idx = None
            for i, (eid, cur_f, cur_w) in enumerate(elevs):
                if eid == e_id:
                    e_idx = i
                    break
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_enter[p_id]

            # Success transition: weight increases, person location updates
            new_e = elevs[:e_idx] + ((e_id, cur_f, cur_w + self.weight[p_id]),) + elevs[e_idx+1:]
            new_p = persons[:p_idx] + ((p_id, ('in', e_id)),) + persons[p_idx+1:]

            transitions.append((p_succ, (new_e, new_p, rem), 0.0))
            # Failure transition
            transitions.append((1.0 - p_succ, state, 0.0))

        elif name == "EXIT":
            p_id, e_id = action[1], action[2]
            p_idx = None
            for i, p in enumerate(persons):
                if p[0] == p_id:
                    p_idx = i
                    break
            e_idx = None
            for i, (eid, cur_f, cur_w) in enumerate(elevs):
                if eid == e_id:
                    e_idx = i
                    break
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_exit[p_id]

            new_e_tuple = elevs[:e_idx] + ((e_id, cur_f, cur_w - self.weight[p_id]),) + elevs[e_idx+1:]

            if cur_f == self.goal[p_id]:
                # Successful delivery! Reward is granted.
                rew = self.avg_reward[p_id]
                new_p = persons[:p_idx] + persons[p_idx+1:]
                new_rem = rem - 1
                if new_rem == 0:
                    # Game complete, reset board + grant completion bonus
                    rew += self.goal_reward
                    transitions.append((p_succ, self.initial_state, rew))
                else:
                    transitions.append((p_succ, (new_e_tuple, new_p, new_rem), rew))
            else:
                # Transferred to a different floor
                new_p = persons[:p_idx] + ((p_id, ('floor', cur_f)),) + persons[p_idx+1:]
                transitions.append((p_succ, (new_e_tuple, new_p, rem), 0.0))

            # Failure transition
            transitions.append((1.0 - p_succ, state, 0.0))

        return transitions

    def get_min_steps(self, pid, p_loc, elevs):
        """
        Calculates the absolute minimum number of deterministic steps required 
        to deliver a person. Used for aggressive dead-end pruning.
        """
        if p_loc[0] == 'floor':
            f = p_loc[1]
            best = float('inf')
            for eid, e_f, _ in elevs:
                if f in self.reachable[eid]:
                    c = 1 + self.min_D[pid].get(('in', eid), float('inf')) # ENTER cost
                    if e_f != f:
                        c += 1 # MOVE cost
                    if c < best:
                        best = c
            return best
        else:
            eid = p_loc[1]
            e_f = None
            for e_id, f, _ in elevs:
                if e_id == eid:
                    e_f = f
                    break
            if e_f == self.goal[pid]:
                return 1 # Just an EXIT
            else:
                return self.min_D[pid].get(('in', eid), float('inf'))

    def expectimax(self, state, depth, rem_horizon):
        """
        Recursive Expectimax evaluation of the state space.
        Includes memoization and pruning based on deterministic reachability.
        """
        # Time threshold check to gracefully exit deep searches
        if time.perf_counter() - self.start_time > self.time_for_step:
            raise Timeout()
        if rem_horizon <= 0:
            return 0.0
        
        elevs, persons, rem = state
        
        # Dead-end Pruning: If the minimum required steps to deliver ANY person 
        # is strictly greater than the remaining horizon, exploring is pointless.
        if persons:
            min_needed = min(self.get_min_steps(pid, loc, elevs) for pid, loc in persons)
            if rem_horizon < min_needed:
                return 0.0
        
        # Reached depth limit -> Evaluate leaf node using the heuristic
        if depth == 0:
            return self.heuristic(state, rem_horizon)
        
        key = (state, rem_horizon)
        if key in self.memo:
            cached_v, cached_depth = self.memo[key]
            # Only use cache if it was evaluated to an equal or greater depth
            if cached_depth >= depth:
                return cached_v

        actions = self.get_legal_actions(state)
        best_v = -float('inf')
        for a in actions:
            v = 0.0
            for prob, nxt_s, rew in self.get_transitions(state, a):
                if prob > 0:
                    v += prob * (rew + self.expectimax(nxt_s, depth - 1, rem_horizon - 1))
            if v > best_v:
                best_v = v

        self.memo[key] = (best_v, depth)
        return best_v

    def expectimax_root(self, state, depth, rem_horizon, ordered_actions):
        """
        Root level of expectimax search. Evaluates actions and sorts them by expected 
        value to improve branch ordering for subsequent iterative deepening passes.
        """
        action_scores = []

        for a in ordered_actions:
            v = 0.0
            for prob, nxt_s, rew in self.get_transitions(state, a):
                if prob > 0:
                    v += prob * (self.expectimax(nxt_s, depth - 1, rem_horizon - 1) + rew)
            action_scores.append((v, a))

        # Sort actions descending by value for better Alpha-Beta/Expectimax heuristic ordering
        action_scores.sort(key=lambda x: x[0], reverse=True)
        
        best_v = action_scores[0][0]
        sorted_actions = [a for v, a in action_scores]

        return sorted_actions, best_v

    def choose_next_action(self, state):
        """
        Main entry point for action selection.
        Manages allocated time and runs an Iterative Deepening loop.
        """
        rem_horizon = self.max_steps - self.game.get_current_steps()

        elapsed = time.perf_counter() - self.episode_start_time
        rem_time = self.time_limit - elapsed
        
        # Allocate a fraction of remaining time for this step
        self.time_for_step = (rem_time / max(1, rem_horizon)) * 0.85
        self.start_time = time.perf_counter()
        
        # Prevent RAM overflow by periodically clearing the memoization table
        if len(self.memo) > 150000:
            self.memo.clear()

        actions = self.get_legal_actions(state)
        if not actions:
            return "RESET"

        # Optimization: If only one valid action exists, skip tree search
        if len(actions) == 1:
            best_a = actions[0]
            if best_a[0] == "RESET":
                return "RESET"
            return f"{best_a[0]}{{{best_a[1]},{best_a[2]}}}"

        # Shallow depth=0 sweep to establish a baseline best action
        best_a = actions[0]
        best_v = -float('inf')

        for a in actions:
            v = 0.0
            for prob, nxt_s, rew in self.get_transitions(state, a):
                if prob > 0:
                    v += prob * (rew + self.heuristic(nxt_s, rem_horizon - 1))
            if v > best_v:
                best_v = v
                best_a = a

        ordered_actions = actions

        # Iterative Deepening
        # Progressively search deeper until timeout exception is thrown
        try:
            for depth in range(2, rem_horizon + 1):
                ordered_actions, v = self.expectimax_root(state, depth, rem_horizon, ordered_actions)
                best_a = ordered_actions[0]
        except Timeout:
            pass # Time is up! Fall back to the best action found in the last fully completed depth

        # Format output for the game API
        if best_a[0] == "RESET":
            return "RESET"
        return f"{best_a[0]}{{{best_a[1]},{best_a[2]}}}"