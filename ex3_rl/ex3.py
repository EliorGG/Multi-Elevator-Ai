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
import math
import re
class Timeout(Exception):
    """Exception raised to break out of the iterative deepening search when time is up."""
    pass

class Controller:
    """
    Optimized Model-Based RL Controller.
    Merges Iterative Deepening Expectimax with a Bayesian learning layer
    and Upper Confidence Bound (UCB) exploration bonuses.
    """
    def __init__(self, game):
        self.game = game
        self.max_steps = game.get_max_steps()
        self.initial_state = game.get_initial_state()
        self.goal_reward = game.get_goal_reward()

        self.reachable = game.get_reachable()
        self.capacities = game.get_capacities()

        self.all_floors = set()
        for r in self.reachable.values():
            self.all_floors.update(r)

        self.elevator_ids = sorted(self.capacities.keys())
        self.person_ids = [p[0] for p in self.initial_state[1]]

        self.weight = {}
        self.goal = {}
        self.start_loc = {}

        for pid, loc in self.initial_state[1]:
            self.weight[pid] = self.game.get_person_weight(pid)
            self.goal[pid] = self.game.get_person_goal(pid)
            self.start_loc[pid] = loc[1]
            self.all_floors.add(self.goal[pid])

        # Bayesian counts for Transitions & Rewards
        self.move_s = {e: 0 for e in self.elevator_ids}
        self.move_f = {e: 0 for e in self.elevator_ids}
        self.person_s = {p: 0 for p in self.person_ids}
        self.person_f = {p: 0 for p in self.person_ids}
        self.reward_sum = {p: 0.0 for p in self.person_ids}
        self.reward_cnt = {p: 0 for p in self.person_ids}

        # Model cache (will be updated dynamically)
        self.p_move = {}
        self.p_enter = {}
        self.p_exit = {}
        self.avg_reward = {}

        self.last_action = None
        self.last_state = None

        self.episode_start_time = time.perf_counter()
        self.time_limit = 20.0 + 0.5 * self.max_steps

        self.memo = {}
        
        # Identify transfer floors to aggressively prune the branching factor
        self.transfer_floors = set()
        elevs_list = list(self.initial_state[0])
        for i in range(len(elevs_list)):
            for j in range(i + 1, len(elevs_list)):
                floors_e1 = set(self.reachable[elevs_list[i][0]]).union({elevs_list[i][1]})
                floors_e2 = set(self.reachable[elevs_list[j][0]]).union({elevs_list[j][1]})
                self.transfer_floors.update(floors_e1.intersection(floors_e2))

    def _update_learning_model(self, curr_state):
        """Infers transition successes/failures from the observation delta."""
        if not self.last_action or self.last_action == "RESET":
            return

        m = re.match(r"(MOVE|ENTER|EXIT)\{(-?\d+),(-?\d+)\}", self.last_action)
        if not m: return
        act_type, a, b = m.group(1), int(m.group(2)), int(m.group(3))

        prev_state = self.last_state
        episode_finished = (prev_state[2] > 0 and curr_state[2] == self.initial_state[2] and curr_state[0] == self.initial_state[0])

        def get_e_floor(st, eid):
            for e in st[0]:
                if e[0] == eid: return e[1]
            return None

        def get_p_loc(st, pid):
            for p in st[1]:
                if p[0] == pid: return p[1]
            return None

        if act_type == "MOVE":
            if get_e_floor(curr_state, a) == b:
                self.move_s[a] += 1
            else:
                self.move_f[a] += 1

        elif act_type == "ENTER":
            if get_p_loc(curr_state, a) == ('in', b):
                self.person_s[a] += 1
            else:
                self.person_f[a] += 1

        elif act_type == "EXIT":
            r = self.game.get_last_gained_reward()
            if r > 0:
                self.person_s[a] += 1
                if episode_finished:
                    r -= self.goal_reward
                self.reward_sum[a] += r
                self.reward_cnt[a] += 1
            else:
                if get_p_loc(curr_state, a) != get_p_loc(prev_state, a):
                    self.person_s[a] += 1
                else:
                    self.person_f[a] += 1

    def _update_probabilities_and_D(self):
        """Applies UCB estimates and recalibrates the heuristic distance matrix."""
        t = max(1, self.game.get_current_steps())
        horizon_ratio = t / self.max_steps

        # Optimistic Priors: Assuming 95% success rate initially
        prior_s = 19.0
        prior_f = 1.0

        for eid in self.elevator_ids:
            s, f = self.move_s[eid], self.move_f[eid]
            self.p_move[eid] = (s + prior_s) / (s + f + prior_s + prior_f)

        for pid in self.person_ids:
            s, f = self.person_s[pid], self.person_f[pid]
            p_succ = (s + prior_s) / (s + f + prior_s + prior_f)
            self.p_enter[pid] = p_succ
            self.p_exit[pid] = p_succ

            n = self.reward_cnt[pid]
            base_c = 4.0
            c = base_c * max(0.1, (1.0 - horizon_ratio))
            if n == 0:
                self.avg_reward[pid] = 30.0 + c * math.sqrt(math.log(t + 1) / 1.0)
            else:
                self.avg_reward[pid] = (self.reward_sum[pid] / n) + c * math.sqrt(math.log(t + 1) / n)


        # Dynamic Expected Distances (D)
        self.D = {}
        for pid in self.person_ids:
            D_p = {}
            p_goal = self.goal[pid]
            D_p[('floor', p_goal)] = 0.0

            for _ in range(len(self.all_floors) + 2):
                for eid in self.elevator_ids:
                    val = float('inf')
                    for f in self.reachable[eid]:
                        cost = 1.0 / self.p_exit[pid]
                        if f != p_goal:
                            cost += D_p.get(('floor', f), float('inf'))
                        if val > 1.0 / self.p_move[eid] + cost:
                            val = 1.0 / self.p_move[eid] + cost
                    if val < D_p.get(('in', eid), float('inf')):
                        D_p[('in', eid)] = val

                for f in self.all_floors:
                    val = float('inf')
                    for eid in self.elevator_ids:
                        if f in self.reachable[eid]:
                            cost = 1.0 / self.p_enter[pid] + D_p.get(('in', eid), float('inf'))
                            if cost < val:
                                val = cost
                    if val < D_p.get(('floor', f), float('inf')):
                        D_p[('floor', f)] = val
            self.D[pid] = D_p

        # Deterministic absolute minimum steps (for dead-end pruning)
        self.min_D = {}
        for pid in self.person_ids:
            min_D_p = {}
            p_goal = self.goal[pid]
            min_D_p[('floor', p_goal)] = 0

            for _ in range(len(self.all_floors) + 2):
                for eid in self.elevator_ids:
                    val = float('inf')
                    for f in self.reachable[eid]:
                        val = min(val, 2 + min_D_p.get(('floor', f), float('inf')))
                    if val < min_D_p.get(('in', eid), float('inf')):
                        min_D_p[('in', eid)] = val

                for f in self.all_floors:
                    val = float('inf')
                    for eid in self.elevator_ids:
                        if f in self.reachable[eid]:
                            cost = 1 + min_D_p.get(('in', eid), float('inf'))
                            if cost < val:
                                val = cost
                    if val < min_D_p.get(('floor', f), float('inf')):
                        min_D_p[('floor', f)] = val
            self.min_D[pid] = min_D_p

        # Optimal global reward rate for heuristic extrapolation
        max_manual_rate = 0.0
        total_cost = 0.0
        total_rew = sum(self.avg_reward.values()) + self.goal_reward

        for pid in self.person_ids:
            c = self.get_min_steps(pid, ('floor', self.start_loc[pid]), self.initial_state[0])
            total_cost += c
            rate = self.avg_reward[pid] / (c + 1.0)
            if rate > max_manual_rate:
                max_manual_rate = rate

        natural_rate = total_rew / max(1.0, total_cost)
        
        self.optimal_reward_rate = max(max_manual_rate, natural_rate)

    def get_min_steps(self, pid, p_loc, elevs):
        if p_loc[0] == 'floor':
            f = p_loc[1]
            best = float('inf')
            for eid, e_f, _ in elevs:
                if f in self.reachable[eid]:
                    c = 1 + self.min_D[pid].get(('in', eid), float('inf'))
                    if e_f != f:
                        c += 1
                    if c < best:
                        best = c
            return best
        else:
            eid = p_loc[1]
            e_f = next((e[1] for e in elevs if e[0] == eid), None)
            if e_f == self.goal[pid]:
                return 1
            
            best_c = float('inf')
            for f in self.reachable[eid]:
                move_cost = 0 if f == e_f else 1
                c = move_cost + 1 + self.min_D[pid].get(('floor', f), float('inf'))
                if c < best_c:
                    best_c = c
            return best_c

    def get_dynamic_cost(self, pid, p_loc, elevs):
        if p_loc[0] == 'floor':
            f = p_loc[1]
            best = float('inf')
            for eid, e_f, _ in elevs:
                if f in self.reachable[eid]:
                    c = 1.0 / self.p_enter[pid] + self.D[pid].get(('in', eid), float('inf'))
                    if e_f != f:
                        c += 1.0 / self.p_move[eid]
                    if c < best:
                        best = c
            return best
        else:
            eid = p_loc[1]
            e_f = next((e[1] for e in elevs if e[0] == eid), None)
            if e_f == self.goal[pid]:
                return 1.0 / self.p_exit[pid]
            
            best_c = float('inf')
            for f in self.reachable[eid]:
                move_cost = 0.0 if f == e_f else 1.0 / self.p_move[eid]
                c = move_cost + 1.0 / self.p_exit[pid] + self.D[pid].get(('floor', f), float('inf'))
                if c < best_c:
                    best_c = c
            return best_c

    def heuristic(self, state, rem_horizon):
        elevs, persons, rem = state
        items = []
        for pid, loc in persons:
            c = self.get_dynamic_cost(pid, loc, elevs)
            v = self.avg_reward[pid]
            if c != float('inf'):
                items.append((pid, loc, v, c))

        items.sort(key=lambda x: x[2] / x[3] if x[3] > 0 else float('inf'), reverse=True)
        
        val_farm = 0.0
        rem_h_farm = float(rem_horizon)
        for pid, loc, v, c in items:
            if c > 0 and (v / c) >= self.optimal_reward_rate:
                if c <= rem_h_farm:
                    val_farm += v
                    rem_h_farm -= c
                else:
                    val_farm += v * (rem_h_farm / c)
                    rem_h_farm = 0
                    break
                    
        if rem_h_farm > 1.0:
            val_farm += (rem_h_farm - 1.0) * self.optimal_reward_rate
        else:
            val_farm += rem_h_farm * self.optimal_reward_rate

        val_natural = 0.0
        rem_h_nat = float(rem_horizon)
        for pid, loc, v, c in items:
            if c <= rem_h_nat:
                val_natural += v
                rem_h_nat -= c
            else:
                if c > 0:
                    val_natural += v * (rem_h_nat / c)
                rem_h_nat = 0
                break
                
        if rem_h_nat > 0 and len(items) == len(persons):
            val_natural += self.goal_reward
            val_natural += rem_h_nat * self.optimal_reward_rate


        fallback = (float(rem_horizon) - 1.0) * self.optimal_reward_rate if rem_horizon > 1.0 else 0.0

        return max(val_farm, val_natural, fallback)

    def get_legal_actions(self, state):
        elevs, persons, rem = state
        mandatory_exits = []

        for pid, loc in persons:
            if loc[0] == 'in':
                e_id = loc[1]
                e_f = next((e[1] for e in elevs if e[0] == e_id), None)
                if e_f == self.goal[pid]:
                    mandatory_exits.append(("EXIT", pid, e_id))
        
        if mandatory_exits:
            return mandatory_exits
            
        actions = [("RESET",)]
        
        active_floors = set(self.transfer_floors)
        for pid, loc in persons:
            if loc[0] == 'floor':
                active_floors.add(loc[1])
            active_floors.add(self.goal[pid])

        for e_id, cur_f, cur_w in elevs:
            for f in self.reachable[e_id]:
                if f != cur_f and f in active_floors:
                    actions.append(("MOVE", e_id, f))

        for pid, loc in persons:
            if loc[0] == 'floor':
                f_p = loc[1]
                for e_id, cur_f, cur_w in elevs:
                    if cur_f == f_p and cur_w + self.weight[pid] <= self.capacities[e_id]:
                        actions.append(("ENTER", pid, e_id))
            elif loc[0] == 'in':
                e_id = loc[1]
                e_f = next((e[1] for e in elevs if e[0] == e_id), None)
                if e_f in active_floors:
                    actions.append(("EXIT", pid, e_id))
                    
        return actions

    def get_transitions(self, state, action):
        elevs, persons, rem = state
        if action[0] == "RESET":
            return [(1.0, self.initial_state, 0.0)]

        name = action[0]
        transitions = []

        if name == "MOVE":
            e_id, target_f = action[1], action[2]
            e_idx = next(i for i, e in enumerate(elevs) if e[0] == e_id)
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_move[e_id]

            new_e_tuple = elevs[:e_idx] + ((e_id, target_f, cur_w),) + elevs[e_idx+1:]
            transitions.append((p_succ, (new_e_tuple, persons, rem), 0.0))

            fail_floors = set([cur_f]).union(set(self.reachable[e_id]) - set([target_f]))
            if fail_floors and p_succ < 1.0:
                p_fail_each = (1.0 - p_succ) / len(fail_floors)
                for f_fail in fail_floors:
                    fail_e = elevs[:e_idx] + ((e_id, f_fail, cur_w),) + elevs[e_idx+1:]
                    transitions.append((p_fail_each, (fail_e, persons, rem), 0.0))

        elif name == "ENTER":
            p_id, e_id = action[1], action[2]
            p_idx = next(i for i, p in enumerate(persons) if p[0] == p_id)
            e_idx = next(i for i, e in enumerate(elevs) if e[0] == e_id)
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_enter[p_id]

            new_e = elevs[:e_idx] + ((e_id, cur_f, cur_w + self.weight[p_id]),) + elevs[e_idx+1:]
            new_p = persons[:p_idx] + ((p_id, ('in', e_id)),) + persons[p_idx+1:]

            transitions.append((p_succ, (new_e, new_p, rem), 0.0))
            transitions.append((1.0 - p_succ, state, 0.0))

        elif name == "EXIT":
            p_id, e_id = action[1], action[2]
            p_idx = next(i for i, p in enumerate(persons) if p[0] == p_id)
            e_idx = next(i for i, e in enumerate(elevs) if e[0] == e_id)
            cur_f, cur_w = elevs[e_idx][1], elevs[e_idx][2]
            p_succ = self.p_exit[p_id]

            new_e_tuple = elevs[:e_idx] + ((e_id, cur_f, cur_w - self.weight[p_id]),) + elevs[e_idx+1:]

            if cur_f == self.goal[p_id]:
                rew = self.avg_reward[p_id]
                new_p = persons[:p_idx] + persons[p_idx+1:]
                new_rem = rem - 1
                if new_rem == 0:
                    rew += self.goal_reward
                    transitions.append((p_succ, self.initial_state, rew))
                else:
                    transitions.append((p_succ, (new_e_tuple, new_p, new_rem), rew))
            else:
                new_p = persons[:p_idx] + ((p_id, ('floor', cur_f)),) + persons[p_idx+1:]
                transitions.append((p_succ, (new_e_tuple, new_p, rem), 0.0))

            transitions.append((1.0 - p_succ, state, 0.0))

        return transitions

    def expectimax(self, state, depth, rem_horizon):
        if time.perf_counter() - self.start_time > self.time_for_step:
            raise Timeout()
        if rem_horizon <= 0:
            return 0.0
        
        elevs, persons, rem = state
        
        if persons:
            min_needed = min(self.get_min_steps(pid, loc, elevs) for pid, loc in persons)
            if rem_horizon < min_needed:
                return 0.0
        
        if depth == 0:
            return self.heuristic(state, rem_horizon)
        
        key = (state, rem_horizon)
        if key in self.memo:
            cached_v, cached_depth = self.memo[key]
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
        action_scores = []
        for a in ordered_actions:
            v = 0.0
            for prob, nxt_s, rew in self.get_transitions(state, a):
                if prob > 0:
                    v += prob * (self.expectimax(nxt_s, depth - 1, rem_horizon - 1) + rew)
            action_scores.append((v, a))

        action_scores.sort(key=lambda x: x[0], reverse=True)
        return [a for v, a in action_scores], action_scores[0][0]

    def choose_next_action(self, state):
        # 1. Update the learning model from previous action observation
        self._update_learning_model(state)
        
        # 2. Apply UCB and update dynamic heuristics
        self._update_probabilities_and_D()

        rem_horizon = self.max_steps - self.game.get_current_steps()
        elapsed = time.perf_counter() - self.episode_start_time
        rem_time = self.time_limit - elapsed
        self.time_for_step = (rem_time / max(1, rem_horizon)) * 0.85
        self.start_time = time.perf_counter()
        
        # CLEAR cache! The probabilities/heuristics change each turn.
        self.memo.clear()

        actions = self.get_legal_actions(state)
        if not actions:
            best_action = "RESET"
        elif len(actions) == 1:
            best_action = actions[0]
        else:
            best_action = actions[0]
            best_v = -float('inf')

            for a in actions:
                v = 0.0
                for prob, nxt_s, rew in self.get_transitions(state, a):
                    if prob > 0:
                        v += prob * (rew + self.heuristic(nxt_s, rem_horizon - 1))
                if v > best_v:
                    best_v = v
                    best_action = a

            ordered_actions = actions

            try:
                # Iterative Deepening. Capped at 5 for performance safety in deep MDPs.
                for depth in range(2, min(rem_horizon + 1, 6)): 
                    ordered_actions, v = self.expectimax_root(state, depth, rem_horizon, ordered_actions)
                    best_action = ordered_actions[0]
            except Timeout:
                pass

        self.last_state = state
        
        if isinstance(best_action, str):
            self.last_action = best_action
            return best_action
            
        if best_action[0] == "RESET":
            self.last_action = "RESET"
            return "RESET"
            
        formatted_action = f"{best_action[0]}{{{best_action[1]},{best_action[2]}}}"
        self.last_action = formatted_action
        return formatted_action