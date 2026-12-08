"""
======================================================================
AI Usage Declaration
======================================================================
As per the assignment guidelines, I would like to declare the use of 
AI tools in the development of this solution:

1. Gemini Pro: 
   Used as an advisory tool for debugging, consulting on the relevance of 
   algorithmic ideas I have thought of, and seeking advice on efficient 
   Python implementations (e.g., selecting optimal data structures for 
   specific procedures to improve performance). I also used this model 
   to draft this AI usage statement based on my explanation of the usage.

2. GitHub Copilot (built-in VS): 
   Used for writing, formulating, and auto-completing the textual 
   comments within the code.
======================================================================
"""

class ElevatorsProblem:
    """This class implements an elevators problem"""

    def __init__(self, initial):

        self.height = initial["height"]
        self.elevators_data =[]
        self.persons_data = []

        # cretaing compact elevators state without constant data, and saving the constant data in a dictionary for later use
        elevators_state=[]
        for id,info in initial["Elevators"].items():
            elevators_state.append(info[0])
            self.elevators_data.append(tuple([id] + list(info[1:])))
        # cretaing compact persons state without constant data, and saving the constant data in a dictionary for later use
        persons_state=[]
        for id,info in initial["Persons"].items():
            #note that if a person is in a floor we just put the floor number in the second place, but if the person is in an elevator we put the elevator -(1+elevator_id) in the second place, this way we can easily check if a person is in an elevator or not by checking if the second place is negative or not
            #here the intial place is a floor so just info[0]
            persons_state.append(info[0])
            self.persons_data.append(tuple([id] + list(info[1:])))
        
        # if a floor is not a start or target for any person, and it's not a transfer floor, then we can ignore it, since no one will want to wait there and no elevator will want to stop there, so we can filter the elevators floors to only include the relevant ones
        self.relavant_floors = set()
        for strart,_,target in initial["Persons"].values():
            self.relavant_floors.add(strart)
            self.relavant_floors.add(target)

        self.transfer_floors = set()
        elevators_list = list(initial["Elevators"].values())
        for i in range(len(elevators_list)):
            for j in range(i + 1, len(elevators_list)):
                floors_e1 = set(elevators_list[i][1]).union({elevators_list[i][0]})
                floors_e2 = set(elevators_list[j][1]).union({elevators_list[j][0]})
                
                transfer_floors = floors_e1.intersection(floors_e2)
                self.transfer_floors.update(transfer_floors)
        self.relavant_floors.update(self.transfer_floors)


        for e_info in self.elevators_data:
            original_floors = set(e_info[1])
            max_weight = e_info[2]
            
            filtered_floors = tuple(original_floors.intersection(self.relavant_floors))
            
            self.elevators_data[self.elevators_data.index(e_info)] = (e_info[0], filtered_floors, max_weight)

        # Pre-computation for Heuristic: Min ENTER/EXIT actions ---
        num_elevators = len(self.elevators_data)
        
        # Initialize distance matrix for Floyd-Warshall
        # dist[i][j] will store the minimum number of TRANSFERS between elevator i and j.
        dist = [[float('inf')] * num_elevators for _ in range(num_elevators)]
        for i in range(num_elevators):
            dist[i][i] = 0
            for j in range(i + 1, num_elevators):
                # If they share at least one floor, it takes 1 transfer to move between them (adjacency matrix)
                floors_i = set(self.elevators_data[i][1]).union({elevators_state[i]})
                floors_j = set(self.elevators_data[j][1]).union({elevators_state[j]})
                if floors_i.intersection(floors_j):
                    dist[i][j] = dist[j][i] = 1

        # Floyd-Warshall Algorithm
        for k in range(num_elevators):
            for i in range(num_elevators):
                for j in range(num_elevators):
                    if dist[i][k] + dist[k][j] < dist[i][j]:
                        dist[i][j] = dist[i][k] + dist[k][j]

        self.floor_to_goal_actions = {}
        self.elev_to_goal_actions = {}
        
        # Helper to find minimum elevators needed from a set of start elevators to a target floor
        def get_min_elevators(start_elevators, target_f):
            target_elevators = [i for i, data in enumerate(self.elevators_data) if target_f in data[1] or target_f == elevators_state[i]]
            if not target_elevators or not start_elevators:
                return float('inf')
            
            # min_transfers is the minimum distance in our FW matrix
            min_transfers = min(dist[s][t] for s in start_elevators for t in target_elevators)
            
            if min_transfers == float('inf'):
                return float('inf')
            
            # The number of elevators used is the number of transfers + 1
            return min_transfers + 1

        # Populate the dictionaries for O(1) retrieval during h_astar
        for target_f in self.relavant_floors:
            # From any elevator to target_f
            for e_idx in range(num_elevators):
                depth = get_min_elevators([e_idx], target_f)
                if depth != float('inf'):
                    # inside an elevator: depth = k. Actions = EXIT + (ENTER+EXIT)*(k-1) = 2k - 1
                    self.elev_to_goal_actions[(e_idx, target_f)] = 2 * depth - 1
                else:
                    self.elev_to_goal_actions[(e_idx, target_f)] = float('inf')
            
            # From any floor to target_f
            for start_f in self.relavant_floors:
                if start_f == target_f:
                    self.floor_to_goal_actions[(start_f, target_f)] = 0
                else:
                    start_elevators = [i for i, data in enumerate(self.elevators_data) if start_f in data[1] or start_f == elevators_state[i]]
                    depth = get_min_elevators(start_elevators, target_f)
                    if depth != float('inf'):
                        # waiting at floor: depth = k. Actions = (ENTER+EXIT)*k = 2k
                        self.floor_to_goal_actions[(start_f, target_f)] = 2 * depth
                    else:
                        self.floor_to_goal_actions[(start_f, target_f)] = float('inf')

        self.max_cap_by_floor = {}
        for floor in self.relavant_floors:
            max_cap = 0
            for e_id, reachable, wmax in self.elevators_data:
                if floor in reachable:
                    if wmax > max_cap:
                        max_cap = wmax
            self.max_cap_by_floor[floor] = max_cap

        # the state is a tuple of two tuples, one for elevators and one for persons, each sorted by id, to make it hashable and comparable
        start_state = (tuple(elevators_state), tuple(persons_state))

        """ Constructor only needs the initial state.
        Don't forget to set the goal or implement the goal test"""
        self.initial = start_state

    def successor(self, state):
        """ Generates the successor states returns [(action, achieved_states, ...)]"""

        # for each elevator we want to know which people are inside, and for each floor we want to know which people are waiting there, so we can generate the possible actions
        population_list = [[] for _ in state[0]]

        waiting_at_floor = [[] for _ in range(self.height+1)]

        # list for each elevator of the total weight of the people inside, to check if we can add more people or not
        current_weights = [0] * len(state[0])

        for p_idx, loc in enumerate(state[1]):
            if loc < 0:
                e_idx = -loc - 1
                population_list[e_idx].append(p_idx)
                current_weights[e_idx] += self.persons_data[p_idx][1]
            else:
                
                waiting_at_floor[loc].append(p_idx)

        # First we check if we can EXIT any person to their goal floor, if so we only return this action since it's strictly optimal to do it immediately
        for e_idx, e_floor in enumerate(state[0]):
            for p_idx in population_list[e_idx]:
                if e_floor == self.persons_data[p_idx][2]: # Person is at their goal
                    new_persons = state[1][:p_idx] + (e_floor,) + state[1][p_idx+1:]
                    p_id = self.persons_data[p_idx][0]
                    e_id = self.elevators_data[e_idx][0]
                    # We ONLY return this specific exit action. It's strictly optimal.
                    return [(f"EXIT{{{p_id},{e_id}}}", (state[0], new_persons))]

        # populated_floors is the set of floors that have people waiting at them, we will use it to check if it's worth to move an elevator to a floor or not
        populated_floors = {i for i, waiting in enumerate(waiting_at_floor) if waiting}
        
        successors = []
        for e_idx,e_floor in enumerate(state[0]):

            #gathering useful information about the current elevator state to decide which actions are worth to generate
            is_full = (current_weights[e_idx] == self.elevators_data[e_idx][2])
            passengers_destinations = [self.persons_data[p_idx][2] for p_idx in population_list[e_idx]]
            
            # useful_floors is the set of floors that are worth to move to, if the elevator is not full we want to move to floors that have waiting people, and if there are people in the elevator we want to move to their destination floors, and we always want to move to transfer floors since they can increase our options for future moves
            useful_floors = set(self.transfer_floors)
            useful_floors.update(passengers_destinations)
            if not is_full:
                useful_floors.update(populated_floors)
            
            # necessary for the action string
            e_id = self.elevators_data[e_idx][0]

            # generating MOVE actions
            for pos in self.elevators_data[e_idx][1]:
                # we don't want to generate moves to the same floor, or to floors that are not useful(transfer floors or destinations) to move to.
                if pos == e_floor or pos not in useful_floors:
                    continue
                # if the elevator is full and the floor is not a destination for any of the passengers and it's not a transfer floor then it's not useful to move there since we won't be able to exit any passenger there and we won't be able to enter any passenger there, so we skip generating this move
                if is_full and pos not in passengers_destinations and pos not in self.transfer_floors:
                    continue
                new_elevators = state[0][:e_idx] + (pos,) + state[0][e_idx+1:]
                successors.append((f"MOVE{{{e_id},{pos}}}", (new_elevators, state[1])))
            
            # generating EXIT actions
            for p_idx in population_list[e_idx]:
                # if its not transfer floor then it's not useful to exit since we already checked the case where they can exit to their goal floor, but if it's a transfer floor it can be useful to exit there even if it's not their goal floor since it can increase our options for future moves
                if e_floor in self.transfer_floors:
                    new_persons = state[1][:p_idx] + (e_floor,) + state[1][p_idx+1:]
                    p_id = self.persons_data[p_idx][0]
                    successors.append((f"EXIT{{{p_id},{e_id}}}", (state[0], new_persons)))
            
            # if the elevator is full or there are no people waiting at the current floor, then we don't generate ENTER actions since they won't be useful
            if is_full or e_floor not in populated_floors:
                continue
                
            # generating ENTER actions
            for p_idx in waiting_at_floor[e_floor]:
                # we don't want to generate enter actions for people that are already at their goal floor, since it's not useful to enter them to an elevator just to exit them again at the same floor.
                if e_floor == self.persons_data[p_idx][2]:
                    continue
                # only ENTER if it doesn't exceed the weight limit.
                if current_weights[e_idx] + self.persons_data[p_idx][1] <= self.elevators_data[e_idx][2]:
                    new_persons = state[1][:p_idx] + (-(e_idx + 1),) + state[1][p_idx+1:]
                    p_id = self.persons_data[p_idx][0]
                    successors.append((f"ENTER{{{p_id},{e_id}}}", (state[0], new_persons)))

        return successors



    def goal_test(self, state):
        """ given a state, checks if this is the goal state, compares to the created goal state returns True/False"""
        for i in range(len(state[1])):
            if state[1][i] != self.persons_data[i][2]:
                return False
        return True

    def h_astar(self, node):
        elevators, persons = node.state
        h = 0
        # initialize some useful data structures for the heuristic calculation
        current_elevator_floors = set(elevators)
        
        waiting_weight_by_floor = {}
        waiting_people_by_floor = {}
        elevators_on_floor = {}
        
        # we calculate the heuristic based on the number of actions needed to get each person to their goal floor, assuming no capacity constraints and that they can always take the optimal elevator, plus a lower bound on the number of MOVE actions needed to get elevators to the right floors to serve the waiting people, based on the number of people waiting at each floor and the elevators capacities, and we use pre-computed values for the number of ENTER/EXIT actions needed from each floor and elevator to each target floor based on the minimum number of transfers needed, which we computed in the constructor using Floyd-Warshall algorithm.
        for e_idx, f in enumerate(elevators):
            elevators_on_floor[f] = elevators_on_floor.get(f, 0) + 1
            
        required_floors = set()
        
        # ENTER/EXIT part
        for p_idx, loc in enumerate(persons):
            goal = self.persons_data[p_idx][2]
            
            if loc == goal:
                continue
                
            if loc >= 0: # Person is waiting at a floor
                # if the person is waiting at a floor, we need to consider the cost to ENTER to an elevator that can get them to their goal floor, which might be different from the cost to ENTER to an elevator that can get them to a transfer floor, since it might require a different number of TRANSFERS, so we use the pre-computed dictionary for this
                h += self.floor_to_goal_actions.get((loc, goal), 0)
                
                # we add the current floor and the goal floor to the required floors, since we will need to move there eventually to ENTER and EXIT the person, and if they are not currently occupied by an elevator it will require at least one MOVE action to get there
                required_floors.add(loc)
                required_floors.add(goal)

                # we also want to account for the weight on each floor, since if there are many people waiting at a floor and the elevators have low capacity, it might require multiple trips to get them all on their way to the goal, so we calculate a lower bound on the number of MOVE actions needed to serve all the waiting people based on their total weight and the elevators capacities, and we add this to the heuristic as well
                waiting_weight_by_floor[loc] = waiting_weight_by_floor.get(loc, 0) + self.persons_data[p_idx][1]
                waiting_people_by_floor[loc] = waiting_people_by_floor.get(loc, 0) + 1
            else: # Person is inside an elevator
                e_idx = -loc - 1
                # if the person is inside an elevator, we need to consider the cost to EXIT to their goal floor, which might be different from the cost to EXIT to a transfer floor, since it might require a different number of TRANSFERS, so we use the pre-computed dictionary for this as well
                h += self.elev_to_goal_actions.get((e_idx, goal), 0)
                # we also add the goal floor to the required floors, since we will need to move there eventually to EXIT the person, and if it's not currently occupied by an elevator it will require at least one MOVE action to get there
                required_floors.add(goal)
                
        # basic MOVE lower bound: every required floor not currently occupied needs at least one MOVE
        uncovered_floors = required_floors - current_elevator_floors
        h += len(uncovered_floors)
        
        # stronger MOVE lower bound for floors with waiting people and capacity bottlenecks
        for floor, total_weight in waiting_weight_by_floor.items():
            """
            max_cap = 0
            for e_idx, (e_id, reachable, wmax) in enumerate(self.elevators_data):
                if floor in reachable:
                    if wmax > max_cap:
                        max_cap = wmax
            """
            max_cap=self.max_cap_by_floor[floor]
            if max_cap > 0:
                # the number of visits needed is the total weight divided by the max capacity, rounded up, since in each visit we can only serve at most max_cap weight, so if there are 20 weight waiting and the max capacity is 6, we need at least 4 visits to serve them all (6+6+6+2)
                visits_needed = (total_weight + max_cap - 1) // max_cap
                already_there = elevators_on_floor.get(floor, 0)
                
                # if there are already elevators at the floor, they can help reduce the number of visits needed, but they might not be enough to cover all the weight, so we calculate the effective number of visits needed after accounting for the already there elevators
                effective_already_there = already_there
                if floor not in current_elevator_floors:
                    effective_already_there = max(1, already_there) 
                    
                # if the number of visits needed is greater than the effective number of elevators already there, then we need additional MOVE actions to bring more elevators, so we add that to the heuristic
                if visits_needed > effective_already_there:
                    h += visits_needed - effective_already_there
                    
        return h

def create_elevators_problem(game):
    """ Create an elevators problem, based on the description.
    game - tuple of tuples as described in pdf file"""
    return ElevatorsProblem(game)
