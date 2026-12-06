"""
divide_and_conquer.py - 0/1 Knapsack by plain recursion (include / exclude).

Idea (Divide and Conquer = break the problem into smaller sub-problems):
    solve(i, cap) = best value using items i, i+1, ..., n-1 with capacity cap
        * base case : i == n            -> 0   (no items left)
        * exclude   : solve(i+1, cap)
        * include   : values[i] + solve(i+1, cap - weights[i])   (only if it fits)
        * answer    : the maximum of the two

There is NO memoization: the same (i, cap) pair can be solved many times.
That is why the running time is exponential, O(2^n).
Auxiliary space is O(n): only the recursion stack (depth n+1) is used.
"""
from common import validate_input


# --------------------------------------------------------------------------
# 1. The clean algorithm (this is the one to explain in the viva)
# --------------------------------------------------------------------------
def _solve(weights, values, i, cap, counter):
    """Recursive helper.  counter[0] counts how many calls were made."""
    counter[0] += 1                      # one more recursive call
    if i == len(weights):                # base case: no items left
        return 0

    NOT_ALLOWED = -1                     # marks "item does not fit"
    include_value = NOT_ALLOWED
    if weights[i] <= cap:                # include only if the item fits
        include_value = values[i] + _solve(weights, values, i + 1,
                                           cap - weights[i], counter)
    exclude_value = _solve(weights, values, i + 1, cap, counter)
    return max(include_value, exclude_value)


def knapsack_dc(weights, values, capacity):
    """Return (best_value, number_of_recursive_calls)."""
    validate_input(weights, values, capacity)
    counter = [0]
    best = _solve(weights, values, 0, capacity, counter)
    return best, counter[0]


def dc_selected_items(weights, values, capacity):
    """Indices of the chosen items.

    The recursion above returns only values, so we walk down the recursion
    tree once, at every item picking the branch that gave the better value
    (ties go to 'exclude').  Returns a sorted list of indices.
    """
    validate_input(weights, values, capacity)
    chosen, cap = [], capacity
    for i in range(len(weights)):
        exclude_value = _solve(weights, values, i + 1, cap, [0])
        include_value = -1
        if weights[i] <= cap:
            include_value = values[i] + _solve(weights, values, i + 1,
                                               cap - weights[i], [0])
        if include_value > exclude_value:
            chosen.append(i)
            cap -= weights[i]
    return chosen


# --------------------------------------------------------------------------
# 2. The traced algorithm (same recursion, but it records what happens so the
#    animation can replay it step by step).  tests.py checks that it returns
#    exactly the same answer and call count as knapsack_dc().
# --------------------------------------------------------------------------
def trace_dc(weights, values, capacity, max_nodes=127):
    """Run the recursion and record the recursion tree and a list of events.

    Returns a dict with: nodes, events, value, selected, calls, distinct.
    Each node: id, parent, branch ('root'/'include'/'exclude'), i, cap,
               children, base, repeat_of, value, inc_value, exc_value, take.
    """
    validate_input(weights, values, capacity)
    n = len(weights)
    nodes, events, first_seen = [], [], {}

    def solve(i, cap, parent, branch):
        if len(nodes) >= max_nodes:
            raise ValueError("recursion tree too large to draw "
                             "(use at most 5 items)")
        nid = len(nodes)
        node = dict(id=nid, parent=parent, branch=branch, i=i, cap=cap,
                    children=[], base=(i == n),
                    repeat_of=first_seen.get((i, cap)),   # earlier twin node
                    value=None, inc_value=None, exc_value=None, take=False)
        nodes.append(node)
        first_seen.setdefault((i, cap), nid)
        if parent is not None:
            nodes[parent]["children"].append(nid)
        calls = len(nodes)

        if i == n:                                   # base case
            node["value"] = 0
            events.append(dict(type="base", node=nid, ops=calls))
            return 0
        events.append(dict(type="call", node=nid, ops=calls))

        if weights[i] <= cap:                        # include branch
            node["inc_value"] = values[i] + solve(i + 1, cap - weights[i],
                                                  nid, "include")
        node["exc_value"] = solve(i + 1, cap, nid, "exclude")
        inc = -1 if node["inc_value"] is None else node["inc_value"]
        node["take"] = inc > node["exc_value"]
        node["value"] = max(inc, node["exc_value"])
        events.append(dict(type="return", node=nid, ops=len(nodes)))
        return node["value"]

    best = solve(0, capacity, None, "root")

    # Follow the winning branches from the root to find the optimal path.
    selected, on_path, cur = [], {0}, 0
    while not nodes[cur]["base"]:
        node = nodes[cur]
        kids = {nodes[c]["branch"]: c for c in node["children"]}
        if node["take"]:
            selected.append(node["i"])
            cur = kids["include"]
        else:
            cur = kids["exclude"]
        on_path.add(cur)
    for nd in nodes:
        nd["on_path"] = nd["id"] in on_path
    events.append(dict(type="optimal", ops=len(nodes)))
    events.append(dict(type="done", ops=len(nodes)))
    distinct = len({(nd["i"], nd["cap"]) for nd in nodes})
    return dict(nodes=nodes, events=events, value=best, selected=selected,
                calls=len(nodes), distinct=distinct)
