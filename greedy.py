"""
greedy.py - Greedy heuristic for 0/1 Knapsack (value / weight ratio).

Steps:
    1. ratio[i] = value[i] / weight[i]
    2. sort the items by ratio, highest first
    3. walk through the sorted list and take an item whenever it still fits

Items are NEVER split (that would be Fractional Knapsack, a different problem).
For 0/1 Knapsack this heuristic is NOT guaranteed to be optimal.

Time  : O(n log n)  (dominated by the sort)
Space : the implementation builds a ratio list (n numbers) and an index list
        (n numbers); Python's sort (Timsort) needs up to O(n) extra memory.
        So the auxiliary space of THIS implementation is O(n).
        (With an in-place heap sort it would be O(1) extra besides the output.)
"""
from functools import cmp_to_key
from common import validate_input


def _sort_by_ratio(weights, values):
    """Return (order, ratios, comparisons).

    order = item indices sorted by ratio (highest first; equal ratios keep
    their original order because Python's sort is stable).
    comparisons = how many times the sort compared two ratios.
    """
    n = len(weights)
    ratios = [values[i] / weights[i] for i in range(n)]
    comparisons = [0]

    def compare(a, b):
        comparisons[0] += 1
        if ratios[a] > ratios[b]:
            return -1            # a comes first
        if ratios[a] < ratios[b]:
            return 1
        return 0

    order = sorted(range(n), key=cmp_to_key(compare))
    return order, ratios, comparisons[0]


def knapsack_greedy(weights, values, capacity):
    """Return (total_value, selected_indices_in_pick_order, operations).

    operations = n ratio computations + sort comparisons + n 'does it fit?' checks
    """
    validate_input(weights, values, capacity)
    order, ratios, comparisons = _sort_by_ratio(weights, values)
    remaining, total, selected, fit_checks = capacity, 0, [], 0
    for i in order:
        fit_checks += 1
        if weights[i] <= remaining:          # take the whole item or nothing
            selected.append(i)
            remaining -= weights[i]
            total += values[i]
    return total, selected, len(weights) + comparisons + fit_checks


def trace_greedy(weights, values, capacity):
    """Same algorithm, but records events for the animation."""
    validate_input(weights, values, capacity)
    n = len(weights)
    order, ratios, comparisons = _sort_by_ratio(weights, values)
    events, ops = [], 0
    for i in range(n):                                   # 1. ratios
        ops += 1
        events.append(dict(type="ratio", item=i, ratio=ratios[i], ops=ops))
    ops += comparisons                                   # 2. sort
    events.append(dict(type="sort", order=order, comparisons=comparisons,
                       ops=ops))
    remaining, total, selected = capacity, 0, []
    for rank, i in enumerate(order):                     # 3. selection
        ops += 1
        fits = weights[i] <= remaining
        events.append(dict(type="consider", item=i, rank=rank, fits=fits,
                           remaining=remaining, total=total, ops=ops))
        if fits:
            remaining -= weights[i]
            total += values[i]
            selected.append(i)
            events.append(dict(type="accept", item=i, rank=rank,
                               remaining=remaining, total=total, ops=ops))
        else:
            events.append(dict(type="reject", item=i, rank=rank,
                               remaining=remaining, total=total, ops=ops))
    events.append(dict(type="done", remaining=remaining, total=total, ops=ops))
    return dict(events=events, order=order, ratios=ratios, value=total,
                selected=selected, ops=ops, remaining=remaining)
