"""
dynamic_programming.py - bottom-up (tabulation) DP for 0/1 Knapsack.

    dp[i][w] = best value using the FIRST i items with capacity w

    dp[0][w] = 0 and dp[i][0] = 0                       (base cases)
    if weights[i-1] > w:  dp[i][w] = dp[i-1][w]         (item does not fit)
    else:                 dp[i][w] = max(dp[i-1][w],                        # exclude
                                         values[i-1] + dp[i-1][w - weights[i-1]])  # include

Every sub-problem is solved exactly once and stored, so nothing is recomputed.
Time O(nW), space O(nW).  W is the NUMBER capacity (not the input length), so
O(nW) is "pseudo-polynomial".
"""
from common import validate_input, weight_gcd


def knapsack_dp(weights, values, capacity):
    """Return (best_value, dp_table, cells_computed)."""
    validate_input(weights, values, capacity)
    n = len(weights)
    # Row 0 and column 0 stay 0 : these are the base cases.
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    cells = 0
    for i in range(1, n + 1):
        wt, val = weights[i - 1], values[i - 1]
        for w in range(1, capacity + 1):
            cells += 1
            if wt > w:                               # item too heavy
                dp[i][w] = dp[i - 1][w]
            else:                                    # max(exclude, include)
                dp[i][w] = max(dp[i - 1][w], val + dp[i - 1][w - wt])
    return dp[n][capacity], dp, cells


def dp_backtrack(dp, weights, capacity):
    """Walk back through the finished table and return the chosen item indices.

    If dp[i][w] differs from dp[i-1][w], item i-1 must have been taken.
    """
    selected, w = [], capacity
    for i in range(len(weights), 0, -1):
        if dp[i][w] != dp[i - 1][w]:
            selected.append(i - 1)
            w -= weights[i - 1]
    selected.reverse()
    return selected


def trace_dp(weights, values, capacity, max_events=20000):
    """Same table filling, but records events for the animation.

    Only columns that are multiples of g = gcd(weights) are recorded as
    events (all other columns just copy the column to their left), but EVERY
    cell is still computed and counted in 'ops'.
    """
    validate_input(weights, values, capacity)
    n = len(weights)
    g = weight_gcd(weights)
    dp = [[0] * (capacity + 1) for _ in range(n + 1)]
    events, cells = [], 0
    events.append(dict(type="init", ops=0))
    for i in range(1, n + 1):
        wt, val = weights[i - 1], values[i - 1]
        for w in range(1, capacity + 1):
            cells += 1
            exclude = dp[i - 1][w]
            include = val + dp[i - 1][w - wt] if wt <= w else None
            dp[i][w] = exclude if include is None else max(exclude, include)
            if w % g == 0:
                events.append(dict(type="cell", i=i, w=w, wt=wt, val=val,
                                   exclude=exclude, include=include,
                                   result=dp[i][w],
                                   take=(include is not None and include > exclude),
                                   ops=cells))
                if len(events) > max_events:
                    raise ValueError("DP table too large to animate")
    # backtracking
    selected, w, path = [], capacity, [(n, capacity)]
    events.append(dict(type="bt_start", i=n, w=capacity, ops=cells))
    for i in range(n, 0, -1):
        took = dp[i][w] != dp[i - 1][w]
        events.append(dict(type="bt", i=i, w=w, took=took, here=dp[i][w],
                           above=dp[i - 1][w], wt=weights[i - 1], ops=cells))
        if took:
            selected.append(i - 1)
            w -= weights[i - 1]
        path.append((i - 1, w))
    selected.reverse()
    events.append(dict(type="done", ops=cells))
    return dict(events=events, dp=dp, value=dp[n][capacity], selected=selected,
                cells=cells, g=g, path=path)
