"""
common.py - shared helpers used by every module in the project.

Holds the common example (so that all three algorithms get EXACTLY the same
input) and a validator for user supplied inputs.
"""
from math import gcd
from functools import reduce

# ---- The common example used everywhere in the project -------------------
EXAMPLE_NAMES = ["A", "B", "C"]
EXAMPLE_WEIGHTS = [10, 20, 30]
EXAMPLE_VALUES = [60, 100, 120]
EXAMPLE_CAPACITY = 50


def default_names(n):
    """Item names A, B, C, ... for n items."""
    return [chr(ord("A") + i) for i in range(n)]


def validate_input(weights, values, capacity):
    """Raise ValueError if the knapsack input is not valid.

    Rules: same number of weights and values, weights are positive integers,
    values are non-negative integers, capacity is a non-negative integer.
    """
    if len(weights) != len(values):
        raise ValueError("weights and values must have the same length")
    for w in weights:
        if not isinstance(w, int) or w <= 0:
            raise ValueError("every weight must be a positive integer")
    for v in values:
        if not isinstance(v, int) or v < 0:
            raise ValueError("every value must be a non-negative integer")
    if not isinstance(capacity, int) or capacity < 0:
        raise ValueError("capacity must be a non-negative integer")


def weight_gcd(weights):
    """Greatest common divisor of all weights (used to group DP columns)."""
    return reduce(gcd, weights) if weights else 1


def names_of(indices, names):
    """Turn a list of item indices into a readable string such as 'B, C'."""
    if not indices:
        return "none"
    return ", ".join(names[i] for i in sorted(indices))


def parse_items(text):
    """Parse a text such as  'A:10:60, B:20:100'  or  '10:60; 20:100'.

    Each item is  name:weight:value  (name optional).  Returns
    (names, weights, values).  Raises ValueError with a friendly message.
    """
    names, weights, values = [], [], []
    tokens = [t for t in text.replace(";", ",").split(",") if t.strip()]
    if not tokens:
        raise ValueError("Enter at least one item, e.g.  A:10:60, B:20:100")
    for k, tok in enumerate(tokens):
        parts = tok.replace(":", " ").split()
        try:
            if len(parts) == 3:
                name, w, v = parts[0], int(parts[1]), int(parts[2])
            elif len(parts) == 2:
                name, w, v = default_names(k + 1)[k], int(parts[0]), int(parts[1])
            else:
                raise ValueError
        except ValueError:
            raise ValueError(f"Cannot read item '{tok.strip()}'. Use name:weight:value, e.g. A:10:60")
        names.append(name)
        weights.append(w)
        values.append(v)
    validate_input(weights, values, 0)
    return names, weights, values
