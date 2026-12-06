"""
tests.py - unit tests.   Run with:   python tests.py     (or: python main.py --test)
"""
import itertools
import random
import unittest

from common import (EXAMPLE_WEIGHTS as W, EXAMPLE_VALUES as V,
                    EXAMPLE_CAPACITY as CAP)
from divide_and_conquer import knapsack_dc, dc_selected_items, trace_dc
from greedy import knapsack_greedy, trace_greedy
from dynamic_programming import knapsack_dp, dp_backtrack, trace_dp


def brute_force(weights, values, capacity):
    """Try all 2^n subsets - an independent check of the three algorithms."""
    best = 0
    for mask in itertools.product([0, 1], repeat=len(weights)):
        w = sum(m * x for m, x in zip(mask, weights))
        if w <= capacity:
            best = max(best, sum(m * x for m, x in zip(mask, values)))
    return best


def run_all(weights, values, capacity):
    dc, _ = knapsack_dc(weights, values, capacity)
    gr, _, _ = knapsack_greedy(weights, values, capacity)
    dp, _, _ = knapsack_dp(weights, values, capacity)
    return dc, gr, dp


class TestRequiredCases(unittest.TestCase):
    def test_main_example(self):
        dc, gr, dp = run_all(W, V, CAP)
        self.assertEqual((dc, gr, dp), (220, 160, 220))

    def test_selected_items_main_example(self):
        self.assertEqual(dc_selected_items(W, V, CAP), [1, 2])      # B, C
        value, table, _ = knapsack_dp(W, V, CAP)
        self.assertEqual(dp_backtrack(table, W, CAP), [1, 2])
        _, picked, _ = knapsack_greedy(W, V, CAP)
        self.assertEqual(sorted(picked), [0, 1])                    # A, B

    def test_greedy_finds_optimum(self):          # capacity 30: A + B = 160
        dc, gr, dp = run_all(W, V, 30)
        self.assertEqual((dc, gr, dp), (160, 160, 160))

    def test_greedy_fails(self):                  # capacity 50
        dc, gr, dp = run_all(W, V, 50)
        self.assertLess(gr, dp)

    def test_no_item_fits(self):
        self.assertEqual(run_all(W, V, 5), (0, 0, 0))

    def test_all_items_fit(self):
        self.assertEqual(run_all(W, V, 100), (280, 280, 280))

    def test_zero_capacity(self):
        self.assertEqual(run_all(W, V, 0), (0, 0, 0))

    def test_empty_item_list(self):
        self.assertEqual(run_all([], [], 10), (0, 0, 0))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            knapsack_dp([0], [5], 10)
        with self.assertRaises(ValueError):
            knapsack_dc([1, 2], [5], 10)
        with self.assertRaises(ValueError):
            knapsack_greedy([1], [5], -1)


class TestRandomised(unittest.TestCase):
    def test_against_brute_force(self):
        rng = random.Random(2026)
        for _ in range(200):
            n = rng.randint(0, 9)
            w = [rng.randint(1, 15) for _ in range(n)]
            v = [rng.randint(0, 40) for _ in range(n)]
            cap = rng.randint(0, 50)
            best = brute_force(w, v, cap)
            dc, gr, dp = run_all(w, v, cap)
            self.assertEqual(dc, best)
            self.assertEqual(dp, best)
            self.assertLessEqual(gr, best)         # greedy never beats optimum

    def test_selected_sets_are_feasible_and_optimal(self):
        rng = random.Random(7)
        for _ in range(100):
            n = rng.randint(1, 8)
            w = [rng.randint(1, 12) for _ in range(n)]
            v = [rng.randint(0, 30) for _ in range(n)]
            cap = rng.randint(0, 40)
            best, table, _ = knapsack_dp(w, v, cap)
            for chosen in (dp_backtrack(table, w, cap),
                           dc_selected_items(w, v, cap)):
                self.assertLessEqual(sum(w[i] for i in chosen), cap)
                self.assertEqual(sum(v[i] for i in chosen), best)

    def test_traces_match_clean_versions(self):
        rng = random.Random(11)
        for _ in range(60):
            n = rng.randint(1, 5)
            w = [rng.randint(1, 10) for _ in range(n)]
            v = [rng.randint(0, 30) for _ in range(n)]
            cap = rng.randint(0, 30)
            val, calls = knapsack_dc(w, v, cap)
            t = trace_dc(w, v, cap)
            self.assertEqual((t["value"], t["calls"]), (val, calls))
            self.assertEqual(sorted(t["selected"]), dc_selected_items(w, v, cap))
            gv, gsel, gops = knapsack_greedy(w, v, cap)
            tg = trace_greedy(w, v, cap)
            self.assertEqual((tg["value"], tg["selected"], tg["ops"]),
                             (gv, gsel, gops))
            dv, table, cells = knapsack_dp(w, v, cap)
            td = trace_dp(w, v, cap)
            self.assertEqual((td["value"], td["cells"]), (dv, cells))
            self.assertEqual(td["selected"], dp_backtrack(table, w, cap))

    def test_call_count_example(self):
        self.assertEqual(knapsack_dc(W, V, CAP)[1], 14)
        t = trace_dc(W, V, CAP)
        self.assertEqual((t["calls"], t["distinct"]), (14, 13))   # one repeat


if __name__ == "__main__":
    unittest.main(verbosity=2)
