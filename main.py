"""
main.py - entry point of the project.

    python main.py                 open the interactive animation window
    python main.py --demo          print the results of all three algorithms
    python main.py --test          run the unit tests
    python main.py --benchmark     measure time / operations, save charts
    python main.py --figures       save screenshots of the animation to figures/
    python main.py --video         export animation.mp4  (add --gif for a GIF)
    python main.py --all           test + benchmark + figures + video
"""
import argparse
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from common import (EXAMPLE_NAMES, EXAMPLE_WEIGHTS, EXAMPLE_VALUES, EXAMPLE_CAPACITY, names_of)
from divide_and_conquer import knapsack_dc, dc_selected_items
from greedy import knapsack_greedy
from dynamic_programming import knapsack_dp, dp_backtrack


def demo():
    """Run the three algorithms on the common example and print a summary."""
    w, v, cap, names = EXAMPLE_WEIGHTS, EXAMPLE_VALUES, EXAMPLE_CAPACITY, EXAMPLE_NAMES
    print("0/1 Knapsack - common input")
    print("  item  weight  value")
    for n_, w_, v_ in zip(names, w, v):
        print(f"   {n_}     {w_:4d}   {v_:4d}")
    print(f"  capacity = {cap}\n")
    dc_val, calls = knapsack_dc(w, v, cap)
    gr_val, gr_sel, gr_ops = knapsack_greedy(w, v, cap)
    dp_val, table, cells = knapsack_dp(w, v, cap)
    rows = [("Divide and Conquer", names_of(dc_selected_items(w, v, cap), names), dc_val, f"{calls} recursive calls"),
            ("Greedy", names_of(gr_sel, names), gr_val, f"{gr_ops} basic operations"),
            ("Dynamic Programming", names_of(dp_backtrack(table, w, cap), names), dp_val, f"{cells} table cells")]
    print(f"{'Algorithm':22s}{'Items':10s}{'Value':8s}Counted work")
    for r in rows:
        print(f"{r[0]:22s}{r[1]:10s}{r[2]:<8d}{r[3]}")
    print("\nDP table (rows = items 0..n, columns = capacity 0..W, every 10th column):")
    for i, row in enumerate(table):
        print(f"  i={i}: " + " ".join(f"{x:4d}" for x in row[::10]))


def run_tests():
    suite = unittest.defaultTestLoader.discover(HERE, pattern="tests.py")
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return result.wasSuccessful()


def make_figures():
    """Screenshots of the real interactive window (saved with the Agg backend)."""
    import visualization as V
    V.use_headless()
    out = os.path.join(HERE, "figures")
    os.makedirs(out, exist_ok=True)
    app = V.KnapsackApp()
    shots = [("dc", 12, "screenshot_dc_mid"), ("dc", -1, "screenshot_dc_final"),
             ("greedy", 9, "screenshot_greedy_mid"), ("greedy", -1, "screenshot_greedy_final"),
             ("dp", 10, "screenshot_dp_mid"), ("dp", -1, "screenshot_dp_final"),
             ("compare", -1, "screenshot_compare")]
    for algo, step, name in shots:
        app.goto(algo, step)
        app.fig.savefig(os.path.join(out, name + ".png"), dpi=150, facecolor=V.BG)
        print("saved", name + ".png")


def main():
    ap = argparse.ArgumentParser(description="Divide and Conquer vs Greedy vs Dynamic Programming (0/1 Knapsack)")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--figures", action="store_true")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--gif", action="store_true", help="with --video: export a GIF instead of MP4")
    ap.add_argument("--scene", type=int, help="with --video: render only this scene (1-9)")
    ap.add_argument("--force", action="store_true", help="with --video: re-render finished scenes")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()

    if a.demo:
        demo()
    elif a.test:
        sys.exit(0 if run_tests() else 1)
    elif a.benchmark:
        import benchmark
        benchmark.main()
    elif a.figures:
        make_figures()
    elif a.video:
        import video
        video.export_video(os.path.join(HERE, "animation.mp4"), scene=a.scene, force=a.force, gif=a.gif)
    elif a.all:
        if not run_tests():
            sys.exit(1)
        import benchmark
        benchmark.main()
        make_figures()
        import video
        video.export_video(os.path.join(HERE, "animation.mp4"))
    else:
        import visualization as V
        V.run_app()


if __name__ == "__main__":
    main()
