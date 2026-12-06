"""
benchmark.py - REAL measurements of the three algorithms (nothing is estimated).

What is measured
  * time        : wall-clock seconds from time.perf_counter(); the median of
                  several repeats for fast runs (one run when a run is slow).
  * operations  : counted INSIDE the implementations
        Divide and Conquer : number of recursive calls
        Greedy             : n ratio computations + sort comparisons + n fit checks
        Dynamic Programming: number of table cells computed by the recurrence (n x W)
    The three counts measure different kinds of work, so compare their GROWTH
    (shape of the curve), not the absolute numbers across algorithms.

Test instances are random but seeded (reproducible): weights 5..50,
values 10..100, capacity = half of the total weight (unless stated).

Run:  python main.py --benchmark
"""
import json
import os
import platform
import random
import statistics
import sys
import time

from divide_and_conquer import knapsack_dc
from greedy import knapsack_greedy
from dynamic_programming import knapsack_dp

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
RESULTS_JSON = os.path.join(FIG_DIR, "benchmark_results.json")
SEED = 2026


def make_instance(n, seed=SEED, capacity=None):
    """Seeded random instance with n items."""
    rng = random.Random(seed * 1000 + n)
    w = [rng.randint(5, 50) for _ in range(n)]
    v = [rng.randint(10, 100) for _ in range(n)]
    return w, v, (sum(w) // 2 if capacity is None else capacity)


def timed(fn, repeats=5, slow_limit=0.3):
    """Median time of fn() in seconds; stops repeating once a run is slow."""
    times, result = [], None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - t0)
        if times[-1] > slow_limit:
            break
    return statistics.median(times), result


def run_benchmarks(verbose=True):
    log = print if verbose else (lambda *a, **k: None)
    data = {"seed": SEED,
            "machine": f"{platform.system()} {platform.machine()}, "
                       f"Python {platform.python_version()}"}

    # ---- A. small n: all three algorithms --------------------------------
    A = []
    log("A. all three algorithms, n = 4..22 (capacity = half of total weight)")
    for n in range(4, 23, 2):
        w, v, cap = make_instance(n)
        t_dc, (v_dc, calls) = timed(lambda: knapsack_dc(w, v, cap), 3)
        t_gr, (v_gr, _, g_ops) = timed(lambda: knapsack_greedy(w, v, cap))
        t_dp, (v_dp, _, cells) = timed(lambda: knapsack_dp(w, v, cap))
        assert v_dc == v_dp and v_gr <= v_dp, "algorithms disagree!"
        A.append(dict(n=n, W=cap, t_dc=t_dc, t_gr=t_gr, t_dp=t_dp,
                      ops_dc=calls, ops_gr=g_ops, ops_dp=cells,
                      v_dc=v_dc, v_gr=v_gr, v_dp=v_dp))
        log(f"  n={n:2d} W={cap:4d}  D&C {t_dc*1e3:9.3f} ms ({calls:8d} calls) | "
            f"Greedy {t_gr*1e3:7.4f} ms | DP {t_dp*1e3:8.3f} ms ({cells} cells)")
    data["A"] = A

    # ---- B. larger n: Greedy vs DP (D&C would never finish) ----------------
    B = []
    log("B. Greedy vs DP, n = 25..400")
    for n in (25, 50, 100, 200, 300, 400):
        w, v, cap = make_instance(n)
        t_gr, (v_gr, _, g_ops) = timed(lambda: knapsack_greedy(w, v, cap))
        t_dp, (v_dp, _, cells) = timed(lambda: knapsack_dp(w, v, cap), 3)
        B.append(dict(n=n, W=cap, t_gr=t_gr, t_dp=t_dp, ops_gr=g_ops,
                      ops_dp=cells, v_gr=v_gr, v_dp=v_dp))
        log(f"  n={n:3d} W={cap:5d}  Greedy {t_gr*1e3:8.4f} ms | DP {t_dp*1e3:9.2f} ms")
    data["B"] = B

    # ---- C. fixed n = 14, growing capacity ---------------------------------
    C = []
    log("C. n = 14 items fixed, capacity W grows (same weights/values)")
    w, v, _ = make_instance(14)
    for cap in (50, 100, 200, 400, 1000, 10000, 100000):
        t_dc, (v_dc, calls) = timed(lambda: knapsack_dc(w, v, cap), 3)
        t_gr, (v_gr, _, g_ops) = timed(lambda: knapsack_greedy(w, v, cap))
        t_dp, (v_dp, _, cells) = timed(lambda: knapsack_dp(w, v, cap), 3)
        assert v_dc == v_dp
        C.append(dict(W=cap, t_dc=t_dc, t_gr=t_gr, t_dp=t_dp, ops_dc=calls,
                      ops_gr=g_ops, ops_dp=cells))
        log(f"  W={cap:6d}  D&C {t_dc*1e3:8.3f} ms ({calls} calls) | "
            f"Greedy {t_gr*1e3:7.4f} ms | DP {t_dp*1e3:9.2f} ms ({cells} cells)")
    data["C"] = C

    # ---- D. how good is Greedy? (n = 10, 500 random instances) -------------
    log("D. Greedy quality over 500 random instances (n = 10)")
    rng = random.Random(SEED)
    optimal_hits, ratios = 0, []
    for _ in range(500):
        n = 10
        w = [rng.randint(5, 50) for _ in range(n)]
        v = [rng.randint(10, 100) for _ in range(n)]
        cap = sum(w) // 2
        best, _, _ = knapsack_dp(w, v, cap)
        g, _, _ = knapsack_greedy(w, v, cap)
        optimal_hits += (g == best)
        ratios.append(g / best if best else 1.0)
    D = dict(instances=500, n=10, optimal=optimal_hits,
             mean_ratio=statistics.mean(ratios), min_ratio=min(ratios))
    data["D"] = D
    log(f"  greedy optimal in {optimal_hits}/500; mean value ratio "
        f"{D['mean_ratio']:.4f}; worst {D['min_ratio']:.4f}")

    os.makedirs(FIG_DIR, exist_ok=True)
    with open(RESULTS_JSON, "w") as f:
        json.dump(data, f, indent=1)
    return data


def load_results():
    with open(RESULTS_JSON) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Charts.  Each plot_* function draws on a given axes using a colour theme, so
# the same code makes light (report) and dark (video) versions.
# ---------------------------------------------------------------------------
BLUE, ORANGE, GREEN = "#4aa3ff", "#ff9f43", "#3ddc84"
THEMES = {
    "light": dict(bg="white", fg="#222222", grid="#dddddd", blue="#1f77d4",
                  orange="#e8740c", green="#1f9d55"),
    "dark": dict(bg="#0f1419", fg="#e6edf3", grid="#2a3547", blue=BLUE,
                 orange=ORANGE, green=GREEN),
}


def _style(ax, th, title, xlabel, ylabel):
    ax.set_facecolor(th["bg"])
    ax.set_title(title, color=th["fg"], fontsize=11, fontweight="bold")
    ax.set_xlabel(xlabel, color=th["fg"])
    ax.set_ylabel(ylabel, color=th["fg"])
    ax.tick_params(colors=th["fg"])
    ax.grid(True, color=th["grid"], linewidth=0.6)
    for s in ax.spines.values():
        s.set_color(th["grid"])


def _legend(ax, th):
    leg = ax.legend(facecolor=th["bg"], edgecolor=th["grid"], labelcolor=th["fg"])
    return leg


def plot_final_values(ax, th, values=(220, 160, 220)):
    names = ["Divide &\nConquer", "Greedy", "Dynamic\nProgramming"]
    bars = ax.bar(names, values, color=[th["blue"], th["orange"], th["green"]])
    for b, val in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, val + 4, str(val), ha="center",
                color=th["fg"], fontweight="bold")
    ax.set_ylim(0, max(values) * 1.18)
    _style(ax, th, "Final value for the common example (W = 50)", "", "Total value")


def plot_time_small(ax, th, data):
    A = data["A"]
    n = [r["n"] for r in A]
    ax.semilogy(n, [r["t_dc"] for r in A], "o-", color=th["blue"], label="Divide & Conquer")
    ax.semilogy(n, [r["t_gr"] for r in A], "s-", color=th["orange"], label="Greedy")
    ax.semilogy(n, [r["t_dp"] for r in A], "^-", color=th["green"], label="Dynamic Programming")
    _style(ax, th, "Measured time vs number of items n", "n (items)", "time (seconds, log scale)")
    _legend(ax, th)


def plot_ops_small(ax, th, data):
    A = data["A"]
    n = [r["n"] for r in A]
    ax.semilogy(n, [r["ops_dc"] for r in A], "o-", color=th["blue"], label="D&C: recursive calls")
    ax.semilogy(n, [r["ops_gr"] for r in A], "s-", color=th["orange"], label="Greedy: ratio+compare+fit")
    ax.semilogy(n, [r["ops_dp"] for r in A], "^-", color=th["green"], label="DP: cells computed")
    _style(ax, th, "Counted operations vs number of items n", "n (items)", "operations (log scale)")
    _legend(ax, th)


def plot_time_large(ax, th, data):
    B = data["B"]
    n = [r["n"] for r in B]
    ax.loglog(n, [r["t_gr"] for r in B], "s-", color=th["orange"], label="Greedy")
    ax.loglog(n, [r["t_dp"] for r in B], "^-", color=th["green"], label="Dynamic Programming")
    _style(ax, th, "Greedy vs DP for larger n (D&C omitted: exponential)",
           "n (items)", "time (seconds, log-log)")
    _legend(ax, th)


def plot_time_capacity(ax, th, data):
    C = data["C"]
    cap = [r["W"] for r in C]
    ax.loglog(cap, [r["t_dc"] for r in C], "o-", color=th["blue"], label="Divide & Conquer")
    ax.loglog(cap, [r["t_gr"] for r in C], "s-", color=th["orange"], label="Greedy")
    ax.loglog(cap, [r["t_dp"] for r in C], "^-", color=th["green"], label="Dynamic Programming")
    _style(ax, th, "Fixed n = 14, growing capacity W", "capacity W", "time (seconds, log-log)")
    _legend(ax, th)


CHARTS = {
    "bar_final_values": plot_final_values,
    "time_vs_n": plot_time_small,
    "operations_vs_n": plot_ops_small,
    "time_large_n": plot_time_large,
    "time_vs_capacity": plot_time_capacity,
}


def save_charts(data, theme="light", out_dir=FIG_DIR):
    import matplotlib
    import matplotlib.pyplot as plt
    th = THEMES[theme]
    suffix = "" if theme == "light" else "_dark"
    for name, fn in CHARTS.items():
        fig, ax = plt.subplots(figsize=(6.4, 4.0), dpi=150, facecolor=th["bg"])
        fn(ax, th) if name == "bar_final_values" else fn(ax, th, data)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name + suffix + ".png"), facecolor=th["bg"])
        plt.close(fig)


def write_latex_tables(data, path=None):
    """Write the measured numbers as LaTeX tables so the report can \\input them."""
    path = path or os.path.join(FIG_DIR, "benchmark_tables.tex")
    def ms(x):
        return f"{x*1e3:.3f}" if x >= 1e-4 else f"{x*1e3:.4f}"
    L = []
    L.append("% Auto-generated by benchmark.py - do not edit by hand.")
    L.append("\\begin{table}[h]\\centering\\small")
    L.append("\\begin{tabular}{@{}rrrrrrrr@{}}\\toprule")
    L.append("$n$ & $W$ & D\\&C (ms) & Greedy (ms) & DP (ms) & D\\&C calls & Greedy ops & DP cells \\\\\\midrule")
    for r in data["A"]:
        L.append(f"{r['n']} & {r['W']} & {ms(r['t_dc'])} & {ms(r['t_gr'])} & {ms(r['t_dp'])} "
                 f"& {r['ops_dc']:,} & {r['ops_gr']} & {r['ops_dp']:,} \\\\".replace(",", "\\,"))
    L.append("\\bottomrule\\end{tabular}")
    L.append("\\caption{Experiment A: measured time and counted operations ($W$ = half of the total weight).}")
    L.append("\\label{tab:expA}\\end{table}\n")
    L.append("\\begin{table}[h]\\centering\\small")
    L.append("\\begin{tabular}{@{}rrrrrr@{}}\\toprule")
    L.append("$W$ & D\\&C (ms) & Greedy (ms) & DP (ms) & D\\&C calls & DP cells \\\\\\midrule")
    for r in data["C"]:
        L.append(f"{r['W']} & {ms(r['t_dc'])} & {ms(r['t_gr'])} & {ms(r['t_dp'])} "
                 f"& {r['ops_dc']:,} & {r['ops_dp']:,} \\\\".replace(",", "\\,"))
    L.append("\\bottomrule\\end{tabular}")
    L.append("\\caption{Experiment C: $n=14$ fixed, capacity $W$ growing.}")
    L.append("\\label{tab:expC}\\end{table}\n")
    L.append("\\begin{table}[h]\\centering\\small")
    L.append("\\begin{tabular}{@{}rrrrr@{}}\\toprule")
    L.append("$n$ & $W$ & Greedy (ms) & DP (ms) & DP cells \\\\\\midrule")
    for r in data["B"]:
        L.append(f"{r['n']} & {r['W']} & {ms(r['t_gr'])} & {ms(r['t_dp'])} & {r['ops_dp']:,} \\\\".replace(",", "\\,"))
    L.append("\\bottomrule\\end{tabular}")
    L.append("\\caption{Experiment B: Greedy versus DP for larger $n$.}")
    L.append("\\label{tab:expB}\\end{table}\n")
    D = data["D"]
    M = ["% Auto-generated by benchmark.py - do not edit by hand.",
         "\\newcommand{\\benchmachine}{" + data["machine"].replace("_", "\\_") + "}",
         f"\\newcommand{{\\greedyOptimal}}{{{D['optimal']}}}",
         f"\\newcommand{{\\greedyInstances}}{{{D['instances']}}}",
         f"\\newcommand{{\\greedyMeanRatio}}{{{D['mean_ratio']*100:.2f}}}",
         f"\\newcommand{{\\greedyMinRatio}}{{{D['min_ratio']*100:.1f}}}"]
    with open(os.path.join(os.path.dirname(path), "benchmark_tables_macros.tex"), "w") as f:
        f.write("\n".join(M) + "\n")
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")
    return path


def main():
    data = run_benchmarks()
    os.makedirs(FIG_DIR, exist_ok=True)
    save_charts(data, "light")
    save_charts(data, "dark")
    p = write_latex_tables(data)
    print(f"\nSaved results to {RESULTS_JSON}\nSaved charts to {FIG_DIR}\nSaved LaTeX tables to {p}")


if __name__ == "__main__":
    main()
