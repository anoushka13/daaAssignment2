"""
visualization.py - drawing code and the interactive window.

Design (easy to explain):
  * Each algorithm module produces a list of EVENTS (what happened, in order).
  * A "step" s means "the first s events have happened".  Step 0 = nothing yet.
  * draw_frame(ax, problem, algo, s, p) draws the picture for step s, where
    p in [0, 1] is how far the NEWEST event has animated (used for smooth
    transitions: fade-in, flying cards, travelling values).
  * The same draw_frame() is used by the interactive app (KnapsackApp), by the
    video exporter (video.py) and by the screenshot exporter (main.py --figures).
Because a frame depends only on (algo, s, p), Previous / Next / Reset are trivial.
"""
import textwrap

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyBboxPatch

from common import (EXAMPLE_NAMES, EXAMPLE_WEIGHTS, EXAMPLE_VALUES,
                    EXAMPLE_CAPACITY, default_names, validate_input,
                    names_of, parse_items)
from divide_and_conquer import trace_dc
from greedy import trace_greedy
from dynamic_programming import trace_dp

# ------------------------------------------------------------------ theme
BG, PANEL, PANEL2, LINE = "#0f1419", "#18212d", "#223044", "#33445c"
TEXT, MUTED = "#e6edf3", "#8b98a9"
BLUE, ORANGE, GREEN = "#4aa3ff", "#ff9f43", "#3ddc84"      # D&C, Greedy, DP
GOLD, RED, TEAL, PINK = "#ffd166", "#ff5d73", "#2ec4b6", "#ff4fa3"
PURPLE, SKY = "#c77dff", "#4cc9f0"                          # DP: exclude / include refs

ALGOS = {
    "dc": ("Divide and Conquer", BLUE),
    "greedy": ("Greedy", ORANGE),
    "dp": ("Dynamic Programming", GREEN),
    "compare": ("Side-by-side comparison", GOLD),
}
UW, UH = 160.0, 90.0           # drawing units: 160 x 90 (16:9)
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"


def use_headless():
    """Switch to the non-interactive Agg backend (for videos and screenshots)."""
    plt.switch_backend("Agg")


# ---------------------------------------------------------------- helpers
def mix(c1, c2, t):
    """Blend colour c1 -> c2 (t = 0 gives c1, t = 1 gives c2)."""
    a, b = to_rgb(c1), to_rgb(c2)
    return tuple(a[k] + (b[k] - a[k]) * t for k in range(3))


def box(ax, x, y, w, h, fc=PANEL, ec=LINE, lw=1.0, r=0.8, alpha=1.0, z=2, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=ec, lw=lw, alpha=alpha, zorder=z, ls=ls)
    ax.add_patch(p)
    return p


def txt(ax, x, y, s, size=9, color=TEXT, ha="center", va="center",
        weight="normal", alpha=1.0, z=10, family=None):
    return ax.text(x, y, s, fontsize=size, color=color, ha=ha, va=va,
                   fontweight=weight, alpha=alpha, zorder=z, family=family)


def lerp(a, b, t):
    return a + (b - a) * t


def wrap(s, width):
    return textwrap.wrap(s, width) or [""]


class Layout:
    """Vertical layout.  strip = height reserved at the bottom (buttons or caption)."""

    def __init__(self, strip=13.0):
        self.strip = strip
        self.expl_y0 = strip + 1.5
        self.expl_h = 19.0
        self.canvas_y0 = self.expl_y0 + self.expl_h + 1.5
        self.canvas_y1 = 80.0
        self.left = (2.0, 38.0)
        self.main = (41.0, 158.0)


INTERACTIVE, VIDEO = Layout(13.0), Layout(5.5)


# ------------------------------------------------------------ the problem
class Problem:
    """One knapsack input + the traces of all three algorithms."""

    def __init__(self, weights=None, values=None, capacity=None, names=None):
        weights = list(EXAMPLE_WEIGHTS if weights is None else weights)
        values = list(EXAMPLE_VALUES if values is None else values)
        capacity = EXAMPLE_CAPACITY if capacity is None else capacity
        validate_input(weights, values, capacity)
        self.weights, self.values, self.capacity = weights, values, capacity
        self.n = len(weights)
        self.names = list(names) if names else (
            list(EXAMPLE_NAMES) if self.n == 3 and weights == EXAMPLE_WEIGHTS
            else default_names(self.n))
        self.dc = trace_dc(weights, values, capacity)
        self.gr = trace_greedy(weights, values, capacity)
        self.dpt = trace_dp(weights, values, capacity)
        self.optimum = self.dpt["value"]
        self.tree_pos, self.n_leaves = _layout_tree(self.dc["nodes"])
        self.events = {
            "dc": self.dc["events"], "greedy": self.gr["events"],
            "dp": self.dpt["events"],
            "compare": [dict(type="reveal", which=k) for k in ("dc", "greedy", "dp")]
                       + [dict(type="table")],
        }

    def steps(self, algo):
        return len(self.events[algo])

    def results(self):
        """(selected indices, value, operations) for every algorithm."""
        return {"dc": (self.dc["selected"], self.dc["value"], self.dc["calls"]),
                "greedy": (self.gr["selected"], self.gr["value"], self.gr["ops"]),
                "dp": (self.dpt["selected"], self.dpt["value"], self.dpt["cells"])}


def _layout_tree(nodes):
    """x position (in leaf units) of every recursion-tree node."""
    pos, counter = {}, [0]

    def rec(nid):
        kids = nodes[nid]["children"]
        if not kids:
            x = counter[0] + 0.5
            counter[0] += 1
        else:
            xs = [rec(c) for c in kids]
            x = sum(xs) / len(xs)
        pos[nid] = x
        return x

    rec(0)
    return pos, counter[0]


def build_custom_problem(cap_text, items_text):
    """Parse text boxes of the GUI.  Raises ValueError with a friendly message."""
    try:
        capacity = int(cap_text.strip())
    except ValueError:
        raise ValueError("Capacity must be a whole number, e.g. 50")
    names, weights, values = parse_items(items_text)
    if not 1 <= len(weights) <= 5:
        raise ValueError("Use 1 to 5 items (so the recursion tree stays readable)")
    from common import weight_gcd
    if capacity // weight_gcd(weights) > 25:
        raise ValueError("Capacity too large for a readable table: keep capacity / "
                         "gcd(weights) <= 25 (the algorithms themselves have no limit)")
    return Problem(weights, values, capacity, names)


# ====================================================================== states
class State:
    """Everything the side panels need for one step."""
    def __init__(self):
        self.selected, self.rejected = set(), set()
        self.rem = self.total = None
        self.ops, self.ops_label = 0, "Operations"
        self.rem_label, self.total_label = "Remaining capacity", "Total value"
        self.text, self.why = [], []
        self.final = None
        self.active = None


def _tree_info(prob, s):
    ev = prob.dc["events"]
    appear, returned = {}, {}
    for k, e in enumerate(ev[:s]):
        if e["type"] in ("call", "base"):
            appear[e["node"]] = k
        if e["type"] in ("return", "base"):
            returned[e["node"]] = k
    cur = ev[s - 1] if s > 0 else None
    return appear, returned, cur


def state_dc(prob, s):
    st = State()
    st.ops_label = "Recursive calls"
    nodes = prob.dc["nodes"]
    N = prob.names
    appear, returned, cur = _tree_info(prob, s)
    st.ops = cur["ops"] if cur else 0
    st.rem, st.total = prob.capacity, 0
    st.why = ["f(i, cap) = max( Exclude: f(i+1, cap),  Include: v[i] + f(i+1, cap - w[i]) ).  "
              "Nothing is stored, so the same sub-problem (same i and cap) can be solved "
              "again and again -> about 2^n calls: O(2^n) time, O(n) stack space."]
    if cur is None:
        st.text = [f"Start: the recursion begins at f(0, {prob.capacity}) - decide item "
                   f"{N[0]} with the whole capacity free.",
                   "Press Start or Next Step. Each node is one recursive call; "
                   "each call tries Include and Exclude."]
        return st
    t = cur["type"]
    if t in ("call", "base", "return"):
        nd = nodes[cur["node"]]
        st.active = nd["i"] if nd["i"] < prob.n else None
        # items included along the path root -> this node
        path_sel, n_ = set(), nd
        while n_["parent"] is not None:
            par = nodes[n_["parent"]]
            if n_["branch"] == "include":
                path_sel.add(par["i"])
            n_ = par
        st.selected = path_sel
        st.rem = nd["cap"]
        st.total = sum(prob.values[i] for i in path_sel)
        st.rem_label, st.total_label = "Capacity at this call", "Value on this path"
        if t == "call":
            it = N[nd["i"]]
            w, v = prob.weights[nd["i"]], prob.values[nd["i"]]
            if nd["repeat_of"] is not None:
                st.text = [f"REPEATED SUBPROBLEM: f({nd['i']}, {nd['cap']}) was already solved "
                           f"(node #{nd['repeat_of'] + 1}), but there is no memoization -> it is solved again."]
            elif w <= nd["cap"]:
                st.text = [f"Call f({nd['i']}, {nd['cap']}): item {it} (weight {w}, value {v}) fits "
                           f"({w} <= {nd['cap']}) -> explore Include {it} and Exclude {it}."]
            else:
                st.text = [f"Call f({nd['i']}, {nd['cap']}): item {it} (weight {w}) does not fit "
                           f"({w} > {nd['cap']}) -> only Exclude {it} is possible."]
        elif t == "base":
            st.text = [f"BASE CASE: i = {nd['i']} = n, no items left -> return 0 to the parent call."]
        else:
            it = N[nd["i"]]
            if nd["inc_value"] is None:
                st.text = [f"Return from f({nd['i']}, {nd['cap']}): Include not allowed (item {it} too heavy); "
                           f"Exclude = {nd['exc_value']}  ->  returns {nd['value']}."]
            else:
                st.text = [f"Return from f({nd['i']}, {nd['cap']}):  Include {it} = {prob.values[nd['i']]} + "
                           f"{nd['inc_value'] - prob.values[nd['i']]} = {nd['inc_value']},   "
                           f"Exclude {it} = {nd['exc_value']}  ->  max = {nd['value']}"
                           f"  ({'take' if nd['take'] else 'skip'} {it})."]
    else:                                              # optimal / done
        st.selected = set(prob.dc["selected"])
        st.rem = prob.capacity - sum(prob.weights[i] for i in st.selected)
        st.total = prob.dc["value"]
        st.rem_label, st.total_label = "Capacity left", "Total value"
        calls, dist = prob.dc["calls"], prob.dc["distinct"]
        if t == "optimal":
            st.text = [f"Follow the winning (max) branches from the root: the optimal path takes "
                       f"items {names_of(st.selected, N)}.  Gold = optimal selection."]
        else:
            st.final = f"Items {names_of(st.selected, N)}  ->  value {st.total}"
            st.text = [f"Result: items {names_of(st.selected, N)}, total value {st.total}.  "
                       f"{calls} recursive calls were made for only {dist} distinct sub-problems: "
                       f"{calls - dist} call(s) were pure repetition."]
            st.why = ["Without memoization repeated sub-problems are re-solved every time. With n items the "
                      "tree can reach 2^(n+1) - 1 calls, so time is O(2^n); only the recursion stack "
                      "(depth n + 1) is needed, so auxiliary space is O(n)."]
    return st


def state_greedy(prob, s):
    st = State()
    st.ops_label = "Ops (ratio+compare+fit)"
    N, ev = prob.names, prob.gr["events"][:s]
    st.rem, st.total = prob.capacity, 0
    for e in ev:
        st.ops = e["ops"]
        if e["type"] == "accept":
            st.selected.add(e["item"])
            st.rem, st.total = e["remaining"], e["total"]
        elif e["type"] == "reject":
            st.rejected.add(e["item"])
    st.why = ["Greedy heuristic: sort by value/weight and take whatever fits. It makes one locally best "
              "choice at a time and never reconsiders -> fast, O(n log n), but for 0/1 Knapsack "
              "it is NOT guaranteed to be optimal."]
    if s == 0:
        st.text = ["Start: each card shows an item's weight and value. Step 1: compute the ratio "
                   "value / weight for every item."]
        return st
    e = ev[-1]
    t = e["type"]
    if t == "ratio":
        i = e["item"]
        st.active = i
        st.text = [f"Ratio of item {N[i]} = value / weight = {prob.values[i]} / {prob.weights[i]} = "
                   f"{e['ratio']:.2f}"]
    elif t == "sort":
        parts = "  >  ".join(f"{N[i]} ({prob.gr['ratios'][i]:.2f})" for i in e["order"])
        st.text = [f"Sort items by ratio, highest first:  {parts}",
                   f"(the sort made {e['comparisons']} comparisons)"]
    elif t == "consider":
        i = e["item"]
        st.active = i
        w = prob.weights[i]
        st.text = [f"Next highest ratio: item {N[i]} (ratio {prob.gr['ratios'][i]:.2f}).  "
                   f"Does it fit?  weight {w} {'<=' if e['fits'] else '>'} remaining {e['remaining']}  ->  "
                   f"{'YES' if e['fits'] else 'NO'}"]
    elif t == "accept":
        i = e["item"]
        st.active = i
        st.text = [f"TAKE item {N[i]} whole: remaining capacity {e['remaining'] + prob.weights[i]} -> "
                   f"{e['remaining']},  total value {e['total'] - prob.values[i]} -> {e['total']}."]
    elif t == "reject":
        i = e["item"]
        st.active = i
        st.text = [f"REJECT item {N[i]}: weight {prob.weights[i]} > remaining {e['remaining']}.  "
                   "In 0/1 Knapsack an item cannot be split, so it is skipped."]
    else:
        st.selected = set(prob.gr["selected"])
        st.final = f"Items {names_of(st.selected, N)}  ->  value {st.total}"
        if prob.gr["value"] < prob.optimum:
            st.text = [f"Greedy result: items {names_of(st.selected, N)}, value {prob.gr['value']}.  "
                       f"The optimum is {prob.optimum} -> Greedy MISSED the optimal solution.",
                       "Taking the best ratio first used up capacity that a better combination needed."]
        else:
            st.text = [f"Greedy result: items {names_of(st.selected, N)}, value {prob.gr['value']} - "
                       f"equal to the optimum ({prob.optimum}) on THIS input, but that is not guaranteed."]
        st.why = ["Time O(n log n) (sorting). Auxiliary space of this implementation: O(n) - a ratio "
                  "list plus the index list that Python's sort (Timsort) uses; an in-place sort would "
                  "need O(1) extra. Optimality is NOT guaranteed for 0/1 Knapsack."]
    return st


def state_dp(prob, s):
    st = State()
    st.ops_label = "Cells computed"
    N, W = prob.names, prob.capacity
    ev = prob.dpt["events"][:s]
    st.rem, st.total = None, None
    st.rem_label, st.total_label = "Capacity (current col)", "dp value (current cell)"
    for e in ev:
        st.ops = e["ops"]
    st.why = ["dp[i][w] = best value using the first i items with capacity w. Every sub-problem is "
              "solved ONCE and stored in the table; later cells just look the answer up. "
              "Time and space are O(nW)."]
    if s == 0:
        st.text = ["Start: an empty table. Rows = items, columns = capacities. "
                   "First the base cases are set to 0."]
        return st
    e = ev[-1]
    t = e["type"]
    if t == "init":
        st.text = ["Base cases: dp[0][w] = 0 (no items) and dp[i][0] = 0 (no capacity). "
                   "Now fill the table row by row."]
    elif t == "cell":
        i, w = e["i"], e["w"]
        it = N[i - 1]
        st.rem, st.total = w, e["result"]
        st.active = i - 1
        line1 = f"dp[{i}][{w}]: item {it} (weight {e['wt']}, value {e['val']}), capacity {w}."
        if e["include"] is None:
            st.text = [line1, f"Item too heavy ({e['wt']} > {w}) -> dp[{i}][{w}] = dp[{i-1}][{w}] = {e['exclude']}"]
        else:
            st.text = [line1,
                       f"Exclude: dp[{i-1}][{w}] = {e['exclude']}      Include: {e['val']} + dp[{i-1}][{w - e['wt']}] "
                       f"= {e['val']} + {e['include'] - e['val']} = {e['include']}",
                       f"dp[{i}][{w}] = max({e['exclude']}, {e['include']}) = {e['result']}   "
                       f"->  {'INCLUDE' if e['take'] else 'EXCLUDE'} {it}"]
    elif t in ("bt_start", "bt", "done"):
        bts = [x for x in ev if x["type"] == "bt" and x["took"]]
        st.selected = {x["i"] - 1 for x in bts}
        st.total = sum(prob.values[i] for i in st.selected)
        st.rem = W - sum(prob.weights[i] for i in st.selected)
        st.rem_label, st.total_label = "Capacity left", "Value of chosen items"
        if t == "bt_start":
            st.text = [f"Table complete. Answer = dp[{prob.n}][{W}] = {prob.dpt['value']}.",
                       "Backtracking: start at the bottom-right cell and walk upwards to find WHICH items were used."]
        elif t == "bt":
            nm = N[e["i"] - 1]
            if e["took"]:
                st.text = [f"dp[{e['i']}][{e['w']}] = {e['here']} differs from dp[{e['i']-1}][{e['w']}] = {e['above']} "
                           f"-> item {nm} WAS taken;  move to capacity {e['w']} - {e['wt']} = {e['w'] - e['wt']}."]
            else:
                st.text = [f"dp[{e['i']}][{e['w']}] = {e['here']} equals dp[{e['i']-1}][{e['w']}] = {e['above']} "
                           f"-> item {nm} was NOT needed;  capacity stays {e['w']}."]
        else:
            st.final = f"Items {names_of(st.selected, N)}  ->  value {st.total}"
            st.text = [f"Result: items {names_of(st.selected, N)}, total value {st.total}.  "
                       f"{prob.dpt['cells']} cells were computed, each exactly once - nothing was re-solved."]
            st.why = ["Storing earlier answers avoids repeated work: O(nW) time and O(nW) space. "
                      "W is a NUMBER, not the input length, so O(nW) is pseudo-polynomial: doubling "
                      "the capacity doubles the work."]
    return st


STATE_FN = {"dc": state_dc, "greedy": state_greedy, "dp": state_dp}


# ================================================================ side panels
def draw_header(ax, prob, algo, s, color_name=None, subtitle=None):
    name, color = ALGOS[algo]
    box(ax, 0, 82.0, UW, 8.0, fc=PANEL, ec=PANEL, r=0)
    txt(ax, 3, 86.4, "One Problem  \u2192  Three Strategies", 15, TEXT, "left", weight="bold")
    txt(ax, 3, 83.7, subtitle or "0/1 Knapsack: Divide and Conquer vs Greedy vs Dynamic Programming",
        8, MUTED, "left")
    pw = 54
    box(ax, UW - pw - 3, 83.3, pw, 5.4, fc=mix(color, BG, 0.75), ec=color, lw=1.6, r=2.6)
    txt(ax, UW - pw / 2 - 3, 86.0, name, 12, color, weight="bold")
    if algo != "compare":
        n_steps = prob.steps(algo)
        txt(ax, UW - pw - 6, 86.0, f"Step {s} / {n_steps}", 9, MUTED, "right")


def draw_input_panel(ax, prob, algo, st, lay):
    x0, x1 = lay.left
    y0, y1 = lay.expl_y0, lay.canvas_y1
    color = ALGOS[algo][1]
    box(ax, x0, y0, x1 - x0, y1 - y0, fc=PANEL, ec=LINE, r=1.2)
    txt(ax, x0 + 2, y1 - 2.2, "COMMON INPUT", 8, MUTED, "left", weight="bold")
    txt(ax, x0 + 2, y1 - 5.6, f"Capacity W = {prob.capacity}", 12, TEXT, "left", weight="bold")
    # column headings
    hy = y1 - 9.6
    for cx, lab in ((x0 + 2.0, "Item"), (x0 + 11.5, "Wt"), (x0 + 19.5, "Val"), (x0 + 29.5, "v/w")):
        txt(ax, cx, hy, lab, 7.5, MUTED, "left" if lab == "Item" else "center")
    rows_top = hy - 2.4
    rh = min(3.9, (rows_top - (y0 + 33.5)) / max(prob.n, 1))
    for i in range(prob.n):
        ry = rows_top - (i + 1) * rh
        if i in st.selected:
            box(ax, x0 + 1, ry + 0.2, x1 - x0 - 2, rh - 0.4, fc=mix(color, BG, 0.72), ec=color, lw=1.3, r=0.6, z=3)
        elif i in st.rejected:
            box(ax, x0 + 1, ry + 0.2, x1 - x0 - 2, rh - 0.4, fc=mix(RED, BG, 0.82), ec=RED, lw=1.0, r=0.6, z=3)
        if st.active == i:
            box(ax, x0 + 1, ry + 0.2, x1 - x0 - 2, rh - 0.4, fc="none", ec=TEXT, lw=1.4, r=0.6, z=4)
        cy = ry + rh / 2
        txt(ax, x0 + 3.0, cy, prob.names[i], 9.5, TEXT, "center", weight="bold")
        txt(ax, x0 + 11.5, cy, str(prob.weights[i]), 9, TEXT)
        txt(ax, x0 + 19.5, cy, str(prob.values[i]), 9, TEXT)
        txt(ax, x0 + 29.5, cy, f"{prob.values[i] / prob.weights[i]:.2f}", 8.5, MUTED)
    # live stats (built bottom-up)
    base = y0 + 11.0
    stats = [("Selected items", names_of(st.selected, prob.names) if st.selected else "none"),
             (st.ops_label, str(st.ops)),
             (st.total_label, "-" if st.total is None else str(st.total)),
             (st.rem_label, "-" if st.rem is None else str(st.rem))]
    for k, (lab, val) in enumerate(stats):
        by = base + k * 5.9
        box(ax, x0 + 1, by, x1 - x0 - 2, 5.2, fc=PANEL2, ec=LINE, lw=0.8, r=0.6, z=3)
        txt(ax, x0 + 2.2, by + 3.55, lab, 6.8, MUTED, "left")
        txt(ax, x0 + 2.2, by + 1.45, val, 10, color if k != 0 else TEXT, "left", weight="bold")
    # final banner
    if st.final:
        box(ax, x0 + 1, y0 + 1, x1 - x0 - 2, 8.6, fc=mix(color, BG, 0.65), ec=color, lw=2.0, r=1.0, z=3)
        txt(ax, (x0 + x1) / 2, y0 + 7.0, "FINAL RESULT", 7.5, color, weight="bold")
        txt(ax, (x0 + x1) / 2, y0 + 3.4, st.final, 8.6, TEXT, weight="bold")
    else:
        box(ax, x0 + 1, y0 + 1, x1 - x0 - 2, 8.6, fc="none", ec=LINE, lw=0.8, r=1.0, z=3, ls="--")
        txt(ax, (x0 + x1) / 2, y0 + 5.3, "result appears at the end", 7.5, MUTED)


def draw_explanation(ax, st, algo, lay, message=None):
    x0, x1 = lay.main
    y0, h = lay.expl_y0, lay.expl_h
    color = ALGOS[algo][1]
    box(ax, x0, y0, x1 - x0, h, fc=PANEL, ec=color, lw=1.4, r=1.2)
    txt(ax, x0 + 2, y0 + h - 2.0, "CURRENT OPERATION", 7.5, color, "left", weight="bold")
    lines = []
    for t in st.text:
        lines += wrap(t, 112)
    for k, ln in enumerate(lines[:4]):
        txt(ax, x0 + 2, y0 + h - 4.8 - k * 2.4, ln, 9.4, TEXT, "left")
    ax.plot([x0 + 2, x1 - 2], [y0 + 5.6, y0 + 5.6], color=LINE, lw=0.8, zorder=3)
    why = wrap(" ".join(st.why), 150)
    for k, ln in enumerate(why[:2]):
        txt(ax, x0 + 2, y0 + 3.7 - k * 2.2, ln, 7.6, MUTED, "left")
    if message:
        box(ax, x0 + 1, y0 + h + 0.3, x1 - x0 - 2, 3.2, fc=mix(RED, BG, 0.75), ec=RED, r=0.8, z=11)
        txt(ax, x0 + 3, y0 + h + 1.9, message, 8.5, TEXT, "left", z=12)


# ====================================================================== tree
def draw_tree(ax, prob, bbox, s, p=1.0, compact=False):
    x0, y0, x1, y1 = bbox
    nodes, n = prob.dc["nodes"], prob.n
    appear, returned, cur = _tree_info(prob, s)
    finished = cur is not None and cur["type"] in ("optimal", "done")
    W, H = x1 - x0, y1 - y0
    top, bot = (0.0, 0.0) if compact else (5.0, 4.5)
    slot = W / prob.n_leaves
    gap = (H - top - bot) / (n + 1)
    nw = min(12.0, slot * 0.88)
    nh = min(7.6, gap * 0.66)
    def pos(nid):
        return (x0 + prob.tree_pos[nid] * slot, y1 - top - (nodes[nid]["i"] + 0.5) * gap)
    fs = max(3.2, min(9.0, nw * 0.78)) if not compact else max(3.0, nw * 0.7)
    if not compact:
        txt(ax, x0 + 1, y1 - 1.8, "f(i, cap)  =  max(  Exclude: f(i+1, cap)  ,  Include: v[i] + f(i+1, cap - w[i])  )"
            "      i = item index,  cap = remaining capacity", 8, MUTED, "left")
    # repeated sub-problems (both twins)
    rep = set()
    for nid in appear:
        if nodes[nid]["repeat_of"] is not None:
            rep.add(nid)
            if nodes[nid]["repeat_of"] in appear:
                rep.add(nodes[nid]["repeat_of"])
    # ---- edges
    for nid in appear:
        nd = nodes[nid]
        if nd["parent"] is None:
            continue
        a = appear[nid]
        al = p if (cur and a == s - 1 and cur["type"] in ("call", "base")) else 1.0
        (px, py), (cx, cy) = pos(nd["parent"]), pos(nid)
        gold = finished and nd["on_path"]
        col = GOLD if gold else (BLUE if nd["branch"] == "include" else "#7d8ba1")
        ax.plot([px, cx], [py - nh / 2, cy + nh / 2], color=col, lw=(3.0 if gold else 1.5) * (0.6 if compact else 1),
                ls="-" if (nd["branch"] == "include" or gold) else (0, (3, 2)), alpha=al, zorder=2)
        if not compact and slot > 8:
            lab = ("Include " if nd["branch"] == "include" else "Exclude ") + prob.names[nodes[nd["parent"]]["i"]]
            if slot < 11:
                lab = "+" + prob.names[nodes[nd["parent"]]["i"]] if nd["branch"] == "include" else "\u2212" + prob.names[nodes[nd["parent"]]["i"]]
            t_ = txt(ax, (px + cx) / 2, (py + cy) / 2, lab, 6.4, GOLD if gold else (BLUE if nd["branch"] == "include" else MUTED),
                     alpha=al, z=5)
            t_.set_bbox(dict(fc=BG, ec="none", pad=0.8))
    # ---- nodes
    for nid in sorted(appear):
        nd = nodes[nid]
        x, y = pos(nid)
        is_cur = cur is not None and cur["type"] in ("call", "base", "return") and cur["node"] == nid
        al = p if (cur and appear[nid] == s - 1 and cur["type"] in ("call", "base")) else 1.0
        on_gold = finished and nd["on_path"]
        if nd["base"]:
            fc, ec = mix(TEAL, BG, 0.78), TEAL
        else:
            fc, ec = mix(BLUE, BG, 0.82), BLUE
        if on_gold:
            fc, ec = mix(GOLD, BG, 0.78), GOLD
        lw = 2.2 if on_gold else 1.3
        if nid in rep:
            ec, lw = PINK, 2.6
        box(ax, x - nw / 2, y - nh / 2, nw, nh, fc=fc, ec=ec, lw=lw * (0.7 if compact else 1), r=min(1.2, nh * 0.2),
            alpha=al, z=4)
        if is_cur and cur["type"] != "return":
            box(ax, x - nw / 2 - 0.5, y - nh / 2 - 0.5, nw + 1, nh + 1, fc="none", ec=TEXT, lw=1.6, r=1.4, z=6, alpha=al)
        if is_cur and cur["type"] == "return":
            box(ax, x - nw / 2 - 0.5, y - nh / 2 - 0.5, nw + 1, nh + 1, fc="none", ec=GOLD, lw=1.8, r=1.4, z=6)
        if not compact:
            line1 = "BASE" if nd["base"] else prob.names[nd["i"]]
            has_val = nid in returned and returned[nid] < s
            ret_now = cur is not None and cur["type"] in ("return", "base") and cur["node"] == nid
            if nh >= 5.0:
                txt(ax, x, y + nh * 0.27, line1, fs, TEXT, weight="bold", alpha=al, z=7)
                txt(ax, x, y - nh * 0.02, f"cap {nd['cap']}", fs * 0.86, MUTED, alpha=al, z=7)
                if has_val:
                    txt(ax, x, y - nh * 0.30, f"= {nd['value']}", fs * 0.95, GOLD, weight="bold", z=7,
                        alpha=(min(1.0, p * 2) if ret_now else 1.0))
            else:
                txt(ax, x, y, f"{line1} c{nd['cap']}" + (f"={nd['value']}" if has_val else ""), fs * 0.8, TEXT, z=7, alpha=al)
        else:
            if nid in returned and nd["base"] is False and finished is False:
                pass
    # ---- value travelling up to the parent
    if cur is not None and cur["type"] in ("return", "base") and not compact:
        nd = nodes[cur["node"]]
        if nd["parent"] is not None:
            (cx, cy), (px, py) = pos(nd["id"]), pos(nd["parent"])
            t = p if cur["type"] == "return" else min(1.0, 0.4 + p * 0.6)
            bx, by = lerp(cx, px, t), lerp(cy + nh / 2, py - nh / 2, t)
            box(ax, bx - 2.4, by - 1.2, 4.8, 2.4, fc=GOLD, ec=GOLD, r=1.2, z=9)
            txt(ax, bx, by, str(nd["value"]), 7.5, BG, weight="bold", z=12)
    # ---- legend
    if not compact:
        ly = y0 + 1.4
        items = [(BLUE, "Include (solid)"), ("#7d8ba1", "Exclude (dashed)"), (TEAL, "Base case"),
                 (PINK, "Repeated sub-problem"), (GOLD, "Returned value / optimal path")]
        lx = x0 + 1
        for col, lab in items:
            box(ax, lx, ly - 0.9, 2.4, 1.8, fc=mix(col, BG, 0.5), ec=col, r=0.4)
            txt(ax, lx + 3.2, ly, lab, 7.0, MUTED, "left")
            lx += 5.5 + len(lab) * 0.95


# ===================================================================== greedy
def _greedy_info(prob, s):
    ev = prob.gr["events"][:s]
    ratios, order, accepted, rejected = {}, None, [], set()
    for e in ev:
        if e["type"] == "ratio":
            ratios[e["item"]] = e["ratio"]
        elif e["type"] == "sort":
            order = e["order"]
        elif e["type"] == "accept":
            accepted.append(e["item"])
        elif e["type"] == "reject":
            rejected.add(e["item"])
    cur = prob.gr["events"][s - 1] if s > 0 else None
    return ratios, order, accepted, rejected, cur


def draw_card(ax, x, y, w, h, prob, i, ratio, state, f, alpha=1.0):
    """state: normal / active / ghost / rejected / calc"""
    color = ORANGE
    fc, ec, lw, ls = PANEL2, LINE, 1.2, "-"
    if state == "active":
        fc, ec, lw = mix(ORANGE, BG, 0.8), ORANGE, 3.0
    elif state == "calc":
        fc, ec, lw = mix(SKY, BG, 0.85), SKY, 2.2
    elif state == "ghost":
        fc, ec, lw, ls = mix(PANEL2, BG, 0.5), mix(ORANGE, BG, 0.4), 1.4, (0, (3, 2))
    elif state == "rejected":
        fc, ec, lw = mix(RED, BG, 0.82), RED, 2.2
    box(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=1.4 * f, alpha=alpha, z=5, ls=ls)
    dim = 0.45 if state == "ghost" else 1.0
    sz = lambda v: max(3.4, v * f)
    txt(ax, x + w * 0.2, y + h * 0.72, prob.names[i], sz(17), TEXT, weight="bold", alpha=alpha * dim, z=8)
    txt(ax, x + w * 0.62, y + h * 0.78, f"w = {prob.weights[i]}", sz(9.5), TEXT, alpha=alpha * dim, z=8)
    txt(ax, x + w * 0.62, y + h * 0.55, f"v = {prob.values[i]}", sz(9.5), TEXT, alpha=alpha * dim, z=8)
    r_txt = "v/w = ?" if ratio is None else f"v/w = {ratio:.2f}"
    txt(ax, x + w / 2, y + h * 0.22, r_txt, sz(10), SKY if ratio is not None else MUTED, weight="bold",
        alpha=alpha * dim, z=8)
    if state == "rejected":
        txt(ax, x + w * 0.88, y + h * 0.9, "\u2715", sz(11), RED, weight="bold", z=9)
    if state == "ghost" and f >= 0.9:
        txt(ax, x + w / 2, y - 1.6, "in knapsack \u2713", sz(7.5), ORANGE, z=9, alpha=0.9)


def draw_greedy(ax, prob, bbox, s, p=1.0, compact=False):
    x0, y0, x1, y1 = bbox
    W, H = x1 - x0, y1 - y0
    f = min(1.0, W / 112.0, H / 48.0) if compact else 1.0
    ratios, order, accepted, rejected, cur = _greedy_info(prob, s)
    n = prob.n
    cw = min(22.0, (W - 2 - 4 * f * (n - 1)) / n)
    gap = 4 * f
    ch = min(18.0, 0.38 * H) if not compact else 0.38 * H
    row_w = n * cw + (n - 1) * gap
    rx0 = x0 + (W - row_w) / 2
    cy = y1 - (4.2 if not compact else 1.2) - ch
    if not compact:
        title = "ITEMS" if order is None else "ITEMS SORTED BY v/w  (highest ratio first)"
        txt(ax, x0 + 1, y1 - 1.8, title, 8, MUTED, "left", weight="bold")
    # slot of every item
    rank_of = {i: k for k, i in enumerate(order)} if order else {i: i for i in range(n)}
    sort_now = cur is not None and cur["type"] == "sort"
    def slot_x(i, tween=False):
        k_new = rank_of[i]
        k_old = i
        k = lerp(k_old, k_new, p) if (sort_now and tween) else k_new
        return rx0 + k * (cw + gap)
    # knapsack bar
    bar_h = min(9.0, 0.18 * H) if not compact else 0.16 * H
    bar_y = y0 + (0.22 * H if not compact else 0.2 * H)
    bx0, bx1 = x0 + 3, x1 - 3
    bw = bx1 - bx0
    cap = max(prob.capacity, 1)
    box(ax, bx0, bar_y, bw, bar_h, fc=BG, ec=ORANGE, lw=2.0 if not compact else 1.2, r=1.2, z=2)
    used = 0
    seg = {}
    for i in accepted:
        seg[i] = (bx0 + used / cap * bw, prob.weights[i] / cap * bw)
        used += prob.weights[i]
    remaining = prob.capacity - used
    cur_accept = cur["item"] if (cur and cur["type"] == "accept") else None
    for i, (sx, sw) in seg.items():
        a = p if i == cur_accept else 1.0
        box(ax, sx + 0.2, bar_y + 0.3, sw - 0.4, bar_h - 0.6, fc=mix(ORANGE, BG, 0.25), ec=ORANGE, r=0.8, z=3, alpha=a)
        txt(ax, sx + sw / 2, bar_y + bar_h / 2, f"{prob.names[i]}  ({prob.weights[i]})", max(3.5, 9 * f), BG,
            weight="bold", z=9, alpha=a)
    if remaining > 0:
        rx = bx0 + used / cap * bw
        txt(ax, rx + (bx1 - rx) / 2, bar_y + bar_h / 2, f"free: {remaining}", max(3.5, 8.5 * f), MUTED, z=4)
    lab_y = bar_y + bar_h + (2.4 if not compact else 1.4)
    txt(ax, bx0, lab_y, f"KNAPSACK   capacity {prob.capacity}   |   used {used}   |   remaining {remaining}",
        max(3.5, 8.5 * f), ORANGE, "left", weight="bold")
    total = sum(prob.values[i] for i in accepted)
    txt(ax, bx1, lab_y, f"value so far: {total}", max(3.5, 8.5 * f), TEXT, "right", weight="bold")
    # cards
    consider = cur["item"] if (cur and cur["type"] in ("consider", "accept", "reject")) else None
    for i in range(n):
        x = slot_x(i, tween=True)
        yy = cy
        if sort_now:
            yy += 2.2 * f * __import__("math").sin(3.14159 * p) * (1 if rank_of[i] != i else 0)
        r_ = ratios.get(i)
        state = "normal"
        if cur and cur["type"] == "ratio" and cur["item"] == i:
            state = "calc"
        if i in accepted:
            state = "ghost"
        if i in rejected:
            state = "rejected"
        if consider == i and cur["type"] in ("consider",):
            state = "active"
        if consider == i and cur["type"] == "reject":
            state = "rejected"
        draw_card(ax, x, yy, cw, ch, prob, i, r_ if (r_ is not None) else None, state, f if not compact else f * 0.9)
        if not compact and order is not None and state in ("normal", "active", "rejected"):
            txt(ax, x + 1.8, yy + ch + 1.3, f"#{rank_of[i] + 1}", 7.5, ORANGE, weight="bold")
    # card flying into the knapsack
    if cur and cur["type"] == "accept":
        i = cur["item"]
        sx, sw = seg[i]
        fx = lerp(slot_x(i), sx + sw / 2 - cw * 0.5 * (sw / cw if sw < cw else 1), p)
        fy = lerp(cy, bar_y + bar_h / 2 - ch / 2, p)
        scale = lerp(1.0, 0.0, p)
        if scale > 0.05:
            draw_card(ax, fx + cw * (1 - scale) / 2, fy + ch * (1 - scale) / 2, cw * scale, ch * scale, prob, i,
                      ratios.get(i), "active", f * scale, alpha=1 - 0.5 * p)
    # rejected note
    if not compact and rejected:
        names = ", ".join(prob.names[i] for i in sorted(rejected))
        txt(ax, x0 + W / 2, y0 + 1.8, f"Rejected (does not fit): {names}", 8.5, RED, weight="bold")
    if compact and rejected:
        txt(ax, x0 + W / 2, y0 + 1.2, "rejected: " + ", ".join(prob.names[i] for i in sorted(rejected)),
            max(3.5, 7 * f), RED)


# ========================================================================== DP
def _dp_info(prob, s):
    g = prob.dpt["g"]
    ev = prob.dpt["events"][:s]
    vals, init, path, took = {}, False, [], {}
    W = prob.capacity
    for e in ev:
        if e["type"] == "init":
            init = True
        elif e["type"] == "cell":
            vals[(e["i"], e["w"] // g)] = e["result"]
        elif e["type"] == "bt_start":
            path = [(prob.n, W)]
        elif e["type"] == "bt":
            took[e["i"]] = e["took"]
            path.append((e["i"] - 1, e["w"] - e["wt"] if e["took"] else e["w"]))
    cur = prob.dpt["events"][s - 1] if s > 0 else None
    return g, vals, init, path, took, cur


def draw_dp(ax, prob, bbox, s, p=1.0, compact=False):
    x0, y0, x1, y1 = bbox
    W_, H_ = x1 - x0, y1 - y0
    g, vals, init, path, took, cur = _dp_info(prob, s)
    n, W = prob.n, prob.capacity
    ncols = W // g + 1
    rl = 24.0 if not compact else 8.5
    rm = 12.0 if not compact else 0.5
    top = 5.0 if not compact else 0.5
    bot = 4.5 if not compact else 0.5
    rows = n + 2
    ch = min(9.0, (H_ - top - bot) / rows)
    cw = min(14.0, (W_ - rl - rm) / ncols)
    tx0 = x0 + rl + ((W_ - rl - rm) - cw * ncols) / 2
    ty1 = y1 - top - ch
    fs = max(3.2, min(11.0, ch * 1.9, cw * 1.55))
    def cell_xy(i, c):
        return tx0 + c * cw, ty1 - (i + 1) * ch
    if not compact:
        txt(ax, x0 + 1, y1 - 1.8, "dp[i][w] = max( dp[i-1][w] ,  v[i] + dp[i-1][w - w[i]] )     "
            + (f"columns shown in steps of {g} (other capacities repeat the column on their left)" if g > 1
               else "one column per capacity"), 8, MUTED, "left")
    # header row
    for c in range(ncols):
        x, y = cell_xy(-1, c)
        txt(ax, x + cw / 2, y + ch / 2, str(c * g), fs * 0.95, MUTED, weight="bold")
    txt(ax, tx0 - 1.0, ty1 + ch / 2, "w \u2192" if not compact else "", 7.5, MUTED, "right")
    # row labels
    for i in range(n + 1):
        x, y = cell_xy(i, 0)
        if i == 0:
            lab = "i=0  none" if not compact else "0"
        else:
            lab = (f"i={i}  {prob.names[i - 1]} ({prob.weights[i - 1]},{prob.values[i - 1]})" if not compact
                   else prob.names[i - 1])
        txt(ax, tx0 - 1.2, y + ch / 2, lab, fs * 0.9 if not compact else fs, TEXT if not compact else MUTED, "right")
    # refs for the current cell
    ref_ex = ref_in = cur_cell = None
    if cur and cur["type"] == "cell":
        i, c = cur["i"], cur["w"] // g
        cur_cell = (i, c)
        ref_ex = (i - 1, c)
        if cur["include"] is not None:
            ref_in = (i - 1, (cur["w"] - cur["wt"]) // g)
    path_cells = {(i, w // g) for (i, w) in path}
    # cells
    for i in range(n + 1):
        for c in range(ncols):
            x, y = cell_xy(i, c)
            val, fc, ec, lw, tc = None, BG, LINE, 0.6, TEXT
            if init and (i == 0 or c == 0):
                val, fc, ec = 0, mix(TEAL, BG, 0.85), mix(TEAL, BG, 0.4)
            if (i, c) in vals:
                val, fc, ec = vals[(i, c)], mix(GREEN, BG, 0.86), mix(GREEN, BG, 0.45)
            a = 1.0
            if cur_cell == (i, c):
                fc, ec, lw = mix(GREEN, BG, 0.4 + 0.3 * (1 - p)), GREEN, 2.2
                a = p
            if (i, c) in path_cells:
                fc, ec, lw = mix(GOLD, BG, 0.72), GOLD, 2.2
            box(ax, x + 0.25, y + 0.25, cw - 0.5, ch - 0.5, fc=fc, ec=ec, lw=lw, r=0.5, z=3, alpha=a if val is not None else 1)
            if val is not None:
                txt(ax, x + cw / 2, y + ch / 2, str(val), fs, TEXT, weight="bold", alpha=a)
            elif not compact:
                txt(ax, x + cw / 2, y + ch / 2, "?", fs * 0.8, mix(MUTED, BG, 0.5))
    for ref, col in ((ref_ex, PURPLE), (ref_in, SKY)):
        if ref is not None and ref[1] >= 0:
            x, y = cell_xy(*ref)
            box(ax, x + 0.1, y + 0.1, cw - 0.2, ch - 0.2, fc="none", ec=col, lw=2.6, r=0.6, z=6)
    # backtracking path: arrows from cell to cell (they stop short of the numbers)
    if len(path) > 1:
        pts = [(cell_xy(i, w // g)[0] + cw / 2, cell_xy(i, w // g)[1] + ch / 2) for (i, w) in path]
        last = cur is not None and cur["type"] == "bt"
        for k in range(len(pts) - 1):
            a, b = pts[k], pts[k + 1]
            if last and k == len(pts) - 2:
                b = (lerp(a[0], b[0], p), lerp(a[1], b[1], p))
            ax.annotate("", xy=b, xytext=a, zorder=7,
                        arrowprops=dict(arrowstyle="-|>", color=GOLD, lw=2.0 if not compact else 1.2,
                                        shrinkA=(13 if not compact else 5), shrinkB=(13 if not compact else 5)))
    # take / skip labels (backtracking)
    if not compact:
        for i, tk in took.items():
            x, y = cell_xy(i, ncols - 1)
            txt(ax, x + cw + 1.0, y + ch / 2, ("\u2713 take " if tk else "skip ") + prob.names[i - 1], 8,
                GOLD if tk else MUTED, "left", weight="bold")
        ly = y0 + 1.4
        lx = x0 + 1
        for col, lab in ((GREEN, "current cell"), (PURPLE, "Exclude source dp[i-1][w]"),
                         (SKY, "Include source dp[i-1][w-w_i]"), (TEAL, "base case = 0"), (GOLD, "backtracking path")):
            box(ax, lx, ly - 0.9, 2.4, 1.8, fc=mix(col, BG, 0.5), ec=col, r=0.4)
            txt(ax, lx + 3.2, ly, lab, 7.0, MUTED, "left")
            lx += 6.0 + len(lab) * 0.95


# =================================================================== compare
TABLE_ROWS = [
    ("Strategy", "Recursive decomposition", "Locally best choice", "Store sub-problem results"),
    ("Selected items", None, None, None),
    ("Maximum value returned", None, None, None),
    ("Optimal solution guaranteed", "Yes", "No", "Yes"),
    ("Time complexity", "$\\mathrm{O(2^n)}$", "O(n log n)", "O(nW)"),
    ("Auxiliary space", "O(n)", "Implementation-dependent*", "O(nW)"),
    ("Counted operations (this input)", None, None, None),
    ("Main limitation", "Repeated computation", "May miss optimal solution", "Higher memory usage"),
]


def draw_compare(ax, prob, s, p, lay):
    res = prob.results()
    y_lo, y_hi = lay.expl_y0 - 0.5, lay.canvas_y1
    txt(ax, 80, y_hi + 0.3 - 0.0, "", 1)
    # three panels
    pw, ph = 50.0, 29.0
    py0 = y_hi - ph
    cols = [("dc", 2.0), ("greedy", 55.0), ("dp", 108.0)]
    panel_s = {"dc": prob.steps("dc"), "greedy": prob.steps("greedy"), "dp": prob.steps("dp")}
    ops_lab = {"dc": "recursive calls", "greedy": "basic ops", "dp": "cells"}
    for k, (a, px) in enumerate(cols):
        name, color = ALGOS[a]
        shown = s > k
        al = (p if s == k + 1 else 1.0) if shown else 0.0
        box(ax, px, py0, pw, ph, fc=PANEL, ec=color if shown else LINE, lw=1.6, r=1.2, alpha=1.0, z=1)
        if not shown:
            txt(ax, px + pw / 2, py0 + ph / 2, "...", 14, MUTED)
            continue
        txt(ax, px + pw / 2, y_hi - 2.0, name, 9.5, color, weight="bold", alpha=al)
        bb = (px + 1.5, py0 + 5.8, px + pw - 1.5, y_hi - 4.0)
        if a == "dc":
            draw_tree(ax, prob, bb, panel_s["dc"], 1.0, compact=True)
        elif a == "greedy":
            draw_greedy(ax, prob, bb, panel_s["greedy"], 1.0, compact=True)
        else:
            draw_dp(ax, prob, bb, panel_s["dp"], 1.0, compact=True)
        sel, val, ops = res[a]
        txt(ax, px + pw / 2, py0 + 2.6, f"items {names_of(sel, prob.names)}  \u2192  value {val}", 8.6, TEXT, weight="bold", alpha=al)
    # table
    if s >= 4:
        al = p if s == 4 else 1.0
        tx0, tx1 = 2.0, 112.0
        ty1 = py0 - 1.5
        rows = len(TABLE_ROWS) + 1
        rh = (ty1 - y_lo) / rows
        cw = [26.0, 28.0, 28.0, 28.0]
        xs = [tx0]
        for w in cw:
            xs.append(xs[-1] + w)
        heads = ["Parameter", "Divide and Conquer", "Greedy", "Dynamic Programming"]
        hc = [TEXT, BLUE, ORANGE, GREEN]
        box(ax, tx0, ty1 - rh, tx1 - tx0, rh, fc=PANEL2, ec=LINE, r=0.5, z=2, alpha=al)
        for k, h in enumerate(heads):
            txt(ax, xs[k] + 1, ty1 - rh / 2, h, 8.2, hc[k], "left", weight="bold", alpha=al)
        for r, row in enumerate(TABLE_ROWS):
            ry = ty1 - (r + 2) * rh
            box(ax, tx0, ry, tx1 - tx0, rh, fc=PANEL if r % 2 == 0 else BG, ec=LINE, lw=0.5, r=0.3, z=2, alpha=al)
            cells = list(row)
            if row[0] == "Selected items":
                cells[1:] = [names_of(res[a][0], prob.names) for a in ("dc", "greedy", "dp")]
            elif row[0] == "Maximum value returned":
                cells[1:] = [str(res[a][1]) for a in ("dc", "greedy", "dp")]
            elif row[0].startswith("Counted"):
                cells[1:] = [f"{res['dc'][2]} calls", f"{res['greedy'][2]} ops", f"{res['dp'][2]} cells"]
            for k, c in enumerate(cells):
                emph = k == 0 or row[0] in ("Selected items", "Maximum value returned")
                good = None
                if row[0] == "Optimal solution guaranteed" and k > 0:
                    good = GREEN if c == "Yes" else RED
                txt(ax, xs[k] + 1, ry + rh / 2, c, 7.6, good or (TEXT if emph else "#c6d0dc"), "left",
                    weight="bold" if (emph or good) else "normal", alpha=al)
        txt(ax, tx0, y_lo - 0.6, "*Greedy here: O(n) (ratio list + Timsort); O(1) with an in-place sort.   "
            "n = items, W = capacity (a number).", 6.4, MUTED, "left")
        # bar chart of final values
        bx0, bx1 = 118.0, 156.0
        by0, by1 = y_lo + 4.5, ty1 - 6.5
        txt(ax, (bx0 + bx1) / 2, ty1 - 2.0, "Final value (same input)", 8.6, TEXT, weight="bold", alpha=al)
        vmax = max(res[a][1] for a in res) or 1
        bwid = 9.5
        for k, a in enumerate(("dc", "greedy", "dp")):
            bxk = bx0 + 2 + k * 12.5
            hgt = (by1 - by0) * res[a][1] / vmax
            color = ALGOS[a][1]
            box(ax, bxk, by0, bwid, max(hgt * al, 0.01), fc=color, ec=color, r=0.6, z=3)
            txt(ax, bxk + bwid / 2, by0 + hgt * al + 1.6, str(res[a][1]), 9, TEXT, weight="bold", alpha=al)
            txt(ax, bxk + bwid / 2, by0 - 1.6, ["D&C", "Greedy", "DP"][k], 7.4, color, weight="bold", alpha=al)
        ax.plot([bx0, bx1], [by0, by0], color=LINE, lw=1.0, zorder=2)


# ===================================================================== frame
def prep_axes(ax):
    ax.clear()
    ax.set_xlim(0, UW)
    ax.set_ylim(0, UH)
    ax.axis("off")


def draw_frame(ax, prob, algo, s, p=1.0, lay=INTERACTIVE, message=None):
    """Draw the full picture for (algorithm, step s, animation progress p)."""
    prep_axes(ax)
    s = max(0, min(s, prob.steps(algo)))
    draw_header(ax, prob, algo, s, subtitle=(
        "Same problem \u2192 three strategies \u2192 different computation \u2192 different efficiency and results"
        if algo == "compare" else None))
    if algo == "compare":
        draw_compare(ax, prob, s, p, lay)
        return
    st = STATE_FN[algo](prob, s)
    draw_input_panel(ax, prob, algo, st, lay)
    draw_explanation(ax, st, algo, lay, message)
    bbox = (lay.main[0], lay.canvas_y0, lay.main[1], lay.canvas_y1)
    box(ax, bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1], fc=BG, ec=LINE, r=1.2, z=0)
    inner = (bbox[0] + 1, bbox[1] + 0.5, bbox[2] - 1, bbox[3] - 0.5)
    {"dc": draw_tree, "greedy": draw_greedy, "dp": draw_dp}[algo](ax, prob, inner, s, p)


def make_figure(dpi=96):
    fig = plt.figure(figsize=(UW / 12.0, UH / 12.0), dpi=dpi, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    prep_axes(ax)
    return fig, ax


# ================================================================ interactive
class KnapsackApp:
    """Interactive window: Start / Pause / Reset / Prev / Next / Speed /
    algorithm buttons / custom capacity and items."""
    SUB = 3                                   # animation sub-frames per step

    def __init__(self, problem=None):
        from matplotlib.widgets import Button, Slider, TextBox
        self.prob = problem or Problem()
        self.algo, self.step, self.sub = "dc", 0, self.SUB
        self.playing, self.message, self.speed = False, None, 1.0
        self.fig, self.ax = make_figure()
        try:
            self.fig.canvas.manager.set_window_title("Divide & Conquer vs Greedy vs DP - 0/1 Knapsack")
        except Exception:
            pass
        self.timer = self.fig.canvas.new_timer(interval=330)
        self.timer.add_callback(self._tick)
        self.widgets = {}

        def mk_button(key, label, rect, cb, color=PANEL2):
            a = self.fig.add_axes(rect)
            b = Button(a, label, color=color, hovercolor=LINE)
            b.label.set_color(TEXT)
            b.label.set_fontsize(9)
            b.on_clicked(cb)
            for sp in a.spines.values():
                sp.set_color(LINE)
            self.widgets[key] = b
            return b

        r1, r2, bh = 0.080, 0.012, 0.052
        mk_button("start", "\u25b6 Start", [0.015, r1, 0.075, bh], lambda e: self.start(), mix(GREEN, BG, 0.55))
        mk_button("pause", "\u275a\u275a Pause", [0.095, r1, 0.075, bh], lambda e: self.pause())
        mk_button("reset", "\u21ba Reset", [0.175, r1, 0.065, bh], lambda e: self.reset())
        mk_button("prev", "\u25c0 Prev", [0.250, r1, 0.065, bh], lambda e: self.prev_step())
        mk_button("next", "Next \u25b6", [0.320, r1, 0.065, bh], lambda e: self.next_step())
        sax = self.fig.add_axes([0.45, r1 + 0.012, 0.13, 0.028], facecolor=PANEL2)
        self.speed_slider = Slider(sax, "Speed ", 0.25, 4.0, valinit=1.0, color=ORANGE)
        self.speed_slider.label.set_color(TEXT)
        self.speed_slider.valtext.set_color(TEXT)
        self.speed_slider.on_changed(self._on_speed)
        for key, label, x, w in (("dc", "Divide & Conquer", 0.610, 0.115), ("greedy", "Greedy", 0.730, 0.075),
                                 ("dp", "Dyn. Programming", 0.810, 0.105), ("compare", "Compare all", 0.920, 0.07)):
            mk_button("algo_" + key, label, [x, r1, w, bh], (lambda e, k=key: self.select(k)))
        self.tb_cap = TextBox(self.fig.add_axes([0.085, r2, 0.06, bh]), "Capacity ", initial=str(self.prob.capacity),
                              color=PANEL2, hovercolor=LINE)
        items0 = ", ".join(f"{self.prob.names[i]}:{self.prob.weights[i]}:{self.prob.values[i]}" for i in range(self.prob.n))
        self.tb_items = TextBox(self.fig.add_axes([0.285, r2, 0.50, bh]),
                                "Items  (name:weight:value, ...)  ", initial=items0, color=PANEL2, hovercolor=LINE)
        for tb in (self.tb_cap, self.tb_items):
            tb.label.set_color(TEXT)
            tb.label.set_fontsize(9)
            tb.text_disp.set_color(TEXT)
        mk_button("apply", "Apply custom input", [0.80, r2, 0.115, bh], lambda e: self.apply_custom(), mix(ORANGE, BG, 0.6))
        mk_button("default", "Example", [0.92, r2, 0.065, bh], lambda e: self.use_example())
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self._refresh_buttons()
        self.render()

    # ---- rendering
    def render(self):
        p = 1.0 if self.step == 0 else self.sub / self.SUB
        draw_frame(self.ax, self.prob, self.algo, self.step, p, INTERACTIVE, self.message)
        self.fig.canvas.draw_idle()

    def _refresh_buttons(self):
        for key in ALGOS:
            b = self.widgets["algo_" + key]
            col = mix(ALGOS[key][1], BG, 0.45) if key == self.algo else PANEL2
            b.color = col
            b.ax.set_facecolor(col)

    # ---- state changes
    def total_steps(self):
        return self.prob.steps(self.algo)

    def goto(self, algo=None, step=None):
        """Jump to an algorithm and step (used by screenshots and tests)."""
        if algo and algo != self.algo:
            self.algo = algo
            self._refresh_buttons()
        if step is not None:
            self.step = max(0, min(step if step >= 0 else self.total_steps() + 1 + step, self.total_steps()))
        self.sub = self.SUB
        self.render()

    def select(self, algo):
        self.pause()
        self.message = None
        self.algo, self.step, self.sub = algo, 0, self.SUB
        self._refresh_buttons()
        self.render()

    def start(self):
        if self.step >= self.total_steps():
            self.step, self.sub = 0, self.SUB
        self.playing = True
        self._set_interval()
        self.timer.start()

    def pause(self):
        self.playing = False
        self.timer.stop()

    def reset(self):
        self.pause()
        self.message = None
        self.step, self.sub = 0, self.SUB
        self.render()

    def next_step(self):
        self.pause()
        self.step = min(self.step + 1, self.total_steps())
        self.sub = self.SUB
        self.render()

    def prev_step(self):
        self.pause()
        self.step = max(self.step - 1, 0)
        self.sub = self.SUB
        self.render()

    def _set_interval(self):
        self.timer.interval = max(30, int(1000 / self.SUB / self.speed))

    def _on_speed(self, val):
        self.speed = float(val)
        self._set_interval()

    def _tick(self):
        if not self.playing:
            return
        if self.sub < self.SUB:
            self.sub += 1
        elif self.step < self.total_steps():
            self.step += 1
            self.sub = 1
        else:
            self.pause()
            return
        self.render()

    def _on_key(self, ev):
        if ev.key == " ":
            self.pause() if self.playing else self.start()
        elif ev.key == "right":
            self.next_step()
        elif ev.key == "left":
            self.prev_step()

    # ---- custom input
    def apply_custom(self):
        try:
            prob = build_custom_problem(self.tb_cap.text, self.tb_items.text)
        except ValueError as err:
            self.message = str(err)
            self.render()
            return False
        self.pause()
        self.prob, self.message = prob, None
        self.step, self.sub = 0, self.SUB
        self.render()
        return True

    def use_example(self):
        self.tb_cap.set_val(str(EXAMPLE_CAPACITY))
        self.tb_items.set_val(", ".join(f"{n}:{w}:{v}" for n, w, v in zip(EXAMPLE_NAMES, EXAMPLE_WEIGHTS, EXAMPLE_VALUES)))
        self.apply_custom()


def run_app():
    """Open the interactive window."""
    app = KnapsackApp()
    plt.show()
    return app
