"""
video.py - exports the complete 9-scene animation as MP4 (FFmpeg) or GIF (Pillow).

    python main.py --video              # MP4  (needs FFmpeg installed)
    python main.py --video --gif        # GIF  (needs only Pillow)
    python main.py --video --scene 3    # render only scene 3 (MP4 mode)

How it works: every video frame is drawn with the SAME draw_frame() function as
the interactive app, then handed to FFmpeg through a pipe.  In MP4 mode each
scene is saved as build/scene_N.mp4 first (finished scenes are skipped on the
next run, so an interrupted export can simply be restarted) and the scenes are
joined at the end.
"""
import itertools
import os
import shutil
import subprocess

import numpy as np

import visualization as V
from visualization import (BG, PANEL, PANEL2, LINE, TEXT, MUTED, BLUE, ORANGE, GREEN, GOLD, RED, TEAL,
                           box, txt, mix, lerp, prep_axes, Problem, ALGOS, VIDEO, UW)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(HERE, "figures")
BUILD_DIR = os.path.join(HERE, "build")
FPS = 15
TWEEN = 4                      # animated frames at the start of every step
N_SCENES = 9
SCENE_NAMES = ["Title", "The common problem", "Divide and Conquer", "Greedy", "Dynamic Programming",
               "Side-by-side result", "Time and space complexity", "Advantages and limitations", "Conclusion"]


# ------------------------------------------------------------------ writers
class FFmpegWriter:
    """Sends raw RGB frames to an FFmpeg process."""

    def __init__(self, path, fig, ax):
        self.fig, self.ax = fig, ax
        w, h = fig.canvas.get_width_height()
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264",
               "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "medium", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.last, self.frames = b"", 0

    def write(self):
        self.fig.canvas.draw()
        self.last = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].tobytes()
        self.proc.stdin.write(self.last)
        self.frames += 1

    def hold(self, n):
        for _ in range(max(0, n)):
            self.proc.stdin.write(self.last)
            self.frames += 1

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()


class GifWriter:
    """Collects frames for a GIF; holding a frame just lengthens its duration."""

    def __init__(self, fig, ax):
        self.fig, self.ax = fig, ax
        self.images, self.durations = [], []

    def write(self):
        from PIL import Image
        self.fig.canvas.draw()
        arr = np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]
        img = Image.fromarray(arr).resize((960, 540)).quantize(colors=128)
        self.images.append(img)
        self.durations.append(1000 // FPS)

    def hold(self, n):
        if self.durations:
            self.durations[-1] += int(n * 1000 / FPS)

    def save(self, path):
        self.images[0].save(path, save_all=True, append_images=self.images[1:], duration=self.durations, loop=0)


# ---------------------------------------------------------------- scene tools
def secs(t):
    return int(round(t * FPS))


def fade(t, start, dur=0.8):
    """0 -> 1 between start and start + dur seconds."""
    return max(0.0, min(1.0, (t - start) / dur))


def strip(ax, scene_no, caption):
    """Bottom caption strip with scene progress dots."""
    box(ax, 0, 0, UW, 5.5, fc=PANEL, ec=PANEL, r=0, z=20)
    txt(ax, 3, 2.75, f"Scene {scene_no}/{N_SCENES}  \u00b7  {caption}", 9.5, TEXT, "left", z=22)
    for k in range(N_SCENES):
        on = k + 1 == scene_no
        ax.plot([UW - 4 - (N_SCENES - 1 - k) * 3.2], [2.75], "o", ms=7 if on else 4.5,
                color=GOLD if on else LINE, zorder=22)


def simple_header(ax, title, sub, color=TEXT):
    box(ax, 0, 82.0, UW, 8.0, fc=PANEL, ec=PANEL, r=0)
    txt(ax, 3, 86.4, title, 15, color, "left", weight="bold")
    txt(ax, 3, 83.7, sub, 8, MUTED, "left")


def play_steps(w, prob, algo, scene_no, caption, hold_for):
    """Animate every step of an algorithm.  hold_for(event) -> seconds to hold."""
    n = prob.steps(algo)
    for s in range(n + 1):
        ev = prob.events[algo][s - 1] if s > 0 else None
        hold = secs(hold_for(ev))
        if s == 0:
            V.draw_frame(w.ax, prob, algo, 0, 1.0, VIDEO)
            strip(w.ax, scene_no, caption)
            w.write()
            w.hold(hold - 1)
            continue
        for k in range(TWEEN):
            V.draw_frame(w.ax, prob, algo, s, (k + 1) / TWEEN, VIDEO)
            strip(w.ax, scene_no, caption)
            w.write()
        w.hold(hold - TWEEN)


def play_timed(w, duration, anim_end, draw, scene_no, caption):
    """Render draw(t) for t in [0, anim_end], then hold the last frame."""
    total, anim = secs(duration), secs(anim_end)
    for k in range(total):
        if k <= anim:
            prep_axes(w.ax)
            draw(k / FPS)
            strip(w.ax, scene_no, caption)
            w.write()
        else:
            w.hold(total - k)
            break


# ---------------------------------------------------------------------- scenes
def scene1(w, prob):
    def draw(t):
        a0, a1, a2, a3 = fade(t, 0.2), fade(t, 1.2), fade(t, 2.2), fade(t, 3.6)
        txt(w.ax, 80, 70, "Divide and Conquer  vs  Greedy  vs  Dynamic Programming", 25, TEXT, weight="bold", alpha=a0)
        txt(w.ax, 80, 62, "One Problem, Three Approaches", 17, GOLD, alpha=a0)
        for k, (key, tag) in enumerate((("dc", "Recursive decomposition"), ("greedy", "Locally best choice"),
                                         ("dp", "Store sub-problem results"))):
            name, col = ALGOS[key]
            x = 6 + k * 51
            al = fade(t, 1.4 + 0.6 * k)
            box(w.ax, x, 30, 47, 22, fc=mix(col, BG, 0.82), ec=col, lw=2.2, r=2, alpha=al)
            txt(w.ax, x + 23.5, 45, name, 13, col, weight="bold", alpha=al)
            txt(w.ax, x + 23.5, 36.5, tag, 10, TEXT, alpha=al)
        txt(w.ax, 80, 20, "Common problem: the 0/1 Knapsack Problem", 14, TEXT, alpha=a3)
        txt(w.ax, 80, 14, "Design and Analysis of Algorithms  \u00b7  animation built with Python and Matplotlib", 10, MUTED, alpha=a3)
    play_timed(w, 6, 4.8, draw, 1, "Project title")


def scene2(w, prob):
    subsets = []
    for mask in itertools.product([0, 1], repeat=prob.n):
        ids = [i for i in range(prob.n) if mask[i]]
        wt, val = sum(prob.weights[i] for i in ids), sum(prob.values[i] for i in ids)
        subsets.append((ids, wt, val, wt <= prob.capacity))
    best = max(v for _, _, v, ok in subsets if ok)

    def draw(t):
        simple_header(w.ax, "The common problem: 0/1 Knapsack",
                      "Every algorithm in this video receives exactly the same input")
        a = fade(t, 0.2)
        box(w.ax, 4, 40, 64, 38, fc=PANEL, ec=LINE, r=1.5, alpha=a)
        txt(w.ax, 8, 74.5, f"Knapsack capacity W = {prob.capacity}", 14, TEXT, "left", weight="bold", alpha=a)
        for k, h in enumerate(("Item", "Weight", "Value")):
            txt(w.ax, [12, 32, 52][k], 68.5, h, 10, MUTED, alpha=a)
        for i in range(prob.n):
            y = 62 - i * 7
            box(w.ax, 7, y - 2.8, 58, 5.6, fc=PANEL2, ec=LINE, r=0.8, alpha=fade(t, 0.5 + 0.3 * i))
            for x, s_ in ((12, prob.names[i]), (32, str(prob.weights[i])), (52, str(prob.values[i]))):
                txt(w.ax, x, y, s_, 13, TEXT, weight="bold" if x == 12 else "normal", alpha=fade(t, 0.5 + 0.3 * i))
        txt(w.ax, 36, 42.5, "each item: take it completely or leave it", 8.5, MUTED, alpha=fade(t, 1.5))
        txt(w.ax, 36, 33, r"$\max\ \sum v_i x_i \quad \mathrm{subject\ to}\quad \sum w_i x_i \leq W,\ \ x_i \in \{0,1\}$",
            12, TEXT, alpha=fade(t, 1.8))
        txt(w.ax, 36, 25, "Maximise the total value without exceeding the capacity", 9.5, GOLD, alpha=fade(t, 1.8))
        # all subsets
        box(w.ax, 74, 22, 82, 56, fc=PANEL, ec=LINE, r=1.5, alpha=fade(t, 2.2))
        txt(w.ax, 78, 74.5, f"All {2 ** prob.n} possible selections (the search space)", 11, TEXT, "left", weight="bold", alpha=fade(t, 2.2))
        for k, h in enumerate(("Selection", "Weight", "Value", "Fits?")):
            txt(w.ax, [88, 112, 128, 145][k], 69.5, h, 9, MUTED, alpha=fade(t, 2.4))
        for r, (ids, wt, val, ok) in enumerate(subsets):
            y = 64 - r * 5.6
            al = fade(t, 2.6 + 0.45 * r, 0.4)
            is_best = ok and val == best and t > 7.2
            if is_best:
                box(w.ax, 76, y - 2.2, 78, 4.4, fc=mix(GOLD, BG, 0.75), ec=GOLD, lw=1.8, r=0.8, z=3)
            col = TEXT if ok else RED
            txt(w.ax, 88, y, "{ " + ", ".join(prob.names[i] for i in ids) + " }" if ids else "{ }  (empty)", 10, col, alpha=al)
            txt(w.ax, 112, y, str(wt), 10, col, alpha=al)
            txt(w.ax, 128, y, str(val), 10, col, alpha=al, weight="bold")
            txt(w.ax, 145, y, "\u2713" if ok else "\u2715 too heavy", 10, GREEN if ok else RED, alpha=al)
        txt(w.ax, 36, 17, f"Best feasible value = {best}", 12, GOLD, weight="bold", alpha=fade(t, 7.2))
        txt(w.ax, 36, 12, "Trying every selection is slow: n items give 2\u207f selections", 9, MUTED, alpha=fade(t, 8.5))
    play_timed(w, 14, 11, draw, 2, "Same input for all three approaches")


def scene3(w, prob):
    def hold(ev):
        t = None if ev is None else ev["type"]
        return {None: 2.5, "call": 1.3, "base": 1.1, "return": 1.3, "optimal": 3.0, "done": 4.5}[t]
    play_steps(w, prob, "dc", 3, "Divide and Conquer: recursion tree (Include / Exclude)", hold)


def scene4(w, prob):
    def hold(ev):
        t = None if ev is None else ev["type"]
        return {None: 2.0, "ratio": 1.6, "sort": 3.2, "consider": 1.8, "accept": 2.0, "reject": 2.4, "done": 5.5}[t]
    play_steps(w, prob, "greedy", 4, "Greedy: highest value / weight first", hold)


def scene5(w, prob):
    def hold(ev):
        t = None if ev is None else ev["type"]
        return {None: 2.0, "init": 2.2, "cell": 1.35, "bt_start": 2.8, "bt": 2.2, "done": 5.5}[t]
    play_steps(w, prob, "dp", 5, "Dynamic Programming: fill the table, then backtrack", hold)


def scene6(w, prob):
    n = prob.steps("compare")
    for s in range(n + 1):
        for k in range(TWEEN):
            V.draw_frame(w.ax, prob, "compare", s, (k + 1) / TWEEN, VIDEO)
            strip(w.ax, 6, "Same input, three strategies, different results")
            w.write()
            if s == 0:
                break
        w.hold(secs({0: 1.5, 1: 2.6, 2: 2.6, 3: 3.0, 4: 8.0}[s]) - TWEEN)


def _chart_image(name):
    import matplotlib.image as mpimg
    path = os.path.join(FIG_DIR, name)
    return mpimg.imread(path) if os.path.exists(path) else None


def scene7(w, prob):
    res = prob.results()
    imgs = [_chart_image("time_vs_n_dark.png"), _chart_image("time_vs_capacity_dark.png")]

    def draw(t):
        simple_header(w.ax, "Time and space complexity", "n = number of items, W = knapsack capacity (a number)")
        info = [("dc", "$\\mathrm{O(2^n)}$", "O(n)", f"{res['dc'][2]} recursive calls"),
                ("greedy", "O(n log n)", "O(n) in this code", f"{res['greedy'][2]} basic operations"),
                ("dp", "O(nW)", "O(nW)", f"{res['dp'][2]} table cells")]
        for k, (key, tm, sp, ops) in enumerate(info):
            name, col = ALGOS[key]
            x, al = 4 + k * 52, fade(t, 0.2 + 0.5 * k)
            box(w.ax, x, 58, 48, 21, fc=mix(col, BG, 0.85), ec=col, lw=2, r=1.6, alpha=al)
            txt(w.ax, x + 24, 75.5, name, 10.5, col, weight="bold", alpha=al)
            txt(w.ax, x + 5, 69, "Time", 8, MUTED, "left", alpha=al)
            txt(w.ax, x + 18, 69, tm, 12, TEXT, "left", weight="bold", alpha=al)
            txt(w.ax, x + 5, 63.5, "Space", 8, MUTED, "left", alpha=al)
            txt(w.ax, x + 18, 63.5, sp, 10.5, TEXT, "left", weight="bold", alpha=al)
            txt(w.ax, x + 24, 59.8, "this input: " + ops, 7.8, MUTED, alpha=al)
        for k, im in enumerate(imgs):
            if im is not None:
                al = fade(t, 2.0 + 0.8 * k)
                x0 = 6 + k * 76
                w.ax.imshow(im, extent=[x0, x0 + 68, 8, 8 + 68 * im.shape[0] / im.shape[1] * 1.0], aspect="auto",
                            zorder=2, alpha=al)
        w.ax.set_xlim(0, UW)
        w.ax.set_ylim(0, V.UH)
        txt(w.ax, 80, 6.9, "Measured by benchmark.py on this machine.  Right: with a huge capacity W, "
            "Dynamic Programming can be slower than plain recursion.", 8.2, GOLD, alpha=fade(t, 3.5))
    play_timed(w, 14, 5.5, draw, 7, "Complexity and measured behaviour")


def scene8(w, prob):
    cols = [("dc", ["Simple: follows the definition directly", "Always finds the optimal value", "Only O(n) memory (the stack)"],
             ["Re-solves identical sub-problems", "Exponential time O(2\u207f)", "Practical only for small n"]),
            ("greedy", ["Very fast: O(n log n)", "Easy to code and explain", "Optimal for Fractional Knapsack"],
             ["May miss the optimum in 0/1 Knapsack", "Never reconsiders a choice", "Needs a proof for each problem"]),
            ("dp", ["Always finds the optimal value", "Each sub-problem solved once", "Polynomial in n and W"],
             ["O(nW) memory for the full table", "Slow when W is very large", "Needs integer capacities"])]

    def draw(t):
        simple_header(w.ax, "Advantages and limitations", "No approach wins everywhere: it depends on the problem")
        for k, (key, pros, cons) in enumerate(cols):
            name, col = ALGOS[key]
            x = 4 + k * 52
            al = fade(t, 0.2 + 0.5 * k)
            box(w.ax, x, 12, 48, 66, fc=PANEL, ec=col, lw=2, r=1.6, alpha=al)
            txt(w.ax, x + 24, 73, name, 11.5, col, weight="bold", alpha=al)
            for j, s_ in enumerate(pros):
                a2 = fade(t, 1.5 + 0.5 * j)
                txt(w.ax, x + 3, 64.5 - j * 8.2, "+", 13, GREEN, "left", weight="bold", alpha=a2)
                for q, ln in enumerate(V.wrap(s_, 26)):
                    txt(w.ax, x + 7, 64.5 - j * 8.2 - q * 2.8, ln, 9.2, TEXT, "left", alpha=a2)
            ax_ = 38 - 0.0
            for j, s_ in enumerate(cons):
                a2 = fade(t, 3.6 + 0.5 * j)
                txt(w.ax, x + 3, ax_ - j * 8.2, "\u2212", 13, RED, "left", weight="bold", alpha=a2)
                for q, ln in enumerate(V.wrap(s_, 26)):
                    txt(w.ax, x + 7, ax_ - j * 8.2 - q * 2.8, ln, 9.2, TEXT, "left", alpha=a2)
    play_timed(w, 12, 6, draw, 8, "Advantages and limitations")


def scene9(w, prob):
    def draw(t):
        simple_header(w.ax, "Conclusion", "What this project shows")
        txt(w.ax, 80, 66, "Same Problem  \u2192  Three Strategies  \u2192  Different Computation", 20, TEXT, weight="bold", alpha=fade(t, 0.2))
        txt(w.ax, 80, 58, "\u2192  Different Efficiency and Results", 20, GOLD, weight="bold", alpha=fade(t, 1.0))
        lines = [("dc", "Divide and Conquer: always optimal, but exponential time"),
                 ("greedy", "Greedy: very fast, but not guaranteed optimal for 0/1 Knapsack"),
                 ("dp", "Dynamic Programming: optimal and polynomial in n and W, but needs O(nW) memory")]
        for k, (key, s_) in enumerate(lines):
            col = ALGOS[key][1]
            al = fade(t, 2.0 + 0.8 * k)
            box(w.ax, 18, 40 - k * 9, 124, 7, fc=mix(col, BG, 0.85), ec=col, lw=1.6, r=1.2, alpha=al)
            txt(w.ax, 22, 43.5 - k * 9, s_, 11.5, TEXT, "left", alpha=al)
        txt(w.ax, 80, 10.5, "Choose the algorithm by the problem's properties, the correctness you need, "
            "and your time and memory limits.", 10.5, MUTED, alpha=fade(t, 5.0))
    play_timed(w, 10, 6.5, draw, 9, "Conclusion")


SCENES = [scene1, scene2, scene3, scene4, scene5, scene6, scene7, scene8, scene9]


# ----------------------------------------------------------------- exporters
def _ensure_benchmark_charts():
    """Scene 7 shows the real benchmark charts; create them if missing."""
    if not os.path.exists(os.path.join(FIG_DIR, "time_vs_n_dark.png")):
        import benchmark
        print("Benchmark charts not found - running the benchmark first ...")
        data = benchmark.run_benchmarks(verbose=False)
        benchmark.save_charts(data, "light")
        benchmark.save_charts(data, "dark")
        benchmark.write_latex_tables(data)


def export_video(out_path, scene=None, force=False, gif=False):
    V.use_headless()
    _ensure_benchmark_charts()
    prob = Problem()                              # the common example
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig, ax = V.make_figure(dpi=96)               # 1280 x 720
    if gif or shutil.which("ffmpeg") is None:
        if not gif:
            print("FFmpeg not found - exporting a GIF instead (install FFmpeg for MP4).")
        out_path = os.path.splitext(out_path)[0] + ".gif"
        w = GifWriter(fig, ax)
        for k, fn in enumerate(SCENES, 1):
            if scene and k != scene:
                continue
            print(f"Rendering scene {k}/{N_SCENES}: {SCENE_NAMES[k - 1]} ...", flush=True)
            fn(w, prob)
        w.save(out_path)
        print("Saved", out_path)
        return out_path
    os.makedirs(BUILD_DIR, exist_ok=True)
    parts = []
    for k, fn in enumerate(SCENES, 1):
        part = os.path.join(BUILD_DIR, f"scene_{k}.mp4")
        parts.append(part)
        if scene and k != scene:
            continue
        if os.path.exists(part) and not force and not scene:
            print(f"Scene {k} already rendered - skipping (use --force to redo)")
            continue
        print(f"Rendering scene {k}/{N_SCENES}: {SCENE_NAMES[k - 1]} ...", flush=True)
        w = FFmpegWriter(part, fig, ax)
        fn(w, prob)
        w.close()
        print(f"   {w.frames} frames = {w.frames / FPS:.1f} s")
    if scene:
        return None
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        print("Some scenes are missing:", missing)
        return None
    lst = os.path.join(BUILD_DIR, "list.txt")
    with open(lst, "w") as f:
        for p in parts:
            f.write(f"file '{p}'\n")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst,
                    "-c", "copy", out_path], check=True)
    print("Saved", out_path)
    return out_path
