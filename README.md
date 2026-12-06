# Divide and Conquer vs Greedy vs Dynamic Programming — One Problem, Three Approaches

All three paradigms solve the **same 0/1 Knapsack input**: items A(10, 60), B(20, 100), C(30, 120), capacity 50.

| Approach | Items | Value | Optimal guaranteed | Time | Auxiliary space |
|---|---|---|---|---|---|
| Divide and Conquer (recursion) | B, C | 220 | Yes | O(2^n) | O(n) |
| Greedy (value / weight) | A, B | 160 | No | O(n log n) | O(n) in this implementation |
| Dynamic Programming (tabulation) | B, C | 220 | Yes | O(nW), pseudo-polynomial | O(nW) |

## Project layout

```
algorithm_comparison/
├── main.py                 entry point (animation, tests, benchmark, figures, video)
├── common.py               example data, input validation, input parser
├── divide_and_conquer.py   recursive include/exclude  (knapsack_dc, trace_dc)
├── greedy.py               value/weight heuristic      (knapsack_greedy, trace_greedy)
├── dynamic_programming.py  tabulation + backtracking   (knapsack_dp, dp_backtrack, trace_dp)
├── visualization.py        drawing code + interactive window (KnapsackApp)
├── video.py                9-scene MP4 / GIF exporter
├── benchmark.py            real timings + operation counts + charts + LaTeX tables
├── tests.py                unit tests (13 tests)
├── requirements.txt
├── animation.mp4           the exported video (about 2 min 56 s, 1280x720)
└── figures/                screenshots, charts, benchmark_results.json
```

Every algorithm file has two versions of the same algorithm: a **short clean function** (the one to explain in a viva) and a **`trace_*` function** that also records events for the animation. `tests.py` checks that both give identical answers and operation counts.

## Install (VS Code, Windows / macOS / Linux)

Requires Python 3.9 or newer. Open the `algorithm_comparison` folder in VS Code, open a terminal (Ctrl + `) and run:

```bash
# 1. create a virtual environment
python -m venv .venv

# 2. activate it
#    Windows (PowerShell):   .venv\Scripts\Activate.ps1
#    Windows (cmd):          .venv\Scripts\activate.bat
#    macOS / Linux:          source .venv/bin/activate

# 3. install the libraries
pip install -r requirements.txt
```

If the interactive window does not open on Linux, install Tk: `sudo apt install python3-tk`.
For MP4 export install **FFmpeg** (optional; without it a GIF is produced):
Windows `winget install Gyan.FFmpeg`, macOS `brew install ffmpeg`, Ubuntu `sudo apt install ffmpeg`.

## Run

```bash
python main.py                  # interactive animation window
python main.py --demo           # print results of the three algorithms in the terminal
python main.py --test           # run the unit tests
python main.py --benchmark      # measure time / operations, save charts to figures/
python main.py --figures        # save screenshots of the interactive window to figures/
python main.py --video          # export animation.mp4   (add --gif for a GIF)
python main.py --video --scene 3   # render only one scene (1-9)
python main.py --all            # tests + benchmark + figures + video
```

### Interactive controls
Start / Pause / Reset, Prev / Next step, Speed slider, algorithm buttons (Divide & Conquer, Greedy, Dyn. Programming, Compare all), **Capacity** box, **Items** box (`A:10:60, B:20:100, C:30:120` or just `10:60, 20:100`) and **Apply custom input**. Keyboard: Space = start/pause, ← / → = previous / next step. Custom input is limited to 1–5 items so that the recursion tree stays readable (the algorithms themselves have no limit), and to `capacity / gcd(weights) <= 25` so the DP table stays readable.

## What exactly is measured (benchmark.py)

* **Time**: wall-clock seconds, `time.perf_counter()`, median of several repeats.
* **Operations** (counted inside the code, not estimated):
  Divide and Conquer = recursive calls; Greedy = n ratio computations + sort comparisons + n fit checks; DP = table cells computed (n × W).
  These count different kinds of work, so compare how they *grow*.
* Instances are random but seeded (reproducible). Timings depend on your computer, so re-run `python main.py --benchmark` on yours before quoting numbers.

## Notes

* **DP table display**: the program computes every capacity 0…W. For readability the animation shows only columns that are multiples of gcd(weights) (here 10), because all other columns are identical copies of the column on their left. This changes nothing in the computation.
* **Tie-breaking**: when include and exclude give equal value, all backtracking/selection picks *exclude*; two algorithms may therefore list different item sets of equal value on custom inputs.
* Dynamic Programming is **not** always fastest: for tiny n or huge W plain recursion can be faster (see `figures/time_vs_n.png` and `figures/time_vs_capacity.png`).
