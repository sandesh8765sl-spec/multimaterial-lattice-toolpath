# multimaterial-lattice-toolpath

Python code that plans the print path for flat lattices made of two materials and writes G-code for direct ink writing (DIW). It has three parts: path planning, a small correction at the nodes (junction pullback), and a correction for the old ink still sitting in the nozzle when the material changes (switching lag). Everything here is simulated. None of these paths have been printed yet.

## Background

This project started after I read Z. Li and J. Mueller, "Print path planning and nozzle offset design for multimaterial lattices," *Virtual and Physical Prototyping* 21(1), e2694273 (2026), https://doi.org/10.1080/17452759.2026.2694273. They treat print planning as a rural postman problem, minimize the number of jumps before jump distance, and extend the method to printheads with several nozzles, with printed DIW samples to check it.

This repository is a much smaller exercise. It only handles single-layer 2D lattices. It splits each connected piece of the lattice into Eulerian trails, so the jump count meets the lower bound set by the odd-degree nodes, and it adds junction pullback and a simple switching-lag model. It does not implement their heuristic or their nozzle offset design, and there is no multi-nozzle printhead in it.

## What the code does

1. It builds three test lattices, each 4 x 4 cells with 5 mm struts: a hexagonal honeycomb, a re-entrant auxetic (60°), and a graded hexagonal lattice whose strut width goes from 1.2 mm in the outer rows down to 0.6 mm in the core. In all three, the outer rows are material A and the core is material B.
2. It plans the print order in four ways:
   - `naive_random` prints the struts in a random order (seed 42). It is only there as a floor.
   - `greedy_nearest` always moves to the closest unprinted strut end. It ignores material, which is how a simple travel-minimizing planner behaves.
   - `material_grouped_eulerian` prints all of material A and then all of material B, each in as few continuous trails as possible.
   - `continuous_multimaterial` uses the fewest trails for the whole lattice and changes material along the way.
3. Junction pullback: where a trail ends at a node, the round end of the bead lands on top of the beads already there. The code shortens that end by `d = alpha * (w/2) / tan(theta/2)`, where `w` is the strut width and `theta` is the smallest angle to a neighboring strut. Corners in the middle of a trail are left alone, because the nozzle keeps moving there and trimming them would leave a gap.
4. Switching lag: when the material changes, the nozzle still holds some of the old ink. The code sends the switch command `L_switch` = 2 mm early by walking back along the path. Right after a jump, or on a run shorter than 2 mm, there is not enough path to walk back on, and the results table counts those cases.
5. It writes G-code (`G21`, `G90`, `M82`, with `T0`/`T1` for the two materials) and saves the figures and the GIF below.

## Why 14 jumps is the minimum

Each test lattice has 48 nodes and 63 struts. 30 of the nodes have three struts (odd degree) and the other 18 have two. Every odd node has to be the start or the end of some trail, and a trail has only two ends, so the lattice needs at least 30 / 2 = 15 trails. That means 14 jumps between them, and the continuous planner gets exactly 14.

When the two materials are printed separately, each one is its own graph. Material A falls into two separate pieces (the top and bottom rows) and material B into one. Counting odd nodes the same way gives 17 trails in total, so 16 jumps, which is what the grouped planner gets.

## Results

Settings: print speed 600 mm/min, travel speed 3000 mm/min, 1.5 s per material switch, pullback `alpha` = 1.0, `L_switch` = 2.0 mm, seed 42. Every strategy gets the same pullback and lag correction, so the table compares the path planning alone. The numbers come from [`examples/run_benchmark.py`](examples/run_benchmark.py), and the raw data is in [`outputs/benchmark_results.csv`](outputs/benchmark_results.csv).

Node overlap before pullback is the same for every strategy on a given lattice: 40.09 mm² (hexagonal), 67.18 mm² (auxetic) and 51.18 mm² (graded). The last column is the overlap left after pullback.

| Lattice | Strategy | Travel (mm) | Jumps | Switches | Switches short of 2 mm | Est. time (s) | Overlap after (mm²) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hexagonal | naive_random | 1151.3 | 62 | 26 | 26 | 90.6 | 17.80 |
| Hexagonal | greedy_nearest | 93.0 | 15 | 10 | 2 | 47.6 | 34.23 |
| Hexagonal | material_grouped_eulerian | 92.1 | 16 | 1 | 1 | 34.1 | 33.92 |
| Hexagonal | continuous_multimaterial | 75.1 | 14 | 10 | 4 | 47.3 | 34.54 |
| Auxetic | naive_random | 1007.6 | 61 | 28 | 28 | 102.3 | 40.27 |
| Auxetic | greedy_nearest | 83.4 | 16 | 17 | 11 | 70.7 | 57.51 |
| Auxetic | material_grouped_eulerian | 101.0 | 16 | 1 | 1 | 47.0 | 57.44 |
| Auxetic | continuous_multimaterial | 62.7 | 14 | 15 | 8 | 67.4 | 58.19 |
| Graded hex | naive_random | 1150.8 | 62 | 26 | 26 | 90.2 | 22.52 |
| Graded hex | greedy_nearest | 93.1 | 15 | 10 | 2 | 47.5 | 43.82 |
| Graded hex | material_grouped_eulerian | 92.2 | 16 | 1 | 1 | 34.0 | 43.74 |
| Graded hex | continuous_multimaterial | 75.1 | 14 | 10 | 4 | 47.3 | 44.54 |

What I take from this:

- The random order loses to every real planner by more than 90% on travel, so the fair comparison is with `greedy_nearest`. Against greedy, the continuous planner cuts travel by about 19% on both hexagonal lattices and about 25% on the auxetic one, and it saves one or two jumps.
- The time estimate is mostly switch time. The continuous planner travels less than greedy, but it switches material about as often, so it finishes less than a second sooner on the hexagonal lattices.
- Grouping by material gives one switch per lattice and the shortest estimated time (34 s against 47 s on the hexagonal lattice). This depends on the 1.5 s I charged per switch, which is a guess; on a printhead that switches faster, the order could change. On the auxetic lattice, grouping also costs more travel than greedy (101 mm against 83 mm).
- Pullback lowers node overlap by only 13 to 15% on the planned paths, since it only trims where a trail actually ends. The random path drops by 40 to 56%, but that is because every strut there is its own trail with two free ends.
- On the continuous paths, 4 of the 10 switches (hexagonal) and 8 of the 15 (auxetic) could not be moved back the full 2 mm, so with a real dead volume those boundaries would smear. A planner that places switches where there is room behind them would help here.

## Figures

![Greedy nearest strut and continuous Eulerian trails on the 4x4 hexagonal lattice](outputs/comparison_hex.png)

Greedy nearest strut (left) and continuous Eulerian trails (right) on the 4x4 hexagonal lattice. Dashed lines are travel moves and stars are material switches. The same plots for the auxetic and graded lattices are in `outputs/`.

![One node before and after junction pullback](outputs/junction_pullback.png)

One node before and after pullback. Only the strut whose trail ends at this node gets shorter.

![Simulated printhead following the continuous path](outputs/printhead_hex.gif)

## Limitations

- Less overlap at a node is not automatically better. Extra material at a joint may help its strength, so the right amount of pullback is something to measure on printed samples rather than just minimize.
- The lag model is one fixed length. Real inks are shear-thinning and the pressure takes time to build up and drop, so the right `L_switch` will depend on the ink, the nozzle and the speed.
- The speeds and the 1.5 s switch time are assumed, not measured.
- Only single-layer 2D lattices are handled; there is no slicing into layers.
- Coverage, connectivity, overlap area and the G-code are all checked in simulation only.

## Repository layout

```text
multimaterial-lattice-toolpath/
├── pyproject.toml
├── README.md
├── src/lattice_planner/
│   ├── __init__.py         # public functions
│   ├── lattice.py          # hexagonal, re-entrant auxetic and graded hex lattices
│   ├── path_solver.py      # random, greedy and Eulerian-trail planners
│   ├── compensation.py     # junction pullback and switching-lag correction
│   ├── gcode.py            # two-material DIW G-code (G21/G90/M82, T0/T1)
│   ├── metrics.py          # travel, jumps, switches, time and node overlap
│   └── visualize.py        # comparison plots, junction close-up and GIF
├── examples/
│   ├── run_benchmark.py    # the table above, plus the CSV, figures and G-code
│   └── graded_hex_demo.py  # G-code for the graded lattice on its own
├── tests/
│   └── test_planner.py     # 23 pytest tests
└── outputs/                # generated CSV, PNGs, GIF and G-code
```

## Running it

Python 3.11 or newer.

```bash
git clone https://github.com/sandesh8765sl-spec/multimaterial-lattice-toolpath.git
cd multimaterial-lattice-toolpath
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[dev]"

python examples/run_benchmark.py
python examples/graded_hex_demo.py
pytest -v
```

A short example:

```python
from lattice_planner import (
    GCodeConfig,
    apply_junction_pullback,
    apply_switching_lag,
    compute_metrics,
    create_graded_hex_lattice,
    export_gcode,
    plan_optimized_path,
)

G = create_graded_hex_lattice(
    4, 4, strut_length=5.0, outer_width=1.2, core_width=0.6, width_profile="rows",
)

tp = plan_optimized_path(G, strategy="material_grouped_eulerian")
tp = apply_junction_pullback(tp, alpha=1.0)
tp = apply_switching_lag(tp, lag_mm=2.0)

print(compute_metrics(tp))
export_gcode(tp, "outputs/graded_hex_grouped.gcode", config=GCodeConfig(z_hop_min_gap_mm=1.0))
```
