"""Benchmark of four toolpath strategies on three 2D two-material lattices.

Strategies: a random strut order, a greedy nearest-strut planner, and the two
Eulerian-trail planners. Every strategy gets the same junction pullback and
switching-lag compensation, so the table compares path planning alone.

Lattices:

1. 4x4 Hexagonal (``graded_rows``, ``strut_length=5.0 mm``)
2. 4x4 Re-entrant Auxetic (``60 deg``, ``graded_rows``, ``strut_length=5.0 mm``)
3. 4x4 Thickness- & Material-Graded Hexagonal (``rows``, ``1.2 -> 0.6 mm``)

Exports ``outputs/benchmark_results.csv``, 300 DPI comparison PNGs, zoomed
junction-pullback PNG, animated printhead GIF, and sample ``.gcode`` files,
and prints a Markdown summary table to stdout.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path

from lattice_planner import (
    GCodeConfig,
    apply_junction_pullback,
    apply_switching_lag,
    compute_metrics,
    compute_node_overlap_area,
    create_graded_hex_lattice,
    create_hexagonal_lattice,
    create_printhead_animation,
    create_reentrant_auxetic_lattice,
    export_gcode,
    plan_greedy_path,
    plan_naive_path,
    plan_optimized_path,
    plot_junction_pullback_comparison,
    plot_toolpath_comparison,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "outputs"

PRINT_SPEED = 600.0        # mm/min (10 mm/s)
TRAVEL_SPEED = 3000.0      # mm/min (50 mm/s)
SWITCH_PENALTY_S = 1.5     # s per material switch
PULLBACK_ALPHA = 1.0
L_SWITCH_MM = 2.0
SEED = 42


def _print_markdown_table(rows: list[dict[str, object]]) -> None:
    headers = [
        ("Lattice", "lattice", "<"),
        ("Strategy", "strategy", "<"),
        ("Print (mm)", "total_print_length_mm", ">"),
        ("Travel (mm)", "total_travel_length_mm", ">"),
        ("Ratio", "travel_ratio", ">"),
        ("Jumps", "num_travel_jumps", ">"),
        ("Switches", "num_material_switches", ">"),
        ("Est. Time (s)", "estimated_print_time_s", ">"),
        ("Overlap before pullback (mm²)", "overlap_before_pullback_mm2", ">"),
        ("Overlap after (mm²)", "node_overlap_area_mm2", ">"),
        ("Uncomp.", "uncompensable_short_struts", ">"),
    ]
    print("| " + " | ".join(h[0] for h in headers) + " |")
    sep = []
    for _, _, align in headers:
        sep.append(":---" if align == "<" else "---:")
    print("| " + " | ".join(sep) + " |")
    for row in rows:
        vals = []
        for _, key, _ in headers:
            v = row[key]
            if isinstance(v, float):
                if key in ("travel_ratio", "node_overlap_area_mm2", "overlap_before_pullback_mm2"):
                    vals.append(f"{v:.3f}")
                elif key == "estimated_print_time_s":
                    vals.append(f"{v:.1f}")
                else:
                    vals.append(f"{v:.2f}")
            else:
                vals.append(str(v))
        print("| " + " | ".join(vals) + " |")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gcode_cfg = GCodeConfig(
        print_speed=PRINT_SPEED,
        travel_speed=TRAVEL_SPEED,
        layer_height=0.4,
        nozzle_diameter=0.8,
        z_hop=0.5,
        z_hop_min_gap_mm=1.0,
    )

    benchmarks = [
        (
            "Hexagonal 4x4",
            "hex",
            create_hexagonal_lattice(
                4, 4, strut_length=5.0, assignment_mode="graded_rows", width=0.8
            ),
            "4x4 hexagonal lattice: greedy nearest-strut vs. continuous Eulerian trails",
        ),
        (
            "Reentrant Auxetic 4x4",
            "auxetic",
            create_reentrant_auxetic_lattice(
                4, 4, strut_length=5.0, angle_deg=60.0, assignment_mode="graded_rows", width=0.8
            ),
            "4x4 re-entrant auxetic lattice (60°): greedy nearest-strut vs. continuous Eulerian trails",
        ),
        (
            "Graded Hex 4x4",
            "graded_hex",
            create_graded_hex_lattice(
                4, 4, strut_length=5.0, outer_width=1.2, core_width=0.6, width_profile="rows"
            ),
            "4x4 thickness-graded hex (0.6–1.2 mm): greedy nearest-strut vs. continuous Eulerian trails",
        ),
    ]

    rows: list[dict[str, object]] = []

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        for label, slug, G, fig_title in benchmarks:
            planned = {
                "naive_random": plan_naive_path(G, seed=SEED),
                "greedy_nearest": plan_greedy_path(G),
                "material_grouped_eulerian": plan_optimized_path(
                    G, strategy="material_grouped_eulerian"
                ),
                "continuous_multimaterial": plan_optimized_path(
                    G, strategy="continuous_multimaterial"
                ),
            }
            pulled = {
                name: apply_junction_pullback(tp, alpha=PULLBACK_ALPHA)
                for name, tp in planned.items()
            }
            final = {
                name: apply_switching_lag(tp, lag_mm=L_SWITCH_MM, emit_warnings=False)
                for name, tp in pulled.items()
            }

            for strat_label, tp in final.items():
                metrics = compute_metrics(
                    tp,
                    print_speed=PRINT_SPEED,
                    travel_speed=TRAVEL_SPEED,
                    switch_penalty_s=SWITCH_PENALTY_S,
                )
                overlap_before, _, _ = compute_node_overlap_area(planned[strat_label])
                row: dict[str, object] = {
                    "lattice": label,
                    "strategy": strat_label,
                    "overlap_before_pullback_mm2": round(overlap_before, 4),
                    **metrics,
                }
                rows.append(row)

            greedy_tp = final["greedy_nearest"]
            cont_raw = planned["continuous_multimaterial"]
            cont_pb = pulled["continuous_multimaterial"]
            cont_tp = final["continuous_multimaterial"]
            grouped_tp = final["material_grouped_eulerian"]

            # Side-by-side comparison PNG for each lattice.
            plot_toolpath_comparison(
                greedy_tp,
                cont_tp,
                OUTPUT_DIR / f"comparison_{slug}.png",
                title=fig_title,
                naive_label="Greedy nearest strut",
                optimized_label="Continuous Eulerian trails",
                dpi=300,
            )

            # Extra deliverables for headline hexagonal & graded hex lattices.
            if slug == "hex":
                plot_junction_pullback_comparison(
                    cont_raw,
                    cont_pb,
                    OUTPUT_DIR / "junction_pullback.png",
                    dpi=300,
                )
                create_printhead_animation(
                    cont_tp,
                    OUTPUT_DIR / "printhead_hex.gif",
                    fps=18,
                    max_frames=120,
                    dpi=110,
                    title="4x4 hexagonal lattice, continuous Eulerian path",
                )
                export_gcode(
                    cont_tp,
                    OUTPUT_DIR / "hex_continuous.gcode",
                    config=gcode_cfg,
                )
            elif slug == "graded_hex":
                export_gcode(
                    grouped_tp,
                    OUTPUT_DIR / "graded_hex_grouped.gcode",
                    config=gcode_cfg,
                )

    csv_path = OUTPUT_DIR / "benchmark_results.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved benchmark CSV: {csv_path}\n")
    _print_markdown_table(rows)
    print(f"\nAll benchmark deliverables written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
