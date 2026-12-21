"""Plan and export G-code for a thickness- and material-graded hexagonal lattice.

Strut width and material change by row: thick material A struts in the outer
rows and thin material B struts in the core. The row-wise grading follows the
idea of my graded-lattice-fea project, but this lattice is generated here and
is not imported from those Abaqus models.
"""

from __future__ import annotations

import warnings
from pathlib import Path

from lattice_planner import (
    GCodeConfig,
    apply_junction_pullback,
    apply_switching_lag,
    compute_metrics,
    create_graded_hex_lattice,
    export_gcode,
    plan_optimized_path,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_GCODE = REPO_ROOT / "outputs" / "graded_hex_grouped.gcode"


def main() -> None:
    G = create_graded_hex_lattice(
        nx=4,
        ny=4,
        strut_length=5.0,
        outer_width=1.2,
        core_width=0.6,
        width_profile="rows",
    )

    widths = sorted({d["width"] for _, _, d in G.edges(data=True)})
    raw_tp = plan_optimized_path(G, strategy="material_grouped_eulerian")
    pulled_tp = apply_junction_pullback(raw_tp, alpha=1.0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        final_tp = apply_switching_lag(pulled_tp, lag_mm=2.0, emit_warnings=False)

    raw_metrics = compute_metrics(raw_tp)
    final_metrics = compute_metrics(final_tp)

    cfg = GCodeConfig(
        print_speed=600.0,
        travel_speed=3000.0,
        layer_height=0.4,
        nozzle_diameter=0.8,
        z_hop=0.5,
        z_hop_min_gap_mm=1.0,
    )
    out_path = export_gcode(final_tp, OUTPUT_GCODE, config=cfg)

    overlap_red = 100.0 * (
        1.0 - final_metrics["node_overlap_area_mm2"] / raw_metrics["node_overlap_area_mm2"]
    )
    print("=== Thickness- & Material-Graded Hexagonal Lattice Demo ===")
    print(f"Nodes / Struts       : {G.number_of_nodes()} / {G.number_of_edges()}")
    print(f"Width grading range  : {widths[0]:.2f}–{widths[-1]:.2f} mm ({len(widths)} discrete levels)")
    print(f"Strategy             : {final_tp.strategy} (material order: {final_tp.metadata.get('material_order')})")
    print(f"Total print length   : {final_metrics['total_print_length_mm']:.2f} mm")
    print(f"Total travel length  : {final_metrics['total_travel_length_mm']:.2f} mm (ratio {final_metrics['travel_ratio']:.3f})")
    print(f"Travel jumps         : {final_metrics['num_travel_jumps']}")
    print(f"Material switches    : {final_metrics['num_material_switches']}")
    print(f"Node overlap area    : {raw_metrics['node_overlap_area_mm2']:.3f} -> {final_metrics['node_overlap_area_mm2']:.3f} mm^2 (-{overlap_red:.1f}%)")
    print(f"Connected components : {final_metrics['num_connected_components']}")
    print(f"Estimated print time : {final_metrics['estimated_print_time_s']:.1f} s")
    print(f"Exported G-code      : {out_path}")


if __name__ == "__main__":
    main()
