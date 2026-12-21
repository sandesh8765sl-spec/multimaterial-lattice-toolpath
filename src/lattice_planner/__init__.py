"""Multimaterial lattice toolpath planning for Direct Ink Writing (DIW)."""

from lattice_planner.gcode import GCodeConfig, export_gcode, generate_gcode_string
from lattice_planner.lattice import (
    create_graded_hex_lattice,
    create_hexagonal_lattice,
    create_reentrant_auxetic_lattice,
)
from lattice_planner.metrics import compute_metrics, compute_node_overlap_area
from lattice_planner.compensation import (
    SwitchEvent,
    apply_junction_pullback,
    apply_switching_lag,
)
from lattice_planner.path_solver import (
    PrintSegment,
    Toolpath,
    plan_greedy_path,
    plan_naive_path,
    plan_optimized_path,
)
from lattice_planner.visualize import (
    create_printhead_animation,
    plot_junction_pullback_comparison,
    plot_toolpath_comparison,
)

__version__ = "0.1.0"

__all__ = [
    "GCodeConfig",
    "PrintSegment",
    "SwitchEvent",
    "Toolpath",
    "apply_junction_pullback",
    "apply_switching_lag",
    "compute_metrics",
    "compute_node_overlap_area",
    "create_graded_hex_lattice",
    "create_hexagonal_lattice",
    "create_printhead_animation",
    "create_reentrant_auxetic_lattice",
    "export_gcode",
    "generate_gcode_string",
    "plan_greedy_path",
    "plan_naive_path",
    "plan_optimized_path",
    "plot_junction_pullback_comparison",
    "plot_toolpath_comparison",
]
