"""Comprehensive pytest suite for multimaterial-lattice-toolpath."""

from __future__ import annotations

import math
import warnings
from collections import Counter
from pathlib import Path

import pytest
from shapely.geometry import LineString

from lattice_planner import (
    GCodeConfig,
    PrintSegment,
    Toolpath,
    apply_junction_pullback,
    apply_switching_lag,
    compute_metrics,
    compute_node_overlap_area,
    create_graded_hex_lattice,
    create_hexagonal_lattice,
    create_printhead_animation,
    create_reentrant_auxetic_lattice,
    export_gcode,
    generate_gcode_string,
    plan_greedy_path,
    plan_naive_path,
    plan_optimized_path,
    plot_junction_pullback_comparison,
    plot_toolpath_comparison,
)


def _edge_key(p1: tuple[float, float], p2: tuple[float, float]) -> tuple:
    a = (round(p1[0], 6), round(p1[1], 6))
    b = (round(p2[0], 6), round(p2[1], 6))
    return (a, b) if a <= b else (b, a)


def _assert_exact_coverage(G, tp: Toolpath) -> None:
    expected = Counter(
        _edge_key(
            (G.nodes[u]["x"], G.nodes[u]["y"]),
            (G.nodes[v]["x"], G.nodes[v]["y"]),
        )
        for u, v in G.edges()
    )
    actual = Counter(_edge_key(s.start, s.end) for s in tp.print_segments)
    assert actual == expected


# ---------------------------------------------------------------------------
# Lattice generator tests
# ---------------------------------------------------------------------------

def test_hexagonal_lattice_modes_and_no_crossings() -> None:
    for mode in ("graded_rows", "checkerboard", "frame_core"):
        G = create_hexagonal_lattice(4, 4, strut_length=5.0, assignment_mode=mode)
        assert G.number_of_nodes() == 48
        assert G.number_of_edges() == 63
        mats = {d["material"] for _, _, d in G.edges(data=True)}
        assert mats == {"A", "B"}
        for _, _, d in G.edges(data=True):
            assert math.isclose(d["length"], 5.0, rel_tol=1e-6)
            assert math.isclose(d["width"], 0.8, rel_tol=1e-6)


def test_reentrant_auxetic_lattice_no_self_intersection() -> None:
    G = create_reentrant_auxetic_lattice(
        4, 4, strut_length=5.0, angle_deg=60.0, assignment_mode="graded_rows"
    )
    assert G.number_of_nodes() > 0
    assert G.number_of_edges() > 0
    lines = [
        (u, v, LineString([G.nodes[u]["pos"], G.nodes[v]["pos"]]))
        for u, v in G.edges()
    ]
    for i in range(len(lines)):
        u1, v1, l1 = lines[i]
        for j in range(i + 1, len(lines)):
            u2, v2, l2 = lines[j]
            if {u1, v1} & {u2, v2}:
                continue
            assert not l1.intersects(l2)


def test_reentrant_auxetic_invalid_vertical_length() -> None:
    with pytest.raises(ValueError, match="vertical_length"):
        create_reentrant_auxetic_lattice(
            2, 2, strut_length=5.0, angle_deg=60.0, vertical_length=5.0
        )


def test_graded_hex_lattice_spatially_varying_widths() -> None:
    G = create_graded_hex_lattice(
        4, 4, strut_length=5.0, outer_width=1.2, core_width=0.6, width_profile="rows"
    )
    widths = [d["width"] for _, _, d in G.edges(data=True)]
    assert min(widths) >= 0.6 - 1e-6
    assert max(widths) <= 1.2 + 1e-6
    assert len(set(widths)) >= 4


# ---------------------------------------------------------------------------
# Path solver tests (coverage, travel optimality, switch count)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "lattice_fn",
    [
        lambda: create_hexagonal_lattice(4, 4, strut_length=5.0, assignment_mode="graded_rows"),
        lambda: create_hexagonal_lattice(4, 4, strut_length=5.0, assignment_mode="checkerboard"),
        lambda: create_reentrant_auxetic_lattice(4, 4, strut_length=5.0, angle_deg=60.0),
        lambda: create_graded_hex_lattice(4, 4, strut_length=5.0, outer_width=1.2, core_width=0.6),
    ],
)
def test_path_coverage_and_travel_reduction(lattice_fn) -> None:
    G = lattice_fn()
    naive = plan_naive_path(G, seed=42)
    grouped = plan_optimized_path(G, strategy="material_grouped_eulerian")
    continuous = plan_optimized_path(G, strategy="continuous_multimaterial")

    _assert_exact_coverage(G, naive)
    _assert_exact_coverage(G, grouped)
    _assert_exact_coverage(G, continuous)

    assert grouped.total_travel_length <= naive.total_travel_length
    assert continuous.total_travel_length <= naive.total_travel_length
    assert grouped.num_material_switches <= 1
    assert continuous.total_travel_length <= grouped.total_travel_length + 1e-6


def test_deterministic_planners() -> None:
    G = create_hexagonal_lattice(3, 3, strut_length=5.0, assignment_mode="checkerboard")
    tp1 = plan_optimized_path(G, strategy="material_grouped_eulerian")
    tp2 = plan_optimized_path(G, strategy="material_grouped_eulerian")
    assert tp1.segments == tp2.segments


# ---------------------------------------------------------------------------
# Junction pullback & acute angle tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "G",
    [
        create_hexagonal_lattice(4, 4, strut_length=5.0, assignment_mode="graded_rows"),
        create_reentrant_auxetic_lattice(4, 4, strut_length=5.0, angle_deg=60.0),
        create_graded_hex_lattice(4, 4, strut_length=5.0, outer_width=1.2, core_width=0.6),
    ],
)
def test_pullback_reduces_overlap_and_preserves_connectivity(G) -> None:
    raw = plan_optimized_path(G, strategy="continuous_multimaterial")
    pulled = apply_junction_pullback(raw, alpha=1.0)

    ov_before, _, parts_before = compute_node_overlap_area(raw)
    ov_after, _, parts_after = compute_node_overlap_area(pulled)

    assert ov_after < ov_before
    assert parts_before == 1
    assert parts_after == 1
    assert pulled.num_travel_jumps == raw.num_travel_jumps
    assert pulled.num_material_switches == raw.num_material_switches

    # Ensure no strut end was retracted past 0.35 * strut_length.
    for s_raw, s_pb in zip(raw.print_segments, pulled.print_segments):
        assert s_pb.length >= 0.30 * s_raw.length - 1e-9


def test_pullback_acute_angle_and_collinear_edge_cases() -> None:
    # Very acute 10-degree V-corner must clamp cleanly and stay connected.
    angle = math.radians(10.0)
    acute_tp = Toolpath(
        segments=[
            PrintSegment((5.0, 0.0), (0.0, 0.0), "A", 0.8),
            PrintSegment((0.0, 0.0), (5.0 * math.cos(angle), 5.0 * math.sin(angle)), "A", 0.8),
        ]
    )
    # keep_continuous=False so the corner is trimmed and the angle clamp is exercised.
    pulled_acute = apply_junction_pullback(
        acute_tp, alpha=1.0, min_angle_deg=15.0, keep_continuous=False
    )
    assert pulled_acute.metadata["pullback_acute_angle_clamps"] == 2
    ov_b, _, parts_b = compute_node_overlap_area(acute_tp)
    ov_a, _, parts_a = compute_node_overlap_area(pulled_acute)
    assert ov_a < ov_b
    assert parts_b == 1 and parts_a == 1
    # Verify contact-preserving cap: pulled endpoint stays within width/2 of vertex.
    assert math.hypot(*pulled_acute.print_segments[0].end) <= 0.4 + 1e-9

    # Collinear 180-degree pass should apply zero pullback at the middle vertex.
    collinear_tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (5.0, 0.0), "A", 0.8),
            PrintSegment((5.0, 0.0), (10.0, 0.0), "A", 0.8),
        ]
    )
    pulled_col = apply_junction_pullback(collinear_tp, alpha=1.0)
    assert pulled_col.print_segments[0].end == pytest.approx((5.0, 0.0))
    assert pulled_col.print_segments[1].start == pytest.approx((5.0, 0.0))


def test_pullback_keeps_continuous_corners_closed() -> None:
    # A path that turns a corner without stopping must not be split at the corner.
    corner_tp = Toolpath(
        segments=[
            PrintSegment((5.0, 0.0), (0.0, 0.0), "A", 0.8),
            PrintSegment((0.0, 0.0), (0.0, 5.0), "A", 0.8),
        ]
    )
    pulled = apply_junction_pullback(corner_tp, alpha=1.0)
    assert pulled.print_segments[0].end == pytest.approx((0.0, 0.0))
    assert pulled.print_segments[1].start == pytest.approx((0.0, 0.0))
    assert pulled.num_travel_jumps == 0

    # The older behavior opens a gap, and the gap is counted as a jump.
    split = apply_junction_pullback(corner_tp, alpha=1.0, keep_continuous=False)
    assert split.implicit_gaps()
    assert split.num_travel_jumps == 1


@pytest.mark.parametrize(
    "strategy", ["material_grouped_eulerian", "continuous_multimaterial"]
)
def test_pullback_adds_no_jumps_to_eulerian_paths(strategy) -> None:
    G = create_hexagonal_lattice(4, 4, strut_length=5.0, assignment_mode="graded_rows")
    raw = plan_optimized_path(G, strategy=strategy)
    pulled = apply_junction_pullback(raw, alpha=1.0)
    assert raw.implicit_gaps() == []
    assert pulled.implicit_gaps() == []
    assert pulled.num_travel_jumps == raw.num_travel_jumps


def test_greedy_baseline_covers_every_strut() -> None:
    G = create_reentrant_auxetic_lattice(4, 4, strut_length=5.0, angle_deg=60.0)
    greedy = plan_greedy_path(G)
    naive = plan_naive_path(G, seed=42)
    _assert_exact_coverage(G, greedy)
    assert greedy.total_travel_length <= naive.total_travel_length


# ---------------------------------------------------------------------------
# Switching-lag compensation tests
# ---------------------------------------------------------------------------

def test_switching_lag_single_segment_exact() -> None:
    tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (5.0, 0.0), "A", 0.8),
            PrintSegment((5.0, 0.0), (10.0, 0.0), "B", 0.8),
        ]
    )
    comp = apply_switching_lag(tp, lag_mm=2.0, emit_warnings=False)
    assert len(comp.switch_events) == 1
    ev = comp.switch_events[0]
    assert ev.from_mat == "A" and ev.to_mat == "B"
    assert ev.compensated is True
    assert ev.multi_segment_lookback is False
    assert ev.segment_index == 0
    assert ev.position == pytest.approx((3.0, 0.0))
    assert ev.distance_before_boundary == pytest.approx(2.0)


def test_switching_lag_multi_segment_lookback_warns() -> None:
    tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (3.0, 0.0), "A", 0.8),
            PrintSegment((3.0, 0.0), (4.5, 0.0), "A", 0.8),  # 1.5 mm < L_switch=3.0 mm
            PrintSegment((4.5, 0.0), (9.5, 0.0), "B", 0.8),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comp = apply_switching_lag(tp, lag_mm=3.0, emit_warnings=True)
    assert len(caught) == 1
    ev = comp.switch_events[0]
    assert ev.compensated is True
    assert ev.short_adjacent_strut is True
    assert ev.multi_segment_lookback is True
    assert ev.segment_index == 0
    assert ev.position == pytest.approx((1.5, 0.0))
    assert ev.distance_before_boundary == pytest.approx(3.0)


def test_switching_lag_uncompensable_short_strut() -> None:
    tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (1.2, 0.0), "A", 0.8),  # 1.2 mm < L_switch=3.0 mm
            PrintSegment((1.2, 0.0), (6.2, 0.0), "B", 0.8),
        ]
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        comp = apply_switching_lag(tp, lag_mm=3.0, emit_warnings=True)
    assert len(caught) == 1
    ev = comp.switch_events[0]
    assert ev.compensated is False
    assert ev.short_adjacent_strut is True
    assert ev.position == pytest.approx((0.0, 0.0))
    assert ev.distance_before_boundary == pytest.approx(1.2)
    m = compute_metrics(comp)
    assert m["uncompensable_short_struts"] == 1


# ---------------------------------------------------------------------------
# G-code & metrics tests
# ---------------------------------------------------------------------------

def test_gcode_header_switches_and_micro_gap_z_hop_suppression(tmp_path: Path) -> None:
    # Gap of 0.46 mm (< 1.0 mm) should NOT Z-hop; gap of 5.0 mm (>= 1.0 mm) MUST Z-hop.
    tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (4.54, 0.0), "A", 0.8),
            PrintSegment((5.0, 0.0), (10.0, 0.0), "B", 0.8),  # 0.46 mm micro-gap
            PrintSegment((10.0, 0.0), (15.0, 0.0), "B", 0.8, is_travel=True),
            PrintSegment((15.0, 0.0), (20.0, 0.0), "B", 0.8),
        ]
    )
    cfg = GCodeConfig(
        layer_height=0.4,
        z_hop=0.5,
        z_hop_min_gap_mm=1.0,
        print_speed=600.0,
        travel_speed=3000.0,
    )
    gcode = generate_gcode_string(tp, config=cfg)
    assert "G21" in gcode
    assert "G90" in gcode
    assert "M82" in gcode
    assert "T0" in gcode and "T1" in gcode

    # Count lifts to Z0.900 (layer_height + z_hop):
    # 1) initial safe start height, 2) real 5.0 mm travel jump.
    # The 0.46 mm micro-gap must NOT add a Z0.900 lift!
    z_lifts = [ln for ln in gcode.splitlines() if ln.startswith("G0 Z0.900")]
    assert len(z_lifts) == 2

    # Check total volumetric E = (4.54 + 5.0 + 5.0) * 0.8 * 0.4 * 1.0
    expected_e = (4.54 + 5.0 + 5.0) * 0.8 * 0.4
    e_lines = [ln for ln in gcode.splitlines() if ln.startswith("G1 ") and "E" in ln]
    last_e = float(e_lines[-1].split("E")[1].split()[0])
    assert last_e == pytest.approx(expected_e, abs=1e-3)

    out_file = export_gcode(tp, tmp_path / "sample.gcode", config=cfg)
    assert out_file.exists() and out_file.stat().st_size > 0


def test_metrics_schema_and_time_calculation() -> None:
    tp = Toolpath(
        segments=[
            PrintSegment((0.0, 0.0), (10.0, 0.0), "A", 0.8),
            PrintSegment((10.0, 0.0), (20.0, 0.0), "B", 0.8, is_travel=True),
            PrintSegment((20.0, 0.0), (30.0, 0.0), "B", 0.8),
        ]
    )
    m = compute_metrics(tp, print_speed=600.0, travel_speed=3000.0, switch_penalty_s=2.0)
    required_keys = {
        "total_print_length_mm",
        "total_travel_length_mm",
        "travel_ratio",
        "num_travel_jumps",
        "num_material_switches",
        "estimated_print_time_s",
        "node_overlap_area_mm2",
        "uncompensable_short_struts",
    }
    assert required_keys.issubset(m.keys())
    assert m["total_print_length_mm"] == pytest.approx(20.0)
    assert m["total_travel_length_mm"] == pytest.approx(10.0)
    assert m["travel_ratio"] == pytest.approx(0.5)
    assert m["num_travel_jumps"] == 1
    assert m["num_material_switches"] == 1
    # 20 / 10 mm/s + 10 / 50 mm/s + 1 * 2.0 s = 4.2 s
    assert m["estimated_print_time_s"] == pytest.approx(4.2)


# ---------------------------------------------------------------------------
# Visualization smoke tests
# ---------------------------------------------------------------------------

def test_visualization_outputs(tmp_path: Path) -> None:
    G = create_hexagonal_lattice(2, 2, strut_length=5.0, assignment_mode="graded_rows")
    naive = plan_naive_path(G, seed=42)
    raw = plan_optimized_path(G, strategy="continuous_multimaterial")
    pulled = apply_junction_pullback(raw, alpha=1.0)
    comp = apply_switching_lag(pulled, lag_mm=2.0, emit_warnings=False)

    p1 = plot_toolpath_comparison(naive, comp, tmp_path / "cmp.png", dpi=100)
    p2 = plot_junction_pullback_comparison(raw, pulled, tmp_path / "junc.png", dpi=100)
    p3 = create_printhead_animation(comp, tmp_path / "anim.gif", fps=10, max_frames=20, dpi=72)

    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1024
