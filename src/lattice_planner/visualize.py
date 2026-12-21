"""Publication-grade static plots and animated printhead GIFs."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon as MplPolygon
from shapely.geometry import box
from shapely.ops import unary_union

from lattice_planner.metrics import compute_node_overlap_area, strut_polygons
from lattice_planner.offset_engine import SwitchEvent
from lattice_planner.path_solver import Point2D, PrintSegment, Toolpath

COLOR_MAT_A = "#1B365D"      # Navy
COLOR_MAT_B = "#E86F3A"      # Coral / orange
COLOR_TRAVEL = "#7A869A"     # Dashed gray
COLOR_SWITCH = "#FFD166"     # Gold star marker
COLOR_OVERLAP = "#D62828"    # Crimson excess overlap highlight


def _mat_color(mat: str) -> str:
    return COLOR_MAT_A if mat == "A" else COLOR_MAT_B


def _toolpath_bounds(toolpath: Toolpath, pad: float = 2.0) -> tuple[float, float, float, float]:
    xs: list[float] = []
    ys: list[float] = []
    for s in toolpath.segments:
        xs.extend([s.start[0], s.end[0]])
        ys.extend([s.start[1], s.end[1]])
    if not xs:
        return (-1.0, 1.0, -1.0, 1.0)
    return (min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad)


def _merge_bounds(
    b1: tuple[float, float, float, float],
    b2: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    return (min(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), max(b1[3], b2[3]))


def _draw_toolpath_on_ax(
    ax: plt.Axes,
    toolpath: Toolpath,
    *,
    show_switch_events: bool = True,
    line_scale: float = 2.4,
    travel_alpha: float = 0.55,
) -> None:
    """Render print segments, travel jumps, and switch stars onto ``ax``."""
    for seg in toolpath.segments:
        if seg.is_travel:
            ax.plot(
                [seg.start[0], seg.end[0]],
                [seg.start[1], seg.end[1]],
                linestyle="--",
                color=COLOR_TRAVEL,
                linewidth=0.75,
                alpha=travel_alpha,
                zorder=1,
            )

    for seg in toolpath.segments:
        if seg.is_travel:
            continue
        ax.plot(
            [seg.start[0], seg.end[0]],
            [seg.start[1], seg.end[1]],
            color=_mat_color(seg.material),
            linewidth=max(1.2, seg.width * line_scale),
            solid_capstyle="round",
            zorder=3,
        )

    if show_switch_events:
        if toolpath.switch_events:
            pts = [ev.position for ev in toolpath.switch_events if isinstance(ev, SwitchEvent)]
        else:
            pts = []
            prev_mat: str | None = None
            for seg in toolpath.segments:
                if seg.is_travel:
                    continue
                if prev_mat is not None and seg.material != prev_mat:
                    pts.append(seg.start)
                prev_mat = seg.material
        if pts:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.scatter(
                xs,
                ys,
                marker="*",
                s=115,
                facecolor=COLOR_SWITCH,
                edgecolor="#1A1A1A",
                linewidth=0.7,
                zorder=6,
            )


def _format_panel_stats(tp: Toolpath) -> str:
    ratio = (
        tp.total_travel_length / tp.total_print_length
        if tp.total_print_length > 0
        else 0.0
    )
    return (
        f"Print: {tp.total_print_length:.1f} mm  |  "
        f"Travel: {tp.total_travel_length:.1f} mm (ratio {ratio:.2f})\n"
        f"Jumps: {tp.num_travel_jumps}  |  Switches: {tp.num_material_switches}"
    )


def _style_clean_ax(ax: plt.Axes, bounds: tuple[float, float, float, float]) -> None:
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("X (mm)", fontsize=9)
    ax.set_ylabel("Y (mm)", fontsize=9)
    ax.grid(True, linestyle=":", linewidth=0.5, color="#D0D7DE", alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=8)


def plot_toolpath_comparison(
    naive_tp: Toolpath,
    optimized_tp: Toolpath,
    output_path: str | Path,
    *,
    title: str | None = None,
    naive_label: str = "Naive Baseline",
    optimized_label: str | None = None,
    dpi: int = 300,
) -> Path:
    """Save a 300 DPI side-by-side Naive vs. Optimized toolpath PNG.

    Color-codes Material A (navy), Material B (coral/orange), travel jumps
    (dashed gray), and material switch events (gold star markers).
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    bounds = _merge_bounds(_toolpath_bounds(naive_tp), _toolpath_bounds(optimized_tp))
    opt_title = optimized_label or (
        f"Optimized ({optimized_tp.strategy.replace('_', ' ').title()})"
        if optimized_tp.strategy
        else "Optimized Toolpath"
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 5.4), dpi=dpi)
    fig.patch.set_facecolor("white")

    _draw_toolpath_on_ax(ax1, naive_tp, show_switch_events=True, travel_alpha=0.40)
    _style_clean_ax(ax1, bounds)
    ax1.set_title(naive_label, fontsize=11, fontweight="bold", pad=28)
    ax1.text(
        0.5,
        1.015,
        _format_panel_stats(naive_tp),
        transform=ax1.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#334155",
    )

    _draw_toolpath_on_ax(ax2, optimized_tp, show_switch_events=True, travel_alpha=0.75)
    _style_clean_ax(ax2, bounds)
    ax2.set_title(opt_title, fontsize=11, fontweight="bold", pad=28)
    ax2.text(
        0.5,
        1.015,
        _format_panel_stats(optimized_tp),
        transform=ax2.transAxes,
        ha="center",
        va="bottom",
        fontsize=7.8,
        color="#334155",
    )

    legend_handles = [
        Line2D([0], [0], color=COLOR_MAT_A, lw=3.0, solid_capstyle="round", label="Material A"),
        Line2D([0], [0], color=COLOR_MAT_B, lw=3.0, solid_capstyle="round", label="Material B"),
        Line2D([0], [0], color=COLOR_TRAVEL, lw=1.1, ls="--", label="Travel Move"),
        Line2D(
            [0],
            [0],
            marker="*",
            color="none",
            markerfacecolor=COLOR_SWITCH,
            markeredgecolor="#1A1A1A",
            markersize=11,
            label="Switch Event",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.01),
    )

    if title:
        fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.14, wspace=0.18)
    else:
        fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.14, wspace=0.18)

    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def _select_focus_node(toolpath: Toolpath) -> Point2D:
    """Pick the highest-degree node closest to the lattice centroid."""
    deg_map: dict[tuple[float, float], int] = defaultdict(int)
    pos_map: dict[tuple[float, float], Point2D] = {}
    xs: list[float] = []
    ys: list[float] = []
    for seg in toolpath.segments:
        if seg.is_travel:
            continue
        for p in (seg.start, seg.end):
            k = (round(p[0], 4), round(p[1], 4))
            deg_map[k] += 1
            pos_map[k] = p
            xs.append(p[0])
            ys.append(p[1])
    if not deg_map:
        return (0.0, 0.0)
    cx = float(np.mean(xs))
    cy = float(np.mean(ys))
    best_key = max(
        deg_map.keys(),
        key=lambda k: (deg_map[k], -math.hypot(pos_map[k][0] - cx, pos_map[k][1] - cy)),
    )
    return pos_map[best_key]


def _plot_shapely_geom(
    ax: plt.Axes,
    geom: Any,
    *,
    facecolor: str,
    edgecolor: str = "none",
    alpha: float = 0.5,
    linewidth: float = 0.8,
    zorder: int = 2,
) -> None:
    if geom.is_empty:
        return
    if geom.geom_type == "Polygon":
        polys = [geom]
    elif hasattr(geom, "geoms"):
        polys = [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty]
    else:
        return
    for poly in polys:
        coords = np.asarray(poly.exterior.coords)
        patch = MplPolygon(
            coords,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            alpha=alpha,
            linewidth=linewidth,
            zorder=zorder,
        )
        ax.add_patch(patch)


def _compute_overlap_region(polys: list[Any], clip_box: Any) -> tuple[Any, float]:
    """Return clipped union of pairwise polygon intersections and its area."""
    clipped = [p.intersection(clip_box) for p in polys if p.intersects(clip_box)]
    pairwise_overlaps = []
    for i in range(len(clipped)):
        for j in range(i + 1, len(clipped)):
            if clipped[i].intersects(clipped[j]):
                inter = clipped[i].intersection(clipped[j])
                if not inter.is_empty and inter.area > 1e-8:
                    pairwise_overlaps.append(inter)
    overlap_geom = unary_union(pairwise_overlaps) if pairwise_overlaps else box(0, 0, 0, 0)
    local_sum = sum(p.area for p in clipped)
    local_union = unary_union(clipped).area if clipped else 0.0
    local_overlap_area = max(0.0, float(local_sum - local_union))
    return overlap_geom, local_overlap_area


def plot_junction_pullback_comparison(
    tp_before: Toolpath,
    tp_after: Toolpath,
    output_path: str | Path,
    *,
    focus_node: Point2D | None = None,
    window_radius: float = 2.6,
    dpi: int = 300,
    title: str | None = None,
) -> Path:
    """Save a zoomed 2-panel junction PNG comparing buffered struts before/after pullback.

    Highlights excess overlap regions in crimson and annotates both total
    lattice overlap area and local zoomed-window overlap area.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    center = focus_node if focus_node is not None else _select_focus_node(tp_before)
    cx, cy = center
    xlim = (cx - window_radius, cx + window_radius)
    ylim = (cy - window_radius, cy + window_radius)
    clip = box(xlim[0], ylim[0], xlim[1], ylim[1])

    global_ov_before, _, comp_before = compute_node_overlap_area(tp_before)
    global_ov_after, _, comp_after = compute_node_overlap_area(tp_after)
    red_pct = (
        100.0 * (1.0 - global_ov_after / global_ov_before)
        if global_ov_before > 0
        else 0.0
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 5.0), dpi=dpi)
    fig.patch.set_facecolor("white")

    panels = [
        (ax1, tp_before, "Before Pullback", global_ov_before, comp_before),
        (ax2, tp_after, "After Pullback", global_ov_after, comp_after),
    ]

    for ax, tp, label, g_ov, n_comp in panels:
        polys = strut_polygons(tp, quad_segs=24)
        print_segs = [s for s in tp.segments if not s.is_travel]
        for poly, seg in zip(polys, print_segs):
            if not poly.intersects(clip):
                continue
            col = _mat_color(seg.material)
            _plot_shapely_geom(ax, poly, facecolor=col, edgecolor=col, alpha=0.38, linewidth=1.0, zorder=2)
            ax.plot(
                [seg.start[0], seg.end[0]],
                [seg.start[1], seg.end[1]],
                color="#0F172A",
                linestyle="--",
                linewidth=0.8,
                alpha=0.75,
                zorder=4,
            )
            ax.scatter(
                [seg.start[0], seg.end[0]],
                [seg.start[1], seg.end[1]],
                color="#0F172A",
                s=14,
                zorder=5,
            )

        ov_geom, local_ov = _compute_overlap_region(polys, clip)
        _plot_shapely_geom(
            ax,
            ov_geom,
            facecolor=COLOR_OVERLAP,
            edgecolor="#7F1D1D",
            alpha=0.60,
            linewidth=0.8,
            zorder=3,
        )

        # Mark true theoretical junction center.
        ax.scatter([cx], [cy], marker="+", color="#111827", s=85, linewidth=1.3, zorder=6)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X (mm)", fontsize=9)
        ax.set_ylabel("Y (mm)", fontsize=9)
        ax.grid(True, linestyle=":", linewidth=0.5, color="#CBD5E1", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_title(label, fontsize=11, fontweight="bold", pad=8)

        note = (
            f"Local overlap: {local_ov:.3f} mm²\n"
            f"Total overlap: {g_ov:.2f} mm²\n"
            f"Union parts: {n_comp}"
        )
        ax.text(
            0.03,
            0.97,
            note,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#CBD5E1", "alpha": 0.92},
            zorder=7,
        )

    legend_handles = [
        Patch(facecolor=COLOR_MAT_A, alpha=0.45, edgecolor=COLOR_MAT_A, label="Material A Bead"),
        Patch(facecolor=COLOR_MAT_B, alpha=0.45, edgecolor=COLOR_MAT_B, label="Material B Bead"),
        Patch(facecolor=COLOR_OVERLAP, alpha=0.65, edgecolor="#7F1D1D", label="Excess Overlap"),
        Line2D([0], [0], color="#0F172A", ls="--", lw=1.0, label="Centerline Path"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=8.3,
        bbox_to_anchor=(0.5, 0.01),
    )

    sup = title or f"Junction Pullback Over-Extrusion Reduction (−{red_pct:.1f}% Total Overlap)"
    fig.suptitle(sup, fontsize=12.5, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.84, bottom=0.16, wspace=0.22)
    fig.savefig(out, dpi=dpi, facecolor="white")
    plt.close(fig)
    return out


def _sample_motion_points(
    toolpath: Toolpath,
    max_frames: int,
) -> list[tuple[float, int, float]]:
    """Build cumulative arc-length frames ``(s_dist, seg_idx, frac_in_seg)``."""
    segs = toolpath.segments
    if not segs:
        return []

    lengths = [s.length for s in segs]
    cum = np.cumsum([0.0] + lengths)
    total = float(cum[-1])
    if total <= 1e-9:
        return [(0.0, 0, 1.0)]

    n_frames = max(12, min(max_frames, len(segs) * 3))
    targets = np.linspace(0.0, total, n_frames)
    frames: list[tuple[float, int, float]] = []
    seg_idx = 0
    for s_val in targets:
        while seg_idx < len(segs) - 1 and cum[seg_idx + 1] < s_val - 1e-9:
            seg_idx += 1
        seg_len = lengths[seg_idx]
        frac = 1.0 if seg_len <= 1e-9 else float((s_val - cum[seg_idx]) / seg_len)
        frac = max(0.0, min(1.0, frac))
        frames.append((float(s_val), seg_idx, frac))
    return frames


def create_printhead_animation(
    toolpath: Toolpath,
    output_path: str | Path,
    *,
    fps: int = 18,
    max_frames: int = 120,
    dpi: int = 110,
    title: str | None = None,
    show_switch_events: bool = True,
) -> Path:
    """Render an animated GIF showing the printhead tracing ``toolpath``.

    Uses ``imageio`` to encode in-memory Agg canvas frames directly into a
    looping GIF with zero temporary image files.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    segs = toolpath.segments
    frames_spec = _sample_motion_points(toolpath, max_frames=max_frames)
    bounds = _toolpath_bounds(toolpath, pad=2.5)
    total_len = sum(s.length for s in segs)

    switch_by_seg: dict[int, list[SwitchEvent]] = defaultdict(list)
    if show_switch_events:
        for ev in toolpath.switch_events:
            if isinstance(ev, SwitchEvent) and 0 <= ev.segment_index < len(segs):
                switch_by_seg[ev.segment_index].append(ev)

    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=dpi)
    fig.patch.set_facecolor("white")
    rendered_frames: list[np.ndarray] = []

    def _render_frame(s_val: float, cur_idx: int, frac: float) -> np.ndarray:
        ax.clear()
        _style_clean_ax(ax, bounds)

        # Faint background ghost of full lattice geometry.
        for seg in segs:
            if not seg.is_travel:
                ax.plot(
                    [seg.start[0], seg.end[0]],
                    [seg.start[1], seg.end[1]],
                    color="#E2E8F0",
                    linewidth=max(1.2, seg.width * 2.2),
                    solid_capstyle="round",
                    zorder=1,
                )

        # Completed segments.
        for i in range(cur_idx):
            seg = segs[i]
            if seg.is_travel:
                ax.plot(
                    [seg.start[0], seg.end[0]],
                    [seg.start[1], seg.end[1]],
                    color=COLOR_TRAVEL,
                    linestyle="--",
                    linewidth=0.9,
                    alpha=0.65,
                    zorder=2,
                )
            else:
                ax.plot(
                    [seg.start[0], seg.end[0]],
                    [seg.start[1], seg.end[1]],
                    color=_mat_color(seg.material),
                    linewidth=max(1.6, seg.width * 2.8),
                    solid_capstyle="round",
                    zorder=3,
                )

        # Active partially drawn segment.
        cur_seg = segs[cur_idx]
        px = cur_seg.start[0] + frac * (cur_seg.end[0] - cur_seg.start[0])
        py = cur_seg.start[1] + frac * (cur_seg.end[1] - cur_seg.start[1])
        if cur_seg.is_travel:
            ax.plot(
                [cur_seg.start[0], px],
                [cur_seg.start[1], py],
                color=COLOR_TRAVEL,
                linestyle="--",
                linewidth=1.1,
                alpha=0.85,
                zorder=2,
            )
            head_color = "#64748B"
            state_txt = "TRAVEL"
        else:
            ax.plot(
                [cur_seg.start[0], px],
                [cur_seg.start[1], py],
                color=_mat_color(cur_seg.material),
                linewidth=max(1.8, cur_seg.width * 3.0),
                solid_capstyle="round",
                zorder=4,
            )
            head_color = _mat_color(cur_seg.material)
            state_txt = f"PRINT Mat {cur_seg.material}"

        # Show SwitchEvents already passed up to current frame.
        if show_switch_events:
            passed_pts: list[Point2D] = []
            for seg_i, evs in switch_by_seg.items():
                if seg_i < cur_idx:
                    passed_pts.extend(ev.position for ev in evs)
                elif seg_i == cur_idx:
                    seg_len = max(cur_seg.length, 1e-9)
                    for ev in evs:
                        ev_dist = math.hypot(
                            ev.position[0] - cur_seg.start[0],
                            ev.position[1] - cur_seg.start[1],
                        )
                        if ev_dist <= frac * seg_len + 1e-6:
                            passed_pts.append(ev.position)
            if passed_pts:
                ax.scatter(
                    [p[0] for p in passed_pts],
                    [p[1] for p in passed_pts],
                    marker="*",
                    s=120,
                    facecolor=COLOR_SWITCH,
                    edgecolor="#1A1A1A",
                    linewidth=0.7,
                    zorder=6,
                )

        # Printhead nozzle marker.
        ax.scatter(
            [px],
            [py],
            s=190,
            facecolor="none",
            edgecolor=head_color,
            linewidth=2.0,
            alpha=0.65,
            zorder=7,
        )
        ax.scatter(
            [px],
            [py],
            s=52,
            facecolor=head_color,
            edgecolor="white",
            linewidth=1.1,
            zorder=8,
        )

        pct = 100.0 * (s_val / total_len) if total_len > 0 else 100.0
        header = title or "Optimized Multimaterial DIW Print Simulation"
        ax.set_title(
            f"{header}\n{state_txt}  |  Progress: {pct:5.1f}%",
            fontsize=10.2,
            fontweight="bold",
            pad=8,
        )

        fig.subplots_adjust(left=0.11, right=0.96, top=0.86, bottom=0.10)
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        return rgba[:, :, :3].copy()

    for s_val, seg_idx, frac in frames_spec:
        rendered_frames.append(_render_frame(s_val, seg_idx, frac))

    # Hold final frame briefly (~0.8 s) so loop pause reads clearly.
    if rendered_frames:
        hold_count = max(1, int(0.8 * fps))
        rendered_frames.extend([rendered_frames[-1]] * hold_count)

    plt.close(fig)
    duration_ms = 1000.0 / max(fps, 1)
    imageio.mimsave(out, rendered_frames, duration=duration_ms, loop=0)
    return out
