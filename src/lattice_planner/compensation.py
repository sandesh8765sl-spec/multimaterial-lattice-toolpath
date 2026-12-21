"""Junction pullback and switching-lag compensation for DIW lattice toolpaths.

Implements two fabrication-aware geometric/process compensations:

1. **Junction pullback** (:func:`apply_junction_pullback`): analytically trims
   strut endpoints inward at multi-strut intersections to mitigate
   over-extrusion while keeping incident struts in physical contact.
2. **Upstream switching-lag compensation** (:func:`apply_switching_lag`):
   walks backward along continuous multimaterial paths by dead-volume lag
   ``L_switch`` and inserts :class:`SwitchEvent` valve-switch markers, with
   explicit multi-segment lookback and short-strut warnings.
"""

from __future__ import annotations

import logging
import math
import warnings
from collections import defaultdict
from dataclasses import dataclass

from lattice_planner.path_solver import Point2D, PrintSegment, Toolpath

logger = logging.getLogger(__name__)

_POS_PRECISION = 6
_POS_TOL = 1e-6


def _dist(p1: Point2D, p2: Point2D) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _point_key(p: Point2D, precision: int = _POS_PRECISION) -> tuple[float, float]:
    return (round(float(p[0]), precision), round(float(p[1]), precision))


def _edge_key(p1: Point2D, p2: Point2D) -> tuple[tuple[float, float], tuple[float, float]]:
    k1, k2 = _point_key(p1), _point_key(p2)
    return (k1, k2) if k1 <= k2 else (k2, k1)


def _interpolate(p1: Point2D, p2: Point2D, t: float) -> Point2D:
    return (p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1]))


def _min_incident_angle_rad(
    target_angle: float,
    all_angles: list[float],
    target_index: int,
) -> float:
    """Return the smallest angle (in radians, ``(0, pi]``) to another incident strut."""
    min_delta = math.pi
    for idx, ang in enumerate(all_angles):
        if idx == target_index:
            continue
        diff = abs(target_angle - ang) % (2.0 * math.pi)
        if diff > math.pi:
            diff = 2.0 * math.pi - diff
        if diff < min_delta:
            min_delta = diff
    return min_delta


def _compute_pullback_distance(
    width: float,
    strut_length: float,
    theta_rad: float,
    alpha: float,
    max_length_ratio: float,
    min_angle_deg: float,
    max_width_half_ratio: float,
) -> float:
    """Compute analytically bounded junction pullback distance for one strut end.

    Uses ``d_pull = alpha * (width / 2) / tan(theta / 2)`` clamped by:

    - ``min_angle_deg`` (prevents division blow-up for very acute corners),
    - ``max_length_ratio * strut_length`` (default ``0.35 * L``), and
    - ``max_width_half_ratio * (width / 2)`` (keeps the vertex covered by the
      round-capped nozzle bead to preserve physical contact).
    """
    if strut_length <= _POS_TOL or width <= 0.0 or alpha <= 0.0:
        return 0.0

    # Collinear / nearly straight junctions need no pullback.
    if theta_rad >= math.pi - 1e-6:
        return 0.0

    theta_clamped = max(theta_rad, math.radians(min_angle_deg))
    tan_half = math.tan(0.5 * theta_clamped)
    if tan_half <= 1e-9:
        return 0.0

    d_raw = alpha * (0.5 * width) / tan_half
    d_max_length = max_length_ratio * strut_length
    d_max_contact = max_width_half_ratio * (0.5 * width)
    return min(d_raw, d_max_length, d_max_contact)


@dataclass(frozen=True)
class SwitchEvent:
    """Valve/tool switch marker placed upstream of a material boundary.

    Parameters
    ----------
    position : tuple[float, float]
        Coordinate ``(x, y)`` in mm where the valve/tool switch is triggered.
    from_mat : str
        Outgoing material identifier (e.g., ``"A"``).
    to_mat : str
        Incoming material identifier (e.g., ``"B"``).
    segment_index : int, default=-1
        Index into ``toolpath.segments`` of the print segment containing
        ``position``.
    lag_mm : float, default=0.0
        Requested upstream dead-volume lag ``L_switch`` in mm.
    compensated : bool, default=True
        ``True`` if the full ``lag_mm`` lookback distance was achieved
        (single- or multi-segment), ``False`` if clamped by a short run.
    distance_before_boundary : float, default=0.0
        Actual arc-length (mm) placed upstream of the material boundary.
    boundary_index : int, default=-1
        Index into ``toolpath.segments`` of the first segment of ``to_mat``.
    short_adjacent_strut : bool, default=False
        ``True`` if the print segment immediately preceding the boundary is
        shorter than ``lag_mm``.
    multi_segment_lookback : bool, default=False
        ``True`` if the lookback walked across more than one upstream segment.
    warning : str, default=""
        Human-readable diagnostic message when short-strut fallback occurred.
    """

    position: Point2D
    from_mat: str
    to_mat: str
    segment_index: int = -1
    lag_mm: float = 0.0
    compensated: bool = True
    distance_before_boundary: float = 0.0
    boundary_index: int = -1
    short_adjacent_strut: bool = False
    multi_segment_lookback: bool = False
    warning: str = ""


def apply_junction_pullback(
    toolpath: Toolpath,
    alpha: float = 1.0,
    max_length_ratio: float = 0.35,
    min_angle_deg: float = 15.0,
    max_width_half_ratio: float = 0.95,
    sync_travel: bool = True,
    keep_continuous: bool = True,
) -> Toolpath:
    """Trim strut endpoints inward at nodes with degree >= 2.

    By default only the ends where the nozzle stops (the start and end of each
    continuous trail) are trimmed. Corners that the path runs straight through
    are left alone, because trimming them would open a small gap that the
    printer has to jump across, which undoes the point of planning continuous
    trails.

    At each junction vertex, computes the smallest angle ``theta`` between each
    incident strut and its angular neighbors, then retracts that strut endpoint
    inward by::

        d_pull = alpha * (width / 2) / tan(theta / 2)

    bounded by ``max_length_ratio * strut_length`` and
    ``max_width_half_ratio * (width / 2)`` (with ``theta >= min_angle_deg``) so
    acute corners do not over-retract or lose physical contact.

    Parameters
    ----------
    toolpath : Toolpath
        Input toolpath containing print and travel segments.
    alpha : float, default=1.0
        Dimensionless pullback scaling factor (``0.0`` disables pullback).
    max_length_ratio : float, default=0.35
        Maximum pullback allowed at each end as a fraction of strut length.
    min_angle_deg : float, default=15.0
        Lower angle clamp in degrees before evaluating ``tan(theta / 2)``.
    max_width_half_ratio : float, default=0.95
        Upper pullback cap as a fraction of half extrusion width (``width / 2``)
        to guarantee round-capped nozzle beads stay connected at the node.
    sync_travel : bool, default=True
        If ``True``, shift existing travel segment endpoints to match adjacent
        trimmed print segment endpoints.
    keep_continuous : bool, default=True
        If ``True``, never trim a strut end where the path continues directly
        into the next print segment. If ``False``, trim every end at every
        junction (the older behavior, which splits continuous trails).

    Returns
    -------
    Toolpath
        New toolpath with trimmed print segments and pullback diagnostics in
        ``metadata``.
    """
    if alpha < 0.0:
        raise ValueError(f"alpha must be >= 0, got {alpha}.")
    if not (0.0 < max_length_ratio <= 0.45):
        raise ValueError(
            f"max_length_ratio must be in (0, 0.45], got {max_length_ratio}."
        )
    if not (0.0 < min_angle_deg < 180.0):
        raise ValueError(f"min_angle_deg must be in (0, 180), got {min_angle_deg}.")
    if max_width_half_ratio <= 0.0:
        raise ValueError(
            f"max_width_half_ratio must be > 0, got {max_width_half_ratio}."
        )

    if not toolpath.segments:
        return Toolpath(
            segments=[],
            switch_events=list(toolpath.switch_events),
            strategy=toolpath.strategy,
            metadata=dict(toolpath.metadata),
        )

    # Build node incidence map from unique undirected print edges.
    node_angles: dict[tuple[float, float], list[tuple[tuple, float]]] = defaultdict(list)
    seen_edges: set[tuple[tuple[float, float], tuple[float, float]]] = set()

    for seg in toolpath.segments:
        if seg.is_travel or seg.length <= _POS_TOL:
            continue
        ek = _edge_key(seg.start, seg.end)
        if ek in seen_edges:
            continue
        seen_edges.add(ek)
        k_start = _point_key(seg.start)
        k_end = _point_key(seg.end)
        ang_out_start = math.atan2(seg.end[1] - seg.start[1], seg.end[0] - seg.start[0])
        ang_out_end = math.atan2(seg.start[1] - seg.end[1], seg.start[0] - seg.end[0])
        node_angles[k_start].append((ek, ang_out_start))
        node_angles[k_end].append((ek, ang_out_end))

    # Map (node_key, edge_key) -> minimum incident angle theta_rad.
    min_angles: dict[tuple[tuple[float, float], tuple], float] = {}
    node_degrees: dict[tuple[float, float], int] = {}
    acute_clamp_count = 0

    for nkey, entries in node_angles.items():
        deg = len(entries)
        node_degrees[nkey] = deg
        if deg < 2:
            continue
        angles = [ang for _, ang in entries]
        for idx, (ek, ang) in enumerate(entries):
            theta = _min_incident_angle_rad(ang, angles, idx)
            min_angles[(nkey, ek)] = theta

    pullbacks_mm: list[float] = []
    new_segments: list[PrintSegment] = []

    segs = toolpath.segments

    def _continues_into_next(i: int) -> bool:
        if i + 1 >= len(segs):
            return False
        nxt = segs[i + 1]
        return (not nxt.is_travel) and _point_key(nxt.start) == _point_key(segs[i].end)

    def _continues_from_prev(i: int) -> bool:
        if i == 0:
            return False
        prv = segs[i - 1]
        return (not prv.is_travel) and _point_key(prv.end) == _point_key(segs[i].start)

    for i, seg in enumerate(segs):
        if seg.is_travel or seg.length <= _POS_TOL:
            new_segments.append(seg)
            continue

        ek = _edge_key(seg.start, seg.end)
        length = seg.length
        k_start = _point_key(seg.start)
        k_end = _point_key(seg.end)

        trim_start = not (keep_continuous and _continues_from_prev(i))
        trim_end = not (keep_continuous and _continues_into_next(i))

        d_start = 0.0
        if trim_start and node_degrees.get(k_start, 0) >= 2:
            theta_s = min_angles[(k_start, ek)]
            if theta_s < math.radians(min_angle_deg):
                acute_clamp_count += 1
            d_start = _compute_pullback_distance(
                seg.width,
                length,
                theta_s,
                alpha,
                max_length_ratio,
                min_angle_deg,
                max_width_half_ratio,
            )

        d_end = 0.0
        if trim_end and node_degrees.get(k_end, 0) >= 2:
            theta_e = min_angles[(k_end, ek)]
            if theta_e < math.radians(min_angle_deg):
                acute_clamp_count += 1
            d_end = _compute_pullback_distance(
                seg.width,
                length,
                theta_e,
                alpha,
                max_length_ratio,
                min_angle_deg,
                max_width_half_ratio,
            )

        if d_start > 0.0:
            pullbacks_mm.append(d_start)
        if d_end > 0.0:
            pullbacks_mm.append(d_end)

        t_start = d_start / length
        t_end = 1.0 - (d_end / length)
        new_start = _interpolate(seg.start, seg.end, t_start)
        new_end = _interpolate(seg.start, seg.end, t_end)
        new_segments.append(
            PrintSegment(
                start=new_start,
                end=new_end,
                material=seg.material,
                width=seg.width,
                is_travel=False,
            )
        )

    if sync_travel:
        for i, seg in enumerate(new_segments):
            if not seg.is_travel:
                continue
            prev_end = new_segments[i - 1].end if i > 0 else seg.start
            next_start = (
                new_segments[i + 1].start if i + 1 < len(new_segments) else seg.end
            )
            new_segments[i] = PrintSegment(
                start=prev_end,
                end=next_start,
                material=seg.material,
                width=seg.width,
                is_travel=True,
            )

    new_meta = dict(toolpath.metadata)
    new_meta.update(
        {
            "pullback_applied": True,
            "pullback_alpha": float(alpha),
            "pullback_max_length_ratio": float(max_length_ratio),
            "pullback_max_width_half_ratio": float(max_width_half_ratio),
            "pullback_min_angle_deg": float(min_angle_deg),
            "pullback_keep_continuous": bool(keep_continuous),
            "pullback_num_trimmed_ends": len(pullbacks_mm),
            "pullback_mean_mm": (
                float(sum(pullbacks_mm) / len(pullbacks_mm)) if pullbacks_mm else 0.0
            ),
            "pullback_max_mm": float(max(pullbacks_mm)) if pullbacks_mm else 0.0,
            "pullback_acute_angle_clamps": acute_clamp_count,
        }
    )

    return Toolpath(
        segments=new_segments,
        switch_events=list(toolpath.switch_events),
        strategy=toolpath.strategy,
        metadata=new_meta,
    )


def apply_switching_lag(
    toolpath: Toolpath,
    lag_mm: float = 2.0,
    emit_warnings: bool = True,
    stop_at_travel: bool = True,
) -> Toolpath:
    """Insert upstream ``SwitchEvent`` markers compensating for dead-volume lag.

    Scans consecutive print segments for every ``A -> B`` or ``B -> A`` material
    transition, then walks backward along preceding contiguous print segments of
    ``from_mat`` by ``lag_mm`` to place the valve/tool switch upstream of the
    actual boundary.

    Edge cases explicitly handled and logged:

    - **Adjacent strut shorter than ``lag_mm``**: logs a warning and continues
      walking backward across earlier contiguous ``from_mat`` segments
      (multi-segment lookback).
    - **Total contiguous run shorter than ``lag_mm``**: clamps the switch event
      to the start of the run, marks ``compensated=False``, and logs a warning.

    Parameters
    ----------
    toolpath : Toolpath
        Input toolpath (original or pullback-adjusted).
    lag_mm : float, default=2.0
        Nozzle dead-volume switching lag ``L_switch`` in mm (``>= 0``).
    emit_warnings : bool, default=True
        If ``True``, emit warnings via :mod:`logging` and :mod:`warnings` for
        short-strut transitions.
    stop_at_travel : bool, default=True
        If ``True``, do not walk backward across a non-extruding travel jump
        when compensating a transition.

    Returns
    -------
    Toolpath
        New toolpath carrying ``switch_events`` and lag diagnostics in
        ``metadata``.
    """
    if lag_mm < 0.0:
        raise ValueError(f"lag_mm must be >= 0, got {lag_mm}.")

    segments = toolpath.segments
    print_indices = [i for i, s in enumerate(segments) if not s.is_travel]
    switch_events: list[SwitchEvent] = []
    short_strut_transitions = 0
    uncompensable_count = 0

    for p_pos in range(1, len(print_indices)):
        prev_idx = print_indices[p_pos - 1]
        curr_idx = print_indices[p_pos]
        prev_seg = segments[prev_idx]
        curr_seg = segments[curr_idx]

        if prev_seg.material == curr_seg.material:
            continue

        from_mat = prev_seg.material
        to_mat = curr_seg.material
        has_travel_between = any(
            segments[k].is_travel for k in range(prev_idx + 1, curr_idx)
        )

        # Zero-lag case: switch directly at the boundary.
        if lag_mm == 0.0:
            switch_events.append(
                SwitchEvent(
                    position=curr_seg.start,
                    from_mat=from_mat,
                    to_mat=to_mat,
                    segment_index=curr_idx,
                    lag_mm=0.0,
                    compensated=True,
                    distance_before_boundary=0.0,
                    boundary_index=curr_idx,
                )
            )
            continue

        # If separated by a travel jump and we stop at travel, switch occurs at
        # the start of the new material segment (cannot look back across travel).
        if stop_at_travel and has_travel_between:
            short_strut_transitions += 1
            uncompensable_count += 1
            msg = (
                f"Material switch {from_mat}->{to_mat} at segment {curr_idx} follows "
                f"a travel jump; upstream lag L_switch={lag_mm:.2f} mm cannot walk "
                f"across travel."
            )
            if emit_warnings:
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
            switch_events.append(
                SwitchEvent(
                    position=curr_seg.start,
                    from_mat=from_mat,
                    to_mat=to_mat,
                    segment_index=curr_idx,
                    lag_mm=float(lag_mm),
                    compensated=False,
                    distance_before_boundary=0.0,
                    boundary_index=curr_idx,
                    short_adjacent_strut=True,
                    multi_segment_lookback=False,
                    warning=msg,
                )
            )
            continue

        short_adjacent = prev_seg.length < lag_mm - _POS_TOL
        if short_adjacent:
            short_strut_transitions += 1

        # Walk backward across contiguous print segments of from_mat.
        remaining = float(lag_mm)
        walked = 0.0
        steps_back = 0
        placed_pos: Point2D = prev_seg.start
        placed_idx = prev_idx
        compensated = False

        for q_pos in range(p_pos - 1, -1, -1):
            seg_idx = print_indices[q_pos]
            seg = segments[seg_idx]

            if seg.material != from_mat:
                break

            if q_pos < p_pos - 1 and stop_at_travel:
                next_print_idx = print_indices[q_pos + 1]
                if any(segments[k].is_travel for k in range(seg_idx + 1, next_print_idx)):
                    break

            steps_back += 1
            seg_len = seg.length
            if seg_len >= remaining - _POS_TOL:
                t = max(0.0, min(1.0, (seg_len - remaining) / max(seg_len, _POS_TOL)))
                placed_pos = _interpolate(seg.start, seg.end, t)
                placed_idx = seg_idx
                walked += remaining
                remaining = 0.0
                compensated = True
                break

            remaining -= seg_len
            walked += seg_len
            placed_pos = seg.start
            placed_idx = seg_idx

        multi_seg = steps_back > 1
        msg = ""
        if not compensated:
            uncompensable_count += 1
            msg = (
                f"Uncompensable short run for {from_mat}->{to_mat} at segment "
                f"{curr_idx}: available {from_mat} length {walked:.2f} mm < "
                f"L_switch={lag_mm:.2f} mm (clamped at segment {placed_idx})."
            )
            if emit_warnings:
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)
        elif short_adjacent:
            msg = (
                f"Short adjacent strut ({prev_seg.length:.2f} mm < "
                f"L_switch={lag_mm:.2f} mm) for {from_mat}->{to_mat} at segment "
                f"{curr_idx}; resolved via multi-segment lookback ({steps_back} "
                f"segments, placed on segment {placed_idx})."
            )
            if emit_warnings:
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=2)

        switch_events.append(
            SwitchEvent(
                position=placed_pos,
                from_mat=from_mat,
                to_mat=to_mat,
                segment_index=placed_idx,
                lag_mm=float(lag_mm),
                compensated=compensated,
                distance_before_boundary=float(walked),
                boundary_index=curr_idx,
                short_adjacent_strut=short_adjacent,
                multi_segment_lookback=multi_seg,
                warning=msg,
            )
        )

    new_meta = dict(toolpath.metadata)
    new_meta.update(
        {
            "L_switch": float(lag_mm),
            "switch_lag_applied": True,
            "num_switch_events": len(switch_events),
            "short_strut_transitions": short_strut_transitions,
            "uncompensable_short_struts": uncompensable_count,
        }
    )

    return Toolpath(
        segments=list(toolpath.segments),
        switch_events=switch_events,
        strategy=toolpath.strategy,
        metadata=new_meta,
    )
