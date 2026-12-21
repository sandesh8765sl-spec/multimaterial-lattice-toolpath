"""Standard G-code exporter for dual-material Direct Ink Writing (DIW).

Emits absolute-coordinate (``G90``), millimetre (``G21``), absolute-extrusion
(``M82``) G-code with volumetric extrusion proportional to
``segment_length * width * layer_height`` and valve/tool switch commands
(``T0`` / ``T1``) at compensated :class:`~lattice_planner.offset_engine.SwitchEvent`
locations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from lattice_planner.offset_engine import SwitchEvent
from lattice_planner.path_solver import Point2D, PrintSegment, Toolpath

_POS_TOL = 1e-6


def _dist(p1: Point2D, p2: Point2D) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _proj_t(start: Point2D, end: Point2D, point: Point2D) -> float:
    """Project ``point`` onto segment ``[start, end]`` returning ``t in [0, 1]``."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    len_sq = dx * dx + dy * dy
    if len_sq <= 1e-18:
        return 0.0
    t = ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / len_sq
    return max(0.0, min(1.0, t))


@dataclass(frozen=True)
class GCodeConfig:
    """Machine and extrusion parameters for DIW G-code export.

    Parameters
    ----------
    print_speed : float, default=600.0
        Feedrate during extrusion moves in mm/min.
    travel_speed : float, default=3000.0
        Feedrate during rapid travel moves in mm/min.
    layer_height : float, default=0.4
        Printed layer height in mm.
    nozzle_diameter : float, default=0.8
        Nozzle inner diameter in mm.
    extrusion_multiplier : float, default=1.0
        Dimensionless multiplier applied to volumetric extrusion
        ``segment_length * width * layer_height``.
    z_hop : float, default=0.5
        Vertical lift during non-extruding travel moves in mm (``0`` disables).
    z_hop_min_gap_mm : float, default=1.0
        Minimum horizontal gap distance (mm) required to trigger a Z-hop.
        Micro-gaps smaller than this threshold (e.g., ~0.46 mm pullback
        corners) move in-plane (``G0 X... Y...``) without lifting Z.
    switch_dwell_ms : int, default=0
        Optional dwell command ``G4 P<ms>`` emitted after each valve switch.
    material_to_tool : dict[str, str], optional
        Mapping from material label to G-code tool command (default
        ``{"A": "T0", "B": "T1"}``).
    """

    print_speed: float = 600.0
    travel_speed: float = 3000.0
    layer_height: float = 0.4
    nozzle_diameter: float = 0.8
    extrusion_multiplier: float = 1.0
    z_hop: float = 0.5
    z_hop_min_gap_mm: float = 1.0
    switch_dwell_ms: int = 0
    material_to_tool: dict[str, str] = field(
        default_factory=lambda: {"A": "T0", "B": "T1"}
    )

    def __post_init__(self) -> None:
        if self.print_speed <= 0 or self.travel_speed <= 0:
            raise ValueError("print_speed and travel_speed must be > 0.")
        if self.layer_height <= 0 or self.nozzle_diameter <= 0:
            raise ValueError("layer_height and nozzle_diameter must be > 0.")
        if self.extrusion_multiplier <= 0:
            raise ValueError("extrusion_multiplier must be > 0.")
        if self.z_hop < 0:
            raise ValueError("z_hop must be >= 0.")
        if self.z_hop_min_gap_mm < 0:
            raise ValueError("z_hop_min_gap_mm must be >= 0.")
        if self.switch_dwell_ms < 0:
            raise ValueError("switch_dwell_ms must be >= 0.")


def _format_switch_command(
    event: SwitchEvent,
    tool_map: dict[str, str],
    switch_dwell_ms: int,
) -> list[str]:
    tool = tool_map.get(event.to_mat, f"T{event.to_mat}")
    if event.lag_mm > 0.0:
        if event.compensated:
            note = f"compensated L_switch={event.lag_mm:.1f}mm"
            if event.multi_segment_lookback:
                note += ", multi-segment lookback"
        else:
            note = (
                f"UNCOMPENSATED L_switch={event.lag_mm:.1f}mm, "
                f"actual={event.distance_before_boundary:.2f}mm"
            )
    else:
        note = "direct boundary switch"
    lines = [f"{tool} ; SWITCH {event.from_mat}->{event.to_mat} ({note})"]
    if switch_dwell_ms > 0:
        lines.append(f"G4 P{switch_dwell_ms} ; Valve switch dwell")
    return lines


def _emit_travel(
    lines: list[str],
    target: Point2D,
    cfg: GCodeConfig,
    is_lifted: bool,
    gap_mm: float | None = None,
) -> bool:
    """Emit a rapid travel move to ``target``, applying conditional Z-hop."""
    should_hop = cfg.z_hop > 0.0 and (
        gap_mm is None or gap_mm >= cfg.z_hop_min_gap_mm - _POS_TOL
    )
    z_travel = cfg.layer_height + cfg.z_hop
    if should_hop and not is_lifted:
        lines.append(f"G0 Z{z_travel:.3f} F{cfg.travel_speed:.0f}")
        is_lifted = True
    lines.append(
        f"G0 X{target[0]:.3f} Y{target[1]:.3f} F{cfg.travel_speed:.0f}"
    )
    return is_lifted


def generate_gcode_string(
    toolpath: Toolpath,
    config: GCodeConfig | None = None,
    *,
    print_speed: float | None = None,
    travel_speed: float | None = None,
    layer_height: float | None = None,
    nozzle_diameter: float | None = None,
    extrusion_multiplier: float | None = None,
    z_hop: float | None = None,
    z_hop_min_gap_mm: float | None = None,
    switch_dwell_ms: int | None = None,
) -> str:
    """Render a :class:`Toolpath` as a G-code string.

    Keyword overrides take precedence over fields in ``config`` when provided.
    """
    base = config or GCodeConfig()
    cfg = GCodeConfig(
        print_speed=base.print_speed if print_speed is None else print_speed,
        travel_speed=base.travel_speed if travel_speed is None else travel_speed,
        layer_height=base.layer_height if layer_height is None else layer_height,
        nozzle_diameter=(
            base.nozzle_diameter if nozzle_diameter is None else nozzle_diameter
        ),
        extrusion_multiplier=(
            base.extrusion_multiplier
            if extrusion_multiplier is None
            else extrusion_multiplier
        ),
        z_hop=base.z_hop if z_hop is None else z_hop,
        z_hop_min_gap_mm=(
            base.z_hop_min_gap_mm
            if z_hop_min_gap_mm is None
            else z_hop_min_gap_mm
        ),
        switch_dwell_ms=(
            base.switch_dwell_ms if switch_dwell_ms is None else switch_dwell_ms
        ),
        material_to_tool=dict(base.material_to_tool),
    )

    lines: list[str] = [
        "; Multimaterial DIW Lattice Toolpath",
        f"; Strategy: {toolpath.strategy or 'unspecified'}",
        f"; Print speed: {cfg.print_speed:.1f} mm/min | Travel speed: {cfg.travel_speed:.1f} mm/min",
        f"; Layer height: {cfg.layer_height:.3f} mm | Nozzle: {cfg.nozzle_diameter:.3f} mm | EM: {cfg.extrusion_multiplier:.3f}",
    ]
    if "L_switch" in toolpath.metadata:
        lines.append(f"; Switching lag L_switch: {toolpath.metadata['L_switch']:.2f} mm")
    if toolpath.metadata.get("pullback_applied"):
        lines.append(
            f"; Junction pullback alpha: {toolpath.metadata.get('pullback_alpha', 0.0):.2f}"
        )

    lines.extend(
        [
            "G21 ; Set units to millimetres",
            "G90 ; Use absolute positioning",
            "M82 ; Absolute extrusion mode",
            "G92 E0.0000 ; Reset extruder",
        ]
    )

    print_segs = [s for s in toolpath.segments if not s.is_travel]
    if not print_segs:
        lines.append("; Empty toolpath")
        lines.append("M84 ; Disable steppers")
        return "\n".join(lines) + "\n"

    initial_mat = print_segs[0].material
    initial_tool = cfg.material_to_tool.get(initial_mat, f"T{initial_mat}")
    active_mat = initial_mat
    lines.append(f"{initial_tool} ; Select initial material {initial_mat}")

    # Group precomputed SwitchEvents by host segment index.
    events_by_seg: dict[int, list[tuple[float, SwitchEvent]]] = defaultdict(list)
    use_switch_events = len(toolpath.switch_events) > 0
    if use_switch_events:
        for ev in toolpath.switch_events:
            if not isinstance(ev, SwitchEvent):
                continue
            if 0 <= ev.segment_index < len(toolpath.segments):
                seg = toolpath.segments[ev.segment_index]
                t = _proj_t(seg.start, seg.end, ev.position)
                events_by_seg[ev.segment_index].append((t, ev))
        for seg_idx in events_by_seg:
            events_by_seg[seg_idx].sort(key=lambda item: item[0])

    total_e = 0.0
    current_pos: Point2D | None = None
    is_lifted = True
    lines.append(
        f"G0 Z{cfg.layer_height + cfg.z_hop:.3f} F{cfg.travel_speed:.0f} ; Safe start height"
    )

    def emit_extrusion_move(
        p_start: Point2D, p_end: Point2D, width: float, mat: str
    ) -> None:
        nonlocal total_e, current_pos, is_lifted
        seg_len = _dist(p_start, p_end)
        if seg_len <= _POS_TOL:
            return
        if is_lifted:
            lines.append(f"G0 Z{cfg.layer_height:.3f} F{cfg.travel_speed:.0f}")
            is_lifted = False
        delta_e = seg_len * width * cfg.layer_height * cfg.extrusion_multiplier
        total_e += delta_e
        lines.append(
            f"G1 X{p_end[0]:.3f} Y{p_end[1]:.3f} E{total_e:.4f} F{cfg.print_speed:.0f}"
        )
        current_pos = p_end

    for idx, seg in enumerate(toolpath.segments):
        if seg.is_travel:
            gap = None if current_pos is None else _dist(current_pos, seg.end)
            is_lifted = _emit_travel(lines, seg.end, cfg, is_lifted, gap_mm=gap)
            current_pos = seg.end
            continue

        # Handle travel to first point or small micro-gap from junction pullback.
        if current_pos is None or _dist(current_pos, seg.start) > _POS_TOL:
            gap = None if current_pos is None else _dist(current_pos, seg.start)
            is_lifted = _emit_travel(lines, seg.start, cfg, is_lifted, gap_mm=gap)
            current_pos = seg.start

        # If no explicit SwitchEvents are present, switch at material change.
        if not use_switch_events and seg.material != active_mat:
            direct_ev = SwitchEvent(
                position=seg.start,
                from_mat=active_mat,
                to_mat=seg.material,
                segment_index=idx,
                lag_mm=0.0,
                compensated=False,
            )
            lines.extend(
                _format_switch_command(
                    direct_ev, cfg.material_to_tool, cfg.switch_dwell_ms
                )
            )
            active_mat = seg.material

        # Split segment cleanly at any SwitchEvent markers residing on it.
        seg_events = events_by_seg.get(idx, [])
        if seg_events:
            cursor = seg.start
            for _, ev in seg_events:
                if _dist(cursor, ev.position) > _POS_TOL:
                    emit_extrusion_move(cursor, ev.position, seg.width, seg.material)
                    cursor = ev.position
                lines.extend(
                    _format_switch_command(
                        ev, cfg.material_to_tool, cfg.switch_dwell_ms
                    )
                )
                active_mat = ev.to_mat
            if _dist(cursor, seg.end) > _POS_TOL:
                emit_extrusion_move(cursor, seg.end, seg.width, seg.material)
        else:
            emit_extrusion_move(seg.start, seg.end, seg.width, seg.material)

    lines.extend(
        [
            f"G0 Z{cfg.layer_height + 5.0:.3f} F{cfg.travel_speed:.0f} ; Lift nozzle",
            f"G0 X0.000 Y0.000 F{cfg.travel_speed:.0f} ; Return home",
            "M84 ; Disable steppers",
            "; End of multimaterial DIW toolpath",
        ]
    )
    return "\n".join(lines) + "\n"


def export_gcode(
    toolpath: Toolpath,
    output_path: str | Path,
    config: GCodeConfig | None = None,
    *,
    print_speed: float | None = None,
    travel_speed: float | None = None,
    layer_height: float | None = None,
    nozzle_diameter: float | None = None,
    extrusion_multiplier: float | None = None,
    z_hop: float | None = None,
    z_hop_min_gap_mm: float | None = None,
    switch_dwell_ms: int | None = None,
) -> Path:
    """Export a :class:`Toolpath` to a ``.gcode`` file.

    Parameters
    ----------
    toolpath : Toolpath
        Input toolpath (optionally pullback-adjusted and lag-compensated).
    output_path : str or pathlib.Path
        Destination path for the generated ``.gcode`` file. Parent directories
        are created automatically if needed.
    config : GCodeConfig or None, default=None
        Optional machine configuration object. Individual keyword parameters
        override fields in ``config``.

    Returns
    -------
    pathlib.Path
        Resolved path to the written G-code file.
    """
    gcode_text = generate_gcode_string(
        toolpath,
        config=config,
        print_speed=print_speed,
        travel_speed=travel_speed,
        layer_height=layer_height,
        nozzle_diameter=nozzle_diameter,
        extrusion_multiplier=extrusion_multiplier,
        z_hop=z_hop,
        z_hop_min_gap_mm=z_hop_min_gap_mm,
        switch_dwell_ms=switch_dwell_ms,
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(gcode_text, encoding="utf-8")
    return out
