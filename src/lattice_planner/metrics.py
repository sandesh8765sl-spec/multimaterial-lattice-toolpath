"""Quantitative fabrication and geometric quality metrics for lattice toolpaths."""

from __future__ import annotations

from typing import Any

from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union

from lattice_planner.path_solver import Toolpath


def strut_polygons(toolpath: Toolpath, quad_segs: int = 16) -> list[Polygon]:
    """Return round-capped ``shapely`` buffer polygons for all print segments."""
    polys: list[Polygon] = []
    for seg in toolpath.segments:
        if seg.is_travel or seg.width <= 0.0:
            continue
        geom = LineString([seg.start, seg.end]).buffer(
            0.5 * seg.width,
            quad_segs=quad_segs,
            cap_style="round",
            join_style="round",
        )
        polys.append(geom)
    return polys


def compute_node_overlap_area(
    toolpath: Toolpath,
    quad_segs: int = 16,
) -> tuple[float, float, int]:
    """Compute exact intersection excess area and union connectivity.

    Excess overlap area is defined as::

        sum(area(buffered strut polygons)) - area(unary_union(polygons))

    Parameters
    ----------
    toolpath : Toolpath
        Input toolpath containing print segments with ``width > 0``.
    quad_segs : int, default=16
        Resolution used by :meth:`shapely.geometry.LineString.buffer`.

    Returns
    -------
    tuple[float, float, int]
        ``(overlap_area_mm2, union_area_mm2, num_connected_components)``.
    """
    polys = strut_polygons(toolpath, quad_segs=quad_segs)
    if not polys:
        return (0.0, 0.0, 0)

    sum_area = sum(p.area for p in polys)
    union = unary_union(polys)
    union_area = float(union.area)
    overlap_area = max(0.0, float(sum_area - union_area))

    if union.is_empty:
        num_components = 0
    elif union.geom_type == "Polygon":
        num_components = 1
    elif hasattr(union, "geoms"):
        num_components = len(union.geoms)
    else:  # pragma: no cover - defensive fallback
        num_components = 1

    return (overlap_area, union_area, num_components)


def compute_metrics(
    toolpath: Toolpath,
    *,
    print_speed: float = 600.0,
    travel_speed: float = 3000.0,
    switch_penalty_s: float = 1.5,
    quad_segs: int = 16,
) -> dict[str, Any]:
    """Compute a structured dictionary of toolpath and geometric metrics.

    Parameters
    ----------
    toolpath : Toolpath
        Input toolpath (naive, optimized, or compensated).
    print_speed : float, default=600.0
        Extrusion feedrate in mm/min.
    travel_speed : float, default=3000.0
        Rapid travel feedrate in mm/min.
    switch_penalty_s : float, default=1.5
        Valve pause / flush time penalty per material switch in seconds.
    quad_segs : int, default=16
        Buffer arc resolution for ``shapely`` overlap area computation.

    Returns
    -------
    dict[str, Any]
        Dictionary containing:

        - ``total_print_length_mm``
        - ``total_travel_length_mm``
        - ``travel_ratio``
        - ``num_travel_jumps``
        - ``num_material_switches``
        - ``estimated_print_time_s``
        - ``node_overlap_area_mm2``
        - ``uncompensable_short_struts``
        - ``union_area_mm2``
        - ``num_connected_components``
    """
    if print_speed <= 0.0 or travel_speed <= 0.0:
        raise ValueError("print_speed and travel_speed must be > 0.")
    if switch_penalty_s < 0.0:
        raise ValueError("switch_penalty_s must be >= 0.")

    print_len = float(toolpath.total_print_length)
    travel_len = float(toolpath.total_travel_length)
    travel_ratio = float(travel_len / print_len) if print_len > 0.0 else 0.0
    num_jumps = int(toolpath.num_travel_jumps)
    num_switches = int(toolpath.num_material_switches)

    print_time_s = print_len / (print_speed / 60.0)
    travel_time_s = travel_len / (travel_speed / 60.0)
    est_time_s = float(print_time_s + travel_time_s + num_switches * switch_penalty_s)

    overlap_area, union_area, num_components = compute_node_overlap_area(
        toolpath, quad_segs=quad_segs
    )

    if "uncompensable_short_struts" in toolpath.metadata:
        uncompensable = int(toolpath.metadata["uncompensable_short_struts"])
    elif toolpath.switch_events:
        uncompensable = sum(
            1 for ev in toolpath.switch_events if not getattr(ev, "compensated", True)
        )
    else:
        uncompensable = 0

    return {
        "total_print_length_mm": round(print_len, 4),
        "total_travel_length_mm": round(travel_len, 4),
        "travel_ratio": round(travel_ratio, 4),
        "num_travel_jumps": num_jumps,
        "num_material_switches": num_switches,
        "estimated_print_time_s": round(est_time_s, 3),
        "node_overlap_area_mm2": round(overlap_area, 4),
        "uncompensable_short_struts": uncompensable,
        "union_area_mm2": round(union_area, 4),
        "num_connected_components": num_components,
    }
