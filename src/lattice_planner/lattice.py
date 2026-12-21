"""Parametric 2D multimaterial architected lattice graph generators.

Each generator returns a :class:`networkx.Graph` representing the lattice
skeleton in millimeters:

- **Nodes** store ``x`` (float), ``y`` (float), and ``pos``
  (``tuple[float, float]``).
- **Edges** store ``material`` (``"A"`` or ``"B"``), ``width`` (float, mm),
  and ``length`` (float, mm).
"""

from __future__ import annotations

import math
from typing import Literal

import networkx as nx

AssignmentMode = Literal["graded_rows", "checkerboard", "frame_core"]
WidthProfile = Literal["rows", "frame", "linear_y"]
Material = Literal["A", "B"]

_VALID_ASSIGNMENT_MODES = ("graded_rows", "checkerboard", "frame_core")
_VALID_WIDTH_PROFILES = ("rows", "frame", "linear_y")


class _LatticeBuilder:
    """Helper that merges coincident 2D vertices into integer node IDs."""

    def __init__(self, precision: int = 6) -> None:
        self._precision = precision
        self._coord_to_id: dict[tuple[float, float], int] = {}
        self.graph: nx.Graph = nx.Graph()

    def _key(self, x: float, y: float) -> tuple[float, float]:
        return (round(float(x), self._precision), round(float(y), self._precision))

    def get_or_add_node(self, x: float, y: float) -> int:
        """Return existing node ID at ``(x, y)`` or create a new one."""
        key = self._key(x, y)
        if key not in self._coord_to_id:
            node_id = len(self._coord_to_id)
            self._coord_to_id[key] = node_id
            self.graph.add_node(
                node_id,
                x=float(x),
                y=float(y),
                pos=(float(x), float(y)),
            )
        return self._coord_to_id[key]

    def add_strut(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        material: Material = "A",
        width: float = 0.8,
        cell: tuple[int, int] | None = None,
    ) -> None:
        """Add an undirected strut edge if not already present."""
        u = self.get_or_add_node(p1[0], p1[1])
        v = self.get_or_add_node(p2[0], p2[1])
        if u == v or self.graph.has_edge(u, v):
            return
        x1, y1 = self.graph.nodes[u]["x"], self.graph.nodes[u]["y"]
        x2, y2 = self.graph.nodes[v]["x"], self.graph.nodes[v]["y"]
        length = math.hypot(x2 - x1, y2 - y1)
        attrs: dict[str, object] = {
            "material": material,
            "width": float(width),
            "length": float(length),
        }
        if cell is not None:
            attrs["cell"] = cell
        self.graph.add_edge(u, v, **attrs)

    def normalize_origin(self) -> nx.Graph:
        """Shift all node coordinates so ``min(x) == 0`` and ``min(y) == 0``."""
        if self.graph.number_of_nodes() == 0:
            return self.graph
        xs = [data["x"] for _, data in self.graph.nodes(data=True)]
        ys = [data["y"] for _, data in self.graph.nodes(data=True)]
        min_x, min_y = min(xs), min(ys)
        for _, data in self.graph.nodes(data=True):
            nx_val = float(data["x"] - min_x)
            ny_val = float(data["y"] - min_y)
            # Clean tiny negative zero artifacts from subtraction.
            nx_val = 0.0 if abs(nx_val) < 1e-12 else nx_val
            ny_val = 0.0 if abs(ny_val) < 1e-12 else ny_val
            data["x"] = nx_val
            data["y"] = ny_val
            data["pos"] = (nx_val, ny_val)
        return self.graph


def _validate_grid_args(nx_cells: int, ny_cells: int, strut_length: float) -> None:
    if nx_cells < 1 or ny_cells < 1:
        raise ValueError(f"nx and ny must be >= 1, got nx={nx_cells}, ny={ny_cells}.")
    if strut_length <= 0:
        raise ValueError(f"strut_length must be > 0, got {strut_length}.")


def _validate_assignment_mode(assignment_mode: str) -> None:
    if assignment_mode not in _VALID_ASSIGNMENT_MODES:
        raise ValueError(
            f"Unknown assignment_mode={assignment_mode!r}. "
            f"Expected one of {_VALID_ASSIGNMENT_MODES}."
        )


def _edge_bounds(G: nx.Graph) -> tuple[float, float, float, float]:
    xs = [data["x"] for _, data in G.nodes(data=True)]
    ys = [data["y"] for _, data in G.nodes(data=True)]
    return min(xs), max(xs), min(ys), max(ys)


def _assign_materials(
    G: nx.Graph,
    nx_cells: int,
    ny_cells: int,
    assignment_mode: AssignmentMode,
) -> None:
    """Assign ``material`` (``'A'`` or ``'B'``) deterministically to edges."""
    _validate_assignment_mode(assignment_mode)
    if G.number_of_edges() == 0:
        return

    min_x, max_x, min_y, max_y = _edge_bounds(G)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    for u, v, data in G.edges(data=True):
        x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
        x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2)
        ux = (mx - min_x) / span_x
        uy = (my - min_y) / span_y

        if assignment_mode == "graded_rows":
            if ny_cells >= 3:
                # Outer top/bottom rows are stiff Material A; core is Material B.
                dist_from_mid = abs(2.0 * uy - 1.0)
                mat: Material = "A" if dist_from_mid >= 0.42 else "B"
            else:
                mat = "A" if uy < 0.5 else "B"
        elif assignment_mode == "checkerboard":
            col, row = data.get("cell", (0, 0))
            if nx_cells == 1 and ny_cells == 1:
                mat = "A" if ux < 0.5 else "B"
            else:
                mat = "A" if (col + row) % 2 == 0 else "B"
        elif assignment_mode == "frame_core":
            if nx_cells >= 3 and ny_cells >= 3:
                col, row = data.get("cell", (0, 0))
                is_boundary_cell = (
                    col == 0 or col == nx_cells - 1 or row == 0 or row == ny_cells - 1
                )
                mat = "A" if is_boundary_cell else "B"
            else:
                dx = abs(2.0 * ux - 1.0)
                dy = abs(2.0 * uy - 1.0)
                mat = "A" if max(dx, dy) >= 0.5 else "B"
        else:  # pragma: no cover - guarded by _validate_assignment_mode
            raise ValueError(f"Unsupported assignment_mode: {assignment_mode!r}")

        data["material"] = mat


def _build_flat_top_hex_grid(
    nx_cells: int,
    ny_cells: int,
    strut_length: float,
    width: float,
) -> nx.Graph:
    """Build a conformal flat-top hexagonal honeycomb skeleton."""
    builder = _LatticeBuilder()
    dx = 1.5 * strut_length
    dy = math.sqrt(3.0) * strut_length
    angles = [math.radians(60.0 * k) for k in range(6)]

    # Deterministic iteration order ensures reproducible edge creation / cell tags.
    for row in range(ny_cells):
        for col in range(nx_cells):
            cx = col * dx
            cy = row * dy + (0.5 * dy if (col % 2 == 1) else 0.0)
            verts = [
                (cx + strut_length * math.cos(a), cy + strut_length * math.sin(a))
                for a in angles
            ]
            for k in range(6):
                builder.add_strut(
                    verts[k],
                    verts[(k + 1) % 6],
                    material="A",
                    width=width,
                    cell=(col, row),
                )

    return builder.normalize_origin()


def create_hexagonal_lattice(
    nx: int,
    ny: int,
    strut_length: float = 5.0,
    assignment_mode: AssignmentMode = "graded_rows",
    width: float = 0.8,
) -> nx.Graph:
    """Create a 2D regular flat-top hexagonal multimaterial lattice graph.

    Parameters
    ----------
    nx : int
        Number of hexagonal unit cells along the x-axis (must be >= 1).
    ny : int
        Number of hexagonal unit cells along the y-axis (must be >= 1).
    strut_length : float, default=5.0
        Edge length of each hexagon strut in mm.
    assignment_mode : {"graded_rows", "checkerboard", "frame_core"}, default="graded_rows"
        Rule used to assign Material ``"A"`` or ``"B"`` to each strut.
    width : float, default=0.8
        Uniform strut extrusion width in mm.

    Returns
    -------
    networkx.Graph
        Undirected graph with node attributes ``x``, ``y``, ``pos`` and edge
        attributes ``material``, ``width``, ``length``.
    """
    _validate_grid_args(nx, ny, strut_length)
    _validate_assignment_mode(assignment_mode)
    if width <= 0:
        raise ValueError(f"width must be > 0, got {width}.")

    G = _build_flat_top_hex_grid(nx, ny, strut_length, width)
    _assign_materials(G, nx, ny, assignment_mode)

    G.graph.update(
        {
            "lattice_type": "hexagonal",
            "assignment_mode": assignment_mode,
            "nx": nx,
            "ny": ny,
            "strut_length": float(strut_length),
            "default_width": float(width),
        }
    )
    return G


def create_reentrant_auxetic_lattice(
    nx: int,
    ny: int,
    strut_length: float = 5.0,
    angle_deg: float = 60.0,
    assignment_mode: AssignmentMode = "graded_rows",
    width: float = 0.8,
    vertical_length: float | None = None,
) -> nx.Graph:
    """Create a 2D re-entrant (bow-tie) auxetic multimaterial lattice graph.

    Each unit cell consists of two vertical side walls of height
    ``vertical_length`` and four inward-angled struts of length
    ``strut_length`` inclined at ``angle_deg`` from the horizontal. Adjacent
    cells share exact nodes and edges with no self-intersections.

    Parameters
    ----------
    nx : int
        Number of auxetic unit cells along the x-axis (must be >= 1).
    ny : int
        Number of auxetic unit cells along the y-axis (must be >= 1).
    strut_length : float, default=5.0
        Length of each angled re-entrant strut in mm.
    angle_deg : float, default=60.0
        Inclination angle of each re-entrant strut measured from the horizontal
        axis in degrees (``0 < angle_deg < 85``). At ``angle_deg = 60``, the
        interior acute angle at the vertical wall corner is ``30`` degrees.
    assignment_mode : {"graded_rows", "checkerboard", "frame_core"}, default="graded_rows"
        Rule used to assign Material ``"A"`` or ``"B"`` to each strut.
    width : float, default=0.8
        Uniform strut extrusion width in mm.
    vertical_length : float or None, default=None
        Height of the vertical side walls in mm. When ``None``, defaults to
        ``2.0 * strut_length * sin(angle_deg) + 0.6 * strut_length`` so the
        re-entrant tips maintain a clean positive waist gap.

    Returns
    -------
    networkx.Graph
        Undirected graph with node attributes ``x``, ``y``, ``pos`` and edge
        attributes ``material``, ``width``, ``length``.
    """
    _validate_grid_args(nx, ny, strut_length)
    _validate_assignment_mode(assignment_mode)
    if width <= 0:
        raise ValueError(f"width must be > 0, got {width}.")
    if not (0.0 < angle_deg < 85.0):
        raise ValueError(f"angle_deg must be in (0, 85), got {angle_deg}.")

    theta = math.radians(angle_deg)
    dx_arm = strut_length * math.cos(theta)
    dy_in = strut_length * math.sin(theta)

    min_vertical = 2.0 * dy_in + 1e-6
    h = (
        float(vertical_length)
        if vertical_length is not None
        else 2.0 * dy_in + 0.6 * strut_length
    )
    if h <= min_vertical:
        raise ValueError(
            f"vertical_length ({h:.3f}) must exceed 2 * strut_length * sin(angle_deg) "
            f"({2.0 * dy_in:.3f}) to prevent self-intersecting bow-tie tips."
        )

    builder = _LatticeBuilder()
    col_step = 2.0 * dx_arm
    row_step = h - dy_in
    half_h = 0.5 * h

    for row in range(ny):
        for col in range(nx):
            cx = col * col_step + (dx_arm if (row % 2 == 1) else 0.0)
            cy = row * row_step

            # Counter-clockwise bow-tie vertices ensuring conformal row/col tiling.
            verts = [
                (cx - dx_arm, cy - half_h),        # bottom-left
                (cx, cy - half_h + dy_in),         # bottom-center (re-entrant)
                (cx + dx_arm, cy - half_h),        # bottom-right
                (cx + dx_arm, cy + half_h),        # top-right
                (cx, cy + half_h - dy_in),         # top-center (re-entrant)
                (cx - dx_arm, cy + half_h),        # top-left
            ]
            for k in range(6):
                builder.add_strut(
                    verts[k],
                    verts[(k + 1) % 6],
                    material="A",
                    width=width,
                    cell=(col, row),
                )

    G = builder.normalize_origin()
    _assign_materials(G, nx, ny, assignment_mode)

    G.graph.update(
        {
            "lattice_type": "reentrant_auxetic",
            "assignment_mode": assignment_mode,
            "nx": nx,
            "ny": ny,
            "strut_length": float(strut_length),
            "angle_deg": float(angle_deg),
            "vertical_length": float(h),
            "default_width": float(width),
        }
    )
    return G


def create_graded_hex_lattice(
    nx: int,
    ny: int,
    strut_length: float = 5.0,
    outer_width: float = 1.2,
    core_width: float = 0.6,
    width_profile: WidthProfile = "rows",
    assignment_mode: AssignmentMode | None = None,
) -> nx.Graph:
    """Create a thickness- and material-graded hexagonal lattice graph.

    Mirrors thickness-graded FEA lattices where stiffer/thicker outer struts
    are assigned Material ``"A"`` and thinner core struts are assigned
    Material ``"B"``.

    Parameters
    ----------
    nx : int
        Number of hexagonal unit cells along the x-axis (must be >= 1).
    ny : int
        Number of hexagonal unit cells along the y-axis (must be >= 1).
    strut_length : float, default=5.0
        Edge length of each hexagon strut in mm.
    outer_width : float, default=1.2
        Maximum strut width at the outer/loaded region in mm.
    core_width : float, default=0.6
        Minimum strut width in the compliant core region in mm.
    width_profile : {"rows", "frame", "linear_y"}, default="rows"
        Spatial grading profile controlling strut width variation:

        - ``"rows"``: thickest at top/bottom outer rows, thinnest at mid-plane.
        - ``"frame"``: thickest along the outer perimeter frame, thinnest at center.
        - ``"linear_y"``: monotonic thickness gradient from bottom to top.
    assignment_mode : {"graded_rows", "checkerboard", "frame_core"} or None, default=None
        Optional override for material assignment. When ``None``, derives the
        material split directly from the width grading threshold so thicker
        regions are Material ``"A"`` and thinner regions are Material ``"B"``.

    Returns
    -------
    networkx.Graph
        Undirected graph with spatially varying edge ``width`` and ``material``.
    """
    _validate_grid_args(nx, ny, strut_length)
    if outer_width <= 0 or core_width <= 0:
        raise ValueError(
            f"outer_width ({outer_width}) and core_width ({core_width}) must be > 0."
        )
    if width_profile not in _VALID_WIDTH_PROFILES:
        raise ValueError(
            f"Unknown width_profile={width_profile!r}. "
            f"Expected one of {_VALID_WIDTH_PROFILES}."
        )
    if assignment_mode is not None:
        _validate_assignment_mode(assignment_mode)

    G = _build_flat_top_hex_grid(nx, ny, strut_length, width=core_width)
    min_x, max_x, min_y, max_y = _edge_bounds(G)
    span_x = max(max_x - min_x, 1e-9)
    span_y = max(max_y - min_y, 1e-9)

    for u, v, data in G.edges(data=True):
        mx = 0.5 * (G.nodes[u]["x"] + G.nodes[v]["x"])
        my = 0.5 * (G.nodes[u]["y"] + G.nodes[v]["y"])
        ux = (mx - min_x) / span_x
        uy = (my - min_y) / span_y

        if width_profile == "rows":
            factor = abs(2.0 * uy - 1.0)
            threshold = 0.42
        elif width_profile == "frame":
            factor = max(abs(2.0 * ux - 1.0), abs(2.0 * uy - 1.0))
            threshold = 0.50
        else:  # "linear_y"
            factor = 1.0 - uy
            threshold = 0.50

        factor = min(max(factor, 0.0), 1.0)
        data["width"] = round(core_width + (outer_width - core_width) * factor, 4)
        data["material"] = "A" if factor >= threshold else "B"

    if assignment_mode is not None:
        _assign_materials(G, nx, ny, assignment_mode)

    G.graph.update(
        {
            "lattice_type": "graded_hex",
            "width_profile": width_profile,
            "assignment_mode": assignment_mode or f"profile:{width_profile}",
            "nx": nx,
            "ny": ny,
            "strut_length": float(strut_length),
            "outer_width": float(outer_width),
            "core_width": float(core_width),
        }
    )
    return G
