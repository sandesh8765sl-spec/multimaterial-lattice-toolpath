"""Graph-based print-path planners for 2D multimaterial lattices.

Provides a naive baseline planner and optimized Eulerian trail-decomposition
planners supporting both material-grouped (minimal switches) and continuous
multimaterial (minimal travel) strategies.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Literal

import networkx as nx

Point2D = tuple[float, float]
Strategy = Literal["material_grouped_eulerian", "continuous_multimaterial"]

_POS_TOL = 1e-9
_VALID_STRATEGIES = ("material_grouped_eulerian", "continuous_multimaterial")


def _dist(p1: Point2D, p2: Point2D) -> float:
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def _same_point(p1: Point2D, p2: Point2D, tol: float = _POS_TOL) -> bool:
    return _dist(p1, p2) <= tol


def _node_pos(G: nx.Graph, node: int) -> Point2D:
    data = G.nodes[node]
    return (float(data["x"]), float(data["y"]))


@dataclass(frozen=True)
class PrintSegment:
    """Single linear extrusion or non-printing travel move.

    Parameters
    ----------
    start : tuple[float, float]
        Start coordinate ``(x, y)`` in mm.
    end : tuple[float, float]
        End coordinate ``(x, y)`` in mm.
    material : str
        Active material identifier (``"A"`` or ``"B"``).
    width : float
        Extrusion width in mm (``0.0`` for travel moves).
    is_travel : bool, default=False
        Whether this segment is a non-extruding rapid travel move.
    """

    start: Point2D
    end: Point2D
    material: str
    width: float
    is_travel: bool = False

    @property
    def length(self) -> float:
        """Euclidean segment length in mm."""
        return _dist(self.start, self.end)


@dataclass
class Toolpath:
    """Ordered sequence of print and travel segments with optional metadata.

    Parameters
    ----------
    segments : list[PrintSegment]
        Ordered list of extrusion and travel moves.
    switch_events : list[Any], optional
        Material switch events inserted by lag compensation (Phase 2).
    strategy : str, default=""
        Name of the planner strategy used to produce this toolpath.
    metadata : dict[str, Any], optional
        Additional planner diagnostics or provenance data.
    """

    segments: list[PrintSegment]
    switch_events: list[Any] = field(default_factory=list)
    strategy: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def print_segments(self) -> list[PrintSegment]:
        """Return only extruding segments."""
        return [s for s in self.segments if not s.is_travel]

    @property
    def travel_segments(self) -> list[PrintSegment]:
        """Return only non-extruding travel moves."""
        return [s for s in self.segments if s.is_travel]

    @property
    def total_print_length(self) -> float:
        """Total extruded path length in mm."""
        return sum(s.length for s in self.segments if not s.is_travel)

    def implicit_gaps(self, tol: float = 1e-6) -> list[float]:
        """Lengths of gaps between consecutive print segments with no travel move.

        A printer still has to stop extruding and move across such a gap, so it
        counts as a jump even though no travel segment was written for it.
        """
        gaps: list[float] = []
        prev: PrintSegment | None = None
        for seg in self.segments:
            if (
                prev is not None
                and not prev.is_travel
                and not seg.is_travel
                and _dist(prev.end, seg.start) > tol
            ):
                gaps.append(_dist(prev.end, seg.start))
            prev = seg
        return gaps

    @property
    def total_travel_length(self) -> float:
        """Total non-extruding travel length in mm, including implicit gaps."""
        explicit = sum(s.length for s in self.segments if s.is_travel)
        return explicit + sum(self.implicit_gaps())

    @property
    def num_travel_jumps(self) -> int:
        """Number of non-extruding moves, including implicit gaps."""
        explicit = sum(1 for s in self.segments if s.is_travel)
        return explicit + len(self.implicit_gaps())

    @property
    def num_material_switches(self) -> int:
        """Number of material transitions between consecutive print segments."""
        switches = 0
        prev_mat: str | None = None
        for seg in self.segments:
            if seg.is_travel:
                continue
            if prev_mat is not None and seg.material != prev_mat:
                switches += 1
            prev_mat = seg.material
        return switches


def _extract_edge_subgraph(G: nx.Graph, material: str) -> nx.Graph:
    """Return an edge-induced subgraph containing only edges of ``material``."""
    edges = [
        (u, v) for u, v, data in G.edges(data=True) if data.get("material") == material
    ]
    if not edges:
        return nx.Graph()
    sub = G.edge_subgraph(edges).copy()
    return sub


def _pair_odd_vertices(
    subgraph: nx.Graph, odd_nodes: list[int]
) -> list[tuple[int, int]]:
    """Pair odd-degree vertices to minimize total pairing travel distance.

    Uses exact minimum-weight perfect matching for modest vertex counts and
    falls back to deterministic greedy nearest-neighbor pairing for very large
    graphs.
    """
    n_odd = len(odd_nodes)
    if n_odd == 0:
        return []
    if n_odd % 2 != 0:  # pragma: no cover - impossible in any undirected graph
        raise ValueError("Graph cannot have an odd number of odd-degree vertices.")

    sorted_odd = sorted(odd_nodes)
    if n_odd <= 200:
        complete = nx.Graph()
        for i in range(n_odd):
            u = sorted_odd[i]
            pu = _node_pos(subgraph, u)
            for j in range(i + 1, n_odd):
                v = sorted_odd[j]
                pv = _node_pos(subgraph, v)
                complete.add_edge(u, v, weight=_dist(pu, pv))
        matching = nx.algorithms.matching.min_weight_matching(complete)
        return sorted((min(u, v), max(u, v)) for u, v in matching)

    # Fast deterministic fallback for large odd-vertex sets.
    remaining = set(sorted_odd)
    pairs: list[tuple[int, int]] = []
    while remaining:
        u = min(remaining)
        remaining.remove(u)
        pu = _node_pos(subgraph, u)
        v = min(remaining, key=lambda cand: (_dist(pu, _node_pos(subgraph, cand)), cand))
        remaining.remove(v)
        pairs.append((min(u, v), max(u, v)))
    return pairs


def _decompose_component_into_trails(component: nx.Graph) -> list[list[tuple[int, int]]]:
    """Decompose a connected simple graph into minimal edge-disjoint trails.

    Every real edge appears exactly once across the returned trails (no
    duplicate extrusion passes). For a component with ``2k`` odd-degree
    vertices:

    - ``k == 0``: returns 1 Eulerian circuit.
    - ``k == 1``: returns 1 Eulerian path between the 2 odd vertices.
    - ``k >= 2``: adds ``k`` minimum-weight dummy matching edges to form an
      Eulerian multigraph, extracts an Eulerian circuit, and splits at the
      dummy edges to yield exactly ``k`` trails.
    """
    if component.number_of_edges() == 0:
        return []

    odd_nodes = sorted(v for v in component.nodes() if component.degree(v) % 2 == 1)

    if len(odd_nodes) == 0:
        start = min(
            component.nodes(),
            key=lambda v: (_node_pos(component, v)[0], _node_pos(component, v)[1], v),
        )
        return [list(nx.eulerian_circuit(component, source=start))]

    if len(odd_nodes) == 2:
        return [list(nx.eulerian_path(component, source=odd_nodes[0]))]

    # Build multigraph containing real edges plus minimum-weight dummy pairs.
    multi = nx.MultiGraph()
    multi.add_nodes_from(component.nodes(data=True))
    for u, v in sorted((min(a, b), max(a, b)) for a, b in component.edges()):
        multi.add_edge(u, v, is_dummy=False)

    for u, v in _pair_odd_vertices(component, odd_nodes):
        multi.add_edge(u, v, is_dummy=True)

    start_node = min(multi.nodes())
    circuit = list(nx.eulerian_circuit(multi, source=start_node, keys=True))

    # Split the cyclic circuit at every dummy edge.
    trails: list[list[tuple[int, int]]] = []
    current: list[tuple[int, int]] = []
    first_was_dummy = bool(multi.edges[circuit[0]]["is_dummy"])

    for u, v, key in circuit:
        if multi.edges[u, v, key]["is_dummy"]:
            if current:
                trails.append(current)
                current = []
        else:
            current.append((u, v))

    if current:
        if trails and not first_was_dummy:
            # Wrap-around real edges belong to the same continuous trail.
            trails[0] = current + trails[0]
        else:
            trails.append(current)

    return trails


def _reverse_trail(trail: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Reverse an edge trail and flip each directed edge."""
    return [(v, u) for u, v in reversed(trail)]


def _order_trails_nearest_neighbor(
    G: nx.Graph,
    trails: list[list[tuple[int, int]]],
    start_pos: Point2D | None = None,
) -> list[list[tuple[int, int]]]:
    """Order and orient edge trails greedily to minimize travel jumps."""
    if not trails:
        return []

    remaining = list(trails)
    ordered: list[list[tuple[int, int]]] = []

    if start_pos is None:
        # Start from the trail endpoint closest to the origin (0, 0) for determinism.
        current_pos: Point2D = (0.0, 0.0)
    else:
        current_pos = start_pos

    while remaining:
        best_idx = 0
        best_reverse = False
        best_dist = float("inf")

        for idx, trail in enumerate(remaining):
            d_fwd = _dist(current_pos, _node_pos(G, trail[0][0]))
            if d_fwd < best_dist - 1e-12:
                best_dist = d_fwd
                best_idx = idx
                best_reverse = False

            d_rev = _dist(current_pos, _node_pos(G, trail[-1][1]))
            if d_rev < best_dist - 1e-12:
                best_dist = d_rev
                best_idx = idx
                best_reverse = True

        chosen = remaining.pop(best_idx)
        if best_reverse:
            chosen = _reverse_trail(chosen)
        ordered.append(chosen)
        current_pos = _node_pos(G, chosen[-1][1])

    return ordered


def _trails_to_segments(
    G: nx.Graph,
    trails: list[list[tuple[int, int]]],
    current_pos: Point2D | None = None,
) -> tuple[list[PrintSegment], Point2D | None]:
    """Convert ordered directed edge trails into ``PrintSegment`` objects."""
    segments: list[PrintSegment] = []
    pos = current_pos

    for trail in trails:
        for u, v in trail:
            p_start = _node_pos(G, u)
            p_end = _node_pos(G, v)
            data = G.edges[u, v]
            mat = str(data.get("material", "A"))
            width = float(data.get("width", 0.8))

            if pos is not None and not _same_point(pos, p_start):
                segments.append(
                    PrintSegment(
                        start=pos,
                        end=p_start,
                        material=mat,
                        width=0.0,
                        is_travel=True,
                    )
                )
            segments.append(
                PrintSegment(
                    start=p_start,
                    end=p_end,
                    material=mat,
                    width=width,
                    is_travel=False,
                )
            )
            pos = p_end

    return segments, pos


def _plan_subgraph_trails(subgraph: nx.Graph) -> list[list[tuple[int, int]]]:
    """Collect minimal Eulerian trails across all connected components."""
    trails: list[list[tuple[int, int]]] = []
    components = sorted(
        nx.connected_components(subgraph),
        key=lambda comp: (min(comp), len(comp)),
    )
    for comp_nodes in components:
        comp_sub = subgraph.subgraph(comp_nodes)
        if comp_sub.number_of_edges() == 0:
            continue
        trails.extend(_decompose_component_into_trails(comp_sub))
    return trails


def plan_naive_path(
    G: nx.Graph,
    seed: int = 42,
    shuffle: bool = True,
) -> Toolpath:
    """Plan a baseline naive toolpath printing struts one-by-one.

    Iterates over graph edges in an arbitrary (optionally deterministically
    shuffled) order and inserts a rapid travel move whenever consecutive edges
    are disconnected.

    Parameters
    ----------
    G : networkx.Graph
        Lattice graph produced by :mod:`lattice_planner.lattice`.
    seed : int, default=42
        Random seed used when ``shuffle=True`` for deterministic baseline order.
    shuffle : bool, default=True
        If ``True``, shuffle edges deterministically to simulate unordered
        CAD/mesh edge export. If ``False``, preserve graph edge iteration order.

    Returns
    -------
    Toolpath
        Baseline toolpath covering every edge exactly once.
    """
    edges = [(u, v) for u, v in G.edges()]
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(edges)

    trails = [[edge] for edge in edges]
    segments, _ = _trails_to_segments(G, trails, current_pos=None)
    return Toolpath(
        segments=segments,
        strategy="naive",
        metadata={"seed": seed, "shuffle": shuffle, "num_edges": len(edges)},
    )


def plan_greedy_path(
    G: nx.Graph,
    start_pos: Point2D | None = None,
) -> Toolpath:
    """Plan a distance-first greedy baseline: always print the nearest unprinted strut.

    From the current nozzle position, pick the unprinted strut with the closest
    endpoint, print it starting from that endpoint, and repeat. Struts that
    share the current node are picked first (distance zero), so the path keeps
    going while it can. Materials are ignored, which is how a simple
    travel-minimizing planner behaves. This is a fairer baseline than a random
    strut order.

    Parameters
    ----------
    G : networkx.Graph
        Lattice graph produced by :mod:`lattice_planner.lattice`.
    start_pos : tuple[float, float] or None, default=None
        Starting nozzle position in mm. Defaults to ``(0.0, 0.0)``.

    Returns
    -------
    Toolpath
        Baseline toolpath covering every edge exactly once.
    """
    edges = sorted((min(u, v), max(u, v)) for u, v in G.edges())
    remaining = list(edges)
    current: Point2D = (0.0, 0.0) if start_pos is None else start_pos
    trails: list[list[tuple[int, int]]] = []

    while remaining:
        best_idx, best_dir, best_d = 0, (remaining[0][0], remaining[0][1]), float("inf")
        for idx, (u, v) in enumerate(remaining):
            for a, b in ((u, v), (v, u)):
                d = _dist(current, _node_pos(G, a))
                if d < best_d - 1e-12:
                    best_idx, best_dir, best_d = idx, (a, b), d
        remaining.pop(best_idx)
        trails.append([best_dir])
        current = _node_pos(G, best_dir[1])

    segments, _ = _trails_to_segments(G, trails, current_pos=None)
    return Toolpath(
        segments=segments,
        strategy="greedy_nearest",
        metadata={"num_edges": len(edges)},
    )


def plan_optimized_path(
    G: nx.Graph,
    strategy: Strategy = "material_grouped_eulerian",
    start_pos: Point2D | None = None,
) -> Toolpath:
    """Plan a minimized-travel / minimized-switch continuous toolpath.

    Parameters
    ----------
    G : networkx.Graph
        Lattice graph produced by :mod:`lattice_planner.lattice`.
    strategy : {"material_grouped_eulerian", "continuous_multimaterial"}, default="material_grouped_eulerian"
        Path optimization strategy:

        - ``"material_grouped_eulerian"``: partitions ``G`` into single-material
          subgraphs (``G_A``, ``G_B``), decomposes each connected component into
          minimal edge-disjoint Eulerian trails, and chains trails via
          nearest-neighbor ordering with reversible directions. Achieves the
          minimum possible number of material switches (<= 1 for two materials).
        - ``"continuous_multimaterial"``: decomposes the full multimaterial
          graph ``G`` jointly into minimal Eulerian trails, allowing continuous
          printing across ``A <-> B`` boundaries to minimize travel moves.
    start_pos : tuple[float, float] or None, default=None
        Optional starting printhead coordinate in mm. Defaults to ``(0.0, 0.0)``
        for deterministic ordering.

    Returns
    -------
    Toolpath
        Optimized toolpath covering every lattice strut exactly once.
    """
    if strategy not in _VALID_STRATEGIES:
        raise ValueError(
            f"Unknown strategy={strategy!r}. Expected one of {_VALID_STRATEGIES}."
        )

    if G.number_of_edges() == 0:
        return Toolpath(segments=[], strategy=strategy, metadata={"num_edges": 0})

    if strategy == "continuous_multimaterial":
        trails = _plan_subgraph_trails(G)
        ordered = _order_trails_nearest_neighbor(G, trails, start_pos=start_pos)
        segments, _ = _trails_to_segments(G, ordered, current_pos=None)
        return Toolpath(
            segments=segments,
            strategy=strategy,
            metadata={
                "num_edges": G.number_of_edges(),
                "num_trails": len(ordered),
            },
        )

    # Strategy: "material_grouped_eulerian"
    materials = sorted({str(d.get("material", "A")) for _, _, d in G.edges(data=True)})
    subgraphs = {m: _extract_edge_subgraph(G, m) for m in materials}
    trails_by_mat = {m: _plan_subgraph_trails(sub) for m, sub in subgraphs.items()}

    # Evaluate material ordering (A->B vs B->A for two materials) and pick min travel.
    candidate_orders: list[list[str]]
    if len(materials) == 2:
        candidate_orders = [materials, list(reversed(materials))]
    else:
        candidate_orders = [materials]

    best_segments: list[PrintSegment] | None = None
    best_travel = float("inf")
    best_order: list[str] = materials
    best_num_trails = 0

    for order in candidate_orders:
        all_segments: list[PrintSegment] = []
        cursor = start_pos
        n_trails = 0
        for mat in order:
            ordered = _order_trails_nearest_neighbor(
                subgraphs[mat], trails_by_mat[mat], start_pos=cursor
            )
            n_trails += len(ordered)
            segs, cursor = _trails_to_segments(subgraphs[mat], ordered, current_pos=cursor)
            all_segments.extend(segs)

        total_travel = sum(s.length for s in all_segments if s.is_travel)
        if total_travel < best_travel - 1e-12:
            best_travel = total_travel
            best_segments = all_segments
            best_order = order
            best_num_trails = n_trails

    assert best_segments is not None
    return Toolpath(
        segments=best_segments,
        strategy=strategy,
        metadata={
            "num_edges": G.number_of_edges(),
            "num_trails": best_num_trails,
            "material_order": best_order,
        },
    )
