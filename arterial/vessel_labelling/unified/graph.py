#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import numpy as np
import torch
from torch_geometric.data import Data

# Unified class set: the 14 extracranial classes of the legacy and ResGAT models, then the intracranial ones.
# ICA is one class per side (neck to terminal bifurcation); ACA is one midline class (A1, A2, A3).
UNIFIED_CLASSES = ["other", "AA", "BT", "RCCA", "LCCA", "RSA", "LSA", "RVA", "LVA", "RICA", "LICA", "RECA", "LECA", "BA",
                   "RPCA", "LPCA", "RMCA", "LMCA", "RPcom", "LPcom", "Acom", "ACA"]
# The 14 classes of the extracranial models (ids 0-13), which feature extraction and access prediction use
EXTRACRANIAL_CLASSES = UNIFIED_CLASSES[:14]

def to_extracranial(vessel_type_name):
    """
    Maps a vessel type name to the 14 extracranial classes: intracranial classes become "other".

    Parameters
    ----------
    vessel_type_name : string
        Vessel type name (UNIFIED_CLASSES).

    Returns
    -------
    vessel_type : int
        Extracranial vessel type id.
    vessel_type_name : string
        Extracranial vessel type name.

    """
    if vessel_type_name in EXTRACRANIAL_CLASSES:
        return EXTRACRANIAL_CLASSES.index(vessel_type_name), vessel_type_name
    return 0, "other"
# Points are resampled at FEATURE_SPACING_MM for the segment features and stored at POINT_SPACING_MM, so that
# VMTK (~0.3 mm) and skeleton (voxel) centerlines give the same features
FEATURE_SPACING_MM = 0.5
POINT_SPACING_MM = 1.0
FEATURE_NAMES = ["length", "mean radius", "min radius", "max radius", "tortuosity", "number of points", "min end degree", "max end degree",
                 "pos x", "pos y", "pos z", "direction x", "direction y", "direction z", "z extent"]

class DenseSegData(Data):
    """
    Data with a segment graph (x, edge_index) and a dense point graph (dense_*), batched consistently.

    """
    def __inc__(self, key, value, *args, **kwargs):
        if key in ("dense_edge_index", "pool_point"):
            return self.dense_pos.size(0)
        if key == "pool_seg":
            return self.num_nodes
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "dense_edge_index":
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)

def resample_polyline(points, radii, spacing_mm, min_intervals = 2):
    """
    Resamples a polyline at about spacing_mm by linear interpolation along arc length, keeping both ends.

    Parameters
    ----------
    points : numpy.array
        Point coordinates (n x 3, mm).
    radii : numpy.array
        Radius at each point (mm).
    spacing_mm : float
        Target spacing (mm).
    min_intervals : int, optional
        Minimum number of intervals, so every segment has an interior point. The default is 2.

    Returns
    -------
    points : numpy.array
        Resampled points.
    radii : numpy.array
        Resampled radii.

    """
    points, radii = np.asarray(points, float), np.asarray(radii, float).reshape(-1)
    keep = np.concatenate([[True], np.linalg.norm(np.diff(points, axis = 0), axis = 1) > 1e-9])
    points, radii = points[keep], radii[keep]
    if len(points) == 1:
        points, radii = np.vstack([points, points]), np.concatenate([radii, radii])
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis = 0), axis = 1))])
    n = max(min_intervals, int(round(s[-1] / spacing_mm)))
    t = np.linspace(0.0, s[-1], n + 1)
    return np.stack([np.interp(t, s, points[:, k]) for k in range(3)], axis = 1), np.interp(t, s, radii)

def segments_from_nx_graph(graph):
    """
    Reads the centerline segments of a networkx segments graph (one edge per segment, with
    "coordinate_array" and "radius_array"), as built by Arterial's VMTK centerline extraction.

    Parameters
    ----------
    graph : networkx.Graph
        Segments graph.

    Returns
    -------
    segments : list
        One (node_a, node_b, points, radii) tuple per edge, in edge order.

    """
    segments = []
    for u, v, e in graph.edges(data = True):
        p = np.asarray(e["coordinate_array"], float)
        r = np.asarray(e["radius_array"], float).reshape(-1)[:len(p)]
        # networkx does not keep the (u, v) order of an edge: orient the points from u to v by the node positions
        if "pos" in graph.nodes[u] and "pos" in graph.nodes[v] and \
                np.linalg.norm(np.asarray(graph.nodes[v]["pos"], float) - p[0]) < np.linalg.norm(np.asarray(graph.nodes[u]["pos"], float) - p[0]):
            p, r = p[::-1].copy(), r[::-1].copy()
        segments.append((u, v, p, r))
    return segments

def build_segment_graph(segments):
    """
    Builds the segment graph of the unified labeller: one node per segment, connected to every segment
    that shares one of its end nodes (line graph), with 15 orientation-free features.

    Features (FEATURE_NAMES): length, mean / min / max radius, tortuosity (length / chord), number of points
    at FEATURE_SPACING_MM, sorted end degrees, centroid relative to the point centroid of the graph (replaced
    by a head reference in to_data), unit chord direction (pointing up), z extent.

    Parameters
    ----------
    segments : list
        One (node_a, node_b, points, radii) tuple per segment, points in world mm (any translation of RAS).

    Returns
    -------
    graph : dict
        x (n x 15), edge_index, pos (centroids relative to center), center, points and radii (resampled at
        POINT_SPACING_MM) and ends (n x 2 node ids), as torch tensors.

    """
    ends = np.array([[a, b] for a, b, _p, _r in segments], dtype = np.int64).reshape(-1, 2)
    _, ends = np.unique(ends, return_inverse = True)
    ends = ends.reshape(-1, 2)
    deg = np.bincount(ends.reshape(-1))
    fine = [resample_polyline(p, r, FEATURE_SPACING_MM) for _a, _b, p, r in segments]
    center = np.concatenate([p for p, _r in fine]).mean(0)
    X, pos = [], []
    for (a, b), (p, r) in zip(ends, fine):
        length = float(np.linalg.norm(np.diff(p, axis = 0), axis = 1).sum())
        chord = p[-1] - p[0]
        if chord[2] < 0:
            chord = -chord
        cn = np.linalg.norm(chord)
        X.append([length, r.mean(), r.min(), r.max(), length / max(cn, 1e-3), len(p), min(deg[a], deg[b]), max(deg[a], deg[b]),
                  *(p.mean(0) - center), *(chord / max(cn, 1e-6)), np.ptp(p[:, 2])])
        pos.append(p.mean(0) - center)
    node_segs = {}
    for i, (a, b) in enumerate(ends):
        node_segs.setdefault(a, []).append(i); node_segs.setdefault(b, []).append(i)
    edges = sorted({(i, j) for ids in node_segs.values() for i in ids for j in ids if i != j})
    stored = [resample_polyline(p, r, POINT_SPACING_MM) for _a, _b, p, r in segments]
    return dict(x = torch.tensor(np.array(X), dtype = torch.float32).reshape(-1, len(FEATURE_NAMES)),
                edge_index = torch.tensor(edges, dtype = torch.long).reshape(-1, 2).T.contiguous(),
                pos = torch.tensor(np.array(pos), dtype = torch.float32).reshape(-1, 3), center = torch.tensor(center, dtype = torch.float32),
                points = [torch.tensor(p, dtype = torch.float32) for p, _r in stored], radii = [torch.tensor(r, dtype = torch.float32) for _p, r in stored],
                ends = torch.tensor(ends, dtype = torch.long))

def reference(graph, head_mm = 120.0):
    """
    Position reference shared by head-only and head-and-neck graphs: x, y = length-weighted centroid of the
    segments in the top head_mm of the graph, z = top of the graph.

    Parameters
    ----------
    graph : dict
        Segment graph (build_segment_graph).
    head_mm : float, optional
        Height of the top part used for x, y (mm). The default is 120.0.

    Returns
    -------
    ref : torch.Tensor
        Reference point (world mm).

    """
    c = graph["pos"] + graph["center"]
    top = float((c[:, 2] + graph["x"][:, 14] / 2).max())
    head = c[:, 2] >= top - head_mm
    w = graph["x"][head, 0:1]
    return torch.tensor([*((c[head, :2] * w).sum(0) / w.sum()).tolist(), top])

def build_dense_graph(graph, spacing_mm = 2.0):
    """
    Builds the dense centerline-point graph of a segment graph: each segment resampled every spacing_mm,
    consecutive points linked, segment ends merged into one junction point per node.

    Parameters
    ----------
    graph : dict
        Segment graph (build_segment_graph).
    spacing_mm : float, optional
        Point spacing (mm). The default is 2.0.

    Returns
    -------
    dense : dict
        pos, radius, tangent and junction flag per point, edge_index (both directions), pool_point / pool_seg
        (the interior points of each segment and their segment), and arc (position of each interior point
        along its segment, 0 to 1), as torch tensors.

    """
    node_ids = graph["ends"].unique()
    node_of = {int(n): i for i, n in enumerate(node_ids.tolist())}
    n_nodes = len(node_ids)
    junction_pos, junction_rad, junction_n = np.zeros((n_nodes, 3)), np.zeros(n_nodes), np.zeros(n_nodes)
    pos, rad, edges, pool_point, pool_seg, arc = [], [], [], [], [], []
    count = n_nodes
    for s, ((a, b), p, r) in enumerate(zip(graph["ends"].tolist(), graph["points"], graph["radii"])):
        p, r = p.numpy().astype(float), r.numpy().astype(float)
        a, b = node_of[a], node_of[b]
        for j, k in ((a, 0), (b, -1)):
            junction_pos[j] += p[k]; junction_rad[j] += r[k]; junction_n[j] += 1
        q, qr = resample_polyline(p, r, spacing_mm)
        chain = [a] + list(range(count, count + len(q) - 2)) + [b]
        pos.append(q[1:-1]); rad.append(qr[1:-1])
        arc.append(np.linspace(0.0, 1.0, len(q))[1:-1])
        pool_point += chain[1:-1]; pool_seg += [s] * (len(q) - 2)
        edges += list(zip(chain[:-1], chain[1:]))
        count += len(q) - 2
    pos = np.concatenate([junction_pos / junction_n[:, None]] + pos)
    rad = np.concatenate([junction_rad / junction_n] + rad)
    edges = np.asarray(edges, dtype = np.int64).reshape(-1, 2)
    tangent = np.zeros_like(pos)
    np.add.at(tangent, edges[:, 0], pos[edges[:, 1]] - pos[edges[:, 0]])
    np.add.at(tangent, edges[:, 1], pos[edges[:, 1]] - pos[edges[:, 0]])
    tangent /= np.maximum(np.linalg.norm(tangent, axis = 1, keepdims = True), 1e-9)
    edges = np.concatenate([edges, edges[:, ::-1]])
    return dict(pos = torch.tensor(pos, dtype = torch.float32), radius = torch.tensor(rad, dtype = torch.float32),
                tangent = torch.tensor(tangent, dtype = torch.float32), junction = (torch.arange(len(pos)) < n_nodes).float(),
                edge_index = torch.tensor(edges.T.copy()), pool_point = torch.tensor(pool_point, dtype = torch.long),
                pool_seg = torch.tensor(pool_seg, dtype = torch.long), arc = torch.tensor(np.concatenate(arc) if arc else np.zeros(0), dtype = torch.float32))

def to_data(graph, mean, std, head_mm = 120.0, dense = None):
    """
    Converts a segment graph into model input: positions relative to the head reference, features
    normalized with the training statistics; with a dense graph, also the point graph (DenseSegData), with
    positions on the segment position scale (std[8]) and radii on the mean-radius scale (column 1).

    Parameters
    ----------
    graph : dict
        Segment graph (build_segment_graph).
    mean, std : torch.Tensor
        Feature normalization of the trained model.
    head_mm : float, optional
        See reference. The default is 120.0.
    dense : dict, optional
        Dense point graph (build_dense_graph) for the two-level models. The default is None.

    Returns
    -------
    data : torch_geometric.data.Data or DenseSegData
        Model input.

    """
    x = graph["x"].clone()
    ref = reference(graph, head_mm)
    x[:, 8:11] = graph["pos"] + graph["center"] - ref
    if dense is None:
        return Data(x = (x - mean) / std, edge_index = graph["edge_index"], num_nodes = len(x))
    dense_x = torch.cat([(dense["pos"] - ref) / std[8], ((dense["radius"] - mean[1]) / std[1]).view(-1, 1), dense["tangent"], dense["junction"].view(-1, 1)], 1)
    return DenseSegData(x = (x - mean) / std, edge_index = graph["edge_index"], num_nodes = len(x), dense_x = dense_x, dense_pos = dense["pos"],
                        dense_edge_index = dense["edge_index"], pool_point = dense["pool_point"], pool_seg = dense["pool_seg"])
