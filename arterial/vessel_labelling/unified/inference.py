#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import numpy as np
import torch
import torch.nn.functional as F

from arterial import model_registry
from arterial.io.load_and_save_operations import load_json
from arterial.vessel_labelling.models import ResGAT, DensePointTwoLevel
from arterial.vessel_labelling.preprocessing.utils import extract_features_for_labelling
from arterial.vessel_labelling.unified.graph import segments_from_nx_graph, build_segment_graph, build_dense_graph, to_data, arc_length
from arterial.vessel_labelling.unified.split import label_runs, cut_polyline

def load_unified_model(checkpoint_path, device):
    """
    Loads a unified labelling model (DensePointTwoLevel) with its input normalization.

    Checkpoints are dicts with "state_dict", "init_kwargs" ({"segment": ResGAT kwargs, "dense": DenseTwoLevel
    kwargs, "num_classes", "point_layers"}), "model_class", "mean", "std", "head_mm" and "dense_spacing_mm".

    Parameters
    ----------
    checkpoint_path : string or path-like object
        Path to the checkpoint (model_weights.pth).
    device : torch.device
        Device to load the model on.

    Returns
    -------
    model : torch.nn.Module
        Model in evaluation mode.
    checkpoint : dict
        The checkpoint (normalization and graph settings).

    """
    # normalization stays on the CPU, where the input graphs are built
    checkpoint = torch.load(checkpoint_path, map_location = "cpu", weights_only = False)
    if checkpoint.get("model_class") != "DensePointTwoLevel":
        raise ValueError(f"Unknown model_class {checkpoint.get('model_class')} in {checkpoint_path}.")
    kwargs = checkpoint["init_kwargs"]
    segment_model = ResGAT(**kwargs["segment"])
    model = DensePointTwoLevel(segment_model, kwargs["num_classes"], point_layers = kwargs["point_layers"], **kwargs["dense"])
    model.load_state_dict(checkpoint["state_dict"], strict = True)
    model.to(device)
    model.eval()
    return model, checkpoint

def predict_unified_vessel_types(graph, model_dir = "unified_point", ensemble = True, split_segments = True, min_run_mm = 6.0):
    """
    Labels a segments graph with the unified labeller (22 intra- and extracranial classes), from segment
    and centerline-point predictions. Each segment gets the label of the segment output; with split_segments,
    a segment whose points change label (runs of at least min_run_mm) is split into one edge per run, at the
    midpoint between runs, so that e.g. an ICA segment that continues into the MCA gets both labels.

    Edges get vessel_type, vessel_type_name, vessel_type_probability (mean probability of the label) and
    point_vessel_type (label of each coordinate_array point, before run merging). Split edges keep the
    original cell_id on their first piece; the other pieces get new cell_ids (after the largest one) and
    parent_cell_id, and the new nodes have pos and radius.

    Parameters
    ----------
    graph : networkx.Graph
        Segments graph (edges with cell_id, coordinate_array and radius_array; nodes with pos).
    model_dir : string, optional
        Weights directory inside models/vessel_labelling. The default is "unified_point".
    ensemble : bool, optional
        Average the 5 models in fold_0..fold_4 (otherwise model_weights.pth). The default is True.
    split_segments : bool, optional
        Split segments where the point labels change. The default is True.
    min_run_mm : float, optional
        Shorter point runs are merged into a neighbouring run. The default is 6.0.

    Returns
    -------
    predicted_graph : networkx.Graph
        Labelled graph.

    """
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dataset_description = load_json(model_registry.model_path("vessel_labelling", model_dir, "dataset.json"))
    names = dataset_description["edge_labels_dict"]
    paths = [model_registry.model_path("vessel_labelling", model_dir, f"fold_{k}", "model_weights.pth") for k in range(5)] if ensemble \
        else [model_registry.model_path("vessel_labelling", model_dir, "model_weights.pth")]
    segments = segments_from_nx_graph(graph)
    segment_graph = build_segment_graph(segments)
    seg_prob, point_prob, dense = 0.0, 0.0, None
    with torch.no_grad():
        for path in paths:
            model, checkpoint = load_unified_model(path, device)
            if dense is None:
                spacing = checkpoint["dense_spacing_mm"]
                dense = build_dense_graph(segment_graph, spacing)
            data = to_data(segment_graph, checkpoint["mean"], checkpoint["std"], checkpoint["head_mm"], dense).to(device)
            logits, point_logits = model(data)
            seg_prob = seg_prob + F.softmax(logits, 1).cpu().numpy() / len(paths)
            point_prob = point_prob + F.softmax(point_logits, 1).cpu().numpy() / len(paths)
    return label_segments_graph(graph, segments, seg_prob, point_prob, dense["pool_seg"].numpy(), dense["arc"].numpy(), spacing, names,
                                split_segments, min_run_mm)

def label_segments_graph(graph, segments, seg_prob, point_prob, pool_seg, arc, spacing_mm, names, split_segments = True, min_run_mm = 6.0):
    """
    Writes segment and point predictions into a copy of the segments graph, splitting segments where the
    point labels change (see predict_unified_vessel_types).

    Parameters
    ----------
    graph : networkx.Graph
        Segments graph.
    segments : list
        segments_from_nx_graph(graph): (u, v, points, radii) per edge, points oriented from u to v.
    seg_prob : numpy.array
        Class probabilities per segment (segments x classes).
    point_prob : numpy.array
        Class probabilities per interior dense point (points x classes).
    pool_seg, arc : numpy.array
        Segment of each interior dense point and its position along the segment (0 to 1), in order.
    spacing_mm : float
        Dense point spacing (mm).
    names : dict
        Class names by str(class id).
    split_segments : bool, optional
        Split segments where the point labels change. The default is True.
    min_run_mm : float, optional
        Shorter point runs are merged into a neighbouring run. The default is 6.0.

    Returns
    -------
    predicted_graph : networkx.Graph
        Labelled graph.

    """
    edges = list(graph.edges(data = True))
    predicted_graph = graph.copy()
    next_cell_id = max(int(e["cell_id"]) for _u, _v, e in edges) + 1
    next_node = max(predicted_graph.nodes) + 1
    split = False
    # interior points are stored segment by segment, in order along each segment
    bounds = np.r_[0, np.cumsum(np.bincount(pool_seg, minlength = len(edges)))]
    for s, ((u, v, e), (_a, _b, p, r)) in enumerate(zip(edges, segments)):
        P, t = point_prob[bounds[s]:bounds[s + 1]], arc[bounds[s]:bounds[s + 1]]
        runs = label_runs(P, spacing_mm, min_run_mm) if split_segments and len(P) else []
        if len(runs) <= 1:
            label = int(seg_prob[s].argmax())
            # label of each point of p, from the nearest interior point along the segment, in the order of coordinate_array
            s_p = arc_length(p)
            point_labels = P[np.abs((s_p / max(s_p[-1], 1e-9))[:, None] - t[None]).argmin(1)].argmax(1) if len(P) else np.full(len(p), label)
            if not np.array_equal(p, np.asarray(e["coordinate_array"], float)):
                point_labels = point_labels[::-1].copy()
            predicted_graph[u][v].update(vessel_type = label, vessel_type_name = names[str(label)], vessel_type_probability = float(seg_prob[s, label]),
                                         point_vessel_type = point_labels)
            continue
        split = True
        pieces = cut_polyline(p, r, [(t[b - 1] + t[b]) / 2 for _a, b, _l in runs[:-1]])
        chain = [u] + list(range(next_node, next_node + len(pieces) - 1)) + [v]
        next_node += len(pieces) - 1
        predicted_graph.remove_edge(u, v)
        for k, ((pp, rr), (a, b, label)) in enumerate(zip(pieces, runs)):
            if k > 0:
                predicted_graph.add_node(chain[k], pos = pp[0], radius = rr[0])
            cell_id = int(e["cell_id"]) if k == 0 else next_cell_id
            next_cell_id += k > 0
            predicted_graph.add_edge(chain[k], chain[k + 1], cell_id = cell_id, parent_cell_id = int(e["cell_id"]), coordinate_array = pp, radius_array = rr,
                                     vessel_type = int(label), vessel_type_name = names[str(label)], vessel_type_probability = float(P[a:b, label].mean()),
                                     point_vessel_type = np.full(len(pp), int(label)))
    if split:
        # segment features of the new edges (as build_nx_graph_from_segments_array)
        predicted_graph = extract_features_for_labelling(predicted_graph)
    return predicted_graph
