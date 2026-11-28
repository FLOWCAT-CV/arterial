#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import unittest

import networkx as nx
import numpy as np
import torch
from torch_geometric.loader import DataLoader

from arterial.vessel_labelling.unified.graph import (UNIFIED_CLASSES, FEATURE_NAMES, build_segment_graph, build_dense_graph,
                                                     segments_from_nx_graph, reference, to_data)
from arterial.vessel_labelling.models import ResGAT, DenseTwoLevel, DensePointTwoLevel


def tube_mask(radius_vox=3):
    # A vertical trunk that splits into two branches, 1 mm voxels
    shape = (60, 60, 90)
    zz, yy, xx = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    mask = np.zeros(shape, bool)
    def tube(p0, p1):
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        v = np.stack([zz, yy, xx], -1) - p0
        t = np.clip((v @ d) / (d @ d), 0, 1)
        return np.linalg.norm(v - t[..., None] * d, axis=-1) <= radius_vox
    mask |= tube((30, 30, 5), (30, 30, 45))
    mask |= tube((30, 30, 45), (12, 30, 85))
    mask |= tube((30, 30, 45), (48, 30, 85))
    return mask


def y_segments():
    # Three segments meeting at node 1, in mm (z up)
    trunk = np.c_[np.zeros(41), np.zeros(41), np.linspace(0, 40, 41)]
    left = np.c_[-np.linspace(0, 20, 31), np.zeros(31), np.linspace(40, 70, 31)]
    right = np.c_[np.linspace(0, 20, 31), np.zeros(31), np.linspace(40, 70, 31)]
    return [(0, 1, trunk, np.full(41, 3.0)), (1, 2, left, np.full(31, 2.0)), (1, 3, right, np.full(31, 2.0))]


class TestUnifiedGraph(unittest.TestCase):

    def test_segment_graph_features_and_line_graph_edges(self):
        g = build_segment_graph(y_segments())
        self.assertEqual(tuple(g["x"].shape), (3, len(FEATURE_NAMES)))
        self.assertAlmostEqual(float(g["x"][0, 0]), 40.0, places=3)                         # length
        self.assertAlmostEqual(float(g["x"][0, 1]), 3.0, places=5)                          # mean radius
        self.assertEqual(g["x"][:, 6:8].tolist(), [[1.0, 3.0]] * 3)                          # end degrees
        self.assertTrue(torch.all(g["x"][:, 13] > 0))                                        # chord points up
        self.assertEqual(set(map(tuple, g["edge_index"].T.tolist())), {(i, j) for i in range(3) for j in range(3) if i != j})
        # stored points every 1 mm, ends kept
        self.assertEqual(len(g["points"][0]), 41)
        self.assertTrue(torch.allclose(g["points"][1][-1], torch.tensor([-20.0, 0.0, 70.0])))

    def test_features_do_not_depend_on_point_spacing(self):
        coarse = build_segment_graph(y_segments())
        fine = [(a, b, *map(np.asarray, zip(*[(p0 + (p1 - p0) * t, r0) for p0, p1, r0 in zip(p[:-1], p[1:], r[:-1]) for t in (0, 0.25, 0.5, 0.75)])))
                for a, b, p, r in y_segments()]
        fine = [(a, b, np.vstack([p, q[-1]]), np.r_[r, s[-1]]) for (a, b, p, r), (_a, _b, q, s) in zip(fine, y_segments())]
        self.assertTrue(torch.allclose(coarse["x"], build_segment_graph(fine)["x"], atol=1e-4))

    def test_nx_graph_segments_and_head_reference(self):
        nx_graph = nx.Graph()
        for a, b, p, r in y_segments():
            nx_graph.add_edge(a, b, coordinate_array=p, radius_array=r)
        g = build_segment_graph(segments_from_nx_graph(nx_graph))
        self.assertEqual(len(g["x"]), 3)
        self.assertAlmostEqual(float(reference(g)[2]), 70.0, places=3)

    def test_dense_graph_pools_interior_points(self):
        g = build_segment_graph(y_segments())
        d = build_dense_graph(g, 2.0)
        self.assertEqual(int(d["junction"].sum()), 4)
        self.assertEqual(sorted(torch.bincount(d["pool_seg"]).tolist()), [17, 17, 19])   # 36 mm branches, 40 mm trunk
        self.assertTrue(torch.all((d["arc"] > 0) & (d["arc"] < 1)))

    def test_models_run_on_a_batch(self):
        g = build_segment_graph(y_segments())
        mean, std = torch.zeros(15), torch.ones(15)
        data = [to_data(g, mean, std, dense=build_dense_graph(g, 2.0)) for _ in range(2)]
        batch = next(iter(DataLoader(data, batch_size=2)))
        segment_model = ResGAT(2 * 16 + 15, 16, len(UNIFIED_CLASSES), 3, norm="batch_norm")
        model = DensePointTwoLevel(segment_model, len(UNIFIED_CLASSES), dense_hidden=16, dense_layers=2).eval()
        logits, point_logits = model(batch)
        self.assertEqual(tuple(logits.shape), (6, len(UNIFIED_CLASSES)))
        self.assertEqual(point_logits.shape[0], len(batch.pool_point))
        plain = DenseTwoLevel(ResGAT(2 * 16 + 15, 16, len(UNIFIED_CLASSES), 3), dense_hidden=16, dense_layers=2).eval()
        self.assertEqual(tuple(plain(batch).shape), (6, len(UNIFIED_CLASSES)))


class TestSkeletonSegments(unittest.TestCase):

    def test_bifurcating_tube_gives_three_segments(self):
        from arterial.vessel_labelling.unified.skeleton import skeleton_segments
        segments = skeleton_segments(tube_mask(), np.eye(4))
        self.assertEqual(len(segments), 3)
        nodes = [n for a, b, _p, _r in segments for n in (a, b)]
        self.assertEqual(max(nodes.count(n) for n in nodes), 3)                              # one bifurcation
        for _a, _b, p, r in segments:
            self.assertEqual(len(p), len(r))
            self.assertTrue(2.0 < float(np.median(r)) < 4.5)                                 # tube radius 3 mm
        self.assertAlmostEqual(sum(float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()) for *_x, p, _r in segments), 40 + 2 * np.hypot(18, 40), delta=12)


if __name__ == "__main__":
    unittest.main()
