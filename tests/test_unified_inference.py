#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import os
import json
import argparse
import unittest
from unittest import mock

import numpy as np
import nibabel as nib
import networkx as nx
import torch

from helpers import ArterialTestCase
from arterial.vessel_labelling.models import ResGAT, DensePointTwoLevel
from arterial.vessel_labelling.unified.graph import UNIFIED_CLASSES, FEATURE_NAMES, segments_from_nx_graph
from arterial.vessel_labelling.unified.split import label_runs, cut_polyline
from arterial.vessel_labelling.unified.inference import label_segments_graph
from arterial.vessel_labelling.inference import perform_inference, check_model_version
from arterial.vessel_labelling.vessel_labeller import VesselLabeller
from arterial.io.load_and_save_operations import save_numpy
from test_unified_graph import tube_mask

NAMES = {str(i): c for i, c in enumerate(UNIFIED_CLASSES)}


def write_unified_weights(models_dir):
    # Randomly initialised unified point model in the layout of models/vessel_labelling/unified_point
    out = os.path.join(models_dir, "vessel_labelling", "unified_point")
    init_kwargs = dict(segment=dict(in_channels=2 * 8 + len(FEATURE_NAMES), hidden_channels=8, out_channels=len(UNIFIED_CLASSES), num_layers=2, norm="batch_norm"),
                       dense=dict(dense_in=8, dense_hidden=8, dense_layers=2), num_classes=len(UNIFIED_CLASSES), point_layers=1)
    for k, sub in enumerate(["fold_0", "fold_1", "fold_2", "fold_3", "fold_4", ""]):
        torch.manual_seed(k)
        model = DensePointTwoLevel(ResGAT(**init_kwargs["segment"]), len(UNIFIED_CLASSES), point_layers=1, **init_kwargs["dense"])
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        torch.save(dict(state_dict=model.state_dict(), init_kwargs=init_kwargs, model_class="DensePointTwoLevel", mean=torch.zeros(len(FEATURE_NAMES)),
                        std=torch.full((len(FEATURE_NAMES),), 10.0), head_mm=120.0, dense_spacing_mm=2.0), os.path.join(out, sub, "model_weights.pth"))
    with open(os.path.join(out, "dataset.json"), "w") as f:
        json.dump(dict(graph="unified", edge_labels_dict=NAMES, num_edge_classes=len(UNIFIED_CLASSES)), f)


def y_segments_array():
    # Trunk and two branches meeting at (0, 0, 40), in the centerline_segments_array format (mm)
    trunk = np.c_[np.zeros(41), np.zeros(41), np.linspace(0, 40, 41)]
    left = np.c_[-np.linspace(0, 20, 31), np.zeros(31), np.linspace(40, 70, 31)]
    right = np.c_[np.linspace(0, 20, 31), np.zeros(31), np.linspace(40, 70, 31)]
    array = np.empty((3, 2), dtype=object)
    for i, p in enumerate([trunk, left, right]):
        array[i, 0], array[i, 1] = p, np.full(len(p), 2.0)
    return array


def straight_graph(n_points=41, cell_id=4):
    graph = nx.Graph()
    p = np.c_[np.zeros(n_points), np.zeros(n_points), np.linspace(0, n_points - 1, n_points)]
    graph.add_node(0, pos=p[0], radius=2.0)
    graph.add_node(1, pos=p[-1], radius=2.0)
    graph.add_edge(0, 1, cell_id=cell_id, coordinate_array=p, radius_array=np.full(n_points, 2.0))
    return graph


class TestRuns(unittest.TestCase):

    def one_hot(self, labels):
        prob = np.full((len(labels), len(UNIFIED_CLASSES)), 0.01)
        prob[np.arange(len(labels)), labels] = 0.9
        return prob

    def test_short_runs_are_merged(self):
        runs = label_runs(self.one_hot([9] * 6 + [16] + [9] * 6), spacing_mm=2.0)
        self.assertEqual(runs, [(0, 13, 9)])

    def test_long_runs_are_kept(self):
        runs = label_runs(self.one_hot([9] * 6 + [16] * 6), spacing_mm=2.0)
        self.assertEqual(runs, [(0, 6, 9), (6, 12, 16)])

    def test_cut_polyline_shares_cut_points(self):
        p = np.c_[np.zeros(11), np.zeros(11), np.arange(11.0)]
        pieces = cut_polyline(p, np.arange(11.0), [0.25, 0.75])
        self.assertEqual(len(pieces), 3)
        self.assertTrue(np.allclose(pieces[0][0][-1], [0, 0, 2.5]))
        self.assertTrue(np.allclose(pieces[1][0][0], pieces[0][0][-1]))
        self.assertTrue(np.allclose(pieces[2][0][-1], p[-1]))
        self.assertAlmostEqual(float(pieces[1][1][0]), 2.5)
        # a cut on an input point is not duplicated
        on_point = cut_polyline(p, np.arange(11.0), [0.5])
        self.assertEqual([len(q) for q, _r in on_point], [6, 6])


class TestLabelSegmentsGraph(unittest.TestCase):

    def predict(self, graph, point_labels, segment_label=9, split=True):
        n = len(point_labels)
        point_prob = np.full((n, len(UNIFIED_CLASSES)), 0.01)
        point_prob[np.arange(n), point_labels] = 0.9
        seg_prob = np.full((1, len(UNIFIED_CLASSES)), 0.01)
        seg_prob[0, segment_label] = 0.9
        arc = np.linspace(0, 1, n + 2)[1:-1]
        return label_segments_graph(graph, segments_from_nx_graph(graph), seg_prob, point_prob, np.zeros(n, int), arc, 2.0, NAMES, split)

    def test_segment_with_one_run_keeps_the_segment_label(self):
        pred = self.predict(straight_graph(), [9] * 19, segment_label=10)
        self.assertEqual(len(pred.edges), 1)
        self.assertEqual(pred[0][1]["vessel_type_name"], "LICA")
        self.assertEqual(len(pred[0][1]["point_vessel_type"]), 41)

    def test_two_runs_split_the_segment(self):
        pred = self.predict(straight_graph(), [9] * 10 + [16] * 9)
        self.assertEqual(len(pred.edges), 2)
        self.assertTrue(nx.is_connected(pred))
        by_name = {e["vessel_type_name"]: e for _u, _v, e in pred.edges(data=True)}
        self.assertEqual(set(by_name), {"RICA", "RMCA"})
        self.assertEqual(by_name["RICA"]["cell_id"], 4)
        self.assertEqual(by_name["RMCA"]["cell_id"], 5)
        self.assertEqual({e["parent_cell_id"] for e in by_name.values()}, {4})
        # cut between the two runs (20 mm along the 40 mm segment), at a new node with a position
        new_node = (set(pred.nodes) - {0, 1}).pop()
        self.assertAlmostEqual(float(pred.nodes[new_node]["pos"][2]), 20.0, delta=1.5)
        # every input point is kept once, the cut point is shared
        steps = np.concatenate([np.linalg.norm(np.diff(e["coordinate_array"], axis=0), axis=1) for e in by_name.values()])
        self.assertTrue(np.all(steps > 1e-9))
        self.assertAlmostEqual(float(steps.sum()), 40.0, places=6)

    def test_no_split_when_disabled(self):
        pred = self.predict(straight_graph(), [9] * 10 + [16] * 9, split=False)
        self.assertEqual(len(pred.edges), 1)
        self.assertEqual(sorted(set(pred[0][1]["point_vessel_type"].tolist())), [9, 16])

    def test_reversed_edge_points_are_labelled_in_their_order(self):
        graph = straight_graph()
        e = graph[0][1]
        e["coordinate_array"], e["radius_array"] = e["coordinate_array"][::-1].copy(), e["radius_array"][::-1].copy()
        nx.set_node_attributes(graph, {0: graph.nodes[1]["pos"], 1: graph.nodes[0]["pos"]}, "pos")
        pred = self.predict(graph, [9] * 10 + [16] * 9, split=False)
        self.assertEqual(int(pred[0][1]["point_vessel_type"][0]), 9)


class TestUnifiedLabeller(ArterialTestCase):

    def setUp(self):
        super().setUp()
        self.models_dir = os.path.join(self.case_dir, "models")
        write_unified_weights(self.models_dir)
        env = mock.patch.dict(os.environ, {"ARTERIAL_MODELS_DIR": self.models_dir})
        env.start(); self.addCleanup(env.stop)
        os.makedirs(self.mode_dir, exist_ok=True)

    def test_vmtk_graph_is_labelled(self):
        save_numpy(y_segments_array(), os.path.join(self.mode_dir, "centerline_segments_array.npy"))
        for ensemble in (True, False):
            with self.subTest(ensemble=ensemble):
                labeller = VesselLabeller(self.case_dir, self.mode)
                labeller.build_segments_graph()
                labeller.predict_vessel_types(ensemble=ensemble)
                pred = labeller.segments_graph_pred
                self.assertTrue(all(e["vessel_type_name"] == UNIFIED_CLASSES[e["vessel_type"]] for _u, _v, e in pred.edges(data=True)))
                self.assertTrue(all(0 < e["vessel_type_probability"] <= 1 for _u, _v, e in pred.edges(data=True)))
                # unique cell_ids covering the input segments (random weights may split some)
                cell_ids = [e["cell_id"] for _u, _v, e in pred.edges(data=True)]
                self.assertEqual(len(set(cell_ids)), len(cell_ids))
                self.assertLessEqual({0, 1, 2}, set(cell_ids))

    def test_skeleton_graph_in_the_vmtk_frame(self):
        affine = np.diag([1.0, 1.0, 1.0, 1.0]); affine[:3, 3] = [-30, -30, -100]
        nib.save(nib.Nifti1Image(tube_mask().astype(np.uint8), affine), os.path.join(self.mode_dir, "segmentation.nii.gz"))
        labeller = VesselLabeller(self.case_dir, self.mode, centerline_method="skeleton")
        labeller.build_segments_graph()
        self.assertTrue(os.path.isfile(os.path.join(self.mode_dir, "skeleton_segments_array.npy")))
        self.assertEqual(len(labeller.segments_graph.edges), 3)
        self.assertEqual(max(dict(labeller.segments_graph.degree).values()), 3)
        # relative to the LPI corner (the affine translation of a RAS image), as the VMTK centerlines
        points = np.concatenate(labeller.centerline_segments_array[:, 0])
        self.assertGreaterEqual(points.min(), -1.0)
        with self.assertRaises(ValueError):
            labeller.predict_vessel_types(model_version="segment")
        labeller.predict_vessel_types()
        self.assertGreaterEqual(len(labeller.segments_graph_pred.edges), 3)

    def test_extracranial_models_do_not_label_intracranial_vessels(self):
        with self.assertRaises(NotImplementedError):
            perform_inference(straight_graph(), "intracranial_vessels", model_version="segment")
        with self.assertRaises(ValueError):
            perform_inference(straight_graph(), model_version="unified_point")

    def test_earlier_model_names_are_accepted(self):
        self.assertEqual([check_model_version(v) for v in ("default", "resgat", "point", "segment", "legacy")],
                         ["point", "segment", "point", "segment", "legacy"])


class TestProcessorOptions(unittest.TestCase):

    def args(self, **kwargs):
        return argparse.Namespace(case_dir="/nonexistent_case", **kwargs)

    def test_skeleton_runs_segmentation_and_labelling_only(self):
        from arterial.run.processor import ArterialProcessor
        processor = ArterialProcessor(self.args(centerline_method="skeleton"))
        self.assertEqual(processor.vessel_labeller.centerline_method, "skeleton")
        self.assertTrue(processor.skip_centerline_extraction and processor.skip_landmark_detection)
        self.assertTrue(processor.skip_feature_extraction and processor.skip_access_prediction)
        self.assertFalse(processor.skip_segmentation or processor.skip_vessel_labelling)
        with self.assertRaises(ValueError):
            ArterialProcessor(self.args(centerline_method="skeleton", labelling_model="segment"))

    def test_labelling_settings_are_recorded(self):
        from arterial.run.processor import get_run_settings
        settings = get_run_settings(self.args(labelling_model="legacy"))
        self.assertEqual((settings["labelling_model"], settings["centerline_method"]), ("legacy", "vmtk"))
        # an earlier name records the same setting, so resuming does not re-run labelling
        self.assertEqual(get_run_settings(self.args(labelling_model="resgat"))["labelling_model"], "segment")
        self.assertEqual(get_run_settings(self.args())["labelling_model"], "point")


if __name__ == "__main__":
    unittest.main()
