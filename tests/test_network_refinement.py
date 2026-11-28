#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cc3d
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from arterial.landmark_detection import utils
from arterial.io.load_and_save_operations import save_vtkpolydata, load_vtkpolydata


class TestNetworkRefinement(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'network_0.vtk'
        self.mask = np.ones((30, 30, 30), dtype=np.uint8)
        self.network = vtk.vtkPolyData()
        points = vtk.vtkPoints()
        for point in [(10, 10, 10), (15, 10, 10), (10, 15, 10), (10, 10, 15)]:
            points.InsertNextPoint(point)
        self.network.SetPoints(points)
        cells = vtk.vtkCellArray()
        for end in (1, 2, 3):
            cells.InsertNextCell(2)
            cells.InsertCellPoint(0)
            cells.InsertCellPoint(end)
        self.network.SetLines(cells)
        topology = numpy_to_vtk(np.array([[0, -1], [0, -1], [0, -1]], dtype=np.int64))
        topology.SetName('Topology')
        self.network.GetCellData().AddArray(topology)
        radius = numpy_to_vtk(np.full(4, np.nan))
        radius.SetName('Radius')
        self.network.GetPointData().AddArray(radius)
        save_vtkpolydata(self.network, str(self.path), binary=True)

    def refine(self, landmarks, **kwargs):
        return utils.refine_landmarks_with_segmentation(landmarks, self.mask, np.eye(4),
                                                       network_files=[self.path], **kwargs)

    def test_binary_nan_round_trip_and_shared_endpoint_junction(self):
        loaded = load_vtkpolydata(str(self.path))
        self.assertTrue(np.isnan(vtk_to_numpy(loaded.GetPointData().GetArray('Radius'))).all())
        points, junctions, errors = utils._load_network_candidates([self.path])
        self.assertEqual(errors, [])
        np.testing.assert_array_equal(junctions, [[10, 10, 10]])
        self.assertEqual(len(points), 4)

    def test_modes_boundaries_ties_and_no_skeleton(self):
        with patch.object(utils, 'skeletonize', side_effect=AssertionError('unexpected skeleton')):
            refined, stats = self.refine({'l-eica': (17.5, 10, 10), 'l-tica': (12.5, 10, 10)})
            self.assertEqual(refined['l-eica'], (10, 10, 10))
            self.assertEqual(refined['l-tica'], (10, 10, 10))
            self.assertEqual(stats['per_landmark']['l-eica']['effective_source'], 'vmtk_network')
            for method, expected in [('bifurcation', (10, 10, 10)), ('centerline', (15, 10, 10))]:
                refined, _ = self.refine({'l-tica': (15, 10, 10)}, method=method)
                self.assertEqual(refined['l-tica'], expected)

    def test_missing_and_malformed_networks_build_skeleton_once(self):
        for files in ([], [self.path.parent / 'missing.vtk'], [self.path]):
            self.path.write_text('broken legacy file')
            with patch.object(utils, 'skeletonize', wraps=utils.skeletonize) as skeleton:
                _, stats = utils.refine_landmarks_with_segmentation(
                    {'l-eica': (10, 10, 10), 'r-eica': (20, 20, 20)}, self.mask, np.eye(4), network_files=files)
                self.assertEqual(skeleton.call_count, 1)
                self.assertTrue(all(s['fallback_reason'] for s in stats['per_landmark'].values()))

    def test_candidates_outside_mask_fall_back(self):
        self.mask[:] = 0
        _, stats = self.refine({'l-tica': (10, 10, 10)})
        self.assertEqual(stats['per_landmark']['l-tica']['effective_source'], 'segmentation')

    def test_nearest_ineligible_point_does_not_hide_valid_candidate(self):
        self.mask[10, 10, 10] = 0
        with patch.object(utils, 'skeletonize', side_effect=AssertionError('unexpected skeleton')):
            refined, _ = self.refine({'l-tica': (11, 10, 10)}, method='centerline')
        self.assertEqual(refined['l-tica'], (15, 10, 10))

    def test_topology_ids_are_local_and_duplicate_branches_do_not_count_twice(self):
        topology = self.network.GetCellData().GetArray('Topology')
        for i in range(3):
            topology.SetTuple2(i, i, i)
        save_vtkpolydata(self.network, str(self.path), binary=True)
        other = self.path.parent / 'network_1.vtk'
        save_vtkpolydata(self.network, str(other), binary=True)
        _, junctions, _ = utils._load_network_candidates([self.path, other])
        self.assertEqual(len(junctions), 0)

    def test_malformed_geometry_topology_and_connectivity_are_rejected(self):
        for kind in ('geometry', 'topology', 'connectivity'):
            network = vtk.vtkPolyData()
            network.DeepCopy(self.network)
            if kind == 'geometry':
                network.GetPoints().SetPoint(0, np.nan, 0, 0)
            elif kind == 'topology':
                network.GetCellData().RemoveArray('Topology')
            else:
                network.GetLines().GetConnectivityArray().SetValue(0, 999)
            save_vtkpolydata(network, str(self.path), binary=True)
            points, junctions, errors = utils._load_network_candidates([self.path])
            self.assertEqual(len(points), 0)
            self.assertEqual(len(junctions), 0)
            self.assertEqual(len(errors), 1)

    def test_legacy_nan_ascii_is_reported_and_radius_boundary_falls_back(self):
        save_vtkpolydata(self.network, str(self.path))
        _, _, errors = utils._load_network_candidates([self.path])
        self.assertTrue(errors)
        save_vtkpolydata(self.network, str(self.path), binary=True)
        _, stats = self.refine({'l-eica': (17.5001, 10, 10)})
        self.assertEqual(stats['per_landmark']['l-eica']['effective_source'], 'segmentation')

    def test_oblique_affine_and_nonfinite_prediction(self):
        affine = np.array([[0, -2, 0, 30], [1, 0, 0, 0], [0, 0, 3, 0], [0, 0, 0, 1.]])
        refined, stats = utils.refine_landmarks_with_segmentation(
            {'l-tica': (10, 10, 14), 'missing': None, 'nan': (np.nan, 0, 0)}, self.mask, affine,
            network_files=[self.path])
        self.assertEqual(refined['l-tica'], (10, 10, 15))
        self.assertIsNone(refined['missing'])
        self.assertTrue(np.isnan(refined['nan'][0]))


class TestCroppedFallback(unittest.TestCase):
    def test_skeleton_neighbors_and_refinement_match_original(self):
        masks = []
        branch = np.zeros((40, 35, 30), np.uint8)
        branch[4:28, 14:17, 14:17] = 1
        branch[15:18, 4:28, 14:17] = 1
        masks.append(branch)
        loop = np.zeros_like(branch)
        loop[4:25, 4:25, 14:17] = 1
        loop[8:21, 8:21, :] = 0
        masks.extend([loop, np.roll(branch, -10, axis=0), branch | loop, np.zeros_like(branch)])
        for mask in masks:
            affine = np.array([[0, -0.5, 0, 10], [1.2, 0, 0.2, 3], [0, 0, 2, -10], [0, 0, 0, 1.]])
            old_skeleton = skeletonize((cc3d.largest_k(mask, k=10, connectivity=26) > 0).astype(np.uint8)).astype(np.uint8)
            old_points = np.argwhere(old_skeleton)
            kernel = np.ones((3, 3, 3), np.uint8)
            kernel[1, 1, 1] = 0
            counts = ndimage.convolve(old_skeleton, kernel, mode='constant', cval=0)
            old_junctions = np.argwhere((old_skeleton > 0) & (counts > 2))
            landmarks = {'l-eica': (0., 22., 20.), 'r-tica': (1., 20., 23.)}
            refiner = utils._LandmarkRefiner(landmarks, mask, affine)
            np.testing.assert_array_equal(refiner.centerline_points, old_points)
            expected = refiner._cluster_points(old_junctions, 3.) if len(old_junctions) else np.empty((0, 3))
            np.testing.assert_array_equal(refiner.bifurcation_points, expected)
            original = utils._LandmarkRefiner(landmarks, mask, affine)
            original._centerline_points = old_points
            original._bifurcation_points = expected
            for method in ('adaptive', 'centerline', 'bifurcation'):
                self.assertEqual(refiner.refine_all(method), original.refine_all(method))


class TestRefinementInterfaces(unittest.TestCase):
    def test_detector_discovers_networks_and_releases_volumes(self):
        from arterial.landmark_detection.landmark_detector import LandmarkDetector
        with tempfile.TemporaryDirectory() as case:
            directory = Path(case) / 'extracranial_vessels' / 'networks'
            directory.mkdir(parents=True)
            path = directory / 'network_0.vtk'
            path.touch()
            detector = LandmarkDetector(case)
            detector.cta_array = np.zeros((3, 3, 3), np.float32)
            detector.cta_affine = np.eye(4)
            detector.segmentation_array = np.ones((3, 3, 3), np.uint8)
            with patch('arterial.landmark_detection.landmark_detector.infer_landmarks_from_array',
                       return_value=({}, {}, None)) as infer:
                detector.detect_landmarks_on_cta(save=False)
                self.assertEqual(infer.call_args.kwargs['network_files'], [str(path)])
                self.assertEqual(infer.call_args.kwargs['refinement_source'], 'vmtk_network')
                detector.detect_landmarks_on_cta(save=False, refinement_source='segmentation')
                self.assertEqual(infer.call_args.kwargs['refinement_source'], 'segmentation')
            detector.release_memory()
            self.assertIsNone(detector.cta_array)
            self.assertIsNone(detector.segmentation_array)
            self.assertFalse(any(isinstance(value, vtk.vtkPolyData) for value in vars(detector).values()))

    def test_standalone_default_falls_back_and_invalid_choices_raise(self):
        mask = np.zeros((9, 9, 9), np.uint8)
        mask[4, 4, 2:7] = 1
        landmarks = {'l-tica': (3., 4., 4.)}
        default, stats = utils.refine_landmarks_with_segmentation(landmarks, mask, np.eye(4))
        explicit, _ = utils.refine_landmarks_with_segmentation(landmarks, mask, np.eye(4),
                                                              refinement_source='segmentation')
        self.assertEqual(default, explicit)
        self.assertEqual(stats['per_landmark']['l-tica']['fallback_reason'], 'no network files')
        for kwargs in ({'method': 'bad'}, {'refinement_source': 'bad'}):
            with self.assertRaises(ValueError):
                utils.refine_landmarks_with_segmentation(landmarks, mask, np.eye(4), **kwargs)

    def test_processor_forwards_the_selected_source(self):
        from arterial.cli import build_parser
        from arterial.run.processor import ArterialProcessor, get_run_settings
        with tempfile.TemporaryDirectory() as case:
            args = build_parser().parse_args(['-cd', case, '--landmark_refinement_source', 'segmentation'])
            args.case_dir = case
            processor = ArterialProcessor(args)
            with patch.object(processor.landmark_detector, 'detect_landmarks_on_cta') as detect:
                processor.perform_landmark_detection(run_centerline_extraction=False)
            detect.assert_called_once_with(refinement_source='segmentation')
            self.assertEqual(get_run_settings(args)['landmark_refinement_source'], 'segmentation')
