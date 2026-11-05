#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import argparse
import json
from pathlib import Path
from unittest import mock

import nibabel as nib
import numpy as np

from helpers import ArterialTestCase
from arterial import cli, resources
from arterial.run import processor as runner


class TestResourceLimits(ArterialTestCase):

    def setUp(self):
        super().setUp()
        self.root = Path(self.case_dir)
        self.mount = self.root / 'cgroup'
        self.child = self.mount / 'service'
        self.child.mkdir(parents=True)
        (self.root / 'membership').write_text('0::/group/service\n')
        (self.root / 'mountinfo').write_text(f'1 0 0:1 /group {self.mount} rw - cgroup2 cgroup rw\n')
        (self.root / 'meminfo').write_text(f'MemAvailable: {64 * 1024 ** 2} kB\n')
        patcher = mock.patch.multiple(resources, CGROUP_MEMBERSHIP_PATH=str(self.root / 'membership'),
                                     CGROUP_MOUNTINFO_PATH=str(self.root / 'mountinfo'), MEMINFO_PATH=str(self.root / 'meminfo'))
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_nested_memory_limits_include_ancestor_usage_and_soft_limits(self):
        for directory, limit, usage in [(self.child, 40, 8), (self.mount, 48, 24)]:
            (directory / 'memory.max').write_text(str(limit * 1024 ** 3))
            (directory / 'memory.current').write_text(str(usage * 1024 ** 3))
        self.assertEqual(resources.get_memory_headroom_gb(), 24)
        (self.child / 'memory.high').write_text(str(20 * 1024 ** 3))
        self.assertEqual(resources.get_memory_headroom_gb(), 12)
        (self.child / 'memory.high').write_text('max')
        self.assertEqual(resources.get_memory_headroom_gb(), 24)

    def test_unlimited_missing_and_exhausted_limits(self):
        (self.child / 'memory.max').write_text('max')
        self.assertEqual(resources.get_memory_headroom_gb(), 64)
        (self.root / 'meminfo').unlink()
        self.assertIsNone(resources.get_memory_headroom_gb())
        (self.child / 'memory.max').write_text('0')
        (self.child / 'memory.current').write_text('100')
        self.assertEqual(resources.get_memory_headroom_gb(), 0)

    def test_nested_cpu_limit(self):
        (self.child / 'cpu.max').write_text('400000 100000')
        (self.mount / 'cpu.max').write_text('150000 100000')
        self.assertEqual(resources.get_cpu_quota(), 1.5)

    def test_namespace_root_and_v1_limits(self):
        (self.root / 'membership').write_text('7:memory:/\n8:cpu,cpuacct:/\n')
        (self.root / 'mountinfo').write_text(f'1 0 0:1 /container {self.mount} rw - cgroup cgroup rw,memory,cpu,cpuacct\n')
        (self.mount / 'memory.limit_in_bytes').write_text(str(32 * 1024 ** 3))
        (self.mount / 'memory.soft_limit_in_bytes').write_text(str(2 ** 63 - 4096))
        (self.mount / 'memory.usage_in_bytes').write_text(str(8 * 1024 ** 3))
        (self.mount / 'cpu.cfs_quota_us').write_text('200000')
        (self.mount / 'cpu.cfs_period_us').write_text('100000')
        self.assertEqual(resources.get_memory_headroom_gb(), 24)
        self.assertEqual(resources.get_cpu_quota(), 2)


class TestResourcePlanning(ArterialTestCase):

    def setUp(self):
        super().setUp()
        for target, value in [('get_available_ram_gb', 64), ('get_usable_cores', 8)]:
            patcher = mock.patch.object(runner, target, return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch.object(runner.torch.cuda, 'is_available', return_value=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_auto_and_explicit_budget(self):
        self.assertEqual(runner.get_max_workers('auto', 8), 2)
        self.assertEqual(runner.get_max_workers('auto', 8, memory_budget_gb=20), 1)
        with self.assertRaises(runner.InsufficientMemoryError):
            runner.get_max_workers(1, 1, memory_budget_gb=1)
        with mock.patch.object(runner, 'get_available_ram_gb', return_value=None):
            self.assertEqual(runner.get_max_workers('auto', 8), 1)
        with mock.patch.object(runner, 'get_available_ram_gb', return_value=8):
            with self.assertRaises(runner.InsufficientMemoryError):
                runner.get_max_workers('auto', 8, memory_budget_gb=1000)

    def test_auto_uses_one_worker_on_a_24_gib_gpu(self):
        with mock.patch.object(runner.torch.cuda, 'is_available', return_value=True), \
             mock.patch.object(runner.torch.cuda, 'mem_get_info', return_value=(24 * 1024 ** 3, 24 * 1024 ** 3)):
            self.assertEqual(runner.get_max_workers('auto', 8), 1)

    def test_header_estimate_does_not_load_voxels(self):
        image = mock.Mock(shape=(512, 512, 1402))
        with mock.patch.object(runner.nib, 'load', return_value=image):
            estimate = runner.estimate_case_memory_gb(argparse.Namespace(case_dir=self.case_dir))
        self.assertGreaterEqual(estimate, runner.RAM_PER_WORKER_GB)
        image.get_fdata.assert_not_called()

    def test_cli_auto_and_validation(self):
        parser = cli.build_parser()
        self.assertEqual(parser.parse_args(['-cd', self.case_dir]).workers, 'auto')
        self.assertEqual(parser.parse_args(['-cd', self.case_dir, '-w', '3']).workers, 3)
        for flag, value in [('-w', '0'), ('-w', '-1'), ('-w', 'bad'), ('--memory_budget_gb', 'nan'),
                            ('--memory_budget_gb', 'inf'), ('--memory_budget_gb', '0')]:
            with self.subTest(flag=flag, value=value), mock.patch('sys.stderr'), self.assertRaises(SystemExit):
                parser.parse_args(['-cd', self.case_dir, flag, value])


class TestStageMemory(ArterialTestCase):

    def processor(self):
        return runner.ArterialProcessor(argparse.Namespace(case_dir=self.case_dir))

    def test_float32_loading_and_explicit_release_preserve_external_arrays(self):
        path = Path(self.case_dir) / 'cta.nii.gz'
        image = nib.Nifti1Image(np.arange(120, dtype=np.int16).reshape(4, 5, 6), np.eye(4))
        image.header.set_slope_inter(2, -1024)
        nib.save(image, path)
        processor = self.processor()
        for module in [processor.vessel_segmenter, processor.landmark_detector, processor.feature_extractor]:
            module._load_cta_nifti_from_file()
            external = module.cta_array
            self.assertEqual(external.dtype, np.float32)
            np.testing.assert_array_equal(external, np.arange(120).reshape(4, 5, 6) * 2 - 1024)
            self.assertFalse(module.cta_nifti.in_memory)
            module.release_memory()
            module.release_memory()
            self.assertIsNone(module.cta_array)
            self.assertEqual(external[0, 0, 0], -1024)
            module._load_cta_nifti_from_file()
            np.testing.assert_array_equal(module.cta_array, external)

    def test_saved_plots_do_not_retain_figures_between_cases(self):
        import matplotlib.pyplot as plt
        import networkx as nx
        from arterial.access_prediction.utils import make_combined_plot
        from arterial.feature_extraction.segment_features.utils import plot_single_segments

        graph = nx.Graph()
        graph.add_node(0, pos=np.array([0, 0, 0]))
        graph.add_node(1, pos=np.array([1, 0, 1]))
        graph.add_edge(0, 1)
        existing = plt.figure()
        self.addCleanup(plt.close, existing)
        figures = plt.get_fignums()
        output = str(Path(self.case_dir) / 'plot.png')
        for _ in range(2):
            make_combined_plot('left', graph, graph, output_path=output)
            plot_single_segments(graph, {'ICA': graph}, output_path=output)
            self.assertEqual(plt.get_fignums(), figures)
        with mock.patch.object(plt, 'savefig', side_effect=OSError('cannot save')):
            with self.assertRaises(OSError):
                make_combined_plot('left', graph, graph, output_path=output)
        self.assertEqual(plt.get_fignums(), figures)

    def test_scaled_binary_segmentation_remains_binary(self):
        processor = self.processor()
        path = Path(processor.landmark_detector.segmentation_nifti_path)
        path.parent.mkdir(parents=True)
        image = nib.Nifti1Image(np.array([0, 2], dtype=np.int16).reshape(1, 1, 2), np.eye(4))
        image.header.set_slope_inter(0.5, 0)
        nib.save(image, path)
        data = processor.landmark_detector._load_segmentation_if_available()
        self.assertEqual(data.dtype, np.uint8)
        np.testing.assert_array_equal(data.ravel(), [0, 1])

    def test_pipeline_release_opt_out_and_exception_cleanup(self):
        for release, fail in [(True, False), (False, False), (True, True)]:
            processor = self.processor()
            calls = []
            modules = [processor.vessel_segmenter, processor.centerline_extractor, processor.landmark_detector,
                       processor.vessel_labeller, processor.feature_extractor, processor.access_predictor]
            for module in modules:
                module.release_memory = mock.Mock()
            for name in ['segmentation', 'centerline_extraction', 'landmark_detection', 'vessel_labelling', 'feature_extraction', 'access_prediction']:
                setattr(processor, 'perform_' + name, mock.Mock(side_effect=lambda: calls.append('run')))
            processor.perform_centerline_extraction.side_effect = RuntimeError('failed') if fail else None
            if fail:
                with self.assertRaises(RuntimeError):
                    processor.perform_analysis(release_data=release)
            else:
                processor.perform_analysis(release_data=release)
            for module in modules:
                self.assertEqual(module.release_memory.called, release)

    def test_status_records_stage_and_failure_without_completion_record(self):
        args = argparse.Namespace(case_dir=self.case_dir, _resources_checked=True, num_threads=1)
        previous_threads = runner.torch.get_num_threads()
        with mock.patch.object(runner.ArterialProcessor, 'perform_segmentation', side_effect=RuntimeError('bad image')):
            with self.assertRaisesRegex(RuntimeError, 'bad image'):
                runner.process_single_case(args)
        self.assertEqual(runner.torch.get_num_threads(), previous_threads)
        path = Path(self.case_dir) / 'extracranial_vessels'
        status = json.loads((path / runner.STATUS_FILENAME).read_text())
        self.assertEqual(status['state'], 'failed')
        self.assertEqual(status['stage'], 'segmentation')
        self.assertIn('bad image', status['error'])
        self.assertFalse((path / runner.RUN_RECORD_FILENAME).exists())
