#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import os
import argparse
import multiprocessing
import math
from datetime import datetime, timezone

import nibabel as nib
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool

import torch

from arterial.resources import get_memory_headroom_gb
from arterial.segmentation.segmenter import VesselSegmenter
from arterial.segmentation.utils import get_num_threads, get_usable_cores, MAX_NUM_THREADS
from arterial.io.load_and_save_operations import save_json, load_json
from arterial.centerline_extraction.centerline_extractor import CenterlineExtractor
from arterial.vessel_labelling.vessel_labeller import VesselLabeller
from arterial.vessel_labelling.inference import check_model_version, MODEL_ALIASES
from arterial.feature_extraction.feature_extractor import FeatureExtractor
from arterial.access_prediction.access_predictor import AccessPredictor
from arterial.landmark_detection.landmark_detector import LandmarkDetector

from time import time

SUPPORTED_MODES = ("extracranial_vessels", "intracranial_vessels")

# Written to case_dir/{mode}/ when the analysis of a case finishes; multi-case runs skip cases that have it
RUN_RECORD_FILENAME = "arterial_run.json"
STATUS_FILENAME = "arterial_status.json"
SKIP_FLAGS = ("skip_segmentation", "skip_centerline_extraction", "skip_branching", "skip_vessel_labelling",
              "skip_feature_extraction", "skip_access_prediction", "skip_landmark_detection")


class IncompleteAnalysisError(RuntimeError):
    """
    Raised when the analysis of a case finished but a stage that ran did not write its main output.

    """
# Parallel GPU admission allowance: measured full-pipeline peak plus headroom.
# One worker is still allowed on smaller GPUs; this is not a minimum hardware requirement.
GPU_MEMORY_PER_WORKER_GB = 23
RAM_PER_WORKER_GB = 16
# Header-based host-memory estimate: fixed runtime allowance plus volume-dependent buffers.
# Calibrated against full-pipeline benchmarks; see docs/reports/memory_stability.md.
RAM_BASE_GB = 8
RAM_BYTES_PER_VOXEL = 24


class InsufficientMemoryError(RuntimeError):
    """
    Raised when the planning budget cannot accommodate even one estimated case.

    """


def _write_status(case_dir, mode, state, stage=None, error=None):
    path = os.path.join(case_dir, mode, STATUS_FILENAME)
    now = datetime.now(timezone.utc).isoformat()
    try:
        record = load_json(path)
    except (OSError, ValueError):
        record = {}
    if state == "running" and stage == "startup":
        record = {"started_at": now, "pid": os.getpid()}
    record.update(state=state, updated_at=now)
    if stage is not None:
        record["stage"] = stage
    if error is not None:
        record["error"] = str(error)
    if state == "complete":
        record.pop("error", None)
    if state != "running":
        record["finished_at"] = now
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_json(record, path)



class ArterialProcessor():
    """
    ArterialProcessor class to perform the desired analysis specified by the parsed arguments upon
    command line call. Wraps all modules' classes and their methods within one object.
    
    """
    def __init__(self, args):
        """
        Initializes object of the ArterialProcessor class, and creates objects for all module central classes
        as attributes for the ArterialProcessor object.

        Parameters
        ----------
        args : argparse.ArgumentParser object
            Contains the parsed command-line arguments (see arterial/cli.py) as attributes.
            These are:
            - case_dir : string or path-like object
                Path to case directory. 
            - cta_nifti_path : string or path-like object
                Path to the CTA nifti to be processed.
            - skip_segmentation : bool, default = False
                If True, it will skip the segmentation process. Useful if segmentation is already done,
                as segmentation is time-consuming. False by default.
            - skip_centerline_extraction : bool, default = False
                If True, it it will skip centerline extraction entirely. False by default.
            - skip_branching : bool, default = False
                If True, it it will skip centerline model branching. False by default.
            - skip_clipping : bool, default = False
                If True, it it will skip surface model clipping. False by default.
            - skip_vessel_labelling : bool, default = False
                If True, it it will skip vessel labelling. False by default.
            - skip_feature_extraction : bool, default = False
                If True, it it will skip feature extraction. False by default.
            - landmark_refinement_source : string, default = "vmtk_network"
                Landmark refinement source: "vmtk_network" or "segmentation".
            - labelling_model : string, default = "point"
                Vessel labelling model version: "point" (unified labeller), "segment" (ResGAT) or "legacy".
            - centerline_method : string, default = "vmtk"
                Centerlines for vessel labelling: "vmtk" or "skeleton". With "skeleton", centerline extraction,
                landmark detection, feature extraction and access prediction are skipped (they need VMTK centerlines).
            - resampling : string, default = "torch"
                Resampling used by nnunet in the segmentation: "scipy" (CPU) or "torch" (GPU).
            - num_threads : int, default = None
                Number of CPU threads. If None, ARTERIAL_NUM_THREADS or the usable cores capped at 8.

        Returns
        -------
        
        """
        # Parameters from args
        self.case_dir = args.case_dir
        self.mode = getattr(args, "mode", "extracranial_vessels")
        if self.mode not in SUPPORTED_MODES:
            raise ValueError(f"mode should be one of {SUPPORTED_MODES}, got {self.mode!r}")
        self.cta_nifti_path = getattr(args, "cta_nifti_path", None)
        if self.cta_nifti_path is None:
            self.cta_nifti_path = os.path.join(self.case_dir, "cta.nii.gz")
        self.sampling_distance_mm = getattr(args, "sampling_distance_mm", 2)
        self.skip_segmentation = getattr(args, "skip_segmentation", False)
        self.fast_segmentation = getattr(args, "fast_segmentation", False)
        self.skip_centerline_extraction = getattr(args, "skip_centerline_extraction", False)
        self.skip_branching = getattr(args, "skip_branching", False)
        self.skip_clipping = getattr(args, "skip_clipping", False)  # kept for CLI compatibility; clipping is not part of the pipeline
        self.skip_vessel_labelling = getattr(args, "skip_vessel_labelling", False)
        self.skip_feature_extraction = getattr(args, "skip_feature_extraction", False)
        self.skip_access_prediction = getattr(args, "skip_access_prediction", False)
        self.landmark_refinement_source = getattr(args, "landmark_refinement_source", "vmtk_network")
        self.skip_landmark_detection = getattr(args, "skip_landmark_detection", False)
        self.use_vanilla_nnunet = not getattr(args, "cl_dice_nnunet", False)
        self.no_slicing = getattr(args, "no_slicing", False)
        self.set_threshold_099 = getattr(args, "set_threshold_099", False)
        self.resampling = getattr(args, "resampling", "torch")
        self.num_threads = getattr(args, "num_threads", None)
        labelling_model = getattr(args, "labelling_model", "point")
        self.labelling_model = MODEL_ALIASES.get(labelling_model, labelling_model)
        self.centerline_method = getattr(args, "centerline_method", "vmtk")
        # fail before segmentation if the labelling model cannot label this mode or these centerlines
        if not self.skip_vessel_labelling:
            check_model_version(self.labelling_model, self.mode, self.centerline_method)
        if self.centerline_method == "skeleton":
            if not (self.skip_centerline_extraction and self.skip_landmark_detection and self.skip_feature_extraction and self.skip_access_prediction):
                print("Skeleton centerlines: centerline extraction, landmark detection, feature extraction and access prediction need VMTK centerlines and are skipped.")
            self.skip_centerline_extraction = self.skip_landmark_detection = self.skip_feature_extraction = self.skip_access_prediction = True

        # Initialize module classes
        self.vessel_segmenter = VesselSegmenter(self.case_dir,
                                                self.mode,
                                                self.cta_nifti_path,
                                                self.fast_segmentation,
                                                self.use_vanilla_nnunet,
                                                self.no_slicing,
                                                self.set_threshold_099,
                                                resampling=self.resampling,
                                                num_threads=self.num_threads)
        self.centerline_extractor = CenterlineExtractor(self.case_dir, 
                                                        self.mode, 
                                                        None, 
                                                        self.fast_segmentation)
        self.vessel_labeller = VesselLabeller(self.case_dir,
                                              self.mode,
                                              centerline_method=self.centerline_method)
        self.landmark_detector = LandmarkDetector(self.case_dir,
                                                self.mode,
                                                self.cta_nifti_path)
        self.feature_extractor = FeatureExtractor(self.case_dir,
                                                self.mode,
                                                self.sampling_distance_mm,
                                                self.cta_nifti_path)
        self.access_predictor = AccessPredictor(self.case_dir,
                                                self.cta_nifti_path,
                                                None,
                                                ['femoral'],
                                                ['left', 'right'])

    def perform_analysis(self, release_data=True):
        """
        Runs the stages and releases their loaded data after its last use.

        Parameters
        ----------
        release_data : bool, default = True
            Releases large stage buffers, including on failure. Set False to inspect the
            processor's in-memory results afterwards. Standalone stage calls retain data.

        Returns
        -------
        times : dict
            Wall-clock seconds for each stage and the full analysis.

        """
        print("Performing analysis over {}. \n".format(self.cta_nifti_path))
        start = time()
        previous_num_threads = torch.get_num_threads()
        torch.set_num_threads(self.vessel_segmenter.num_threads)
        stages = [("segmentation", self.perform_segmentation, [self.vessel_segmenter]),
                  ("centerline_extraction", self.perform_centerline_extraction, []),
                  ("landmark_detection", self.perform_landmark_detection, [self.landmark_detector, self.centerline_extractor]),
                  ("vessel_labelling", self.perform_vessel_labelling, [self.vessel_labeller])]
        if self.mode == "extracranial_vessels":
            stages += [("feature_extraction", self.perform_feature_extraction, [self.feature_extractor]),
                       ("access_prediction", self.perform_access_prediction, [self.access_predictor])]
        times = {"feature_extraction_time": 0, "access_prediction_time": 0}
        try:
            for stage, run, finished_modules in stages:
                self.current_stage = stage
                if getattr(self, "_record_status", False):
                    _write_status(self.case_dir, self.mode, "running", stage)
                step = time()
                run()
                if release_data:
                    for module in finished_modules:
                        module.release_memory()
                times[stage + "_time"] = time() - step
                print("{} took {:.2f} s".format(stage.replace("_", " ").capitalize(), times[stage + "_time"]))
        finally:
            torch.set_num_threads(previous_num_threads)
            if release_data:
                for module in [self.vessel_segmenter, self.centerline_extractor, self.landmark_detector,
                               self.vessel_labeller, self.feature_extractor, self.access_predictor]:
                    module.release_memory()
        times["total_time"] = time() - start
        print("Total time for analysis: {:.2f} s".format(times["total_time"]))
        return times

    def perform_segmentation(self):
        """
        Wrapper method of the segmentation module. Calls method to perform segmentation.

        At the end of the execution, the following files should be generated:

        >>> case_dir/{mode}/segmentation.nii.gz
    
        Parmeters
        ---------

        Returns
        -------

        """
        # Predicts segmentation by nnunet inference
        if not self.skip_segmentation:
            self.vessel_segmenter.segment_vessels_from_cta()
        else:
            print("Skipping segmentation \n")

    def perform_centerline_extraction(self):
        """
        Wrapper method of the centerline_extraction module. Calls methods to perform centerline
        extraction, model branching and clipping as well as postprocessing of the centerline models.

        At the end of the execution, the following files should be generated:
        
        >>> case_dir/{self.mode}/centerlines/centerlines_{idx}.vtk
        >>> case_dir/{self.mode}/segmentations/segmentation_{idx}.vtk
        >>> case_dir/{self.mode}/branch_models/branch_model_{idx}.vtk
        >>> case_dir/{self.mode}/branch_model.vtk
        >>> case_dir/{self.mode}/clipped_models/clipped_model_{idx}.vtk
        >>> case_dir/{self.mode}/clipped_model.vtk
        >>> case_dir/{self.mode}/centerline_segments_array.npy

        Parmeters
        ---------

        Returns
        -------
        
        """
        if not self.skip_centerline_extraction:
            print("Performing centerline extraction...")
            # Applies centerline preprocessing and extraction using VMTK
            self.centerline_extractor.perform_centerline_extraction()
            # if self.mode == "extracranial_vessels":
            if not self.skip_branching:
                print("Performing centerline branching...")
                # Performs centerline model branching with VMTK
                self.centerline_extractor.perform_branch_model_extraction()
                print("done")
            else:
                print("Skipping centerline branching")
            # Surface model clipping (perform_clipped_model_extraction) is not part of the
            # pipeline; --skip_clipping is accepted for compatibility and has no effect.
            # Creates array for easier centerline analysis
            self.centerline_extractor.perform_centerline_postprocessing()
            print("done \n")
        else: 
            print("Skipping centerline extraction \n")

    def perform_vessel_labelling(self):
        """
        Wrapper method of the vessel_labelling module. Calls methods to perform vessel labelling,
        including preprocessing (simple graph generation) and postprocessing.

        At the end of the execution, the following files should be generated:

        >>> case_dir/{self.mode}/segments_graph.pickle
        >>> case_dir/{self.mode}/segments_graph.png
        >>> case_dir/{self.mode}/segments_graph_pred.pickle
        >>> case_dir/{self.mode}/segments_graph_pred.png

        With centerline_method "skeleton", also case_dir/{self.mode}/skeleton_segments_array.npy.

        Parmeters
        ---------

        Returns
        -------
        
        """
        if not self.skip_vessel_labelling:
            print("Performing vessel labelling...")
            # Makes and featurizes simple graph
            self.vessel_labeller.build_segments_graph()
            # Performs inference over simple graph for vessel labelling
            self.vessel_labeller.predict_vessel_types(model_version=self.labelling_model)
            print("done \n")
        else:
            print("Skipping vessel labelling \n")

    def perform_feature_extraction(self):
        """
        Wrapper method of the feature_extraction module. Calls methods to perform feature extraction,
        including centerline graph built, feature extraction at different levels and mapping of 
        catheter pathways for patient characterization.

        At the end of the execution, the following files should be generated:

        >>> case_dir/{self.mode}/graph.pickle
        >>> case_dir/{self.mode}/graph.png
        >>> case_dir/{self.mode}/single_segments.png
        >>> case_dir/{self.mode}/supersegments/{configuration_name}.pickle
        >>> case_dir/{self.mode}/supersegments.png

        Additionally, if a patient_configuration.json file is available, the following files should be
        generated:

        >>> case/dir/thrombectomy_configuration/supersegment.pickle
        >>> case/dir/thrombectomy_configuration/supersegment.png

        Parameters
        ----------

        Returns
        -------

        """
        if not self.skip_feature_extraction:
            print("Performing feature extraction...")
            # Build centerline graph
            self.feature_extractor.build_local_graph()
            # Perform local feature extraction
            self.feature_extractor.extract_local_features()
            # Perform segment feature extraction
            self.feature_extractor.extract_segment_features()
            # Perform global feature extraction
            self.feature_extractor.extract_global_features()
            # Extract catheter pathways
            self.feature_extractor.extract_supersegments()
            print("done \n")
        else:
            print("Skipping feature extraction \n")

    def perform_access_prediction(self):
        """
        Wrapper method of the access_prediction module. Calls methods to perform access prediction,
        including preprocessing and inference.

        At the end of the execution, the following directories should be generated:

        >>> case_dir/extracranial_vessels/access_prediction/femoral_left
        >>> case_dir/extracranial_vessels/access_prediction/femoral_right

        Each of the directories will contain the following files:

        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/access_prediction.json
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/attention_map.pickle
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/attention_map.png
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/attention_map.vtk
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/dense_supersegment.pickle
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/segment_supersegment.pickle
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/global_features.json
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/combined_plot.png
        >>> case_dir/extracranial_vessels/access_prediction/{access}_{side}/preprocessed_supersegment_dict.pickle

        Parameters
        ----------

        Returns
        -------

        """
        if not self.skip_access_prediction:
            # Perform access prediction
            self.access_predictor.predict_accessibility()

    def perform_landmark_detection(self, run_centerline_extraction=True):
        """
        Wrapper method of the landmark_detection module. Calls methods to perform landmark detection,
        including preprocessing and inference.

        At the end of the execution, the following files should be generated:

        >>> case_dir/{mode}/landmarks.json
        >>> case_dir/{mode}/landmarks_slicer.json
        >>> case_dir/extracranial_vessels/individual_centerlines/individual_centerline_{centerline_id}.vtk
        >>> case_dir/extracranial_vessels/individual_centerlines/individual_centerline_{centerline_id}.pickle
        >>> case_dir/extracranial_vessels/individual_centerlines/individual_centerline_{centerline_id}.png
        """
        from arterial.io.load_and_save_operations import load_vtkpolydata
        if not self.skip_landmark_detection:
            feature_extractor_for_landmark_detection = FeatureExtractor(self.case_dir, self.mode, self.sampling_distance_mm, self.cta_nifti_path)
            try:
                print("Performing landmark detection...")
                self.landmark_detector.detect_landmarks_on_cta(refinement_source=self.landmark_refinement_source)
                print("done \n")
                if run_centerline_extraction:
                    # Extract centerlines between detected landmarks/endpoints
                    if self.mode == "extracranial_vessels":
                        landmark_pairs = {
                            'l-ica': ('l-eica', 'l-tica'),
                            'r-ica': ('r-eica', 'r-tica'),
                            'l-mca': ('l-tica', 'l-mca'),
                            'r-mca': ('r-tica', 'r-mca'),
                            'l-ica_mca': ('l-eica', 'l-mca'),
                            'r-ica_mca': ('r-eica', 'r-mca')
                        }
                    elif self.mode == "intracranial_vessels":
                        landmark_pairs = {
                            'l-mca': ('l-tica', 'l-mca'),
                            'r-mca': ('r-tica', 'r-mca'),
                        }
                    else:
                        raise ValueError(f"No landmark pairs defined for mode {self.mode!r}")
                    for landmark_pair_key in landmark_pairs.keys():
                        try:
                            self.centerline_extractor.extract_centerline_between_endpoints(self.landmark_detector.landmarks_ras_mm_dict[landmark_pairs[landmark_pair_key][0]], self.landmark_detector.landmarks_ras_mm_dict[landmark_pairs[landmark_pair_key][1]], landmark_pair_key, save=True)
                        except Exception as e:
                            print(f"Error extracting centerline between {landmark_pairs[landmark_pair_key][0]} and {landmark_pairs[landmark_pair_key][1]}: {e}")
                            continue

                    for centerline_id in list(landmark_pairs.keys()):
                        if os.path.isfile(os.path.join(self.case_dir, f"{self.mode}/individual_centerlines", f"individual_centerline_{centerline_id}.vtk")):
                            print(f"Building and featurizing {centerline_id}")
                            centerline_model = load_vtkpolydata(os.path.join(self.case_dir, f"{self.mode}/individual_centerlines", f"individual_centerline_{centerline_id}.vtk"))
                            try:
                                feature_extractor_for_landmark_detection.build_and_featurize_individual_centerline_graph(centerline_model, centerline_id=centerline_id, save=True)
                            except Exception as e:
                                print(f"Error building and featurizing {centerline_id}: {e}")
                                continue
            finally:
                feature_extractor_for_landmark_detection.release_memory()
        else:
            print("Skipping landmark detection \n")


def get_run_settings(args):
    """
    Returns the arguments that determine the outputs of a case, used to decide whether a previous run can be reused.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments.

    Returns
    -------
    settings : dict
        Skip flags and segmentation, landmark and feature extraction settings, with defaults for missing arguments.

    """
    settings = {flag: getattr(args, flag, False) for flag in SKIP_FLAGS}
    settings.update({
        "landmark_refinement_source": getattr(args, "landmark_refinement_source", "vmtk_network"),
        "fast_segmentation": getattr(args, "fast_segmentation", False),
        "cl_dice_nnunet": getattr(args, "cl_dice_nnunet", False),
        "no_slicing": getattr(args, "no_slicing", False),
        "set_threshold_099": getattr(args, "set_threshold_099", False),
        "resampling": getattr(args, "resampling", "torch"),
        "sampling_distance_mm": float(getattr(args, "sampling_distance_mm", 2)),
        "labelling_model": MODEL_ALIASES.get(getattr(args, "labelling_model", "point"), getattr(args, "labelling_model", "point")),
        "centerline_method": getattr(args, "centerline_method", "vmtk"),
        "cta_nifti_path": os.path.realpath(getattr(args, "cta_nifti_path", None) or os.path.join(args.case_dir, "cta.nii.gz")),
    })
    return settings

def get_missing_outputs(processor):
    """
    Lists the main output of every stage that ran but did not write it. Some stages report errors and carry on,
    so a finished analysis is not necessarily a complete one.

    Parameters
    ----------
    processor : ArterialProcessor
        Processor that ran the analysis of the case.

    Returns
    -------
    missing_outputs : list of str
        Paths of the missing outputs. Empty if the analysis is complete.

    """
    expected_outputs = []
    if not processor.skip_segmentation:
        expected_outputs.append(processor.vessel_segmenter.segmentation_nifti_path)
    if not processor.skip_centerline_extraction and not processor.skip_branching:
        expected_outputs.append(processor.centerline_extractor.branch_model_path)
    if not processor.skip_landmark_detection:
        expected_outputs.append(processor.landmark_detector.landmarks_ras_json_path)
    if not processor.skip_vessel_labelling:
        expected_outputs.append(processor.vessel_labeller.segments_graph_pred_path)
    # Feature extraction and access prediction only run in extracranial_vessels mode
    if processor.mode == "extracranial_vessels":
        if not processor.skip_feature_extraction:
            expected_outputs.append(processor.feature_extractor.local_graph_path)
        if not processor.skip_access_prediction:
            for access in processor.access_predictor.access:
                for side in processor.access_predictor.side:
                    expected_outputs.append(os.path.join(processor.access_predictor.access_prediction_dir_path, f"{access}_{side}", "access_prediction.json"))
    return [path for path in expected_outputs if not os.path.exists(path)]

def save_run_record(args, processor, times, workers=1):
    """
    Saves the run record of a case (stage times and run settings) to case_dir/{mode}/arterial_run.json.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments the case was run with.
    processor : ArterialProcessor
        Processor that ran the analysis of the case.
    times : dict
        Stage times, as returned by ArterialProcessor.perform_analysis.
    workers : int, default = 1
        Number of cases processed in parallel.

    """
    record = {
        "times": times,
        "settings": get_run_settings(args),
        "num_threads": processor.vessel_segmenter.num_threads,
        "workers": workers,
    }
    os.makedirs(os.path.join(processor.case_dir, processor.mode), exist_ok=True)
    save_json(record, os.path.join(processor.case_dir, processor.mode, RUN_RECORD_FILENAME))

def is_case_processed(args):
    """
    Checks whether a previous run already completed the same analysis of a case, i.e. whether
    case_dir/{mode}/arterial_run.json exists, was written with the same settings, and the outputs are still there.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments, with a single case_dir.

    Returns
    -------
    processed : bool
        True if the case can be skipped.

    """
    run_record_path = os.path.join(args.case_dir, getattr(args, "mode", "extracranial_vessels"), RUN_RECORD_FILENAME)
    if not os.path.isfile(run_record_path):
        return False
    previous_settings = load_json(run_record_path).get("settings", {})
    if not isinstance(previous_settings, dict):
        return False
    previous_settings.setdefault("landmark_refinement_source", "segmentation")
    if previous_settings != get_run_settings(args):
        return False
    return not get_missing_outputs(ArterialProcessor(args))

def get_available_ram_gb():
    """
    Returns host RAM availability constrained by this process's cgroup limits, in GiB.

    """
    return get_memory_headroom_gb()


def estimate_case_memory_gb(args):
    """
    Estimates peak host memory from the input header without loading image voxels.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments for one case.

    Returns
    -------
    memory_gb : float
        Conservative host memory estimate in GiB; zero when all stages are skipped.

    """
    if all(getattr(args, flag, False) for flag in SKIP_FLAGS if flag != "skip_branching"):
        return 0.0
    path = getattr(args, "cta_nifti_path", None) or os.path.join(args.case_dir, "cta.nii.gz")
    try:
        shape = nib.load(path).shape[:3]
        return max(RAM_PER_WORKER_GB, RAM_BASE_GB + RAM_BYTES_PER_VOXEL * math.prod(shape) / 1024 ** 3)
    except (OSError, ValueError, nib.filebasedimages.ImageFileError):
        # Let the stage report the original input error; don't admit extra workers using a guessed tiny image.
        return 32.0


def get_max_workers(workers, n_cases, case_args=None, memory_budget_gb=None):
    """
    Limits workers using CPU, GPU and effective RAM budgets.

    Parameters
    ----------
    workers : int or str
        Requested maximum, or "auto" (at most two workers).
    n_cases : int
        Number of pending cases.
    case_args : list of argparse.Namespace, optional
        Pending cases used for header-based memory estimation.
    memory_budget_gb : float, optional
        Explicit host memory planning budget in GiB. The default reserves 20% of available RAM.

    Returns
    -------
    workers : int
        Admitted concurrent cases. Raises InsufficientMemoryError if no case can fit.

    """
    if workers != "auto" and (not isinstance(workers, int) or workers < 1):
        raise ValueError("workers must be 'auto' or a positive integer")
    if memory_budget_gb is not None and (not math.isfinite(memory_budget_gb) or memory_budget_gb <= 0):
        raise ValueError("memory_budget_gb must be positive and finite")
    requested = min(2 if workers == "auto" else workers, max(1, n_cases))
    selected = min(requested, max(1, get_usable_cores() // 2)) if workers == "auto" else requested
    estimate = max((estimate_case_memory_gb(args) for args in case_args), default=0) if case_args is not None else RAM_PER_WORKER_GB
    available = get_available_ram_gb()
    if available is None:
        selected = 1
        budget = memory_budget_gb
        print("Warning: available RAM could not be detected; using one worker")
    else:
        budget = 0.8 * available if memory_budget_gb is None else min(available, memory_budget_gb)
    if budget is not None and estimate > budget:
        raise InsufficientMemoryError(f"Estimated case memory {estimate:.1f} GiB exceeds the {budget:.1f} GiB planning budget. "
                                      "Free RAM, raise the service/container limit, or set --memory_budget_gb if more of the available RAM can be used.")
    if budget is not None and estimate:
        selected = min(selected, max(1, int(budget // estimate)))
    gpu_description = "CPU only"
    if torch.cuda.is_available():
        free_gpu_gb = torch.cuda.mem_get_info()[0] / 1024 ** 3
        gpu_description = f"{free_gpu_gb:.1f} GiB free GPU memory"
        selected = min(selected, max(1, int(free_gpu_gb // GPU_MEMORY_PER_WORKER_GB)))
    budget_description = f"{budget:.1f} GiB" if budget is not None else "unknown"
    print(f"Resource plan: {selected} worker(s), requested {workers}; estimated {estimate:.1f} GiB/case; "
          f"RAM budget {budget_description}; {gpu_description}")
    if selected < requested:
        print("Reducing workers to fit the CPU/GPU/RAM limits; CPU threads do not bound volume memory")
    return selected


def process_single_case(args, workers=1):
    """
    Runs the analysis of one case and, if it is complete, saves its run record. A run record from an earlier run
    is removed first, so a case that fails now is not taken as complete. Top-level function so that worker
    processes can run it.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments, with a single case_dir.
    workers : int, default = 1
        Number of cases processed in parallel, stored in the run record.

    Returns
    -------
    times : dict
        Stage times, as returned by ArterialProcessor.perform_analysis.

    """
    processor = None
    previous_num_threads = torch.get_num_threads()
    mode = getattr(args, "mode", "extracranial_vessels")
    run_record_path = os.path.join(args.case_dir, mode, RUN_RECORD_FILENAME)
    if os.path.isfile(run_record_path):
        os.remove(run_record_path)
    _write_status(args.case_dir, mode, "running", "startup")
    try:
        if not getattr(args, "_resources_checked", False):
            get_max_workers(1, 1, [args], getattr(args, "memory_budget_gb", None))
        if getattr(args, "num_threads", None) is not None:
            torch.set_num_threads(args.num_threads)
        processor = ArterialProcessor(args)
        processor._record_status = True
        times = processor.perform_analysis()
        missing_outputs = get_missing_outputs(processor)
        if missing_outputs:
            raise IncompleteAnalysisError(f"incomplete analysis of {processor.case_dir}, missing {', '.join(missing_outputs)}")
        save_run_record(args, processor, times, workers)
        _write_status(args.case_dir, mode, "complete", "complete")
        return times
    except Exception as error:
        _write_status(args.case_dir, mode, "failed", getattr(processor, "current_stage", "startup"), error)
        raise
    finally:
        torch.set_num_threads(previous_num_threads)


def process_cases(args):
    """
    Runs the analysis of several cases (args.case_dir is a list), args.workers of them in parallel on the same GPU.
    Cases that a previous run already completed with the same settings are skipped, so an interrupted run can be
    resumed. The CPU threads (args.num_threads) are divided between the workers.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed command-line arguments, with a list of case directories as case_dir.

    Returns
    -------
    results : dict
        Stage times of every case that finished in this run, and the error message of every case that failed, by case_dir.

    """
    # The same case given twice (e.g. with and without a trailing slash) must not be processed by two workers at once
    case_dirs = list({os.path.realpath(case_dir): case_dir for case_dir in reversed(args.case_dir)}.values())[::-1]
    case_args = [argparse.Namespace(**{**vars(args), "case_dir": case_dir}) for case_dir in case_dirs]
    case_args = [single_case_args for single_case_args in case_args if not is_case_processed(single_case_args)]
    print(f"{len(case_dirs)} cases, {len(case_dirs) - len(case_args)} already processed, {len(case_args)} to process")
    if not case_args:
        return {}

    workers = get_max_workers(getattr(args, "workers", "auto"), len(case_args), case_args, getattr(args, "memory_budget_gb", None))
    total_threads, usable_cores, source = get_num_threads(getattr(args, "num_threads", None))
    workers = min(workers, total_threads)
    threads_per_worker = max(1, total_threads // workers)
    print(f"Using {workers} worker(s) with {threads_per_worker} CPU thread(s) each (usable cores {usable_cores}, source: {source})")
    for single_case_args in case_args:
        single_case_args.num_threads = threads_per_worker
        single_case_args._resources_checked = True
    results = {}
    if workers == 1:
        for single_case_args in case_args:
            try:
                results[single_case_args.case_dir] = process_single_case(single_case_args)
            except Exception as e:
                print(f"Error processing {single_case_args.case_dir}: {e}")
                results[single_case_args.case_dir] = f"error: {e}"
    else:
        # Limit the BLAS/OpenMP threads of the workers too (read when they import numpy), unless already set
        for variable in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
            os.environ.setdefault(variable, str(threads_per_worker))
        crashed = []
        # "spawn" so that every worker initializes CUDA on its own
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(process_single_case, single_case_args, workers): single_case_args for single_case_args in case_args}
            for future in as_completed(futures):
                try:
                    results[futures[future].case_dir] = future.result()
                except BrokenProcessPool:
                    # A worker died and took the pool with it: every unfinished case ends up here, not only the culprit
                    interrupted_args = futures[future]
                    _write_status(interrupted_args.case_dir, getattr(interrupted_args, "mode", "extracranial_vessels"),
                                  "interrupted", error="Worker pool terminated unexpectedly; this alone does not establish OOM")
                    crashed.append(interrupted_args)
                except Exception as e:
                    print(f"Error processing {futures[future].case_dir}: {e}")
                    results[futures[future].case_dir] = f"error: {e}"
        if crashed:
            print(f"A worker process died, running the {len(crashed)} unfinished case(s) one at a time to isolate it")
        for single_case_args in crashed:
            if is_case_processed(single_case_args):
                record_path = os.path.join(single_case_args.case_dir, getattr(single_case_args, "mode", "extracranial_vessels"), RUN_RECORD_FILENAME)
                results[single_case_args.case_dir] = load_json(record_path).get("times", {})
                _write_status(single_case_args.case_dir, getattr(single_case_args, "mode", "extracranial_vessels"), "complete", "complete")
                continue
            single_case_args._resources_checked = False
            # One case per pool, so a crash can only be attributed to the case that caused it
            with ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn")) as executor:
                try:
                    results[single_case_args.case_dir] = executor.submit(process_single_case, single_case_args, 1).result()
                except Exception as e:
                    print(f"Error processing {single_case_args.case_dir}: {e}")
                    results[single_case_args.case_dir] = f"error: {e}"
                    if isinstance(e, BrokenProcessPool):
                        _write_status(single_case_args.case_dir, getattr(single_case_args, "mode", "extracranial_vessels"),
                                      "interrupted", error="Worker died during sequential retry; inspect system OOM/signal records")

    n_failed = sum(isinstance(result, str) for result in results.values())
    print(f"Finished {len(results) - n_failed} of {len(results)} cases ({n_failed} failed)")
    return results
