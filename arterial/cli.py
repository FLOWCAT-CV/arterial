#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""
Command-line entry point of the Arterial pipeline.

Installed as the ``arterial`` command (see setup.py); ``python -m arterial.cli``
works as well.
"""

import os
import sys
import argparse
import math

from arterial.run.processor import SUPPORTED_MODES, IncompleteAnalysisError, InsufficientMemoryError, process_cases, process_single_case
from arterial.vessel_labelling.inference import MODEL_DIRS, MODEL_ALIASES
from arterial.vessel_labelling.vessel_labeller import CENTERLINE_METHODS


def _workers(value):
    if value == "auto":
        return value
    try:
        count = int(value)
        if count > 0:
            return count
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("workers must be 'auto' or a positive integer")


def _memory_budget(value):
    try:
        budget = float(value)
        if math.isfinite(budget) and budget > 0:
            return budget
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("memory_budget_gb must be a positive finite number")


def build_parser():
    """
    Builds the command-line parser of the Arterial pipeline.

    Returns
    -------
    parser : argparse.ArgumentParser
        Parser whose namespace is accepted by ArterialProcessor.

    """
    parser = argparse.ArgumentParser(prog="arterial", description="Arterial: automated vascular analysis of a head-and-neck CTA.")
    parser.add_argument("-cd", "--case_dir", type=str, nargs="+", required=True,
        help="Path to directory containing the nifti image (assumes that the nifti file has the basename of the dir). Required. "
        "Several directories can be given to process several cases; cases already completed with the same settings "
        "({mode}/arterial_run.json) are skipped.")
    parser.add_argument("-cnp", "--cta_nifti_path", type=str, required=False, default=None,
        help="Path to the nifti image. Not required (assumes is case_dir/cta.nii.gz).")
    parser.add_argument('-m', '--mode', type=str, required=False, default='extracranial_vessels', choices=SUPPORTED_MODES,
        help='Determines whether the analysis is performed for extracranial_vessels or intracranial_vessels. Not required.')
    parser.add_argument("-fast", "--fast_segmentation", action="store_true",
        help="Boolean argument to determine if fast segmentation is used or not. Use (True) if fast segmentation is wanted. "
        "Otherwise, full segmentation will be performed. Not required, default = False.")
    parser.add_argument('-sd', '--sampling_distance_mm', type=float, required=False, default=2,
        help='Sampling density (in mm) for the dense centerline graph sampling from the centerline models. Not required. Default = 2.')
    parser.add_argument("-ss", "--skip_segmentation", action="store_true",
        help="Boolean argument to determine if segmentation is predicted or not. Use (True) if segmentation is already "
        "predicted, to skip nnUNet inference and save time. If True, there should exist a nifti file with the binary map "
        "at case_dir/{mode}/segmentation.nii.gz. Not required, default = False.")
    parser.add_argument("-sce", "--skip_centerline_extraction", action="store_true",
        help="Boolean argument to determine if centerline extraction should be skipped or not. Not required, default = False.")
    parser.add_argument("-sb", "--skip_branching", action="store_true",
        help="Boolean argument to determine if centerline branching should be performed or not. Not required, default = False.")
    parser.add_argument("-sc", "--skip_clipping", action="store_true",
        help="Accepted for backwards compatibility; surface model clipping is not part of the pipeline and this flag has no effect.")
    parser.add_argument("-svl", "--skip_vessel_labelling", action="store_true",
        help="Boolean argument to determine if vessel labelling should be skipped or not. Not required, default = False.")
    parser.add_argument("-lm", "--labelling_model", type=str, required=False, default="point", choices=[*MODEL_DIRS, *MODEL_ALIASES],
        help="Vessel labelling model: point (unified labeller, labels segments and centerline points, 22 intra- and extracranial vessel types), "
        "segment (ResGAT, labels segments, 14 extracranial types, the default until v3) or legacy (original GATv2, 14 extracranial types). "
        "default and resgat are accepted for point and segment. Not required, default = point.")
    parser.add_argument("-cm", "--centerline_method", type=str, required=False, default="vmtk", choices=CENTERLINE_METHODS,
        help="Centerlines for vessel labelling: vmtk (centerline extraction stage) or skeleton (skeletonization of the segmentation; keeps "
        "loops such as the Circle of Willis). With skeleton, only segmentation and vessel labelling run, with the default labelling model. "
        "Not required, default = vmtk.")
    parser.add_argument("-sfe", "--skip_feature_extraction", action="store_true",
        help="Boolean argument to determine if feature extraction should be skipped or not. Not required, default = False.")
    parser.add_argument("-sap", "--skip_access_prediction", action="store_true",
        help="Boolean argument to determine if access prediction should be skipped or not. Not required, default = False.")
    parser.add_argument("--landmark_refinement_source", choices=("vmtk_network", "segmentation"),
                        default="vmtk_network", help="Landmark refinement source (default: vmtk_network).")
    parser.add_argument("-sld", "--skip_landmark_detection", action="store_true",
        help="Boolean argument to determine if landmark detection should be skipped or not. Not required, default = False.")
    parser.add_argument("-clnn", "--cl_dice_nnunet", action="store_true",
        help="Boolean argument to determine if nnunet trained with centerline dice should be used or not. Not required, default = False.")
    parser.add_argument("-ns", "--no_slicing", action="store_true",
        help="Boolean argument to determine if the image should be sliced or not. Meant to be used in case of intracranial_vessels segmentation for head CTA. "
        "Not required, default = False.")
    parser.add_argument("-s99", "--set_threshold_099", action="store_true",
        help="Boolean argument to determine if the segmentation logit threshold should be set to 0.99 or not. Not required, default = False.")
    parser.add_argument("-rs", "--resampling", type=str, required=False, default="torch", choices=["scipy", "torch"],
        help="Resampling used by nnunet before and after the network: scipy (CPU) or torch (GPU, falls back to scipy without a GPU). "
        "Not required, default = torch.")
    parser.add_argument("-nt", "--num_threads", type=int, required=False, default=None,
        help="Number of CPU threads (divided between workers). Not required, default = ARTERIAL_NUM_THREADS if set, "
        "otherwise the usable cores capped at 8.")
    parser.add_argument("-w", "--workers", type=_workers, required=False, default="auto",
        help="Maximum number of cases processed in parallel on the same GPU when several case directories are given. "
        "Use auto (default) for at most two workers, reduced to fit CPU, GPU memory and effective RAM limits.")
    parser.add_argument("--memory_budget_gb", type=_memory_budget, default=None,
        help="RAM planning budget in GiB (not a hard memory limit). Default: 80%% of available host/cgroup RAM. "
        "Worker admission also accounts for scan size; explicit budgets cannot exceed available RAM.")
    return parser


def run(argv=None):
    """
    Runs the pipeline from command-line arguments.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse instead of sys.argv[1:].

    Returns
    -------
    times : dict
        Wall-clock time of every stage, as returned by ArterialProcessor.perform_analysis. With several
        case directories, the times (or error message) of every case processed, by case directory.

    """
    parser = build_parser()
    args = parser.parse_args(argv)
    if len(set(os.path.realpath(case_dir) for case_dir in args.case_dir)) > 1:
        if args.cta_nifti_path is not None:
            parser.error("-cnp/--cta_nifti_path can only be used with a single case directory")
        return process_cases(args)

    args.case_dir = args.case_dir[0]
    return process_single_case(args)


def main(argv=None):
    """
    Entry point of the ``arterial`` command.

    Parameters
    ----------
    argv : list of str, optional
        Arguments to parse instead of sys.argv[1:].

    Returns
    -------
    exit_status : int
        0 if every case was analysed completely, 1 otherwise.

    """
    try:
        results = run(argv)
    except (IncompleteAnalysisError, InsufficientMemoryError) as e:
        print(f"Error: {e}")
        return 1
    # With several cases, failed cases are reported as an error message instead of their stage times
    return 1 if any(isinstance(result, str) for result in results.values()) else 0

if __name__ == "__main__":
    sys.exit(main())
