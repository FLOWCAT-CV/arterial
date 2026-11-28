#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import os

import numpy as np

from arterial.vessel_labelling.preprocessing.preprocessing import build_nx_graph_from_segments_array
from arterial.vessel_labelling.inference import perform_inference, UNIFIED_MODEL_VERSIONS
from arterial.vessel_labelling.utils import make_graph_plot
from arterial.io.load_and_save_operations import load_pickle, save_pickle, load_numpy, save_numpy

CENTERLINE_METHODS = ["vmtk", "skeleton"]

class VesselLabeller():
    """
    VesselLabeller class to perform vessel labelling over centerline model.   
    
    """
    def __init__(self, 
                 case_dir, 
                 mode="extracranial_vessels", 
                 centerline_segments_array_path=None,
                 centerline_method="vmtk"
                 ):
        """
        Initializes object of the VesselLabeller class.

        Parameters
        ----------
        case_dir : string or path-like object
            Path to case directory, where outputs will be saved. 
        mode : string, optional
            Mode of the vessel labeller. The default is "extracranial_vessels", it can also be "intracranial_vessels".
        centerline_segments_array_path : string or path-like object, optional
            Path to centerline segments array. If None, it will be set to `{mode}/centerline_segments_array.npy`
            (VMTK) or `{mode}/skeleton_segments_array.npy` (skeleton). The default is None.
        centerline_method : string, optional
            Centerlines the segments graph is built from: "vmtk" (centerline extraction stage) or "skeleton"
            (skeletonization of `{mode}/segmentation.nii.gz`, which keeps loops such as the Circle of Willis and
            needs no VMTK). Skeleton graphs are labelled by the unified model only. The default is "vmtk".
        
        """
        assert case_dir is not None, "case_dir should be provided as the directory where all results will be saved."
        assert mode in ["extracranial_vessels", "intracranial_vessels"], "mode should be either 'extracranial_vessels' or 'intracranial_vessels'."
        assert centerline_method in CENTERLINE_METHODS, f"centerline_method should be one of {CENTERLINE_METHODS}."

        self.case_dir = case_dir
        self.mode = mode
        self.centerline_method = centerline_method

        self.segmentation_path = os.path.join(self.case_dir, self.mode, "segmentation.nii.gz")
        if centerline_segments_array_path is None:
            name = "centerline_segments_array.npy" if centerline_method == "vmtk" else "skeleton_segments_array.npy"
            self.centerline_segments_array_path = os.path.join(self.case_dir, self.mode, name)
        else:
            self.centerline_segments_array_path = centerline_segments_array_path
        self.centerline_segments_array = None

        self.segments_graph = None
        self.segments_graph_pred = None

        self.segments_graph_path = os.path.join(self.case_dir, self.mode, "segments_graph.pickle")
        self.segments_graph_pred_path = os.path.join(self.case_dir, self.mode, "segments_graph_pred.pickle")
        self.segments_array_pred_path = os.path.join(self.case_dir, self.mode, "segments_array_pred.npy")
        self.segments_graph_plot_path = os.path.join(self.case_dir, self.mode, "segments_graph.png")
        self.segments_graph_pred_plot_path = os.path.join(self.case_dir, self.mode, "segments_graph_pred.png")

    def release_memory(self):
        """
        Releases references to loaded volumes and large intermediate results.

        Keeps paths, configuration and small result summaries. Files and externally held
        arrays are unchanged; later stage calls reload their required inputs from disk.

        """
        self.centerline_segments_array = None
        self.segments_graph = None
        self.segments_graph_pred = None

    def build_segments_graph(self, save=True):
        """
        Runs preprocessing for vessel labelling. Generates a networkx graph where
        vessel segments are represented by edges, and nodes correspond to bifurcations.
        We call these "segments" graphs. Also performs featurization at a segment level.

        With centerline_method "skeleton", the centerline segments are first extracted from the
        segmentation by skeletonization and saved as `{mode}/skeleton_segments_array.npy`, in the
        coordinate frame of the VMTK centerlines.

        Parameters
        ----------
        save : bool, optional
            Whether to save the generated graph. The default is True.
        
        Returns
        -------

        """        
        if save: os.makedirs(os.path.join(self.case_dir, self.mode), exist_ok=True)
        if self.centerline_method == "skeleton":
            self.extract_skeleton_segments_array(save=save)
        else:
            self._load_centerline_segments_array()
        # Build segments graph from centerline segments array
        print("Building segments graph...")
        self.segments_graph = build_nx_graph_from_segments_array(self.centerline_segments_array)

        if save:
            print(f"Saving segments graph to {self.segments_graph_path}")
            save_pickle(self.segments_graph, self.segments_graph_path)
            print(f"Saving segments graph plot to {self.segments_graph_plot_path}")
            make_graph_plot(self.segments_graph, label="cell_id", output_path=self.segments_graph_plot_path)

    def extract_skeleton_segments_array(self, save=True):
        """
        Extracts centerline segments from `{mode}/segmentation.nii.gz` by skeletonization
        (unified.skeleton.skeleton_segments_array), relative to the LPI corner of the image as the
        VMTK centerlines, and saves them as `{mode}/skeleton_segments_array.npy`.

        Parameters
        ----------
        save : bool, optional
            Whether to save the array. The default is True.

        Returns
        -------

        """
        import nibabel as nib
        from arterial.vessel_labelling.unified.skeleton import skeleton_segments_array
        from arterial.centerline_extraction.postprocessing.postprocessing import compute_lpi_corner_coordinates
        if not os.path.isfile(self.segmentation_path):
            raise FileNotFoundError(f"Segmentation not found in {self.segmentation_path}")
        print("Extracting skeleton centerlines...")
        segmentation = nib.load(self.segmentation_path)
        mask = np.asanyarray(segmentation.dataobj) > 0
        corner = compute_lpi_corner_coordinates(segmentation.affine, mask.shape)
        self.centerline_segments_array = skeleton_segments_array(mask, segmentation.affine, origin=corner)
        if save:
            print(f"Saving skeleton segments array to {self.centerline_segments_array_path}")
            save_numpy(self.centerline_segments_array, self.centerline_segments_array_path)

    def predict_vessel_types(self, ensemble=True, save=True, model_version="default", split_segments=True):
        """
        This method calls perform_inference to label the segments graph generated in preprocessing,
        with one trained model or an ensemble of models.

        Besides the predicted graph, it saves `{mode}/segments_array_pred.npy`, the centerline segments
        array with one row per edge of the predicted graph (row = cell_id). It equals the input array
        unless the unified model split segments, and it is what feature extraction reads.

        Parameters
        ----------
        ensemble : bool, optional
            Whether to use an ensemble of models. The default is True.
        save : bool, optional  
            Whether to save the predicted graph. The default is True.
        model_version : string, optional
            Model version: "default" (unified labeller, 22 intra- and extracranial classes), "resgat"
            (ResGAT, 14 extracranial classes, the default until v3) or "legacy" (original GATv2). The default is "default".
        split_segments : bool, optional
            Unified labeller only: split segments where the label of their points changes. The default is True.

        Returns
        -------

        """
        if self.segments_graph is None:
            if os.path.isfile(self.segments_graph_path):
                self._load_segments_graph()
            else:
                self.build_segments_graph()

        # Perform sanity check on the segments graph
        self.segments_graph_sanity_check()
        if self.centerline_method == "skeleton" and model_version not in UNIFIED_MODEL_VERSIONS:
            raise ValueError(f"model_version '{model_version}' was trained on VMTK centerlines only; skeleton centerlines need model_version='default'.")
            
        print("Predicting vessel types...")
        self.segments_graph_pred = perform_inference(self.segments_graph, self.mode, ensemble, model_version, split_segments)

        if save:
            print(f"Saving predicted segments graph to {self.segments_graph_pred_path}")
            save_pickle(self.segments_graph_pred, self.segments_graph_pred_path)
            print(f"Saving predicted segments array to {self.segments_array_pred_path}")
            save_numpy(self.segments_array_pred(), self.segments_array_pred_path)
            print(f"Saving predicted segments graph plot to {self.segments_graph_pred_plot_path}")
            make_graph_plot(self.segments_graph_pred, label="vessel_type_name", output_path=self.segments_graph_pred_plot_path)

    def segments_array_pred(self):
        """
        Builds the centerline segments array of the predicted graph: one row per cell_id, with the
        coordinates and radii of its edge ([:, 0] and [:, 1], as centerline_segments_array). Rows
        without an edge (input segments with a single point) keep the input row.

        Parameters
        ----------

        Returns
        -------
        segments_array_pred : numpy.array
            Object array (cell_ids x 2).

        """
        if self.centerline_segments_array is None and os.path.isfile(self.centerline_segments_array_path):
            self._load_centerline_segments_array()
        edges = {int(e["cell_id"]): e for _u, _v, e in self.segments_graph_pred.edges(data=True)}
        n = max(max(edges) + 1, 0 if self.centerline_segments_array is None else len(self.centerline_segments_array))
        out = np.empty((n, 2), dtype=object)
        for cell_id in range(n):
            if cell_id in edges:
                out[cell_id, 0], out[cell_id, 1] = edges[cell_id]["coordinate_array"], edges[cell_id]["radius_array"]
            else:
                out[cell_id, 0], out[cell_id, 1] = self.centerline_segments_array[cell_id, 0], self.centerline_segments_array[cell_id, 1]
        return out

    def segments_graph_sanity_check(self):
        """
        Performs sanity check on segments graph. Raises an error
        if the graph has less than 2 edges.

        Parameters
        ----------

        Returns
        -------

        """
        if self.segments_graph is None:
            raise ValueError("Segments graph is not loaded or created.")
        if len(self.segments_graph.edges) < 2:
            raise ValueError("Segment graph has less than 2 edges. This is a critical error, processing is interrupted.")

    def _load_centerline_segments_array(self):
        if not os.path.isfile(self.centerline_segments_array_path):
            raise FileNotFoundError(f"Centerline segments array not found in {self.centerline_segments_array_path}")
        
        self.centerline_segments_array = load_numpy(self.centerline_segments_array_path)

    def _load_segments_graph(self):
        if not os.path.isfile(self.segments_graph_path):
            raise FileNotFoundError(f"Segments graph not found in {self.segments_graph_path}")
        self.segments_graph = load_pickle(self.segments_graph_path)

    def _load_segments_graph_pred(self):
        if not os.path.isfile(self.segments_graph_pred_path):
            raise FileNotFoundError(f"Predicted segments graph not found in {self.segments_graph_pred_path}")
        self.segments_graph_pred = load_pickle(self.segments_graph_pred_path)

    def _set_case_dir(self, case_dir):
        if not isinstance(case_dir, str):
            raise ValueError("case_dir should be a string.")
        self.case_dir = case_dir

    def _set_mode(self, mode):
        if mode not in ["extracranial_vessels", "intracranial_vessels"]:
            raise ValueError("mode should be either 'extracranial_vessels' or 'intracranial_vessels'.")
        self.mode = mode

    def _set_centerline_segments_array_path(self, path):
        if not isinstance(path, str):
            raise ValueError("path should be a string.")
        self.centerline_segments_array_path = path
    
    def _set_segments_graph_path(self, path):
        if not isinstance(path, str):
            raise ValueError("path should be a string.")
        self.segments_graph_path = path
    
    def _set_segments_graph_pred_path(self, path):
        if not isinstance(path, str):
            raise ValueError("path should be a string.")
        self.segments_graph_pred_path = path

    def _set_segments_graph_plot_path(self, path):
        if not isinstance(path, str):
            raise ValueError("path should be a string.")
        self.segments_graph_plot_path = path

    def _set_segments_graph_pred_plot_path(self, path):
        if not isinstance(path, str):
            raise ValueError("path should be a string.")
        self.segments_graph_pred_plot_path = path

    def make_segments_graph_plot(self):
        if self.segments_graph is None:
            if os.path.isfile(self.segments_graph_path):
                self.segments_graph = load_pickle(self.segments_graph_path)
            else:
                self.build_segments_graph()
        print(f"Saving segments graph plot to {self.segments_graph_plot_path}")
        make_graph_plot(self.segments_graph, label="cell_id", output_path=self.segments_graph_plot_path)
    
    def make_segments_graph_pred_plot(self):
        if self.segments_graph_pred is None:
            if os.path.isfile(self.segments_graph_pred_path):
                self._load_segments_graph_pred()
            else:
                self.predict_vessel_types()
        print(f"Saving segments predicted graph plot to {self.segments_graph_pred_plot_path}")
        make_graph_plot(self.segments_graph_pred, label="vessel_type_name", output_path=self.segments_graph_pred_plot_path)
