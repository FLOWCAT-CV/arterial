#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import torch
import cc3d

import numpy as np
import torchio as tio
from scipy import ndimage
from skimage.morphology import skeletonize


class SingleCTADataset:
    """
    Dataset class for loading a single CTA for the landmark detection model.

    Parameters
    ----------
    cta_array : np.ndarray
        CTA data.
    cta_affine : np.ndarray
        Affine transformation matrix.
    segmentation_array : np.ndarray, optional
        Vessel segmentation mask. If provided, will be used as second channel.
    """
    def __init__(self, 
                 cta_array, 
                 cta_affine,
                 segmentation_array=None
                 ):
        self.cta_array = cta_array
        self.cta_affine = cta_affine
        self.segmentation_array = segmentation_array
        self.target_spacing = (0.8, 0.8, 0.8)  # mm
        self.target_shape = (320, 320, 480)  # (W, H, D)
        self.clipping_lower_bound = 0
        self.clipping_upper_bound = 700

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        """
        Uses TorchIO to resample, crop and pad the CTA to the target shape and spacing and normalize the data.
        Returns 1-channel or 2-channel volume depending on whether segmentation was provided.
        """
        # Process CTA
        tio_img = tio.ScalarImage(tensor=torch.from_numpy(np.asarray(self.cta_array, dtype=np.float32)).unsqueeze(0), affine=self.cta_affine)
        tio_img = tio.Resample(self.target_spacing, scalars_only=True)(tio_img)
        tio_img = tio.CropOrPad(self.target_shape)(tio_img)
        
        # Normalize CTA: clip and divide
        cta_volume = torch.clamp(tio_img.data, self.clipping_lower_bound, self.clipping_upper_bound) / self.clipping_upper_bound
        # Transpose to match training: (C, H, W, D) -> (C, D, H, W)
        cta_volume = cta_volume.permute(0, 3, 1, 2).float()
        
        preprocessed_affine = tio_img.affine
        
        # If segmentation provided, process and stack as second channel
        if self.segmentation_array is not None:
            tio_seg = tio.ScalarImage(
                tensor=torch.from_numpy(self.segmentation_array.astype(np.float32, copy=False)).unsqueeze(0),
                affine=self.cta_affine
            )
            tio_seg = tio.Resample(self.target_spacing, scalars_only=True, image_interpolation="nearest")(tio_seg)
            tio_seg = tio.CropOrPad(self.target_shape)(tio_seg)
            
            # Binarize segmentation
            seg_volume = (tio_seg.data > 0).float()
            # Transpose to match training: (C, H, W, D) -> (C, D, H, W)
            seg_volume = seg_volume.permute(0, 3, 1, 2)
            
            # Stack: (2, D, H, W)
            volume = torch.cat([cta_volume, seg_volume], dim=0)
        else:
            volume = cta_volume

        return volume, preprocessed_affine


def preprocess_for_landmark_detection(cta_array, cta_affine, segmentation_array=None, device='cpu'):
    """
    Prepare the input array for the model.

    Parameters
    ----------
    cta_array : np.ndarray
        CTA data.
    cta_affine : np.ndarray
        Affine transformation matrix.
    segmentation_array : np.ndarray, optional
        Vessel segmentation mask. If provided, creates 2-channel input.
    device : str
        Device to run the model on ('cpu' or 'cuda'). Defaults to 'cpu'.

    Returns
    -------
    preprocessed_volume : torch.Tensor
        Preprocessed volume. Shape (1, C, D, H, W) where C=1 or 2.
    preprocessed_affine : np.ndarray
        Affine transformation matrix.
    """
    dataset = SingleCTADataset(cta_array, cta_affine, segmentation_array)
    preprocessed_volume, preprocessed_affine = dataset[0]
    return preprocessed_volume.unsqueeze(0).to(device), preprocessed_affine


def resample_mask_to_original_cta(predicted_mask_array, predicted_mask_affine, cta_array, cta_affine):
    """
    Resample the predicted mask to the original CTA space.

    Parameters
    ----------
    predicted_mask_array : np.ndarray
        Predicted mask.
    predicted_mask_affine : np.ndarray
        Affine transformation matrix of the predicted mask.
    cta_array : np.ndarray
        CTA data.
    cta_affine : np.ndarray
        Affine transformation matrix of the CTA.

    Returns
    -------
    resampled_predicted_mask : np.ndarray
        Resampled predicted mask.
    """
    tio_img = tio.ScalarImage(tensor=torch.from_numpy(predicted_mask_array).unsqueeze(0), affine=predicted_mask_affine)
    target_spacing = np.abs(np.diag(cta_affine)[:3])
    tio_img = tio.Resample(target_spacing, scalars_only=True, image_interpolation="nearest")(tio_img)
    tio_img = tio.CropOrPad(cta_array.shape)(tio_img)
    return tio_img.data.squeeze(0).numpy()


# Reference TICA→MCA distances from GT analysis. Used to flag anatomically
# implausible MCA placements at inference time (no GT required).
# Index 0 = r-mca (r-tica pair), index 1 = l-mca (l-tica pair).
_TICA_MCA_DIST_MEAN = np.array([17.1, 16.1])  # mm
_TICA_MCA_DIST_STD  = np.array([ 6.2,  7.0])  # mm
_MIRROR_MIN_DISP_MM = 5.0


def _apply_mca_mirror_correction(centroids_ras):
    """
    Conditional mirror-reflection correction for MCA landmarks.

    When one MCA has an anatomically implausible TICA→MCA distance and the
    contralateral MCA is healthy, the healthy MCA is reflected across the
    sagittal midplane (estimated from all four bilateral landmarks) to replace
    the bad prediction.

    Landmark index layout (training label order 1-6):
        0=l-tica  1=r-tica  2=l-eica  3=r-eica  4=r-mca  5=l-mca

    Parameters
    ----------
    centroids_ras : np.ndarray, shape (6, 3)
        Landmark coordinates in RAS mm. Modified in-place.

    Returns
    -------
    centroids_ras : np.ndarray
    correction_log : dict  {landmark_name: {"displacement_mm": float}}
    """
    L_TICA, R_TICA, L_EICA, R_EICA, R_MCA, L_MCA = 0, 1, 2, 3, 4, 5

    bilateral = centroids_ras[[L_TICA, R_TICA, L_EICA, R_EICA], 0]
    if np.all(np.isnan(bilateral)):
        return centroids_ras, {}
    # Missing landmarks are NaN and are left out of the midplane
    midplane_x = float(np.nanmean(bilateral))

    r_dist = float(np.linalg.norm(centroids_ras[R_MCA] - centroids_ras[R_TICA]))
    l_dist = float(np.linalg.norm(centroids_ras[L_MCA] - centroids_ras[L_TICA]))

    def _bad(dist, i):
        # A NaN distance (missing MCA or TICA) counts as bad
        return not (_TICA_MCA_DIST_MEAN[i] - 2.0 * _TICA_MCA_DIST_STD[i] <= dist <= _TICA_MCA_DIST_MEAN[i] + 2.0 * _TICA_MCA_DIST_STD[i])

    r_bad, l_bad = _bad(r_dist, 0), _bad(l_dist, 1)
    correction_log = {}

    for bad_idx, good_idx, name, is_bad, contra_bad in [
        (R_MCA, L_MCA, "r-mca", r_bad, l_bad),
        (L_MCA, R_MCA, "l-mca", l_bad, r_bad),
    ]:
        if is_bad and not contra_bad:
            mirrored = np.array([2.0 * midplane_x - centroids_ras[good_idx, 0],
                                 centroids_ras[good_idx, 1],
                                 centroids_ras[good_idx, 2]])
            if np.any(np.isnan(mirrored)):
                continue
            disp = float(np.linalg.norm(mirrored - centroids_ras[bad_idx]))
            # A missing MCA (NaN displacement) is always replaced by the mirrored one
            if np.isnan(disp) or disp > _MIRROR_MIN_DISP_MM:
                centroids_ras[bad_idx] = mirrored
                correction_log[name] = {"displacement_mm": None if np.isnan(disp) else round(disp, 1)}

    return centroids_ras, correction_log


def postprocess_preds(preds, affine, return_mask=False):
    """
    Postprocess model predictions to extract landmark coordinates.

    Parameters
    ----------
    preds : torch.Tensor
        Model predictions with shape (1, 7, D, H, W).
    affine : np.ndarray
        Affine transformation matrix of the preprocessed volume.
    return_mask : bool
        Whether to return the predicted mask.

    Returns
    -------
    landmarks_ras_mm : np.ndarray
        Landmark coordinates in mm space (6, 3).
    predicted_mask : np.ndarray or None
        Predicted mask. None if return_mask is False.
    """
    preds = preds.cpu().numpy()[0]  # Remove batch dim: (7, D, H, W)

    # Create combined mask by taking the class with highest confidence
    combined = np.zeros(preds.shape[1:], dtype=np.uint8)
    confidence_map = np.zeros(preds.shape[1:], dtype=np.float32)

    for c in range(1, preds.shape[0]):  # Skip background (class 0)
        mask = (preds[c] > -1) & ((preds[c] > confidence_map) | (combined == 0))
        confidence_map[mask] = preds[c][mask]
        combined[mask] = c

    # Detect centroids for each landmark class
    centroids_ijk = np.zeros((6, 3), dtype=np.float32)
    all_largest_components = []

    for label in range(1, 7):  # Classes 1-6
        binary_mask = (combined == label).astype(np.uint8)
        # Apply a 2x2 morphological closing on each (axis 0, axis 1) slice to clean up the mask.
        # This reproduces the previous OpenCV call, which treated axis 2 as channels; OpenCV >= 5
        # rejects 3D inputs, and scipy needs no extra dependency.
        binary_mask = ndimage.binary_closing(binary_mask, structure=np.ones((2, 2, 1), dtype=bool)).astype(np.uint8)
        # Find largest connected component
        labels_cc = cc3d.largest_k(binary_mask, k=1, connectivity=26)
        all_largest_components.append(labels_cc)
        # Calculate centroid
        stats = cc3d.statistics(labels_cc)
        if len(stats["centroids"]) > 1:
            centroid = stats["centroids"][1]  # Index 1 is the largest component
            # Convert from (z, y, x) to (x, y, z) order to match original
            centroids_ijk[label - 1] = [centroid[1], centroid[2], centroid[0]]
        else:
            # No voxel of this class was predicted: NaN marks it as missing (a placeholder would look like a detection)
            print(f"Warning: landmark class {label} was not detected")
            centroids_ijk[label - 1] = np.nan

    # Convert to mm coordinates with affine from preprocessed volume
    centroids_ras = np.array([ijk_to_ras(centroids_ijk[i], affine) for i in range(6)])

    # MCA mirror correction: fixes hemisphere confusion when one MCA is
    # placed on the wrong side (detected via anatomical distance plausibility).
    centroids_ras, _ = _apply_mca_mirror_correction(centroids_ras)

    if return_mask:
        combined_largest_components = np.zeros(preds.shape[1:], dtype=np.uint8)
        for i, mask in enumerate(all_largest_components):
            combined_largest_components[mask > 0] = i + 1
        combined_largest_components = combined_largest_components.transpose(1, 2, 0)
        return centroids_ras, combined_largest_components
    else:
        return centroids_ras, None


def ras_to_ijk(coordinates_ras, affine):
    """Convert RAS coordinates to IJK coordinates."""
    return np.dot(np.linalg.inv(affine), np.append(coordinates_ras, 1))[:3]


def ijk_to_ras(coordinates_ijk, affine):
    """Convert IJK coordinates to RAS coordinates."""
    return np.dot(affine, np.append(coordinates_ijk, 1))[:3]


# =============================================================================
# LANDMARK REFINEMENT FUNCTIONS
# =============================================================================

def refine_landmarks_with_segmentation(landmarks_dict, segmentation_array, affine, 
                                        method='adaptive', search_radius_mm=5.0,
                                        refinement_source='vmtk_network', network_files=None):
    """
    Refines landmark positions using networks with segmentation fallback.
    
    Snaps landmarks to the vessel centerline or bifurcation points.

    Parameters
    ----------
    landmarks_dict : dict
        Dictionary of landmark names to RAS coordinates.
    segmentation_array : np.ndarray
        Binary vessel segmentation mask.
    affine : np.ndarray
        Affine transformation matrix.
    method : str
        Refinement method: 'centerline', 'bifurcation', 'adaptive'.
        'adaptive' uses bifurcation for eica landmarks, centerline for others.
    search_radius_mm : float
        Maximum search radius in mm.

    refinement_source : str
        'vmtk_network' (default) or 'segmentation'. Networks fall back to the segmentation.
    network_files : sequence of path-like, optional
        Saved VMTK networks. Missing or invalid networks use segmentation refinement.

    Returns
    -------
    refined_landmarks : dict
        Dictionary of refined landmark coordinates.
    refinement_stats : dict
        Displacements, effective sources and fallback reasons per landmark.

    """
    if refinement_source not in ('vmtk_network', 'segmentation'):
        raise ValueError("Unknown refinement_source: " + str(refinement_source))
    if method not in ('adaptive', 'bifurcation', 'centerline'):
        raise ValueError("Unknown refinement method: " + str(method))
    refiner = _LandmarkRefiner(landmarks_dict, segmentation_array, affine)
    if refinement_source == 'vmtk_network':
        points, junctions, errors = _load_network_candidates(network_files)
        refined_landmarks = refiner.refine_network(points, junctions, errors, method, search_radius_mm)
    else:
        refined_landmarks = refiner.refine_all(method=method, search_radius_mm=search_radius_mm)
    return refined_landmarks, refiner.get_stats()


def _load_network_candidates(network_files):
    # Keep topology identifiers local to each file. Radius attributes are not used.
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    points, junctions, errors = [], [], []
    for path in sorted(network_files or [], key=str):
        try:
            reader = vtk.vtkPolyDataReader()
            failures = []
            reader.AddObserver('ErrorEvent', lambda *args: failures.append(True))
            reader.SetFileName(str(path))
            reader.Update()
            network = reader.GetOutput()
            topology = network.GetCellData().GetArray('Topology')
            if failures or reader.GetErrorCode() or network.GetPoints() is None:
                raise ValueError('unreadable network')
            xyz = vtk_to_numpy(network.GetPoints().GetData()).astype(float)
            count = network.GetNumberOfCells()
            if not len(xyz) or not np.all(np.isfinite(xyz)) or count == 0:
                raise ValueError('invalid network geometry')
            if topology is None or topology.GetNumberOfComponents() != 2 or topology.GetNumberOfTuples() != count:
                raise ValueError('invalid Topology array')
            ids = vtk_to_numpy(topology)
            if not np.all(np.isfinite(ids)) or not np.all(ids == np.floor(ids)):
                raise ValueError('invalid topology identifiers')
            if network.GetNumberOfLines() != count:
                raise ValueError('network contains non-line cells')
            connectivity = vtk_to_numpy(network.GetLines().GetConnectivityArray())
            offsets = vtk_to_numpy(network.GetLines().GetOffsetsArray())
            if len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != len(connectivity) or np.any(np.diff(offsets) < 2):
                raise ValueError('invalid branch offsets')
            if np.any(connectivity < 0) or np.any(connectivity >= len(xyz)):
                raise ValueError('invalid branch connectivity')
            groups = {}
            used_points = set()
            for index in range(count):
                indices = connectivity[offsets[index]:offsets[index + 1]]
                used_points.update(indices)
                for junction_id, point_id in zip(ids[index], (indices[0], indices[-1])):
                    groups.setdefault(int(junction_id), []).append((index, point_id))
            file_junctions = []
            for junction_id, endpoints in sorted(groups.items()):
                if junction_id >= 0 and len({branch for branch, _ in endpoints}) >= 3:
                    # Preserve sampled endpoints, including slightly separated junction ends.
                    file_junctions.extend(xyz[point] for point in sorted({point for _, point in endpoints}))
            points.extend(xyz[index] for index in sorted(used_points))
            junctions.extend(file_junctions)
        except (ValueError, OSError, RuntimeError) as error:
            reason = f'{path}: {error}'
            errors.append(reason)
            print(f'Network refinement fallback: {reason}')
    if not network_files:
        errors.append('no network files')
    return np.asarray(points).reshape(-1, 3), np.asarray(junctions).reshape(-1, 3), errors


class _LandmarkRefiner:
    """Internal class for landmark refinement."""
    
    def __init__(self, landmarks_dict, segmentation_array, affine):
        self.original_landmarks = landmarks_dict.copy()
        self.segmentation = (segmentation_array > 0).astype(np.uint8)
        self.affine = affine
        
        self._crop_offset = np.zeros(3, dtype=int)
        self._centerline = None
        self._centerline_points = None
        self._bifurcation_points = None
        
        self.refined_landmarks = {}
        self.stats = {}
    
    @property
    def centerline(self):
        if self._centerline is None:
            cleaned = cc3d.largest_k(self.segmentation, k=10, connectivity=26)
            cleaned = (cleaned > 0).astype(np.uint8)
            bounds = ndimage.find_objects(cleaned)
            if bounds:
                crop = tuple(slice(max(0, axis.start - 1), min(size, axis.stop + 1))
                             for axis, size in zip(bounds[0], cleaned.shape))
                self._crop_offset = np.array([axis.start for axis in crop])
                cleaned = cleaned[crop]
            self._centerline = skeletonize(cleaned).astype(np.uint8)
        return self._centerline
    
    @property
    def centerline_points(self):
        if self._centerline_points is None:
            self._centerline_points = np.array(np.where(self.centerline > 0)).T + self._crop_offset
        return self._centerline_points
    
    @property
    def bifurcation_points(self):
        if self._bifurcation_points is None:
            points = self.centerline_points
            local = points - self._crop_offset
            padded = np.pad(self.centerline, 1)
            neighbor_count = np.zeros(len(points), dtype=np.uint8)
            for offset in np.ndindex(3, 3, 3):
                if offset != (1, 1, 1):
                    neighbor_count += padded[tuple((local + offset).T)]
            coords = points[neighbor_count > 2]
            self._bifurcation_points = self._cluster_points(coords, 3.0) if len(coords) > 0 else np.array([]).reshape(0, 3)
        return self._bifurcation_points
    
    def _distances_mm(self, points_ijk, coords_ijk):
        # Voxel offsets through the affine's linear part: correct for anisotropic and oblique voxel grids
        return np.linalg.norm((np.asarray(points_ijk, dtype=float) - coords_ijk) @ self.affine[:3, :3].T, axis=1)

    def _cluster_points(self, points, min_dist_mm):
        if len(points) == 0:
            return np.array([])
        clustered = []
        used = np.zeros(len(points), dtype=bool)
        for i, p in enumerate(points):
            if used[i]:
                continue
            dists = self._distances_mm(points, p)
            cluster_mask = dists < min_dist_mm
            used[cluster_mask] = True
            clustered.append(np.mean(points[cluster_mask], axis=0))
        return np.array(clustered)
    
    def refine_all(self, method='adaptive', search_radius_mm=5.0):
        bifurc_landmarks = ['l-eica', 'r-eica']
        
        for name, coords in self.original_landmarks.items():
            if coords is None or not isinstance(coords, (list, tuple)) or len(coords) != 3 or not np.all(np.isfinite(coords)):
                self.refined_landmarks[name] = coords
                continue
            
            coords_ijk = ras_to_ijk(np.array(coords), self.affine)
            
            if method == 'adaptive':
                if name in bifurc_landmarks:
                    refined_ijk, dist = self._snap_to_bifurcation(coords_ijk, search_radius_mm * 1.5)
                else:
                    refined_ijk, dist = self._snap_to_centerline(coords_ijk, search_radius_mm)
            elif method == 'bifurcation':
                refined_ijk, dist = self._snap_to_bifurcation(coords_ijk, search_radius_mm)
            else:  # centerline
                refined_ijk, dist = self._snap_to_centerline(coords_ijk, search_radius_mm)
            
            refined_ras = ijk_to_ras(refined_ijk, self.affine).tolist()
            self.refined_landmarks[name] = tuple(refined_ras)
            self.stats[name] = {'displacement_mm': float(dist), 'method': method,
                                'effective_source': 'segmentation', 'fallback_reason': None}
        
        return self.refined_landmarks
    
    def refine_network(self, points, junctions, errors, method, search_radius_mm):
        candidates = []
        for values in (points, junctions):
            if len(values):
                voxels = np.rint((values - self.affine[:3, 3]) @ np.linalg.inv(self.affine[:3, :3]).T)
                valid = np.all(np.isfinite(voxels), axis=1) & np.all(voxels >= 0, axis=1) & np.all(voxels < self.segmentation.shape, axis=1)
                values, voxels = values[valid], voxels[valid].astype(int)
                values = values[self.segmentation[tuple(voxels.T)] > 0]
            candidates.append(values)
        fallback = {}
        reasons = {}
        for name, coords in self.original_landmarks.items():
            if coords is None or not isinstance(coords, (list, tuple)) or len(coords) != 3 or not np.all(np.isfinite(coords)):
                self.refined_landmarks[name] = coords
                continue
            use_junction = method == 'bifurcation' or (method == 'adaptive' and name in ('l-eica', 'r-eica'))
            radius = search_radius_mm * (1.5 if method == 'adaptive' and use_junction else 1.0)
            values = candidates[int(use_junction)]
            if len(values):
                distances = np.linalg.norm(values - coords, axis=1)
                index = np.argmin(distances)
                if distances[index] <= radius:
                    self.refined_landmarks[name] = tuple(values[index].tolist())
                    self.stats[name] = {'displacement_mm': float(distances[index]), 'method': method,
                                        'effective_source': 'vmtk_network', 'fallback_reason': None}
                    continue
            fallback[name] = coords
            reasons[name] = '; '.join(errors) if errors else 'no eligible network candidate within radius'
        original = self.original_landmarks
        self.original_landmarks = fallback
        self.refine_all(method, search_radius_mm)
        self.original_landmarks = original
        for name in fallback:
            self.stats[name]['fallback_reason'] = reasons[name]
        return self.refined_landmarks

    def _snap_to_centerline(self, coords_ijk, search_radius_mm):
        if len(self.centerline_points) == 0:
            return coords_ijk, 0.0
        
        dists = self._distances_mm(self.centerline_points, coords_ijk)
        min_idx = np.argmin(dists)
        min_dist_mm = dists[min_idx]
        
        if min_dist_mm > search_radius_mm:
            return coords_ijk, 0.0
        
        return self.centerline_points[min_idx], min_dist_mm
    
    def _snap_to_bifurcation(self, coords_ijk, search_radius_mm):
        if len(self.bifurcation_points) == 0:
            return self._snap_to_centerline(coords_ijk, search_radius_mm)
        
        dists = self._distances_mm(self.bifurcation_points, coords_ijk)
        min_idx = np.argmin(dists)
        min_dist_mm = dists[min_idx]
        
        if min_dist_mm > search_radius_mm:
            return self._snap_to_centerline(coords_ijk, search_radius_mm)
        
        return self.bifurcation_points[min_idx], min_dist_mm
    
    def get_stats(self):
        if not self.stats:
            return {}
        displacements = [s['displacement_mm'] for s in self.stats.values()]
        return {
            'mean_displacement_mm': float(np.mean(displacements)),
            'max_displacement_mm': float(np.max(displacements)),
            'per_landmark': self.stats
        }
