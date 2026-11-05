# Segmentation Module

The segmentation module provides deep learning-based vessel segmentation for CT Angiography (CTA) images. It leverages **nnU-Net v2** as the underlying framework to perform accurate segmentation of both intracranial and extracranial vasculature.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Usage](#usage)
  - [Minimal Example](#minimal-example)
  - [Extracranial Vessel Segmentation](#extracranial-vessel-segmentation)
  - [Intracranial Vessel Segmentation](#intracranial-vessel-segmentation)
  - [Fast Segmentation Mode](#fast-segmentation-mode)
- [Processing Pipeline Variations](#processing-pipeline-variations)
- [Expected Outputs](#expected-outputs)
- [Configuration Options](#configuration-options)
- [Module Components](#module-components)
- [References](#references)

---

## Overview

The segmentation module performs binary vascular segmentation on CTA images, producing masks that identify blood vessels within the head and neck region. It supports two primary modes of operation:

| Mode | Description | Resolution | Use Case |
|------|-------------|------------|----------|
| `extracranial_vessels` | Segments vessels from the neck to the Circle of Willis | Hybrid (3d_fullres + 3d_lowres) | Full carotid tree analysis |
| `intracranial_vessels` | Segments vessels within the cranial cavity | 3d_fullres | Cerebral vascular analysis |

---

## Architecture

The module uses pre-trained **nnU-Net v2** models organized as follows:

```
models/
├── extracranial_vessels/
│   └── nnUNetTrainer__nnUNetPlans__3d_lowres/
├── intracranial_vessels/
│   └── nnUNetTrainer__nnUNetPlans__3d_fullres/
└── totalsegmentator_mandible/
    └── nnUNetTrainer_DASegOrd0_NoMirroring__nnUNetPlans__3d_fullres/
```

The module intelligently combines different resolution models to balance accuracy and computational efficiency:

- **3d_fullres**: High-resolution model for detailed intracranial segmentation
- **3d_lowres**: Lower-resolution model for faster processing of larger neck regions
- **TotalSegmentator**: Used for cranium detection to enable head/neck slicing

> **`totalsegmentator_mandible/` is third-party.** It is the `craniofacial_structures` model
> (nnU-Net `Dataset115_mandible`) from [TotalSegmentator](https://github.com/wasserth/TotalSegmentator),
> redistributed unmodified under the Apache License 2.0 — not under the CC BY-NC 4.0 terms of the Arterial weights.
> Its `LICENSE` and `NOTICE` files ship inside the directory and must stay with the weights wherever
> they are copied. Arterial loads it directly with nnU-Net, without TotalSegmentator's own pre- and
> post-processing, and uses only class 3 (`skull`) of its seven classes. See
> [THIRD_PARTY_NOTICES.md](../../THIRD_PARTY_NOTICES.md).

---

## Usage

### Minimal Example

```python
from arterial.segmentation.segmenter import VesselSegmenter

# Initialize the segmenter
segmenter = VesselSegmenter(
    case_dir="/path/to/case",
    mode="extracranial_vessels",
    cta_nifti_path="/path/to/cta.nii.gz"
)

# Run segmentation
segmenter.segment_vessels_from_cta(save=True)

# Access results
segmentation_array = segmenter.segmentation_array
segmentation_nifti = segmenter.segmentation_nifti
```

### Extracranial Vessel Segmentation

For full head-and-neck CTA analysis:

```python
from arterial.segmentation.segmenter import VesselSegmenter

segmenter = VesselSegmenter(
    case_dir="/path/to/output",
    mode="extracranial_vessels",
    cta_nifti_path="/path/to/cta.nii.gz",
    fast_segmentation=False  # Use high-resolution for head region
)

segmenter.segment_vessels_from_cta(save=True)
```

This mode automatically:
1. Detects the cranium using TotalSegmentator
2. Slices the CTA into head and neck regions
3. Applies 3d_fullres to the head and 3d_lowres to the neck
4. Merges segmentations at the optimal slice (highest Dice similarity)

### Intracranial Vessel Segmentation

For cerebral vasculature only:

```python
segmenter = VesselSegmenter(
    case_dir="/path/to/output",
    mode="intracranial_vessels",
    cta_nifti_path="/path/to/cta.nii.gz"
)

segmenter.segment_vessels_from_cta(save=True)

# Optionally save the cropped head CTA
segmenter.save_head_cta_nifti("/path/to/head_cta.nii.gz")
```

### Fast Segmentation Mode

For rapid processing when high accuracy is not critical:

```python
segmenter = VesselSegmenter(
    case_dir="/path/to/output",
    mode="extracranial_vessels",
    fast_segmentation=True  # Uses 3d_lowres for entire volume
)

segmenter.segment_vessels_from_cta(save=True)
```

> **Note**: Fast segmentation mode produces less reliable cerebral artery segmentation. Use only when processing speed is prioritized over accuracy.

---

## Processing Pipeline Variations

The module adapts its processing strategy based on configuration:

### Standard Pipeline (Default)

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Load CTA   │────▶│  Slice Head/    │────▶│  Segment Head   │
│             │     │  Neck Regions   │     │  (3d_fullres)   │
└─────────────┘     └─────────────────┘     └────────┬────────┘
                                                     │
                    ┌─────────────────┐              │
                    │  Segment Neck   │◀─────────────┘
                    │  (3d_lowres)    │
                    └────────┬────────┘
                             │
                    ┌────────▼────────┐     ┌─────────────────┐
                    │  Merge at Best  │────▶│  Save Output    │
                    │  Dice Slice     │     │                 │
                    └─────────────────┘     └─────────────────┘
```

### Fast Pipeline (`fast_segmentation=True`)

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Load CTA   │────▶│  Segment Whole  │────▶│  Save Output    │
│             │     │  (3d_lowres)    │     │                 │
└─────────────┘     └─────────────────┘     └─────────────────┘
```

### No-Slicing Pipeline (`no_slicing=True`)

```
┌─────────────┐     ┌─────────────────┐     ┌─────────────────┐
│  Load CTA   │────▶│  Segment Whole  │────▶│  Save Output    │
│             │     │  (3d_fullres)   │     │                 │
└─────────────┘     └─────────────────┘     └─────────────────┘
```

---

## Expected Outputs

After running segmentation, the following files are generated:

| Output File | Description |
|-------------|-------------|
| `{case_dir}/{mode}/segmentation.nii.gz` | Binary segmentation mask (NIfTI format) |
| `{case_dir}/{mode}/segmentation_probabilities.nii.gz` | Probability map (if `return_probabilities=True`) |
| `{case_dir}/head_cta.nii.gz` | Cropped head CTA (if saved) |

### Segmentation Mask Values

| Value | Meaning |
|-------|---------|
| 0 | Background |
| 1 | Vessel |

### Probability Map

When `return_probabilities=True`, the output contains continuous values [0, 1] representing the model's confidence that each voxel belongs to the vessel class.

---

## Configuration Options

### VesselSegmenter Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `case_dir` | str | **Required** | Output directory for results |
| `mode` | str | `"extracranial_vessels"` | Segmentation mode: `"extracranial_vessels"` or `"intracranial_vessels"` |
| `cta_nifti_path` | str | `None` | Path to input CTA. If `None`, expects `{case_dir}/cta.nii.gz` |
| `fast_segmentation` | bool | `False` | Use low-resolution model for entire volume |
| `use_vanilla_nnunet` | bool | `True` | Use standard nnU-Net trainer (`all` folds) vs clDice trainer (`fold_0`) |
| `no_slicing` | bool | `False` | Skip head/neck slicing, use full volume |
| `set_threshold_099` | bool | `False` | Apply 0.99 probability threshold for high-confidence segmentation |
| `resampling` | str | `"torch"` | nnU-Net resampling before and after the network: `"torch"` (GPU; falls back to `"scipy"` without one) or `"scipy"` (CPU, as in the model plans) |
| `num_threads` | int | `None` | CPU threads. If `None`, `ARTERIAL_NUM_THREADS`, otherwise the usable cores (CPU affinity and container quota) up to 8 |

### segment_vessels_from_cta() Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `return_probabilities` | bool | `False` | Generate and save probability maps |
| `save` | bool | `True` | Save segmentation to disk |

---

## Module Components

### `segmenter.py`

Contains the main `VesselSegmenter` class that orchestrates the segmentation pipeline.

**Key Methods:**

| Method | Description |
|--------|-------------|
| `segment_vessels_from_cta()` | Main entry point for vessel segmentation |
| `slice_cta()` | Separates CTA into head and neck volumes |
| `save_segmentation_nifti()` | Saves segmentation to disk |
| `save_head_cta_nifti()` | Saves cropped head CTA |

### `inference.py`

Handles the nnU-Net inference logic.

**Key Function:**

```python
perform_single_inference_nnunet(
    img_array,           # 3D numpy array of CTA
    img_affine,          # 4x4 affine transformation matrix
    mode,                # "extracranial_vessels" or "intracranial_vessels"
    nnunet_mode,         # "3d_lowres" or "3d_fullres"
    use_vanilla_nnunet,  # Use standard or clDice trainer
    return_probabilities, # Return probability maps
    set_threshold_099,   # Binarise at probability 0.99
    resampling,          # "scipy" (CPU) or "torch" (GPU)
    num_threads          # CPU threads for the torch resampler
)
```

Each nnU-Net model is loaded once per process and reused by later calls (`get_nnunet_predictor`).

**Returns:**
- `segmentation_nifti`: NIfTI image object
- `segmentation_array`: 3D numpy array
- `probabilities_nifti`: NIfTI probability map (or `None`)

### `utils.py`

Utility functions for image processing:

| Function | Description |
|----------|-------------|
| `slice_cta_head_and_neck()` | Splits CTA into head and neck regions using cranium detection |
| `join_head_and_neck_segmentations()` | Merges separate segmentations at optimal boundary |
| `get_largest_connected_component()` | Filters small components, retaining largest structure |
| `run_cranium_segmentation_totalsegmentator()` | Detects cranium using TotalSegmentator model |
| `get_num_threads()` | Resolves the number of CPU threads (argument, `ARTERIAL_NUM_THREADS` or default) |

---

## Environment Requirements

Weights are resolved through `arterial.model_registry`: `ARTERIAL_MODELS_DIR` if set, otherwise
`$arterial_dir/models`, where `arterial_dir` points at the *package* directory:

```bash
export arterial_dir="/path/to/arterial/arterial"     # the inner package directory
# or, to keep the weights elsewhere:
export ARTERIAL_MODELS_DIR="/data/arterial-models"
```

### Hardware Requirements

- **GPU**: CUDA-compatible GPU strongly recommended
- **Memory**: Minimum 8GB VRAM for 3d_fullres models
- **CPU**: Fallback option available but significantly slower

### Performance

`resampling="torch"` moves nnU-Net's resampling to the GPU, and several cases can share one GPU from the command line
(`arterial -cd case_1 case_2 ... -w N`). Timings, accuracy checks and per-worker memory are in the
[segmentation speed report](../reports/segmentation_speedup.md).

---

## References

1. Isensee, F., Jaeger, P. F., Kohl, S. A., Petersen, J., & Maier-Hein, K. H. (2021). **nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation.** *Nature methods*, 18(2), 203-211. [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z)

2. Wasserthal, J., Breit, H.-C., Meyer, M. T., Pradella, M., Hinck, D., Sauter, A. W., Heye, T., Boll, D., Cyriac, J., Yang, S., Bach, M., & Segeroth, M. (2023). **TotalSegmentator: Robust segmentation of 104 anatomic structures in CT images.** *Radiology: Artificial Intelligence*, 5(5). [doi:10.1148/ryai.230024](https://doi.org/10.1148/ryai.230024) — source of the `totalsegmentator_mandible` model.

3. Beyer, M., Brasse, A., Abazi, S., Beyer, M., Vinayahalingam, S., Seifert, L., Wasserthal, J., Segeroth, M., Sharma, N., & Thieringer, F. M. (2026). **An innovative AI-based dual segmentation application for head surgery.** *International Journal of Oral and Maxillofacial Surgery*. [doi:10.1016/j.ijom.2025.11.005](https://doi.org/10.1016/j.ijom.2025.11.005) — the `craniofacial_structures` model used for head/neck splitting.

---

## See Also

- [Landmark Detection Module](landmark_detection.md) - Anatomical landmark detection
- [Centerline Extraction Module](centerline_extraction.md) - Vascular centerline extraction
- [Feature Extraction Module](feature_extraction.md) - Geometric feature analysis


### Releasing loaded data

`release_memory()` drops this stage's references to large volumes and intermediate
results. It is safe to call repeatedly and does not remove saved files or invalidate
arrays held by the caller. Configuration, paths and small summaries remain available;
subsequent stage calls load their required inputs again. Standalone calls retain data
unless this method is called. The full-pipeline processor releases data by default.
