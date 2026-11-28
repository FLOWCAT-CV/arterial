# Vessel Labelling Module

The vessel labelling module performs automatic anatomical labelling of vascular segments using Graph Neural Networks (GNNs). It classifies each vessel segment in the centerline graph with its corresponding anatomical name (e.g., "LCCA" for Left Common Carotid Artery, "RMCA" for Right Middle Cerebral Artery).

---

## Table of Contents

- [Overview](#overview)
- [Model Versions](#model-versions)
- [Vessel Classes](#vessel-classes)
- [Architecture](#architecture)
- [Usage](#usage)
  - [Minimal Example](#minimal-example)
  - [Previous Models](#previous-models)
  - [Intracranial Vessels and Skeleton Centerlines](#intracranial-vessels-and-skeleton-centerlines)
  - [Point Labels and Split Segments](#point-labels-and-split-segments)
  - [Visualization](#visualization)
- [Processing Pipeline](#processing-pipeline)
- [Expected Outputs](#expected-outputs)
- [Graph Features](#graph-features)
- [Configuration Options](#configuration-options)
- [Module Components](#module-components)
- [References](#references)

---

## Overview

The vessel labelling module transforms centerline segments into a graph representation where:
- **Nodes** represent bifurcation points
- **Edges** represent vessel segments

The default model, the **unified labeller**, labels intracranial and extracranial vessels (22 classes) in head-and-neck and
head-only scans, from VMTK or skeleton centerlines, and from CTA or MRA segmentations. It classifies every segment, and every
centerline point, so a segment that spans two vessels (e.g. an ICA that continues into the MCA) is split where its label changes.
Performance and the training data are described in the [report](../reports/vessel_labelling_unified.md).

| Feature | Description |
|---------|-------------|
| **22 vessel classes** | Head-and-neck arteries and the Circle of Willis |
| **Two-level graph network** | GraphSAGE on 2 mm centerline points, ResGAT on the segments |
| **Segment and point labels** | Segments are split where the point labels change |
| **5-model ensemble** | Softmax averaged over 5 models |
| **VMTK or skeleton centerlines** | Skeleton centerlines keep loops such as the Circle of Willis |

---

## Model Versions

| `model_version` | Classes | Model | Use |
|-----------------|---------|-------|-----|
| `"default"` (alias `"unified_point"`) | 22, intra- and extracranial | Unified labeller (`DensePointTwoLevel`) | Default, both modes, VMTK or skeleton centerlines |
| `"resgat"` | 14, extracranial | ResGAT ([report](../reports/vessel_labelling_resgat.md)) | Default until weights v3; extracranial mode, VMTK centerlines |
| `"legacy"` | 14, extracranial | Original GATv2 | Reproducing results before weights v2; extracranial mode, VMTK centerlines |

On the 102-case extracranial test set the unified labeller matches the ResGAT (macro-F1 0.953 vs 0.950 over the 14 extracranial
classes). The class ids 0-13 are the same in all versions. The command-line equivalent of `model_version` is `--labelling_model`.

---

## Vessel Classes

| ID | Label | Full Name | Versions |
|----|-------|-----------|----------|
| 0 | `other` | Unclassified/other vessels | all |
| 1 | `AA` | Aortic Arch | all |
| 2 | `BT` | Brachiocephalic Trunk | all |
| 3 | `RCCA` | Right Common Carotid Artery | all |
| 4 | `LCCA` | Left Common Carotid Artery | all |
| 5 | `RSA` | Right Subclavian Artery | all |
| 6 | `LSA` | Left Subclavian Artery | all |
| 7 | `RVA` | Right Vertebral Artery | all |
| 8 | `LVA` | Left Vertebral Artery | all |
| 9 | `RICA` | Right Internal Carotid Artery | all |
| 10 | `LICA` | Left Internal Carotid Artery | all |
| 11 | `RECA` | Right External Carotid Artery | all |
| 12 | `LECA` | Left External Carotid Artery | all |
| 13 | `BA` | Basilar Artery | all |
| 14 | `RPCA` | Right Posterior Cerebral Artery | default |
| 15 | `LPCA` | Left Posterior Cerebral Artery | default |
| 16 | `RMCA` | Right Middle Cerebral Artery | default |
| 17 | `LMCA` | Left Middle Cerebral Artery | default |
| 18 | `RPcom` | Right Posterior Communicating Artery | default |
| 19 | `LPcom` | Left Posterior Communicating Artery | default |
| 20 | `Acom` | Anterior Communicating Artery | default |
| 21 | `ACA` | Anterior Cerebral Artery (A1-A3, both sides) | default |

With the default model the ICA runs from the carotid bifurcation to the terminal ICA bifurcation; vessels beyond the
Circle of Willis are `other`. In extracranial mode most intracranial segments are removed before labelling
(centerline postprocessing), so the labels are mostly the 14 extracranial ones.

Feature extraction and access prediction use the 14 extracranial classes: intracranial classes count as `other` there
(`arterial.vessel_labelling.unified.graph.to_extracranial`).

---

## Architecture

### Graph Representation

**Edge Form (Original)**
```
Nodes = Bifurcation points
Edges = Vessel segments (with features)
```

**Node Form (For GNN)**
```
Nodes = Vessel segments (with features)
Edges = Connectivity between adjacent vessels (segments that share a bifurcation)
```

### Unified labeller (default)

```
Segments graph (coordinate_array, radius_array per edge)
        │
        ├──────────────────────────────┐
        ▼                              ▼
  Dense point graph (2 mm)       Segment graph (line graph)
  position, radius, tangent,     15 features per segment, positions
  junction flag                  relative to the top of the graph
        │                              │
        ▼                              │
  3 GraphSAGE layers (64)              │
        │  mean + max pooling          │
        └──────────► concatenate ◄─────┘
                         │
                         ▼
               ResGAT, 6 layers (64)  ──►  segment classes (22)
                         │
                         ▼
        segment context on every point,
        2 GraphSAGE layers               ──►  point classes (22)
```

- **Input graphs** (`unified/graph.py`): `build_segment_graph` computes 15 orientation-free features per segment from its
  points resampled at 0.5 mm, so VMTK (~0.3 mm) and skeleton (voxel) centerlines give the same features. Positions are
  relative to the top of the graph and the centroid of its top 120 mm (`reference`), which exists in head-only and
  head-and-neck scans alike. `build_dense_graph` resamples every segment at 2 mm and merges segment ends into junctions.
- **Training:** 1,367 graphs from 8 sources (EVC head-and-neck CTA, VMTK and skeleton centerlines; TopCoW and TopBrain
  CTA and MRA, ground-truth and predicted masks), with partial labels where a source labels only some vessels,
  head-only crops (30% of head-and-neck graphs per epoch) and dropped edges. See the [report](../reports/vessel_labelling_unified.md).
- **Ensemble:** 5 models trained on all data with different seeds; segment and point softmax are averaged.

### ResGAT and legacy models

`node_transform` connects two segments when they share a bifurcation, and the edges are made undirected
before inference (`get_edge_transforms("topological")` in `arterial/vessel_labelling/utils.py`). Segments
that meet at one bifurcation form a clique, so sibling vessels (e.g. ICA and ECA) share their neighbourhood.
The residual connection keeps each segment's own features apart from its neighbours', so siblings can be
told apart.

Each checkpoint (`model_weights.pth`) records how it was trained, and `load_vessel_labelling_model`
(in `arterial/vessel_labelling/inference.py`) builds the model and inputs accordingly. All five folds of
an ensemble must agree:

| Key | ResGAT | Legacy model |
|-----|--------|--------------|
| `model_class` | `ResGAT` (BatchNorm) | `GAT` (GATv2) |
| `edge_mode` | `topological` | `radius_only`: `RadiusGraph(r=0.5)`, which leaves almost no edges, so each segment is labelled from its own features |
| `position_mode` | `root_centred` | none (normalised positions) |

Unified checkpoints instead have `model_class` `DensePointTwoLevel`, `init_kwargs` for the segment and point parts,
the feature normalisation (`mean`, `std`), `head_mm` and `dense_spacing_mm` (`unified/inference.py`, `load_unified_model`).

### Ensemble Inference

```
┌──────────────┐  ┌──────────────┐       ┌──────────────┐
│   Model 0    │  │   Model 1    │  ...  │   Model 4    │
└──────┬───────┘  └──────┬───────┘       └──────┬───────┘
       ▼                 ▼                      ▼
   Softmax           Softmax               Softmax
       └────────────┬────┴──────────────────────┘
                    ▼
              Mean probabilities
                    ▼
              Argmax → Final Prediction
```

---

## Usage

### Minimal Example

```python
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

# Initialize the labeller
labeller = VesselLabeller(
    case_dir="/path/to/case",
    mode="extracranial_vessels"
)

# Step 1: Build graph from centerline segments
labeller.build_segments_graph(save=True)

# Step 2: Predict vessel types (unified labeller, 5-model ensemble)
labeller.predict_vessel_types(ensemble=True, save=True)

# Access results
for src, dst, data in labeller.segments_graph_pred.edges(data=True):
    print(f"Segment {data['cell_id']}: {data['vessel_type_name']} ({data['vessel_type_probability']:.2f})")
```

### Previous Models

The previous labellers stay available, for example to reproduce earlier results:

```python
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

labeller = VesselLabeller(case_dir="/path/to/case")
labeller.build_segments_graph(save=True)
labeller.predict_vessel_types(model_version="resgat")   # ResGAT, the default until weights v3
labeller.predict_vessel_types(model_version="legacy")   # original GATv2 labeller
```

From the command line: `arterial -cd /path/to/case --labelling_model resgat`.

### Intracranial Vessels and Skeleton Centerlines

The unified labeller also runs in `intracranial_vessels` mode. With `centerline_method="skeleton"` the segments graph is
built from `{mode}/segmentation.nii.gz` by skeletonization (skimage + skan) instead of the VMTK centerlines: it needs no
seed points and keeps loops such as the Circle of Willis, so it is recommended for intracranial labelling.

```python
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

labeller = VesselLabeller(case_dir="/path/to/case", mode="intracranial_vessels", centerline_method="skeleton")
labeller.build_segments_graph(save=True)    # writes skeleton_segments_array.npy and segments_graph.pickle
labeller.predict_vessel_types(save=True)
```

From the command line: `arterial -cd /path/to/case -m intracranial_vessels --centerline_method skeleton`. With skeleton
centerlines only segmentation and labelling run: centerline extraction, landmark detection, feature extraction and access
prediction need the VMTK centerlines. The ResGAT and legacy models label VMTK centerlines in extracranial mode only.

### Point Labels and Split Segments

Every edge of the predicted graph has `point_vessel_type`, the label of each of its `coordinate_array` points. With
`split_segments=True` (default), a segment whose points change label over runs of at least 6 mm is split at the
midpoint between the runs: its first piece keeps the `cell_id`, the others get new ones, all keep the original as
`parent_cell_id`, and the new nodes have `pos` and `radius`. `segments_array_pred.npy` has one row per `cell_id` of the
predicted graph, so feature extraction follows the split segments.

```python
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

labeller = VesselLabeller(case_dir="/path/to/case")
labeller.build_segments_graph(save=True)
labeller.predict_vessel_types(split_segments=False)   # one label per input segment, point labels kept
```

### Visualization

Generate graph visualization plots:

```python
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

labeller = VesselLabeller(case_dir="/path/to/case")

# Generate visualization of the input graph
labeller.build_segments_graph(save=True)
labeller.make_segments_graph_plot()  # Saves segments_graph.png

# Generate visualization with predictions
labeller.predict_vessel_types(save=True)
labeller.make_segments_graph_pred_plot()  # Saves segments_graph_pred.png
```

### Full Pipeline Integration

Using vessel labelling after centerline extraction:

```python
from arterial.centerline_extraction.centerline_extractor import CenterlineExtractor
from arterial.vessel_labelling.vessel_labeller import VesselLabeller

# Step 1: Extract centerlines
extractor = CenterlineExtractor(case_dir="/path/to/case")
extractor.perform_preprocessing(save=True)
extractor.perform_centerline_extraction(save=True)
extractor.perform_centerline_postprocessing(save=True)  # Creates segments array

# Step 2: Label vessels
labeller = VesselLabeller(case_dir="/path/to/case")
labeller.build_segments_graph(save=True)
labeller.predict_vessel_types(ensemble=True, save=True)
```

---

## Processing Pipeline

```
┌─────────────────────────────┐
│  centerline_segments_array  │   VMTK centerlines, or skeleton_segments_array
│         (.npy)              │   (skeletonization of the segmentation)
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│    Graph Construction       │
│  • Nodes = bifurcations     │
│  • Edges = vessel segments  │
│  • Merge coincident nodes   │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│    Model inference          │
│  • default: segment and     │
│    2 mm point graphs        │
│  • resgat / legacy: node    │
│    form, 24 features        │
│  • 5-model ensemble         │
└──────────────┬──────────────┘
               ▼
┌─────────────────────────────┐
│    Output Graph             │
│  • vessel_type (ID)         │
│  • vessel_type_name (label) │
│  • default: probability,    │
│    point labels, split      │
│    segments                 │
└──────────────┬──────────────┘
               ▼
       segments_array_pred.npy
       (one row per cell_id)
```

---

## Expected Outputs

### Directory Structure

```
{case_dir}/{mode}/
├── centerline_segments_array.npy   # Input (from centerline extraction)
├── skeleton_segments_array.npy     # Input with centerline_method="skeleton"
├── segments_graph.pickle           # Input graph (NetworkX)
├── segments_graph.png              # Input graph visualization
├── segments_graph_pred.pickle      # Output graph with predictions
├── segments_graph_pred.png         # Predicted graph visualization
└── segments_array_pred.npy         # Segments array of the predicted graph (read by feature extraction)
```

### Graph Structure

Both input and output graphs are NetworkX Graph objects:

**Node Attributes:**
| Attribute | Type | Description |
|-----------|------|-------------|
| `pos` | ndarray (3,) | 3D position (RAS mm, relative to the LPI corner of the image) |
| `radius` | float | Vessel radius at bifurcation |

**Edge Attributes (Input):**
| Attribute | Type | Description |
|-----------|------|-------------|
| `cell_id` | int | Segment identifier (row of the segments array) |
| `coordinate_array` | ndarray (N, 3) | Centerline point coordinates |
| `radius_array` | ndarray (N,) | Radius along segment |
| `features` | ndarray (24,) | Geometric feature vector (ResGAT and legacy models) |
| `features_dict` | dict | Named feature dictionary |
| `pos` | ndarray (3,) | Segment center position |

**Edge Attributes (Output, additional):**
| Attribute | Type | Description |
|-----------|------|-------------|
| `vessel_type` | int | Predicted class ID (0-21 default, 0-13 resgat and legacy) |
| `vessel_type_name` | str | Anatomical name (e.g., "LCCA") |
| `vessel_type_probability` | float | Default model: mean probability of the label |
| `point_vessel_type` | ndarray (N,) | Default model: label of each centerline point |
| `parent_cell_id` | int | Default model, split segments only: `cell_id` of the input segment |

---

## Graph Features

### Unified labeller (15 per segment)

`FEATURE_NAMES` in `arterial/vessel_labelling/unified/graph.py`: length, mean / min / max radius, tortuosity (length /
chord), number of points (at 0.5 mm), sorted end degrees (2), position x / y / z (relative to the head reference),
unit chord direction (3, pointing up) and z extent. The dense points have position, radius, tangent and a junction flag.

### ResGAT and legacy models (24 per segment)

| Group | Features |
|-------|----------|
| Radius (6) | `mean radius`, `proximal radius`, `distal radius`, `proximal/distal radius ratio`, `minimum radius`, `maximum radius` |
| Length (3) | `distance` (between endpoints), `relative length` (distance / centerline length), `number of points` |
| Direction (6) | `direction r/a/s` (endpoint to endpoint), `departure angle r/a/s` (first 10 mm) |
| Position (9) | `proximal bifurcation position r/a/s`, `distal bifurcation position r/a/s`, `pos r/a/s` (segment center) |

For the ResGAT the nine position features are expressed relative to the proximal aortic arch
(`find_root`: the graph endpoint with the largest radius), in units of 100 mm, so they do not depend on where
the field of view starts. All other features are normalised with the statistics in `dataset.json`.

---

## Configuration Options

### VesselLabeller Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `case_dir` | str | **Required** | Output directory for results |
| `mode` | str | `"extracranial_vessels"` | `"extracranial_vessels"` or `"intracranial_vessels"` (default model only) |
| `centerline_segments_array_path` | str | `None` | Path to segments array. If `None`, `{case_dir}/{mode}/centerline_segments_array.npy` (VMTK) or `skeleton_segments_array.npy` (skeleton) |
| `centerline_method` | str | `"vmtk"` | `"vmtk"` or `"skeleton"` (default model only) |

### build_segments_graph() Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `save` | bool | `True` | Save graph and visualization to disk |

### predict_vessel_types() Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `ensemble` | bool | `True` | Use the 5-model ensemble (recommended) |
| `save` | bool | `True` | Save predicted graph, visualization and `segments_array_pred.npy` |
| `model_version` | str | `"default"` | `"default"` (unified labeller), `"resgat"` or `"legacy"` (see [Model Versions](#model-versions)) |
| `split_segments` | bool | `True` | Default model: split segments where the point labels change |

---

## Module Components

### `vessel_labeller.py`

Main orchestrator class `VesselLabeller` for vessel labelling.

| Method | Description |
|--------|-------------|
| `build_segments_graph()` | Construct graph from centerline segments |
| `extract_skeleton_segments_array()` | Skeleton centerlines from the segmentation |
| `predict_vessel_types()` | Run GNN inference |
| `segments_array_pred()` | Segments array of the predicted graph |
| `segments_graph_sanity_check()` | Validate graph has minimum edges |
| `make_segments_graph_plot()` | Generate input graph visualization |
| `make_segments_graph_pred_plot()` | Generate predicted graph visualization |

### `inference.py`

| Function | Description |
|----------|-------------|
| `perform_inference()` | Inference dispatcher (`MODEL_DIRS`) |
| `predict_extracranial_vessel_types()` | ResGAT / legacy, single model |
| `predict_extracranial_vessel_types_ensemble()` | ResGAT / legacy, 5-fold ensemble |

### `unified/`

| Function | Description |
|----------|-------------|
| `graph.build_segment_graph()`, `graph.build_dense_graph()`, `graph.to_data()` | Unified labeller inputs |
| `graph.to_extracranial()` | Map a class to the 14 extracranial classes |
| `skeleton.skeleton_segments()`, `skeleton.skeleton_segments_array()` | Skeleton centerlines |
| `inference.predict_unified_vessel_types()` | Unified labeller inference |
| `inference.label_segments_graph()` | Writes labels into the graph and splits segments |
| `split.label_runs()`, `split.cut_polyline()` | Point label runs and segment cuts |

### `utils.py`, `preprocessing/`

| Class/Function | Description |
|----------------|-------------|
| `EVCDatasetInference` | PyTorch Geometric dataset for ResGAT / legacy inference |
| `node_transform()` | Convert edge-form to node-form graph |
| `get_edge_transforms()` | Edge construction of a model (`topological` or `radius_only`) |
| `find_root()` | Proximal aortic arch, origin of the root-centred positions |
| `make_graph_plot()` | Generate matplotlib visualization |
| `build_nx_graph_from_segments_array()` | Create NetworkX graph from segments |
| `extract_features_for_labelling()` | Compute 24 geometric features per segment |

---

## Model Files

The weights are downloaded by `download_models.sh` (see the main README, "Model Weights")
and live under `<models directory>/vessel_labelling/`:

```
<models directory>/vessel_labelling/
├── unified_point/                 # Default model (unified labeller)
│   ├── dataset.json               # 22 class names, "graph": "unified"
│   ├── model_weights.pth          # Single model (ensemble=False): model 0 of the ensemble
│   └── fold_{0..4}/
│       └── model_weights.pth      # Five models for the ensemble (ensemble=True)
├── extracranial_vessels_resgat/   # ResGAT (model_version="resgat"), same layout
└── extracranial_vessels/          # Legacy model (model_version="legacy"), same layout
```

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

| Component | Requirement |
|-----------|-------------|
| GPU | Optional (labelling takes seconds on CPU) |
| CPU | Skeleton centerlines take ~1-2 min per head-and-neck segmentation |

---

## Limitations

- Requires minimum 2 edges in the graph for valid inference
- Performance depends on the quality of the segmentation and centerlines
- Circle of Willis variants (presence of Acom and Pcom) are right in 75-84% of test patients; see the report
- Head-only scans with skeleton centerlines are labelled less accurately than with VMTK centerlines (ICA/VA/ECA/BA F1 0.86 vs 0.95)

---

## References

1. Brody, S., Alon, U., & Yahav, E. (2022). **How Attentive are Graph Attention Networks?** *ICLR 2022*.
2. Hamilton, W., Ying, Z., & Leskovec, J. (2017). **Inductive Representation Learning on Large Graphs.** *NeurIPS 2017*.
3. Yang, K. et al. (2023). **TopCoW: Benchmarking Topology-Aware Anatomical Segmentation of the Circle of Willis.** *arXiv:2312.17670*.
4. Nunez-Iglesias, J. et al. (2018). **A new Python library to analyse skeleton images confirms malaria parasite remodelling of the red blood cell membrane skeleton.** *PeerJ* 6:e4312 (skan).
5. PyTorch Geometric: [https://pytorch-geometric.readthedocs.io/](https://pytorch-geometric.readthedocs.io/)

---

## See Also

- [Centerline Extraction Module](centerline_extraction.md) - Provides input segments array
- [Feature Extraction Module](feature_extraction.md) - Uses labelled vessels for analysis
- [Segmentation Module](segmentation.md) - Upstream segmentation

### Releasing loaded data

`release_memory()` drops this stage's references to large volumes and intermediate
results. It is safe to call repeatedly and does not remove saved files or invalidate
arrays held by the caller. Configuration, paths and small summaries remain available;
subsequent stage calls load their required inputs again. Standalone calls retain data
unless this method is called. The full-pipeline processor releases data by default.
