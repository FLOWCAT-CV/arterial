# Vessel labelling: unified intra- and extracranial labeller

**One model now labels every scan Arterial sees: head-and-neck and head-only, CTA and MRA, VMTK and skeleton
centerlines, from the aortic arch to the Circle of Willis (22 vessel types instead of 14).** On the extracranial test
set it makes 13% fewer errors than the previous default, the ResGAT (53 vs 61 mislabelled segments of 1,727;
macro-F1 0.953 vs 0.950). The previous models stay available with `model_version="segment"` (the ResGAT) and `model_version="legacy"`.

## What changed

| | Weights v2 (ResGAT, `"segment"`) | Weights v3 (unified, `"point"`) |
|---|---|---|
| Vessel types | 14 extracranial | 22: the 14 plus R/L PCA, R/L MCA, R/L Pcom, Acom and ACA |
| Scans | Head-and-neck CTA | Head-and-neck and head-only; CTA and MRA segmentations |
| Centerlines | VMTK | VMTK or skeleton (`--centerline_method skeleton`, keeps the Circle of Willis loops) |
| Modes | `extracranial_vessels` | `extracranial_vessels` and `intracranial_vessels` |
| Output | One label per segment | One label per segment and per centerline point; segments split where the label changes |
| ICA | Up to where the extracranial labels stop | Carotid bifurcation to the terminal ICA bifurcation |

Feature extraction and access prediction are unchanged: they keep working on the 14 extracranial classes, and
intracranial names count as `other` there (see [Pipeline compatibility](#pipeline-compatibility)).

![Labels of one case](../figures/vessel_labelling/unified_cases.png)

*The anonymised test case of the repository, coronal view (patient right on the left). (a) ResGAT labels and (b) unified
labels of the same VMTK centerlines (head-and-neck CTA, extracranial mode). (c) Unified labels of the skeleton centerlines
of the intracranial segmentation of the same CTA (`-m intracranial_vessels --centerline_method skeleton`).*

- **(a, b) Extracranial vessels:** the same labels below the skull base, except that the ResGAT calls the left
  vertebral artery above C2 a basilar artery. The VMTK centerlines of this case have no right vertebral artery, so the left
  one runs into the head without a confluence. The unified labeller also names the intracranial segments (MCA, ACA) that
  the ResGAT leaves as `other`.
- **(b) Errors of the unified labeller on this case:** two segments right of the vertebrobasilar junction (48 mm) are
  labelled RVA, with no right vertebral artery below them, and a 7 mm segment in the ACA tree is labelled BA.
- **(c) Circle of Willis:** vertebral arteries joining into the basilar artery, both PCAs, the left Pcom, Acom, ACA, and
  the MCA territories.

## Data, splits and test sets

- **Training sources** (8; 1,367 graphs for the final models):
  - **EVC:** 561 head-and-neck CTAs of acute ischaemic stroke patients (private), the data of the ResGAT, with its
    manual labels on the VMTK centerlines (14 classes). Also as skeleton graphs of Arterial's segmentation (536 CTAs),
    with the labels transferred from the VMTK centerlines (51% of their length labelled, label purity 0.93).
  - **TopCoW** (90 patients, CTA and MRA) and **TopBrain** (25 of them, more vessel classes): expert voxel labels of the
    Circle of Willis, as skeleton graphs of the expert masks (CTA and MRA) and of Arterial's segmentation (CTA).
- **Partial labels:** each source labels only some vessels (TopCoW and TopBrain nothing below the skull base, EVC no
  intracranial vessel). The loss sums the probability over the classes a segment may have, so a source only teaches the
  vessels it labels.
- **Test sets, frozen before model selection and evaluated once:**
  - **EVC:** the 113 held-out graphs of the ResGAT split. 3 come from the same CTA series as a training graph and 8 have
    no matched CTA for the skeleton graphs, so all models below are scored on the same **102 graphs (1,727 segments)**.
  - **Head:** 19 of the 90 TopCoW patients (seed 2026), stratified by the presence of Acom, R-Pcom and L-Pcom and by
    TopBrain membership (6 of them), with all their graph versions.
- **Model selection** on 5-fold cross-validation of the other graphs. The models below are 5-fold ensembles, as mean ±
  sd over 3 seeds. The released weights are 5 models trained on all graphs, test sets included, with the same settings;
  they give the same label as the cross-validation ensemble on 97.7% of the 1,919 EVC test segments (they were trained on
  them, so their test scores are not reported).

## Results

### Extracranial vessels (EVC test set)

102 test graphs, VMTK centerlines, 14 classes (unified classes outside the 14 count as `other`).

| | Legacy GAT | ResGAT | Unified labeller |
|---|---:|---:|---:|
| Mislabelled segments (of 1,727) | 111 | 60.7 ± 0.9 | **53.0 ± 0.0** (−13%) |
| Graphs with ≥ 1 error (of 102) | 56 | 31.3 ± 0.9 | **29.7 ± 0.5** |
| Accuracy | 0.936 | 0.965 ± 0.001 | **0.969 ± 0.000** |
| Macro-F1 | 0.915 | 0.950 ± 0.001 | **0.953 ± 0.001** |

![Errors per vessel type](../figures/vessel_labelling/unified_errors_per_type.png)

- **Fewer errors on the named vessels** (38 vs 54): the ICAs, VAs, AA, RCCA and LCCA improve most; BT, the subclavians, ECAs and BA
  stay within one error.
- **More errors on `other`** (15 vs 7 of 52 segments): small branches that the EVC labels as `other` are given the name of
  the vessel they leave from, as the intracranial training labels do.

### Head-only scans

The same 102 EVC test graphs cut at the cranium plane, as a head-only field of view would image them. Mean F1 of ICA, VA,
ECA and BA (the vessels left in the crop).

| Centerlines | Unified labeller |
|---|---:|
| VMTK | 0.953 ± 0.001 |
| Skeleton | 0.861 ± 0.003 |

### Circle of Willis (head test set)

19 TopCoW patients and the 6 of them in TopBrain. Named macro-F1 (classes other than `other`) of segments and of 2 mm
centerline points; the share of patients whose Acom, R-Pcom and L-Pcom are all correctly present or absent; voxel Dice
of the labels painted back onto the mask (inside the box of the expert annotation).

| Test graphs | Patients | Segment F1 | Point F1 | Circle of Willis variant | Voxel Dice |
|---|---:|---:|---:|---:|---:|
| TopCoW CTA, expert mask | 19 | 0.961 ± 0.001 | 0.942 ± 0.001 | 0.75 ± 0.03 | 0.883 ± 0.002 |
| TopCoW MRA, expert mask | 19 | 0.946 ± 0.004 | 0.950 ± 0.003 | 0.84 | |
| TopCoW CTA, Arterial segmentation | 19 | 0.882 ± 0.006 | 0.898 ± 0.001 | 0.79 | 0.621 ± 0.005 |
| TopBrain CTA, expert mask | 6 | 0.795 ± 0.006 | 0.849 ± 0.006 | 0.56 ± 0.08 | 0.823 ± 0.006 |
| TopBrain MRA, expert mask | 6 | 0.861 ± 0.010 | 0.887 ± 0.004 | 0.50 ± 0.14 | |
| TopBrain CTA, Arterial segmentation | 6 | 0.937 ± 0.005 | 0.896 ± 0.007 | 0.83 | 0.597 ± 0.006 |

- **Expert masks:** segment F1 0.95-0.96 on TopCoW, CTA and MRA alike.
- **Arterial's segmentation:** 0.88-0.94; its masks miss or merge small vessels (Pcom, Acom), and the Dice is bounded by
  the segmentation.
- **TopBrain:** 6 patients only; their results vary by ±0.1 between patients.

## How it works

- **Two graphs per case** (`arterial/vessel_labelling/unified/graph.py`):
  - **Segments:** one node per centerline segment, connected to the segments it shares a bifurcation with (as the ResGAT).
    15 features per segment, computed from its points resampled at 0.5 mm, so VMTK (~0.3 mm) and skeleton (voxel)
    centerlines give the same values: length, radii, tortuosity, end degrees, direction and position.
  - **Points:** the centerlines resampled every 2 mm, with position, radius, tangent and a junction flag.
- **Positions** are measured from the top of the graph and the centroid of its top 120 mm, which exist in head-only and
  head-and-neck scans alike. The ResGAT measured them from the aortic arch, which a head-only scan does not have.
- **Network** (`DensePointTwoLevel`):
  - 3 GraphSAGE layers on the points, pooled per segment (mean and max) next to its 15 features;
  - a 6-layer ResGAT on the segments, giving the segment labels;
  - 2 GraphSAGE layers on the points with their segment's state, giving the point labels.
- **Training:** 300 epochs, AdamW and a cosine schedule.
  - **Head-only views:** 30% of the head-and-neck graphs per epoch are cut 40 mm below to 10 mm above the cranium plane.
  - **Dropped edges:** 10% of segment connections and 5% of point connections, for missed connections and centerline gaps.
  - **Point loss weight:** 0.3.
- **Labels in Arterial** (`unified/inference.py`):
  - Each segment gets the label of the segment output, the one tested above.
  - **Splitting:** if the point labels of a segment change over runs of at least 6 mm, the segment is split at the
    midpoint between the runs (`split_segments=True`). On the repository test case this happens to 2 of 80 segments.
  - **Point labels:** `point_vessel_type` keeps the label of every centerline point.
- **Skeleton centerlines** (`unified/skeleton.py`):
  - **Extraction:** the mask is thinned (skimage) and traced into segments between bifurcations (skan).
  - **Cleaning:** spurs under 3 mm and components under 20 mm are removed, and the voxel staircase is smoothed.
  - **Radius:** from the distance transform.
  - **Compared with VMTK:** it needs no seed points and keeps loops. On the same mask its points lie a median 0.5 mm from
    the VMTK centerlines (97.5% within 2 mm). It takes about 100 s for a head-and-neck mask and 15 s for an
    intracranial one, on CPU.

**Also tried** (selected on cross-validation, not adopted):
- **Segment model:** the same network without the point output reaches a macro-F1 of 0.942 ± 0.000 on the EVC test (67
  errors). It is the version trained for consistency with the ResGAT, but it is not shipped.
- **Mixed-label segments:** supervising segments whose labels mix two vessels with the set of their labels cost 0.02-0.03
  head-only macro-F1.

## Pipeline compatibility

All stages work with the three model versions. Each was run on the repository test case from labelling through feature
extraction and access prediction, and the unit tests cover the new paths (splitting, skeleton graphs, the 14-class view).

- **Outputs:** `segments_graph_pred.pickle` keeps the 22-class labels, plus `vessel_type_probability`, `point_vessel_type`
  and, for split segments, `parent_cell_id`.
- **Feature extraction** takes the segment coordinates from the predicted graph, by `cell_id`, so split segments keep
  their own label in the dense graph. It
  counts intracranial classes as `other`, so supersegments, single segments and access prediction see the same 14 classes
  as before. ArterialGNet is unchanged.
- **Same results with the old models:** with `model_version="segment"` the labels and the access probabilities of the test
  case are identical to weights v2.
- **On the test case with the default model:**
  - All extracranial labels below the skull base are unchanged, and so are the CCA features (length, tortuosity,
    diameter). The ICAs are 4.5 mm (right) and 2.3 mm (left) longer: their last segment before the terminal bifurcation is
    now ICA instead of `other`.
  - The left VA is 292 mm instead of 136 mm, because its V3-V4 segment is no longer labelled BA (figure, panel b).
  - The access probabilities are 0.0004 and 0.0012 (left and right), against 0.0055 and 0.0012 with the ResGAT.
- **Skeleton centerlines** feed vessel labelling only. Centerline extraction, landmark detection, feature extraction and
  access prediction need the VMTK centerlines and are skipped.

## Limitations

- **Circle of Willis variants:** Acom, R-Pcom and L-Pcom are all right in 75-84% of TopCoW patients. Thin communicating
  arteries are often missing from the masks.
- **Head-only scans with skeleton centerlines:** ICA/VA/ECA/BA F1 0.86, against 0.95 with VMTK centerlines.
  Image-level head-only training data (head-only versions of the EVC CTAs) would target this.
- **Small branches** are more often given the name of their parent vessel than with the ResGAT (`other` errors 15 vs 7).
- **Vessels beyond the Circle of Willis** (M2 onwards, A2 onwards in the ACA class, P2 onwards in the PCA class) follow the
  TopCoW and TopBrain labels; other intracranial branches are `other`.

## Usage

The new model is the default. The previous models stay available, for example to reproduce earlier results:

```python
labeller.predict_vessel_types()                          # unified labeller (default)
labeller.predict_vessel_types(model_version="segment")   # ResGAT, the default of weights v2
labeller.predict_vessel_types(model_version="legacy")    # original GATv2 labeller
labeller.predict_vessel_types(split_segments=False)      # unified labels without splitting segments
```

```bash
arterial -cd /path/to/case                                                      # default
arterial -cd /path/to/case --labelling_model segment                            # previous default (ResGAT)
arterial -cd /path/to/case -m intracranial_vessels --centerline_method skeleton # Circle of Willis
```

The weights are in `vessel_labelling/unified_point/`, next to `extracranial_vessels_resgat/` and the legacy
`extracranial_vessels/` (see [Model Weights](../../README.md#model-weights)).
