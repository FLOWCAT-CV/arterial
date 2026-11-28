# VMTK-first landmark refinement

The default refinement source is `vmtk_network`; `segmentation` retains the previous
algorithm with cropped Lee skeletonization and sparse neighbor counting. The neural
model, preprocessing resolution, junction clustering and VMTK path extraction are
unchanged. New network files use binary legacy VTK, including their original radius
attributes. Existing files are not rewritten or repaired.

## Validation method

The six CTAs from the [memory benchmark](memory_stability.md) are evaluated using
one saved raw landmark prediction per case. The unmodified refiner from the branch's
pre-change `utils.py` at `cd98af7`, the optimized segmentation refiner and network refinement
receive identical predictions, segmentation masks and affines. Legacy networks are
tested as stored, including unreadable files. Separately, fresh full-pipeline runs
generate binary networks. Fixed-prediction downstream replays compare both sources
using those binary networks and their matching fresh segmentation and stage-two
products in separate output directories. Missing model predictions remain missing.

Refinement timings include network loading, candidate filtering and any skeleton
fallback. RSS is sampled every 50 ms during refinement and includes Python and
resident inputs. These comparisons run sequentially in one process, so allocator
retention can affect RSS. Full-pipeline timings use fresh processes, four CPU threads
and the existing memory benchmark's one-second process-tree/GPU sampling. Concurrent
runs on the two GPUs share the host; timings are not isolated speedup measurements.

The local benchmark directory is `local/network_refinement/`: `validate.py` and
`comparison.json` cover identical raw predictions and the original refiner;
`full_runs.py`, `full_0/` and `full_1/` cover fresh pipelines; `replay.py` and
`replay.json` cover fixed-prediction downstream runs and repeated-process checks.
Downstream replays use two separate CPU processes, four threads each; ordinary-case
repeats stay in one of those processes. Detailed per-landmark coordinates,
displacements, effective sources, fallback
reasons, timings and memory measurements remain local with the patient data.

## Scope

The checks establish software correctness, bounded displacement, segmentation
membership of accepted network candidates and network coverage. They do not
establish anatomical accuracy. Network and voxel-skeleton refinements are expected
to differ; downstream differences are measured rather than treated as equality
requirements. Unchanged model inference can itself vary between fresh pipeline runs.

## Identical-prediction refinement results

Measured on 2026-11-08. All 35 detected landmarks matched the original segmentation
refiner exactly after optimization; one raw MCA prediction was missing.

| Input | Original segmentation (s) | Optimized segmentation (s) | Stored-network refinement (s) | Network / detected landmarks |
|---|---:|---:|---:|---:|
| Ordinary | 25.61 | 12.62 | 12.74 | 0 / 6 |
| Large A | 71.76 | 48.71 | 48.41 | 5 / 6 |
| Large B | 69.89 | 27.60 | 27.70 | 0 / 5 |
| Large C | 81.89 | 33.03 | 0.26 | 6 / 6 |
| Large D | 84.95 | 49.84 | 0.12 | 6 / 6 |
| Large E | 82.75 | 33.35 | 34.02 | 5 / 6 |

Stored-network times include fallback. Unreadable legacy radius fields are left
untouched and reported; a fast network-only result is not expected for those files.
The fallback retained the original global component selection and coordinate ordering.

All detected outputs were finite and within the applicable displacement limit.
Thirty-four of the 35 outputs were inside the segmentation at the nearest voxel.
Large A's left MCA prediction had no eligible candidate within 5 mm and was retained
(up to the existing affine round trip), outside the segmentation, by the original,
optimized and network-first refiners alike. This preserves the specified no-candidate
behavior; it is not evidence of a valid anatomical location. Large B's missing right
MCA prediction stayed absent. All accepted network candidates were inside the mask.
The stored networks required coverage fallback for Large A's left MCA and Large E's
left eICA; the Ordinary and Large B legacy networks were unreadable.

## Fresh full pipelines

All six fresh pipelines completed and produced access predictions. These runs use
new inference and binary networks, not the fixed raw predictions from the table above.

| Input | Elapsed (s) | Peak process-tree RSS (GiB) | Peak GPU (GiB) |
|---|---:|---:|---:|
| Ordinary | 132.1 | 5.46 | 20.34 |
| Large A | 334.6 | 11.90 | 20.35 |
| Large B | 338.4 | 11.03 | 20.35 |
| Large C | 400.5 | 11.94 | 20.35 |
| Large D | 359.5 | 12.12 | 20.37 |
| Large E | 360.6 | 12.69 | 20.35 |

Completion does not imply that every individual path was featurized. The existing
Ordinary left-MCA/left-ICA–MCA errors and Large A right-ICA/right-ICA–MCA errors
remained. Large B still lacked the right-MCA paths, but its previous left-sided
feature errors did not recur. Large C and D had no logged path errors.

Large E had one new left-ICA feature rejection, while its former right-ICA and
right-ICA–MCA errors did not recur. Inspection found 16 of 123 points on the new
left-ICA path outside the actual voxel bounds (minimum second voxel coordinate
−39.19); this was not merely an oblique-affine bounding-box false positive. The
left eICA coordinate was unchanged, while the left tICA moved about 1.97 mm versus
the earlier segmentation-refined output. The downstream extractor was unchanged.

## Refinement memory

Sampled peak RSS in GiB for the identical-prediction comparisons. Component labelling
still processes the whole segmentation before cropping, so it can dominate the peak.
These are absolute process RSS values, not incremental allocations.

| Input | Original segmentation | Optimized segmentation | Stored networks + fallback |
|---|---:|---:|---:|
| Ordinary | 1.88 | 1.73 | 1.73 |
| Large A | 3.24 | 3.46 | 3.59 |
| Large B | 2.92 | 2.83 | 2.84 |
| Large C | 3.56 | 3.59 | 2.07 |
| Large D | 3.64 | 3.60 | 2.20 |
| Large E | 3.64 | 3.61 | 3.68 |

## Investigation of the Large E path regression

The left-ICA failure is reproducible with fixed predictions and a freshly prepared
in-memory surface: two segmentation-endpoint trials had 127 path points, all inside
the image; two network-endpoint trials had 123 points, including 16 outside the
image. Both refinements used the same segmentation and surface, and the accepted
network endpoints were inside the segmentation and within the displacement limits.

Repeating against the saved surface instead produced valid paths for both sources
in three trials each (727 versus 735 points). The downstream VMTK path computation
is therefore sensitive to both endpoint choice and surface representation. The
native-surface result confirms a real new per-path regression; the saved-surface
replays alone would have missed it. The pipeline catches this failure and omits that
path's feature products while completing the remaining stages. The explicit
`segmentation` source retains the successful endpoint pair in this test. Path
extraction has not been changed in this implementation, as required by the scope.

`path_diagnostic.json` and `path_diagnostic_native.json` contain the repeated trials.
Aborted benchmark setup attempts are excluded from reported timings and retained
locally under separate directories.

## Fixed-prediction downstream pairs

All twelve initial replays completed. For all six pairs, graph topology, vessel
labels, graph edge geometry, access means and standard deviations, exported global
features and attention-map JSON matched exactly. Individual landmark paths changed.

| Input | Maximum landmark difference (mm) | Maximum path Hausdorff distance (mm) | Featurized paths: segmentation / network |
|---|---:|---:|---:|
| Ordinary | 1.126 | 1.225 | 6 / 4 |
| Large A | 0.938 | 1.852 | 5 / 5 |
| Large B | 0.897 | 0.919 | 2 / 4 |
| Large C | 1.418 | 1.506 | 6 / 6 |
| Large D | 1.722 | 1.564 | 6 / 6 |
| Large E | 1.967 | 2.268 | 6 / 6 |

The Ordinary case lost left-MCA and left-ICA–MCA feature products in the network
replay: both paths contained four points, below the unchanged five-point minimum,
versus eleven points with segmentation refinement. All of these points were inside
the volume. The wrapper reports a generic “not within the image volume” error for
this condition too; that message does not describe the actual cause here. These
short paths also illustrate why successful feature extraction alone is not proof
of anatomical correctness. Large B gained its two left-sided feature products; its
missing right-MCA paths remained absent. The other saved-surface pairs had the same
feature-product availability. The separate native-surface Large E regression above
remains significant despite its successful saved-surface replay.

Binary networks supplied 31 of 35 detected landmark refinements. The Ordinary
right eICA, Large B left eICA, Large A left MCA and Large E left eICA required
segmentation fallback. Thus only two of six cases avoided skeleton construction
entirely; network-first refinement does not eliminate the fallback cost when even
one landmark needs it. All accepted network
candidates were finite, inside the segmentation at the nearest voxel and within
the applicable radius from the identical raw predictions.

| Input | Segmentation refinement (s) | Binary-network refinement (s) | Segmentation / network peak RSS (GiB) |
|---|---:|---:|---:|
| Ordinary | 13.29 | 13.01 | 1.85 / 1.91 |
| Large A | 48.06 | 47.60 | 4.70 / 4.77 |
| Large B | 27.73 | 27.64 | 3.85 / 3.91 |
| Large C | 32.31 | 0.11 | 4.52 / 3.29 |
| Large D | 47.16 | 0.13 | 4.74 / 3.30 |
| Large E | 33.31 | 33.91 | 4.89 / 4.93 |

These refinement RSS samples include the loaded CTA used by the detector, unlike
the initial array-only comparisons, and share an allocator with preceding replays.

Fresh full runs versus the older recorded pipelines changed 0–23 segmentation voxels
and changed the Ordinary graph from 16 to 15 nodes. Matched vessel labels were
unchanged. Maximum absolute access-mean differences ranged from about 1.2e-9 to
0.00839. Those runs include new inference and geometry generation, so they do not
isolate the refinement source; the fixed-input pairs above do. Detailed full-run
comparisons are in `full_comparison.json`.


## Repeated-process checks and tests

Sixteen fixed-prediction downstream runs completed, including three Ordinary-case
pairs in the same CPU process. RSS after the first network run was 0.991 GiB;
after the intervening larger cases, all four final Ordinary runs ended at about
1.094 GiB. Every replay ended with zero registered Matplotlib figures. Network
objects and candidates are temporary to refinement; the detector's normal stage
release clears loaded volumes. This short CPU downstream check shows stable retained
memory after warm-up, not a long-duration GPU inference soak test.

The complete fast unittest tier passed **270 tests, with 18 skipped**, on the final
implementation. The four documentation tests were also rerun after the documentation
edits and passed. Synthetic regressions cover network topology, terminal IDs,
duplicated branch endpoints, file-local IDs, malformed geometry/connectivity,
legacy read failures, binary NaN radius round trips, mode/radius/tie behavior,
segmentation membership, oblique affines, lazy skeleton construction, cropped
skeleton equivalence, standalone fallback, API forwarding, completion records and
memory release. `git diff --check` passed. The complete slow fixture unittest tier
was not run; the six GPU full pipelines and controlled CPU replays above provide
this change's real-case validation.
