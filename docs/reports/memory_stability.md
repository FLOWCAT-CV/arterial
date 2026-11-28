# Memory stability

The memory changes retain the model weights, resolution and algorithms. CTA buffers
use float32, binary masks use uint8, VTK owns its float32 scalar buffer, and the full
processor releases stage buffers after their last use and on failure. Standalone
stages retain their arrays until `release_memory()` is called; full-pipeline callers
can opt out with `perform_analysis(release_data=False)`.

## Measurements

Measured on 2026-11-04–05 against the unchanged `2649545` checkout, using the same
weights and Python environment, two RTX 3090 GPUs and four configured numerical
threads per job. The tabled runs used a 36 GiB hard RAM limit, no cgroup swap,
and no soft memory threshold. Some runs overlapped on separate GPUs. The user service
manager has no delegated CPU controller, so its requested CPU quota was not enforced;
thread environment variables and the pipeline thread option were set to four.

Peak process-tree RSS is in GiB. Elapsed time includes process startup and is in
seconds, shown as baseline / modified. These are observed timings on a shared
server, not an isolated speedup experiment.

| Input | Shape | Baseline RSS | Modified RSS | Reduction | Elapsed seconds |
|---|---|---:|---:|---:|---:|
| Ordinary | 512 × 512 × 477 | 9.51 | 5.39 | 43.3% | 175 / 162 |
| Large A | 512 × 512 × 1312 | 23.12 | 11.98 | 48.2% | 419 / 364 |
| Large B | 512 × 512 × 1196 | 19.18 | 10.82 | 43.6% | 379 / 371 |
| Large C | 512 × 512 × 1305 | 20.83 | 11.93 | 42.7% | 477 / 480 |
| Large D | 512 × 512 × 1352 | 21.81 | 12.31 | 43.6% | 477 / 441 |
| Large E | 512 × 512 × 1402 | 22.70 | 12.52 | 44.8% | 418 / 400 |

The largest scan also completed a second time: baseline peak RSS 22.08 GiB versus
12.42 GiB modified. Across the six distinct inputs, modified elapsed times ranged
from about 13% faster to 1% slower. No benchmark cgroup recorded an OOM kill.
For Large C, sampled landmark-stage RSS fell from 20.83 to 7.98 GiB and centerline
extraction from 17.91 to 7.63 GiB. The modified peak instead occurred during the
segmentation stage's initial head/neck splitting.

The known failure input still failed at access prediction with the same degenerate
supersegment error. The modified run recorded `failed` and `access_prediction` in
`arterial_status.json`, without a completion record. Two initial large-case attempts
were refused by admission while the baseline occupied RAM; both completed on retry.
Those refusals are not included as successful timing measurements.

## Admission calibration

The previous flat 16 GiB estimate did not cover the baseline large-case peaks.
The new estimate reads the input header without loading voxel data:

```
estimated_GiB = max(16, 8 + 24 * voxel_count / 1024**3)
```

The fixed allowance is 8 GiB. For each completed optimized case, take the larger of
sampled process-tree RSS and dedicated-cgroup memory, subtract that allowance, divide
by voxel count, and multiply by 1.25. Rounding the maximum coefficient up to a
multiple of eight gives 24 bytes per voxel. The largest tested scan is estimated at
16.2 GiB. These estimates cover this validation set; they are not universal peak
bounds for arbitrary inputs or unrelated workloads.

Automatic admission uses the largest pending estimate, at most two workers, a shared
eight-thread default budget, and 80% of effective RAM headroom by default. Explicit
RAM budgets are clipped to available host/cgroup headroom. Finite ancestor hard and
soft limits are respected. A real 8 GiB service refused a 16.2 GiB estimated case
even with an explicit 1000 GiB planning budget: effective headroom was 7.5 GiB.
Unknown RAM availability falls back to one worker with a warning.

Measured GPU peaks were about 20.4 GiB, above the old 8.5 GiB parallel-worker
allowance. The new 23 GiB allowance selects one worker on a 24 GiB GPU. This is a
parallel-admission allowance, not a minimum GPU requirement; one worker remains
allowed on smaller devices. Independent jobs on two GPUs need separate RAM budgets.

## Output comparison and retained memory

A downstream replay of Large C using the baseline's exact saved segmentation
matched landmarks, graph topology, vessel labels, centerline coordinates and global
geometry features exactly. Access-prediction means differed by at most 1.4e-9.
A synthetic binary-surface regression test also matches float32 and float64 VTK
inputs exactly.

The initial three-case run in one Python process ended at 2.75, 2.89 and 2.99 GiB
RSS. Inspection found saved access plots and a temporary feature plot left
registered in Matplotlib. Those figures are now closed explicitly, with regression
tests that preserve any caller-owned figures. After the fix, three full runs in the
same process ended at 2.64, 2.73 and 2.76 GiB RSS, with zero registered figures after
each case. Small allocator/high-water increases remain; three runs are not a
long-duration soak test. The tabled fresh-process measurements preceded this final
plot cleanup; the repeated-process check uses the corrected code.

Fresh inference is not bitwise reproducible in the unchanged baseline. Repeating
the ordinary baseline changed five segmentation voxels and its graph node count.
Across the six baseline/modified pairs, only 1–23 segmentation voxels changed
(Dice at least 0.9999927), and all landmark coordinates matched exactly. Some of
those small segmentation changes altered downstream branching, labels and predictions;
Dice alone is therefore insufficient to establish downstream equivalence.

On the same-GPU ordinary baseline repeat versus modified run, segmentation,
landmarks, matched graph topology, vessel labels, centerline coordinates and global
geometry features matched exactly. Access-prediction means differed by at most
2.2e-11. Graph comparisons use physical correspondence rather than raw node IDs.

## Reproducing the measurements

`tutorials/scripts/benchmark_memory.py` runs each input in a fresh process, preserving
inputs and existing results. Give `--repo` an untouched baseline checkout or the
modified checkout, `--inputs` the CTA paths, and `--output` a new directory. Both
checkouts must use the same `ARTERIAL_MODELS_DIR`. Use the same GPU and `--threads 4`.
The modified checkout also accepts `--memory-budget-gb` for its planning budget.

The script writes per-case logs, `samples.jsonl` and a summary with stage timings,
process-tree RSS, GPU memory and optional dedicated-cgroup memory/events. RSS sums
can double-count shared pages. Cgroup memory includes page cache and other members;
use a dedicated cgroup. One-second sampled peaks are lower bounds, not exact
allocation peaks. Compare a fixed saved segmentation downstream when inference
variability prevents a direct end-to-end equivalence comparison. A fresh-process
benchmark does not test retained memory; repeat cases in one Python process too.

Inputs, generated products and detailed comparisons remain local and are not
shipped with the repository. No patient identifiers are included in this report.
The fast unittest tier ran 256 tests successfully, with 18 skipped. The full slow
fixture suite was not run. Real GPU
validation used the complete pipeline on the cases above instead.

## Subsequent landmark refinement change

The measurements above predate the VMTK-first default. See
[landmark refinement validation](landmark_refinement.md) for the separate comparison
of network refinement and the optimized segmentation fallback, including fresh
pipeline and fixed-prediction downstream results.
