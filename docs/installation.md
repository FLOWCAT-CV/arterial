# Installation guide

## System requirements

Python 3.11.

## Operating System
Arterial has been developed and tested on Linux (Ubuntu 22.04), and MacOS (14.X, 15.X).

## Installation

For Ubuntu:

```bash
conda create -n arterial_env python=3.11
conda activate arterial_env
conda install -c conda-forge vmtk

pip install torch==2.6.0 torch_geometric==2.6.1 monai torchio nnunetv2
pip install pyg_lib torch_scatter==2.1.2 torch_sparse==0.6.18 torch_cluster==1.6.3 torch_spline_conv==1.2.2 -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

For MacOS (outdated, not tested):

> **Not recommended for segmentation or landmark detection.** macOS has no CUDA, so those two stages
> run full 3D inference on CPU — on the order of ten minutes per case for segmentation alone. Run them
> on a Linux machine with an NVIDIA GPU. macOS is fine for development and for the remaining stages
> (centerline extraction, vessel labelling, feature extraction, access prediction).

```bash
conda create -n arterial_env python=3.11
conda activate arterial_env
conda install -c conda-forge vmtk

pip install --upgrade pip
pip install torch==2.2.2 torch_geometric
pip install torch_scatter torch_sparse torch_cluster torch_spline_conv -f https://data.pyg.org/whl/torch-2.2.0+cpu.html
```

To clone repo and install arterial as a Python package:

```bash
git clone https://github.com/FLOWCAT-CV/arterial.git
cd arterial
pip install -e .
```

## Setting up paths

Arterial finds its package directory through the `arterial_dir` variable. From the repository root —
where the previous step left you — append it to your shell startup file. This writes the absolute
path, so run it once, from that directory:

```bash
# Linux
echo "export arterial_dir=\"$PWD/arterial\"" >> ~/.bashrc && source ~/.bashrc

# macOS
echo "export arterial_dir=\"$PWD/arterial\"" >> ~/.zshrc && source ~/.zshrc
```

Confirm it points at the inner package directory, not the repository root:

```bash
echo "$arterial_dir"      # should end in .../arterial/arterial
```

## Model weights

The trained weights are not stored in this repository. They are archived on Zenodo, under a DOI, and
downloaded by a bundled script. No account, no token and no licence gate.

> 📦 **[Zenodo record](https://zenodo.org/records/23488527)** — DOI `10.5281/zenodo.23488527`

### Download

```bash
bash download_models.sh --record 23488527
```

This downloads about 1.1 GB into `$arterial_dir/models`, verifies the published SHA256, extracts it,
checks that every expected checkpoint and the two Apache-2.0 files arrived, and writes
`ARTERIAL_MODELS_DIR` into your shell startup file:

```bash
# >>> arterial models >>>
export ARTERIAL_MODELS_DIR="/path/to/arterial/arterial/models"
# <<< arterial models <<<
```

The block is marked, so running the script again updates it in place rather than appending a second
copy, and nothing else in the file is touched. Pass `--no-persist` to skip this and set the variable
yourself. Run `source ~/.zshrc`, or open a new terminal, for it to take effect.

Add `--site https://sandbox.zenodo.org` to pull from a sandbox record.

There is no per-file caching, so re-running re-downloads the whole archive.

### Installing the weights somewhere else

By default the weights land in `$arterial_dir/models`, which is gitignored. To keep them elsewhere —
a shared drive, a larger volume, a location several checkouts can share — set `ARTERIAL_MODELS_DIR`
before running the script, and keep it set so Arterial can find them afterwards:

```bash
export ARTERIAL_MODELS_DIR="/data/arterial-models"   # add to ~/.bashrc or ~/.zshrc
bash download_models.sh --record 23488527
```

`ARTERIAL_MODELS_DIR` always takes precedence over the default location.

### Offline and air-gapped machines

Clinical environments frequently have no outbound network access. Download on a connected machine,
copy the directory across, and point `ARTERIAL_MODELS_DIR` at it:

```bash
# on a connected machine
curl -L -o arterial-models-v2.tar.gz \
  "https://zenodo.org/records/23488527/files/arterial-models-v2.tar.gz?download=1"

# on the target machine
mkdir -p /data/arterial-models
tar xzf arterial-models-v2.tar.gz -C /data/arterial-models
export ARTERIAL_MODELS_DIR=/data/arterial-models
```

### Layout

```
<models directory>/
├── access_prediction/     dataset.json, fold_{0..4}/model_weights.pth
├── landmark_detection/    six_landmarks_2ch.pth, six_landmarks_11_7.pth
├── segmentation/          extracranial_vessels/, intracranial_vessels/,
│                          totalsegmentator_mandible/  (+ LICENSE, NOTICE — Apache-2.0)
└── vessel_labelling/      extracranial_vessels_resgat/ (default), extracranial_vessels/ (legacy)
```

Everything here is an Arterial model under CC BY-NC 4.0 except
`segmentation/totalsegmentator_mandible/`, which comes from
[TotalSegmentator](https://github.com/wasserth/TotalSegmentator) under Apache-2.0. Its `LICENSE` and
`NOTICE` files are downloaded alongside the checkpoint and must stay with it if you copy the weights
to another machine or archive — the tar-and-copy recipe above preserves them. See
[THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## Resource limits on shared servers

The CLI defaults to `--workers auto`, which uses at most two concurrent cases on
one GPU and reduces concurrency using image size and CPU/GPU/RAM availability.
Use `--workers 1` for sequential execution, `--num_threads 4` for a total four-thread
budget, or `--memory_budget_gb 24` to restrict the RAM planning budget. It is not an
OS hard limit. The default RAM budget uses 80% of effective available memory,
including finite ancestor cgroup hard/soft limits; unavailable detection falls
back to one worker with a warning.

Automatic sizing is per invocation. Reserve separate budgets for independent jobs
on multiple GPUs. A low systemd `MemoryHigh` can trigger prolonged reclaim and
systemd-oomd kills; CPU thread limits do not prevent this. Inspect the system journal
and cgroup `memory.events` to distinguish pressure kills, kernel OOM and unrelated
signals. A SIGKILL alone does not establish the cause.

CPU quotas require a delegated CPU controller; a systemd property alone does not
prove that the limit is enforced. Check the job's `cpu.max` (cgroup v2).
`--num_threads` controls the configured numerical thread budget, not an OS quota.
Use CPU affinity or an enforced service/container quota when a hard CPU limit is needed.
