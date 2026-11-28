#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Benchmarks fresh full-pipeline processes without modifying the input cases."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def process_memory(pid):
    """
    Samples Linux RSS for a process and its descendants, including VMTK workers.

    Parameters
    ----------
    pid : int
        Parent process identifier.

    Returns
    -------
    rss_bytes : int
        Summed resident memory (shared pages may be counted more than once).
    pids : set
        Process identifiers included in the sample.

    """
    records = {}
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            fields = dict(line.split(':', 1) for line in path.read_text().splitlines() if ':' in line)
            records[int(path.parent.name)] = (int(fields['PPid']), int(fields.get('VmRSS', '0 kB').split()[0]) * 1024)
        except (OSError, ValueError, KeyError):
            continue
    pids = {pid}
    while True:
        descendants = {p for p, (parent, _) in records.items() if parent in pids}
        if descendants <= pids:
            break
        pids |= descendants
    return sum(records.get(p, (0, 0))[1] for p in pids), pids


def gpu_memory(pids):
    """
    Samples NVIDIA memory assigned to the benchmark's processes.

    Parameters
    ----------
    pids : set
        Process identifiers to include.

    Returns
    -------
    memory_bytes : int or None
        GPU memory, or None if NVIDIA telemetry is unavailable.

    """
    try:
        result = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, timeout=5, check=True)
        return sum(int(memory.strip()) * 1024 ** 2 for line in result.stdout.splitlines()
                   for pid, memory in [line.split(',')] if int(pid.strip()) in pids)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    """
    Runs benchmark cases in fresh processes and writes timings and memory samples.

    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True, help='Checkout to benchmark (baseline or modified).')
    parser.add_argument('--inputs', type=Path, nargs='+', required=True, help='CTA NIfTI paths.')
    parser.add_argument('--output', type=Path, required=True, help='New output directory; existing results are never overwritten.')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--memory-budget-gb', type=float, help='Optional planning budget for a checkout supporting this CLI flag.')
    parser.add_argument('--interval', type=float, default=1.0)
    parser.add_argument('--cgroup', type=Path, help='Optional cgroup dedicated to this benchmark, for aggregate memory/events.')
    args = parser.parse_args()
    if args.threads < 1 or args.interval <= 0:
        parser.error('threads and interval must be positive')
    args.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, PYTHONPATH=str(args.repo.resolve()), arterial_dir=str(args.repo.resolve() / 'arterial'))
    for variable in ['OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS']:
        env[variable] = str(args.threads)
    summaries = []
    for index, source in enumerate(args.inputs):
        case_dir = args.output / f'{index:02d}_{source.name.split(".")[0]}'
        case_dir.mkdir()
        log_path = case_dir / 'pipeline.log'
        command = [sys.executable, '-u', '-m', 'arterial.cli', '-cd', str(case_dir.resolve()),
                   '-cnp', str(source.resolve()), '-nt', str(args.threads), '-w', '1']
        if args.memory_budget_gb is not None:
            command += ['--memory_budget_gb', str(args.memory_budget_gb)]
        start = time.monotonic()
        peak_rss, peak_gpu, peak_cgroup = 0, 0, 0
        stage = 'startup'
        stage_peaks = {}
        with log_path.open('w') as log, (case_dir / 'samples.jsonl').open('w') as samples:
            child = subprocess.Popen(command, cwd=args.repo, env=env, stdout=log, stderr=subprocess.STDOUT)
            while child.poll() is None:
                rss, pids = process_memory(child.pid)
                gpu = gpu_memory(pids)
                # The existing stage messages also work with an unmodified baseline checkout.
                content = log_path.read_text(errors='replace')
                matches = re.findall(r'Performing (?:analysis over|segmentation|centerline extraction|landmark detection|vessel labelling|feature extraction|access prediction)[^\n]*', content)
                if matches:
                    stage = matches[-1]
                sample = {'elapsed_s': time.monotonic() - start, 'rss_bytes': rss, 'gpu_bytes': gpu, 'stage': stage}
                if args.cgroup:
                    for name in ['memory.current', 'memory.events', 'memory.pressure']:
                        try:
                            sample[name] = (args.cgroup / name).read_text().strip()
                        except OSError:
                            sample[name] = None
                    if sample['memory.current'] and sample['memory.current'].isdigit():
                        peak_cgroup = max(peak_cgroup, int(sample['memory.current']))
                peak_rss = max(peak_rss, rss)
                peak_gpu = max(peak_gpu, gpu or 0)
                stage_peaks[stage] = max(stage_peaks.get(stage, 0), rss)
                samples.write(json.dumps(sample) + '\n')
                samples.flush()
                time.sleep(args.interval)
        record = case_dir / 'extracranial_vessels/arterial_run.json'
        summary = {'input': str(source.resolve()), 'case_dir': str(case_dir.resolve()), 'exit_code': child.returncode,
                   'elapsed_s': time.monotonic() - start, 'peak_rss_bytes': peak_rss, 'peak_gpu_bytes': peak_gpu,
                   'peak_cgroup_bytes': peak_cgroup if args.cgroup else None, 'stage_peak_rss_bytes': stage_peaks,
                   'times': json.loads(record.read_text()).get('times') if record.exists() else None}
        summaries.append(summary)
        (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2))
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
