#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

"""Reads process resource limits without changing system configuration."""

import os
from pathlib import Path
import re

CGROUP_MEMBERSHIP_PATH = '/proc/self/cgroup'
CGROUP_MOUNTINFO_PATH = '/proc/self/mountinfo'
MEMINFO_PATH = '/proc/meminfo'


def _unescape_mount(value):
    return re.sub(r'\\([0-7]{3})', lambda match: chr(int(match.group(1), 8)), value)


def _cgroup_directories(controller):
    # Resolve both mount roots and membership paths: services usually live below the root,
    # while containers can expose only a subtree (or a cgroup namespace rooted at '/').
    try:
        memberships = [line.split(':', 2) for line in Path(CGROUP_MEMBERSHIP_PATH).read_text().splitlines()]
        mounts = Path(CGROUP_MOUNTINFO_PATH).read_text().splitlines()
    except OSError:
        return []
    directories = []
    for line in mounts:
        try:
            before, after = line.split(' - ', 1)
            fields, filesystem = before.split(), after.split()
            version = 2 if filesystem[0] == 'cgroup2' else 1 if filesystem[0] == 'cgroup' else 0
            if not version or (version == 1 and controller not in filesystem[2].split(',')):
                continue
            root, mount = Path(_unescape_mount(fields[3])), Path(_unescape_mount(fields[4]))
            for _, controllers, member in memberships:
                if (version == 2 and controllers) or (version == 1 and controller not in controllers.split(',')):
                    continue
                membership = Path(member)
                if membership == Path('/'):
                    current = mount
                else:
                    try:
                        current = mount / membership.relative_to(root)
                    except ValueError:
                        continue
                current = Path(os.path.normpath(current))
                if current != mount and mount not in current.parents:
                    continue
                while True:
                    directories.append((current, version))
                    if current == mount:
                        break
                    current = current.parent
        except (ValueError, IndexError):
            continue
    return directories


def _number(path):
    try:
        value = int(path.read_text().strip())
        # cgroup v1 uses a page-aligned, near-LONG_MAX sentinel for unlimited memory.
        return value if 0 <= value < 2 ** 60 else None
    except (OSError, ValueError):
        return None


def get_memory_headroom_gb():
    """
    Returns available host RAM constrained by this process's cgroup ancestors.

    Returns
    -------
    available_gb : float or None
        Available GiB, respecting finite hard and soft limits; None when unknown.

    """
    available = []
    try:
        for line in Path(MEMINFO_PATH).read_text().splitlines():
            if line.startswith('MemAvailable:'):
                available.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    for directory, version in _cgroup_directories('memory'):
        usage = _number(directory / ('memory.current' if version == 2 else 'memory.usage_in_bytes'))
        if usage is None:
            continue
        names = ['memory.max', 'memory.high'] if version == 2 else ['memory.limit_in_bytes', 'memory.soft_limit_in_bytes']
        for name in names:
            limit = _number(directory / name)
            if limit is not None:
                available.append(max(0, limit - usage))
    return min(available) / 1024 ** 3 if available else None


def get_cpu_quota():
    """
    Returns the tightest finite CPU quota of this process and its cgroup ancestors.

    Returns
    -------
    cores : float or None
        Allowed CPU time in cores, or None when unlimited/unknown.

    """
    quotas = []
    for directory, version in _cgroup_directories('cpu'):
        try:
            if version == 2:
                quota, period = (directory / 'cpu.max').read_text().split()[:2]
            else:
                quota = (directory / 'cpu.cfs_quota_us').read_text().strip()
                period = (directory / 'cpu.cfs_period_us').read_text().strip()
            if float(quota) > 0 and float(period) > 0:
                quotas.append(float(quota) / float(period))
        except (OSError, ValueError):
            continue
    return min(quotas) if quotas else None
