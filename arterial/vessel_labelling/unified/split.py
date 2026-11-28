#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import numpy as np

from arterial.vessel_labelling.unified.graph import arc_length

def label_runs(point_prob, spacing_mm, min_run_mm = 6.0):
    """
    Splits the interior points of a segment (in order along it) into runs of one label. Runs shorter
    than min_run_mm are merged into the neighbouring run whose label they support best, so that
    single-point flicker does not split a segment.

    Parameters
    ----------
    point_prob : numpy.array
        Class probabilities of the interior points (n x classes), in order along the segment.
    spacing_mm : float
        Point spacing (mm).
    min_run_mm : float, optional
        Minimum run length (mm). The default is 6.0.

    Returns
    -------
    runs : list
        One (start, stop, label) tuple per run, start inclusive and stop exclusive point indices.

    """
    labels = point_prob.argmax(1)
    while True:
        change = np.flatnonzero(np.diff(labels)) + 1
        bounds = np.r_[0, change, len(labels)]
        runs = [(int(a), int(b), int(labels[a])) for a, b in zip(bounds[:-1], bounds[1:])]
        short = [i for i, (a, b, _l) in enumerate(runs) if (b - a) * spacing_mm < min_run_mm]
        if len(runs) == 1 or not short:
            return runs
        # merge the shortest run into the neighbour whose label it supports best
        i = min(short, key = lambda i: runs[i][1] - runs[i][0])
        a, b, _l = runs[i]
        neighbours = [runs[j][2] for j in (i - 1, i + 1) if 0 <= j < len(runs)]
        labels[a:b] = max(neighbours, key = lambda l: point_prob[a:b, l].mean())

def cut_polyline(points, radii, fractions):
    """
    Cuts a polyline at fractions of its arc length; consecutive pieces share the cut point.

    Parameters
    ----------
    points : numpy.array
        Point coordinates (n x 3).
    radii : numpy.array
        Radius at each point.
    fractions : list
        Increasing cut positions, as fractions (0 to 1) of the arc length.

    Returns
    -------
    pieces : list
        One (points, radii) tuple per piece.

    """
    points, radii = np.asarray(points, float), np.asarray(radii, float)
    s = arc_length(points)
    pieces, start_p, start_r, i0 = [], points[:1], radii[:1], 1
    for t in fractions:
        d = t * s[-1]
        # cut inside the step from point i - 1 to point i (s[i - 1] < d <= s[i])
        i = min(max(int(np.searchsorted(s, d, side = "left")), i0), len(s) - 1)
        w = (d - s[i - 1]) / max(s[i] - s[i - 1], 1e-12)
        cut_p, cut_r = points[i - 1] + w * (points[i] - points[i - 1]), radii[i - 1] + w * (radii[i] - radii[i - 1])
        pieces.append((np.vstack([start_p, points[i0:i], cut_p]), np.r_[start_r, radii[i0:i], cut_r]))
        # a cut on point i replaces it
        start_p, start_r, i0 = cut_p[None], np.array([cut_r]), i + 1 if w >= 1 - 1e-9 else i
    pieces.append((np.vstack([start_p, points[i0:]]), np.r_[start_r, radii[i0:]]))
    return pieces
