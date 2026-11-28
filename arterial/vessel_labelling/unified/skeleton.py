#    Copyright 2022-2026 Vall d'Hebron Research Institute (VHIR) and Universitat de Barcelona (UB), Barcelona, Spain.
#    SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0

import numpy as np
from scipy import ndimage

def skeleton_segments(mask, affine, spur_mm = 3.0, min_component_mm = 20.0, smoothing = 2):
    """
    Extracts the centerline segments of a binary vessel mask by skeletonization.

    The mask is thinned (skimage, Lee et al. 3D medial axis thinning) and the skeleton is traced into
    paths between nodes (skan). Nodes are skeleton voxels with other than two neighbours; adjacent node
    voxels form one node. Terminal spurs shorter than spur_mm are pruned, degree-2 nodes are merged and
    components shorter than min_component_mm are removed. Unlike VMTK centerlines, the result keeps loops
    (e.g. the Circle of Willis) and every connected component, and needs no seed points.

    Parameters
    ----------
    mask : numpy.array
        Binary vessel mask.
    affine : numpy.array
        4x4 voxel-to-world (RAS mm) affine of the mask.
    spur_mm : float, optional
        Terminal segments shorter than this are pruned. The default is 3.0.
    min_component_mm : float, optional
        Connected components with a smaller total length are removed. The default is 20.0.
    smoothing : int, optional
        Half-width (points) of the moving average applied to the interior points of each segment, which
        removes the voxel staircase of the skeleton. The default is 2.

    Returns
    -------
    segments : list
        One (node_a, node_b, points, radii) tuple per segment: end node ids, world (RAS mm) point
        coordinates (n x 3) from node_a to node_b, and the radius at each point (mm, distance transform).

    """
    from skimage.morphology import skeletonize
    from skan import Skeleton
    mask = np.asarray(mask) > 0
    if not mask.any():
        return []
    # work inside the bounding box of the mask plus one background voxel, which gives the same skeleton and
    # distances as the whole volume at a fraction of its memory
    box = tuple(slice(max(sl.start - 1, 0), min(sl.stop + 1, n)) for sl, n in zip(ndimage.find_objects(mask.astype(np.uint8))[0], mask.shape))
    offset = np.array([sl.start for sl in box])
    mask = mask[box]
    spacing = np.sqrt((np.asarray(affine)[:3, :3] ** 2).sum(0))
    edt = ndimage.distance_transform_edt(mask, sampling = spacing)
    skel = skeletonize(mask) > 0
    if skel.sum() < 2:
        return []
    sk = Skeleton(skel)
    voxels = np.rint(sk.coordinates).astype(int)
    # adjacent node voxels (degree != 2) form one node
    node_mask = np.zeros(skel.shape, bool)
    node_mask[tuple(voxels[sk.degrees != 2].T)] = True
    node_lab, _ = ndimage.label(node_mask, structure = np.ones((3, 3, 3)))
    segments = []
    for i in range(sk.n_paths):
        path = sk.path(i)
        a, b = node_lab[tuple(voxels[path[0]])], node_lab[tuple(voxels[path[-1]])]
        if a == 0 or b == 0 or (a == b and len(path) <= 2):
            # closed loop without a node, or a link inside one node
            continue
        segments.append([int(a), int(b), voxels[path]])
    segments = _clean(segments, spacing, spur_mm, min_component_mm)
    world = lambda v: (affine @ np.c_[v + offset, np.ones(len(v))].T).T[:, :3]
    out = []
    for a, b, chain in segments:
        p = world(chain)
        if smoothing > 0 and len(p) > 2:
            # moving average of the interior points; both ends stay on their node voxel
            k = np.ones(2 * smoothing + 1) / (2 * smoothing + 1)
            padded = np.pad(p, ((smoothing, smoothing), (0, 0)), mode = "edge")
            p[1:-1] = np.stack([np.convolve(padded[:, j], k, mode = "valid") for j in range(3)], axis = 1)[1:-1]
        out.append((a, b, p, edt[tuple(chain.T)]))
    return out

def _clean(segments, spacing, spur_mm, min_component_mm):
    """
    Prunes short terminal spurs, merges degree-2 nodes and removes small components.

    Parameters
    ----------
    segments : list
        [node_a, node_b, voxel chain] per segment.
    spacing : numpy.array
        Voxel spacing (mm).
    spur_mm : float
        Terminal segments shorter than this are pruned.
    min_component_mm : float
        Connected components with a smaller total length are removed.

    Returns
    -------
    segments : list
        The cleaned [node_a, node_b, voxel chain] list.

    """
    seg_len = lambda c: float(np.linalg.norm(np.diff(c * spacing, axis = 0), axis = 1).sum())
    segs = {i: s for i, s in enumerate(segments) if s[0] != s[1]}
    for _ in range(2):
        deg = {}
        for a, b, _c in segs.values():
            deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
        segs = {i: s for i, s in segs.items() if not ((deg[s[0]] == 1 or deg[s[1]] == 1) and deg[s[0]] + deg[s[1]] > 2 and seg_len(s[2]) < spur_mm)}
    # merge degree-2 nodes
    changed = True
    while changed:
        changed = False
        inc = {}
        for i, (a, b, _c) in segs.items():
            inc.setdefault(a, []).append(i); inc.setdefault(b, []).append(i)
        for node, ids in inc.items():
            if len(ids) == 2 and ids[0] != ids[1]:
                (a1, b1, c1), (a2, b2, c2) = segs[ids[0]], segs[ids[1]]
                c1 = c1 if b1 == node else c1[::-1]; o1 = a1 if b1 == node else b1
                c2 = c2 if a2 == node else c2[::-1]; o2 = b2 if a2 == node else a2
                if o1 == o2:
                    continue
                segs[ids[0]] = [o1, o2, np.concatenate([c1, c2[1:]])]
                del segs[ids[1]]
                changed = True
                break
    # components
    parent = {}
    def find(u):
        while parent.setdefault(u, u) != u:
            u = parent[u]
        return u
    for a, b, _c in segs.values():
        parent[find(a)] = find(b)
    comp_len = {}
    for a, b, c in segs.values():
        comp_len[find(a)] = comp_len.get(find(a), 0) + seg_len(c)
    return [s for s in segs.values() if comp_len[find(s[0])] >= min_component_mm]

def skeleton_segments_array(mask, affine, origin = None, **kwargs):
    """
    Skeleton centerline segments (skeleton_segments) in the centerline_segments_array format of the
    VMTK centerlines: an object array with one row per segment, [:, 0] point coordinates and [:, 1]
    radii. The ends of the segments that meet at a node are moved to the node centroid, so that
    build_nx_graph_from_segments_array joins them, and parallel segments between the same two nodes
    (loops such as a duplicated Acom) are cut at their middle point, so that the graph keeps both.

    Parameters
    ----------
    mask : numpy.array
        Binary vessel mask.
    affine : numpy.array
        4x4 voxel-to-world (RAS mm) affine of the mask.
    origin : numpy.array, optional
        Subtracted from the coordinates (e.g. the LPI corner of the image, as the VMTK centerlines). The
        default is None (world coordinates).
    **kwargs
        skeleton_segments parameters.

    Returns
    -------
    centerline_segments_array : numpy.array
        Object array (segments x 2).

    """
    segments = skeleton_segments(mask, affine, **kwargs)
    origin = np.zeros(3) if origin is None else np.asarray(origin, float)
    ends = {}
    for a, b, p, _r in segments:
        ends.setdefault(a, []).append(p[0]); ends.setdefault(b, []).append(p[-1])
    centroid = {n: np.mean(v, axis = 0) for n, v in ends.items()}
    rows, pairs = [], set()
    for a, b, p, r in segments:
        p = p.copy()
        p[0], p[-1] = centroid[a], centroid[b]
        pair = (min(a, b), max(a, b))
        if pair in pairs:
            if len(p) < 3:
                continue
            m = len(p) // 2
            rows += [(p[:m + 1], r[:m + 1]), (p[m:], r[m:])]
        else:
            rows.append((p, r))
        pairs.add(pair)
    out = np.empty((len(rows), 2), dtype = object)
    for i, (p, r) in enumerate(rows):
        out[i, 0], out[i, 1] = p - origin, np.asarray(r, float)
    return out
