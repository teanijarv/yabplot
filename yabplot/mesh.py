import warnings

import nibabel as nib
import numpy as np
import pyvista as pv
import scipy.sparse as sp
from collections import OrderedDict
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkDoubleArray
from vtkmodules.vtkFiltersCore import vtkImplicitPolyDataDistance
from scipy.ndimage import gaussian_filter
from skimage import measure
from concurrent.futures import ThreadPoolExecutor

def load_bmesh(bmesh, cortex_only=False):
    """
    Transforms the `bmesh` parameter into a standardized dictionary of PyVista PolyData meshes.

    Parameters
    ----------
    bmesh : None, str, dict, or pyvista.PolyData
        - None: Returns an empty dictionary (disables background mesh).
        - str: Fetches standard meshes from the registry (e.g., 'midthickness', or
          'midthickness_cb' with the cerebellum and brainstem).
        - dict: Maps custom meshes to 'L' and 'R' keys. Values can be pre-loaded 
          PyVista PolyData objects or string file paths (which are auto-loaded).
        - pyvista.PolyData: A single unified mesh, mapped to the 'both' key.
    cortex_only : bool, optional
        For a standard ``*_cb`` mesh, leave out the cerebellum and brainstem. Default False.

    Returns
    -------
    dict
        Standardized dictionary containing the loaded PyVista meshes.

    Notes
    -----
    The standard meshes are group-average cortical surfaces from the Human
    Connectome Project (fs_LR 32k, 32492 vertices per hemisphere). They are in
    MNI152NLin6Asym space, the MNI152 template distributed with FSL, and cover
    the cortex only. Each also comes as ``<name>_cb`` (e.g. 'pial_cb') with the
    cerebellum and brainstem added, for display only: data still goes on the cortex.
    In the inflated ones they are moved down to clear the cortex. Custom meshes are
    used as they are, in whatever space their coordinates are in.
    """
    from .data import get_surface_paths, _get_bmesh_extra_paths
    from .utils import load_gii2pv

    if bmesh is None:
        return {}
    if isinstance(bmesh, str):
        lh_path, rh_path = get_surface_paths(bmesh, 'bmesh')
        meshes = {'L': load_gii2pv(lh_path), 'R': load_gii2pv(rh_path)}
        if not cortex_only:
            for h, paths in _get_bmesh_extra_paths(bmesh).items():
                if paths:
                    meshes[h] = pv.merge([meshes[h]] + [load_gii2pv(p) for p in paths])
        return meshes
    if isinstance(bmesh, dict):
        clean_dict = {}
        for k, v in bmesh.items():
            if isinstance(v, str):
                if v.endswith('.gii') or v.endswith('.gii.gz'):
                    v = load_gii2pv(v)
                else:
                    v = pv.read(v)
            if k.upper() in ['L', 'LEFT']: clean_dict['L'] = v
            elif k.upper() in ['R', 'RIGHT']: clean_dict['R'] = v
            else: clean_dict[k] = v
        return clean_dict
    
    return {'both': bmesh}

def extract_polydata(mesh_hemi: pv.PolyData):
    """Return vertices and rotated faces for plotting."""
    v = mesh_hemi.points
    f = mesh_hemi.faces.reshape(-1, 4)[:, 1:]
    return v, f
    
def make_cortical_mesh(verts, faces, scalars, scalar_name='Data'):
    """
    Converts standard triangle face arrays into pyvista's specific padded format 
    and injects per-vertex data.
    
    Parameters
    ----------
    verts : numpy.ndarray
        (N, 3) float array of spatial vertex coordinates (x, y, z).
    faces : numpy.ndarray
        (M, 3) int array of triangle face indices.
    scalars : numpy.ndarray
        (N,) float array of per-vertex scalar values.
    scalar_name : str, optional
        the string key to store the data under. default is 'Data'.
        
    Returns
    -------
    mesh : pyvista.PolyData
        the instantiated pyvista mesh with attached scalar data.
    """
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).flatten().astype(int)
    mesh = pv.PolyData(verts, faces_pv)
    mesh[scalar_name] = scalars
    return mesh

def load_vertexwise_mesh(lh_mesh_path, rh_mesh_path, lh_data, rh_data, scalar_name='Data'):
    """
    Loads GIfTI geometry files (i.e. brain mesh), converts them to pyvista meshes, and injects 
    the provided 1D data arrays into them.
    
    Parameters
    ----------
    lh_mesh_path : str
        absolute path to the left hemisphere geometry file (e.g., .surf.gii).
    rh_mesh_path : str
        absolute path to the right hemisphere geometry file (e.g., .surf.gii).
    lh_data : numpy.ndarray
        1D array of scalar values for the left hemisphere vertices.
    rh_data : numpy.ndarray
        1D array of scalar values for the right hemisphere vertices.
    scalar_name : str, optional
        the string key to store the data under in the pyvista point data dictionary. 
        default is 'Data'.
        
    Returns
    -------
    lh_mesh, rh_mesh : tuple of pyvista.PolyData
        left and right hemisphere meshes ready for `yabplot.plotting.plot_vertexwise`.
    """
    from .utils import load_gii
    lh = make_cortical_mesh(*load_gii(lh_mesh_path), lh_data, scalar_name)
    rh = make_cortical_mesh(*load_gii(rh_mesh_path), rh_data, scalar_name)
    return lh, rh

def load_nii_as_mesh(
    nii_path,
    threshold=0.5,
    blur_sigma=1.5,
    smooth_i=10,
    smooth_f=0.1
):
    """
    Build a surface mesh from a 3D NIfTI volume using marching cubes, with optional Gaussian blurring and mesh smoothing.

    Parameters
    ----------
    nii_path : str
        Absolute path to a NIfTI file representing a 3D volume. If 4D, only the first volume will be used.
    threshold : float, optional
        Threshold applied after optional blur. Voxels ``> threshold`` are kept.
    blur_sigma : float, optional
        Gaussian blur (voxel units) before thresholding.
    smooth_i : int, optional
        Number of PyVista smoothing iterations after surface extraction.
    smooth_f : float, optional
        Relaxation factor for mesh smoothing.

    Returns
    -------
    mesh : pyvista.PolyData
        The extracted and smoothed surface mesh ready for plotting.
    """

    img = nib.load(nii_path)
    vol = img.get_fdata()

    if vol.ndim > 3:
        warnings.warn(
            f"[WARNING] detected {vol.ndim}d nifti volume. using the first volume (index 0)."
        )
        vol = vol[..., 0]

    vol = np.nan_to_num(vol, nan=0.0)

    if blur_sigma and blur_sigma > 0:
        vol = gaussian_filter(vol, sigma=float(blur_sigma))

    mask = vol > float(threshold)

    if not np.any(mask):
        raise ValueError("Mask is empty after thresholding. Adjust threshold/blur_sigma.")

    verts_vox, faces, _, _ = measure.marching_cubes(mask.astype(np.float32), level=0.5)
    verts_world = nib.affines.apply_affine(img.affine, verts_vox)

    faces_pv = np.hstack([
        np.full((faces.shape[0], 1), 3, dtype=np.int64),
        faces.astype(np.int64)
    ]).ravel()
    mesh = pv.PolyData(verts_world.astype(np.float32), faces_pv)

    if smooth_i and smooth_i > 0:
        mesh = mesh.smooth(n_iter=int(smooth_i), relaxation_factor=float(smooth_f))

    if mesh.n_points == 0:
        raise ValueError("Extracted mesh has no vertices. Check input mask and parameters.")

    # fill topological holes in the extracted meshes
    try:
        mesh = mesh.fill_holes(1000)
    except Exception as e:
        warnings.warn(f"Mesh hole filling failed: {e}. Continuing with unfilled meshes.")

    return mesh

def map_values_to_surface(data, target_labels, lut_ids, dense_lut_names):
    """maps data to vertices."""
    # filter valid regions
    valid_ids_list = []
    valid_names_list = []
    
    for rid in lut_ids:
        if rid < len(dense_lut_names):
            valid_ids_list.append(rid)
            valid_names_list.append(dense_lut_names[rid])
    
    valid_ids = np.array(valid_ids_list)
    n_regions = len(valid_ids)

    # atlas visualization without data
    if data is None:
        return target_labels

    # data mapping
    max_id = max(target_labels.max(), lut_ids.max())
    lookup_table = np.full(max_id + 1, np.nan)
    source_values = np.full(n_regions, np.nan)

    if isinstance(data, dict):
        for i, name in enumerate(valid_names_list):
            if name in data:
                source_values[i] = data[name]            
    elif isinstance(data, (np.ndarray, list, tuple)):
        # map by order
        if len(data) != n_regions:
            raise ValueError(
                f"Data length mismatch! The atlas LUT defines {n_regions} regions, "
                f"but input data has {len(data)}.\n"
                f"Expected order starts with: {valid_names_list[0:3]}...\n"
                f"Solution: Use a dictionary for partial data, or check `yabplot.get_atlas_regions`."
            )
        source_values = np.array(data)
    else:
        raise ValueError("Data must be dict, list, or numpy array.")

    lookup_table[valid_ids] = source_values
    return lookup_table[target_labels]

def get_adj(faces, n_v):
    """build adjacency matrix from faces."""
    faces = np.asarray(faces)
    row = faces[:, [0, 1, 2, 0, 1, 2]].ravel()
    col = faces[:, [1, 2, 0, 2, 0, 1]].ravel()
    adj = sp.csc_matrix((np.ones(len(row), dtype=int), (row, col)), shape=(n_v, n_v))
    adj.data = np.ones_like(adj.data)
    return adj

def get_smooth_mask(faces, data, iterations=4):
    """blur binary mask for guide of geometric slicing."""
    n_v = len(data)
    mask = data.astype(np.float64)
    adj = get_adj(faces, n_v)
    deg = np.array(adj.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0 
    for _ in range(iterations):
        mask = (mask + (adj.dot(mask) / deg)) / 2.0
    return mask

def apply_internal_blur(faces, data, iterations=1, weight=0.2):
    """blur data only on borders where different regions touch."""
    data_out = np.copy(data)
    n_v = len(data)
    adj = get_adj(faces, n_v)
    rows, cols = adj.nonzero()
    valid = ~np.isnan(data_out)
    diff = valid[rows] & valid[cols] & ~np.isclose(data_out[rows], data_out[cols], atol=1e-5)
    b_verts = np.unique(rows[diff])
    
    if len(b_verts) == 0: return data_out

    for _ in range(iterations):
        temp = np.nan_to_num(data_out, nan=0.0)
        v_counts = adj.dot(valid.astype(float))
        v_counts[v_counts == 0] = 1.0
        n_mean = adj.dot(temp) / v_counts
        data_out[b_verts] = (1 - weight) * data_out[b_verts] + weight * n_mean[b_verts]
    return data_out

def apply_dilation(faces, data, iterations=4):
    """push values into NaN space to keep geometric cut pure."""
    data_out = np.copy(data)
    n_v = len(data)
    adj = get_adj(faces, n_v)
    for _ in range(iterations):
        nan_m = np.isnan(data_out)
        temp = np.nan_to_num(data_out, nan=0.0)
        v_counts = adj.dot((~nan_m).astype(float))
        s_neighbors = adj.dot(temp)
        u_mask = nan_m & (v_counts > 0)
        data_out[u_mask] = s_neighbors[u_mask] / v_counts[u_mask]
    return data_out


def get_smooth_masks_vectorized(faces, n_v, r_masks, iterations=4):
    """blur one mask per region (a column each) along the mesh. a scipy sparse r_masks stays
    sparse, which keeps atlases with many regions small; the values are the same either way."""
    adj = get_adj(faces, n_v)
    deg = np.array(adj.sum(axis=1)).flatten()
    deg[deg == 0] = 1.0
    if sp.issparse(r_masks):
        mask = sp.csr_matrix(r_masks, dtype=np.float64)
        for _ in range(iterations):
            near = (adj @ mask).tocsr()
            near.data /= deg[np.repeat(np.arange(n_v), np.diff(near.indptr))]
            mask = ((mask + near) / 2.0).tocsr()
        return mask
    mask = r_masks.astype(np.float64)
    for _ in range(iterations):
        mask = (mask + (adj.dot(mask) / deg[:, None])) / 2.0
    return mask

def _row_argmax(m):
    """column of the largest value in each row of a sparse matrix, the first one when several are
    as large (as np.argmax). every row needs a value above 0."""
    m = m.tocsr()
    starts = m.indptr[:-1]
    top = np.maximum.reduceat(m.data, starts)
    rows = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    return np.minimum.reduceat(np.where(m.data == top[rows], m.indices, m.shape[1]), starts)

def _subdivide(v, f):
    """the mesh with each triangle split in 16 (two rounds of linear subdivision), and for each
    round a sparse matrix that gives the values of its points from the points before. the values
    are the same as vtk's, which puts each new point in the middle of an edge."""
    mesh = make_cortical_mesh(v, f, np.zeros(len(v)))
    steps = []
    for _ in range(2):
        # a new point gets (i + j) / 2 and (i² + j²) / 2 of the ends i, j of its edge, which
        # give i and j back. a point that was there before keeps its own i
        n = mesh.n_points
        i = np.arange(n, dtype=np.float64)
        mesh.point_data['_i'], mesh.point_data['_ii'] = i, i * i
        mesh = mesh.subdivide(1, subfilter='linear')
        s, ss = 2 * mesh['_i'], 2 * mesh['_ii']
        d = np.sqrt(np.maximum(2 * ss - s * s, 0))
        ends = np.rint(np.column_stack([(s - d) / 2, (s + d) / 2])).astype(np.int64)
        rows = np.repeat(np.arange(mesh.n_points), 2)
        steps.append(sp.csr_matrix((np.full(len(rows), 0.5), (rows, ends.ravel())),
                                   shape=(mesh.n_points, n)))
        del mesh.point_data['_i'], mesh.point_data['_ii']
    return mesh, steps

def get_puzzle_pieces(v, f, raw_vals):
    """
    Creates sharp boundaries without gaps by calculating smooth probability fields
    and interpolating them onto a highly subdivided continuous mesh.
    """
    valid_mask = ~np.isnan(raw_vals)
    u_vals = np.unique(raw_vals[valid_mask])

    # if no data, skip
    if len(u_vals) == 0:
        master = make_cortical_mesh(v, f, np.full(len(v), np.nan))
        return pv.PolyData(), [master]

    n_v = len(v)
    n_k = len(u_vals)

    # one mask per value (column 0 is the medial wall), sparse: a vertex is in few of them
    classes = np.zeros(n_v, dtype=np.int64)
    classes[valid_mask] = np.searchsorted(u_vals, raw_vals[valid_mask]) + 1
    r_masks = sp.csr_matrix((np.ones(n_v), (np.arange(n_v), classes)), shape=(n_v, n_k + 1))
    s_masks = get_smooth_masks_vectorized(f, n_v, r_masks, iterations=4)

    # subdivide to increase resolution (2 levels = 16x faces), and the masks with it
    sub, (step1, step2) = _subdivide(v, f)

    # assign labels to high-res vertices
    best_class = _row_argmax(step2 @ (step1 @ s_masks))
    new_data = np.full(sub.n_points, np.nan)
    valid_idx = best_class > 0

    # map the argmax indices back to their original scalar values
    new_data[valid_idx] = u_vals[best_class[valid_idx] - 1]
    sub['Data'] = new_data

    base_p = pv.PolyData()
    pieces = [sub]

    return base_p, pieces


def get_region_boundaries(vertices, faces, labels, values=None, include_nan=True,
                           region_ids=None):
    """Trace the borders between adjacent regions as a PyVista line mesh.

    The borders are traced through the faces rather than along the mesh edges:
    the labels are turned into smooth per-region fields (the same ones that
    ``proc_vertices='sharp'`` colors the surface with) and a border is placed
    where the fields of two neighboring regions are equal. This gives smooth
    lines that sit on the color borders of the rendered surface.

    Parameters
    ----------
    vertices : numpy.ndarray
        (N, 3) float array of vertex coordinates.
    faces : numpy.ndarray
        (M, 3) int array of triangle face indices.
    labels : numpy.ndarray
        (N,) integer label array (one ID per vertex).
    values : numpy.ndarray, optional
        (N,) float array of mapped data values (may contain NaN). Only used
        together with ``include_nan=False``.
    include_nan : bool, optional
        If False and ``values`` is provided, skip the borders between two
        regions without data — i.e. draw outlines around regions that have
        data (including their border with NaN regions) only. Default True.
    region_ids : set or array-like of int, optional
        If provided, only the borders of these label IDs are included. Draws
        the full outline of each selected region (including its border with
        unselected regions).

    Returns
    -------
    pyvista.PolyData or None
        Line mesh of the borders, or None if no borders exist.
    """
    n_v = len(vertices)
    u_labs, inv = np.unique(labels, return_inverse=True)
    if len(u_labs) < 2:
        return None

    # smooth per-region fields, the same ones 'sharp' takes its colors from
    masks = sp.csr_matrix((np.ones(n_v), (np.arange(n_v), inv)), shape=(n_v, len(u_labs)))
    masks = get_smooth_masks_vectorized(faces, n_v, masks, iterations=4)
    region = _row_argmax(masks)

    # unique mesh edges and, for each face, the ids of its three edges
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    keys, face_edges = np.unique(edges[:, 0].astype(np.int64) * n_v + edges[:, 1], return_inverse=True)
    face_edges = face_edges.reshape(3, -1).T
    v0, v1 = keys // n_v, keys % n_v

    # a border crosses every edge whose two ends lie in different regions,
    # at the point where the fields of those two regions are equal
    crossed = region[v0] != region[v1]
    v0, v1 = v0[crossed], v1[crossed]
    r0, r1 = region[v0], region[v1]
    d0 = np.asarray(masks[v0, r0] - masks[v0, r1]).ravel()
    d1 = np.asarray(masks[v1, r1] - masks[v1, r0]).ravel()
    t = np.divide(d0, d0 + d1, out=np.full(len(d0), 0.5), where=(d0 + d1) > 0)
    t = np.clip(t, 0.01, 0.99)  # stay off the vertices so no segment collapses
    points = vertices[v0] + t[:, None] * (vertices[v1] - vertices[v0])
    pairs = np.column_stack([u_labs[r0], u_labs[r1]])

    point_id = np.full(len(keys), -1)
    point_id[crossed] = np.arange(len(points))
    face_points = point_id[face_edges]
    n_crossed = (face_points >= 0).sum(axis=1)

    # two crossed edges: the border runs straight through the face
    two = np.sort(face_points[n_crossed == 2], axis=1)[:, 1:]
    # three crossed edges: three regions meet inside the face
    three = face_points[n_crossed == 3]
    center_id = len(points) + np.arange(len(three))
    points = np.vstack([points, points[three].mean(axis=1)])
    segments = np.vstack([two] + [np.column_stack([three[:, k], center_id]) for k in range(3)])
    seg_pairs = np.vstack([pairs[two[:, 0]]] + [pairs[three[:, k]] for k in range(3)])

    # optionally restrict to the borders of the requested region IDs
    keep = np.ones(len(segments), dtype=bool)
    if region_ids is not None:
        keep &= np.isin(seg_pairs, list(region_ids)).any(axis=1)

    # optionally skip the borders between two regions without data
    if not include_nan and values is not None:
        has_data = np.unique(labels[~np.isnan(values)])
        keep &= np.isin(seg_pairs, has_data).any(axis=1)

    segments = segments[keep]
    if len(segments) == 0:
        return None

    # drop the points that are not used anymore
    used, segments = np.unique(segments, return_inverse=True)
    segments = segments.reshape(-1, 2)
    lines = np.column_stack([np.full(len(segments), 2), segments]).ravel()

    return pv.PolyData(points[used], lines=lines)


def make_outline_mesh(mesh, line_width):
    """copy of a closed mesh grown by line_width (mm). with its front side hidden, only an outline is left to see."""
    v, f = extract_polydata(mesh.triangulate())
    # a negative volume means that the faces point inwards
    if (v[f[:, 0]] * np.cross(v[f[:, 1]], v[f[:, 2]])).sum() < 0:
        f = f[:, ::-1]
    surface = make_cortical_mesh(v, f, np.zeros(len(v)))
    surface = surface.compute_normals(split_vertices=False, consistent_normals=False)
    grown = v + line_width * surface.point_data['Normals']

    # leave out the faces that turn over in sharp creases, they would show up as black specks
    edges = grown[f[:, 1:]] - grown[f[:, :1]]
    keep = (np.cross(edges[:, 0], edges[:, 1]) * surface.cell_data['Normals']).sum(axis=1) > 0
    return make_cortical_mesh(grown, f[keep], np.zeros(len(v)))


# contacts of the last region sets (a few seconds for a large atlas)
_CONTACT_CACHE = OrderedDict()
_CONTACT_CACHE_LIMIT = 16


def find_region_contacts(meshes, contact=0.1, min_length=4.0):
    """
    where region meshes touch, for drawing outlines. regions sharing wall faces form a structure
    with one outer surface; separate structures get a line where they come within `contact` mm.

    returns a dict with 'surfaces' (per structure), 'neighbours' (nearby structures merged, or None),
    'distances' (per point, to the nearest other structure, inf beyond ~3 mm) and 'lines' (or None).
    """
    key = tuple(id(m) for m in meshes) + (contact, min_length)
    if key in _CONTACT_CACHE:
        _CONTACT_CACHE.move_to_end(key)
        return _CONTACT_CACHE[key][1]

    meshes_tri = [m if m.is_all_triangles else m.triangulate() for m in meshes]
    faces = [m.faces.reshape(-1, 4)[:, 1:] for m in meshes_tri]

    # wall faces: another region has a face with the same centre
    centres = [np.asarray(m.cell_centers().points) for m in meshes_tri]
    owner = np.repeat(np.arange(len(meshes)), [len(c) for c in centres])
    all_centres = np.vstack(centres)
    gap, nearest = cKDTree(all_centres).query(all_centres, k=2)
    other = np.where(owner[nearest[:, 0]] != owner, nearest[:, 0], nearest[:, 1])
    shared = (owner[other] != owner) & (np.linalg.norm(all_centres[other] - all_centres, axis=1) < 1e-4)
    walls = np.split(shared, np.cumsum([len(c) for c in centres])[:-1])
    pairs = set(zip(owner[shared].tolist(), owner[other[shared]].tolist()))

    # structures: regions joined by walls
    n = len(meshes)
    rows, cols = (np.array(x, dtype=int) for x in zip(*pairs)) if pairs else (np.array([], int), np.array([], int))
    _, label = connected_components(sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)),
                                    directed=False)
    surfaces = []
    for s in np.unique(label):
        pieces = []
        for i in np.flatnonzero(label == s):
            keep = faces[i][~walls[i]]
            if len(keep):
                pieces.append(pv.PolyData(np.asarray(meshes_tri[i].points), np.c_[np.full(len(keep), 3), keep].ravel()))
        if not pieces:
            continue
        outer = pv.merge(pieces).clean(tolerance=1e-5, absolute=True) if len(pieces) > 1 else pieces[0].clean()
        outer = pv.PolyData(np.array(outer.points), outer.faces)
        surfaces.append(_orient_outward(outer))

    # borders inside a structure: edges between a wall face and an outer face
    segments = []
    for m, f, w in zip(meshes_tri, faces, walls):
        if not w.any() or w.all():
            continue
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        is_wall = np.tile(w, 3)
        order = np.lexsort((is_wall, edges[:, 1], edges[:, 0]))
        edges, is_wall = edges[order], is_wall[order]
        mixed = (edges[1:] == edges[:-1]).all(axis=1) & (is_wall[1:] != is_wall[:-1])
        segments.append(np.asarray(m.points)[edges[1:][mixed]])
    lines = []
    if segments:
        # each border is in both regions' meshes: keep it once
        seg = np.vstack(segments)
        points, index = np.unique(np.round(seg.reshape(-1, 3), 5), axis=0, return_inverse=True)
        index = np.unique(np.sort(index.reshape(-1, 2), axis=1), axis=0)
        lines.append(pv.PolyData(points, lines=np.c_[np.full(len(index), 2), index].ravel()))

    # between structures: distances near each neighbour, and a line where they touch
    bounds = [np.array(s.bounds) for s in surfaces]
    neighbours, distances, functions, trees = [], [], {}, {}
    for i, surface in enumerate(surfaces):
        points = np.asarray(surface.points)
        nearest = np.full(len(points), np.inf)
        nearest_later = np.full(len(points), np.inf)
        near = []
        for j, b in enumerate(bounds):
            if j == i:
                continue
            close = np.flatnonzero(np.all((points >= b[::2] - 3) & (points <= b[1::2] + 3), axis=1))
            if len(close) == 0:
                continue
            # points with a vertex of the other within 3 mm (+1 for the edge length)
            if j not in trees:
                trees[j] = cKDTree(np.asarray(surfaces[j].points))
            close = close[np.isfinite(trees[j].query(points[close], distance_upper_bound=4)[0])]
            if len(close) == 0:
                continue
            near.append(surfaces[j])
            if j not in functions:
                functions[j] = vtkImplicitPolyDataDistance()
                functions[j].SetInput(surfaces[j])
            values = vtkDoubleArray()
            functions[j].FunctionValue(numpy_to_vtk(points[close], deep=True), values)
            d = vtk_to_numpy(values)
            nearest[close] = np.minimum(nearest[close], d)
            if j > i:
                nearest_later[close] = np.minimum(nearest_later[close], d)
        neighbours.append(pv.merge(near) if near else None)
        distances.append(nearest)
        if not np.isfinite(nearest_later).any():
            continue
        probe = pv.PolyData(points, surface.faces)
        probe['Distance'] = np.minimum(nearest_later, 1e3)
        found = probe.contour([contact], scalars='Distance')
        if found.n_cells == 0:
            continue
        found = found.connectivity()
        sizes = found.compute_cell_sizes(length=True, area=False, volume=False)['Length']
        region = found.cell_data['RegionId']
        long_enough = np.isin(region, [r for r in np.unique(region) if sizes[region == r].sum() >= min_length])
        if long_enough.any():
            segments = found.lines.reshape(-1, 3)[long_enough]
            lines.append(pv.PolyData(np.asarray(found.points), lines=segments.ravel()).clean())

    result = {'surfaces': surfaces, 'neighbours': neighbours, 'distances': distances,
              'lines': pv.merge(lines).clean() if lines else None}
    _CONTACT_CACHE[key] = (meshes, result)  # keep the meshes so their ids stay unique
    if len(_CONTACT_CACHE) > _CONTACT_CACHE_LIMIT:
        _CONTACT_CACHE.popitem(last=False)
    return result


def make_structure_outline(contacts, index, line_width):
    """outline mesh of structure `index` of `find_region_contacts`, without the faces inside a neighbour."""
    shell = make_outline_mesh(contacts['surfaces'][index], line_width)
    # only points closer than line_width to a neighbour can end up inside it
    candidate = np.flatnonzero(contacts['distances'][index] <= line_width)
    if len(candidate) == 0:
        return shell

    # the distance function is slow to set up, keep it with the contacts
    functions = contacts.setdefault('functions', {})
    if index not in functions:
        function = vtkImplicitPolyDataDistance()
        function.SetInput(contacts['neighbours'][index])
        functions[index] = function
    values = vtkDoubleArray()
    functions[index].FunctionValue(numpy_to_vtk(np.asarray(shell.points)[candidate], deep=True), values)
    inside = np.zeros(shell.n_points, dtype=bool)
    inside[candidate] = vtk_to_numpy(values) <= 0

    f = shell.faces.reshape(-1, 4)[:, 1:]
    keep = ~inside[f].any(axis=1)
    return pv.PolyData(np.asarray(shell.points), np.c_[np.full(keep.sum(), 3), f[keep]].ravel())


def _flipped_faces(faces):
    """mask of the faces wound against most of the faces they connect to over edges with two faces."""
    n = len(faces)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    face_id = np.tile(np.arange(n), 3)
    _, inv, count = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    order = np.argsort(inv, kind='stable')
    first = np.searchsorted(inv[order], np.flatnonzero(count == 2))
    a, b = order[first], order[first + 1]
    # two faces agree if they run their shared edge in opposite directions
    agree = edges[a, 0] == edges[b, 1]
    # every face as it is (i) and flipped (i + n): agreeing faces link like with like, the others crosswise
    fa, fb = face_id[a], face_id[b]
    rows = np.r_[fa, fa + n]
    cols = np.r_[np.where(agree, fb, fb + n), np.where(agree, fb + n, fb)]
    graph = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(2 * n, 2 * n))
    label = connected_components(graph, directed=False)[1]
    # keep the winding that most faces of a part have
    votes = np.bincount(label[:n], minlength=2 * n)
    return votes[label[:n]] < votes[label[n:]]


def _orient_outward(mesh):
    """closed mesh with consistent faces and outward point normals (vtk's auto-orient can turn it inside out)."""
    mesh = mesh.compute_normals(consistent_normals=True, auto_orient_normals=False, split_vertices=False)
    points, faces = np.array(mesh.points), mesh.faces.reshape(-1, 4)[:, 1:]
    # vtk can leave patches flipped next to edges with more than two faces
    flip = _flipped_faces(faces)
    if flip.any():
        faces = faces.copy()
        faces[flip] = faces[flip][:, ::-1]
        mesh = pv.PolyData(points, faces=np.column_stack([np.full(len(faces), 3), faces]).ravel())
        mesh = mesh.compute_normals(consistent_normals=False, split_vertices=False)
    signed = np.einsum('ij,ij->i', points[faces[:, 0]], np.cross(points[faces[:, 1]], points[faces[:, 2]]))
    if signed.sum() < 0:
        mesh = pv.PolyData(points, faces=np.column_stack([np.full(len(faces), 3), faces[:, ::-1]]).ravel())
        mesh = mesh.compute_normals(consistent_normals=False, split_vertices=False)
    return mesh


def lines_from_streamlines(streamlines):
    if len(streamlines) == 0: return np.array([]), np.array([]), np.array([])
    
    points = np.vstack(streamlines)
    n_points = [len(s) for s in streamlines]
    offsets = np.insert(np.cumsum(n_points), 0, 0)[:-1]
    
    cells = []
    for length, offset in zip(n_points, offsets):
        cells.append(np.hstack([[length], np.arange(offset, offset + length)]))
    lines = np.hstack(cells)
    
    # calculate tangents
    tangents = []
    for s in streamlines:
        if len(s) < 2: 
            tangents.append(np.array([[0,0,0]]))
            continue
        vecs = np.diff(s, axis=0)
        vecs = np.vstack([vecs, vecs[-1:]])
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        tangents.append(vecs / norms)
        
    return points, lines, np.vstack(tangents)
