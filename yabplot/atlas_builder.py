import os
import glob
import numpy as np
import nibabel as nib
import scipy.sparse as sp
import pyvista as pv
from skimage import measure
from scipy import ndimage
from .utils import restore_volume
from .wrappers import run_wb_import, run_wb_projection
from .data import get_surface_paths
from .mesh import _orient_outward
from .plotting import plot_cortical, plot_subcortical

### CORTICAL

def _to_int_labels(arr):
    """helper to round then cast label/mask data to integer region IDs."""
    return np.asarray(arr).round().astype(int).flatten()

def _build_adjacency(surf_path, n_vert=32492):
    """internal helper to build surface adjacency matrix."""
    surf = nib.load(surf_path)
    faces = surf.darrays[1].data.astype(int)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    row, col = np.concatenate([edges[:, 0], edges[:, 1]]), np.concatenate([edges[:, 1], edges[:, 0]])
    return sp.coo_matrix((np.ones(len(row), dtype=int), (row, col)), shape=(n_vert, n_vert)).tocsr()

def build_cortical_atlas(nii_path, wb_txt_path, out_dir, include_list=None, exclude_list=None, atlasname='atlas'):
    """
    builds a custom yabplot cortical atlas from a volumetric NIfTI file.

    projects a volumetric NIfTI atlas to standard fsLR32k surfaces using connectome workbench, 
    cleans the medial wall, and applies majority-vote boundary smoothing to remove voxel artifacts.

    parameters
    ----------
    nii_path : str
        absolute path to the 3D NIfTI volume of the atlas.
    wb_txt_path : str
        absolute path to the text file formatted specifically for connectome workbench.
    out_dir : str
        directory where the final .csv map and .txt LUT will be saved.
    include_list : list of str, optional
        keywords of regions to strictly include. all other regions are ignored.
    exclude_list : list of str, optional
        keywords of regions to strictly exclude. all other regions are kept.
    atlasname : str, optional
        prefix name for the output files. default is 'atlas'.

    raises
    ------
    ValueError
        if both include_list and exclude_list are provided.
    """
    if include_list and exclude_list:
        raise ValueError("please provide either 'include_list' or 'exclude_list', not both.")

    os.makedirs(out_dir, exist_ok=True)
    
    # define intermediate and output paths
    labeled_nii = os.path.join(out_dir, 'temp_labeled.nii.gz')
    lh_gii = os.path.join(out_dir, 'lh_temp.label.gii')
    rh_gii = os.path.join(out_dir, 'rh_temp.label.gii')
    out_csv = os.path.join(out_dir, f'{atlasname}.csv')
    out_lut = os.path.join(out_dir, f'{atlasname}.txt')

    # fetch standard fsLR32k surfaces and masks via yabplot data system
    print("fetching standard surfaces...")
    lh_mid, rh_mid = get_surface_paths('midthickness', 'bmesh')
    lh_white, rh_white = get_surface_paths('white', 'bmesh')
    lh_pial, rh_pial = get_surface_paths('pial', 'bmesh')
    lh_mask_path, rh_mask_path = get_surface_paths('nomedialwall', 'label')

    # run wb_command wrappers
    print("running volume-to-surface projection...")
    run_wb_import(nii_path, wb_txt_path, labeled_nii)
    run_wb_projection(labeled_nii, lh_mid, lh_gii, lh_white, lh_pial)
    run_wb_projection(labeled_nii, rh_mid, rh_gii, rh_white, rh_pial)

    # extract LUT and apply include/exclude filtering
    labels_dict = nib.load(lh_gii).labeltable.get_labels_as_dict()
    valid_ids = []
    lut_dict = {} 
    
    for rid, name in labels_dict.items():
        if rid == 0 or name == '???': continue 
        
        # filter logic
        if include_list:
            if not any(inc in name for inc in include_list):
                continue
        elif exclude_list:
            if any(exc in name for exc in exclude_list):
                continue
            
        clean_name = name.replace(' ', '_').replace('/', '-')
        np.random.seed(rid)
        r, g, b = np.random.randint(50, 255, 3) 
        
        # store the string in the dictionary instead of writing to a file yet
        lut_dict[rid] = f"{rid}  {clean_name}  {r}  {g}  {b}  0"
        valid_ids.append(rid)
        
    print(f"found {len(valid_ids)} initial cortical regions. mapping and cleaning...")

    # merge LH and RH, then apply masks
    data = np.concatenate([
        _to_int_labels(nib.load(lh_gii).darrays[0].data),
        _to_int_labels(nib.load(rh_gii).darrays[0].data)
    ])

    mask = np.concatenate([
        _to_int_labels(nib.load(lh_mask_path).darrays[0].data) != 0,
        _to_int_labels(nib.load(rh_mask_path).darrays[0].data) != 0
    ])

    data[~mask] = 0
    data[~np.isin(data, valid_ids)] = 0

    # build adjacency and run hole-filling
    print("building surface adjacency and filling holes...")
    adj = sp.block_diag((_build_adjacency(lh_mid), _build_adjacency(rh_mid))).tocsr()
    adj.setdiag(1) 
    n_vert = len(data)

    for _ in range(20): 
        holes = (data == 0) & mask
        if not np.any(holes): break
        
        unique, inv = np.unique(data, return_inverse=True)
        one_hot = sp.coo_matrix((np.ones(n_vert), (np.arange(n_vert), inv)), shape=(n_vert, len(unique))).tocsr()
        votes = (adj @ one_hot).toarray()
        
        zero_idx = np.where(unique == 0)[0][0]
        votes[:, zero_idx] = 0 
        
        winner = np.argmax(votes, axis=1)
        fill_vals = unique[winner]
        data[holes] = fill_vals[holes]

    # smooth final boundaries
    print("smoothing boundaries...")
    for _ in range(10): 
        unique, inv = np.unique(data, return_inverse=True)
        one_hot = sp.coo_matrix((np.ones(n_vert), (np.arange(n_vert), inv)), shape=(n_vert, len(unique))).tocsr()
        winner = np.argmax((adj @ one_hot).toarray(), axis=1)
        data = unique[winner]
        data[~mask] = 0

    # save the final vertex map
    np.savetxt(out_csv, data, fmt='%i')
    
    # find out which regions actually survived the smoothing/masking
    surviving_ids = np.unique(data)
    
    # filter the LUT lines to only include survivors
    final_lines = []
    dropped_count = 0
    
    for rid, line_str in lut_dict.items():
        if rid in surviving_ids:
            final_lines.append(line_str)
        else:
            region_name = line_str.split()[1]
            print(f"[WARNING] {region_name} (id {rid}) lost during smoothing/masking. dropping from lut.")
            dropped_count += 1
            
    # write the perfectly clean file
    with open(out_lut, 'w') as f:
        f.write("\n".join(final_lines))

    print(f"final polished atlas saved to: {out_dir}")
    print(f"saved {len(final_lines)} regions ({dropped_count} empty regions dropped).")
    
    # cleanup intermediate Workbench files to save space
    for temp_file in [labeled_nii, lh_gii, rh_gii]:
        if os.path.exists(temp_file):
            os.remove(temp_file)

def qc_custom_cortical_atlas(atlas_dir, atlasname='atlas'):
    """
    generates a quality control report for a custom cortical atlas.
    
    reads the generated vertex map and lookup table, counts the vertices for each region, 
    saves a summary text file, and generates individual static plots for every region 
    to help identify mapping dropouts or anatomical bleed.

    parameters
    ----------
    atlas_dir : str
        absolute path to the custom atlas directory containing the .csv and .txt files.
    atlasname : str, optional
        prefix name of the files to check. default is 'atlas'.
    """
    
    csv_path = os.path.join(atlas_dir, f"{atlasname}.csv")
    lut_path = os.path.join(atlas_dir, f"{atlasname}.txt")
    qc_dir = os.path.join(atlas_dir, "qc_report")
    
    os.makedirs(qc_dir, exist_ok=True)
    
    # load the mapped data and the lookup table
    labels = np.loadtxt(csv_path).astype(int)
    
    regions = {}
    with open(lut_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                regions[int(parts[0])] = parts[1]
                
    print(f"starting qc for {len(regions)} regions...\n")
    
    report_path = os.path.join(qc_dir, "_vertex_counts.txt")
    
    with open(report_path, 'w') as f_out:
        f_out.write("region_name\tid\tvertex_count\n")
        f_out.write("-" * 40 + "\n")
        
        for rid, name in regions.items():
            count = np.sum(labels == rid)
            f_out.write(f"{name}\t{rid}\t{count}\n")
            
            print(f"[{name}] id: {rid} | vertices: {count}")
            
            if count == 0:
                print(f"[WARNING] {name} is empty! skipping plot.")
                continue
            
            plot_file = os.path.join(qc_dir, f"{rid:03d}_{name}.png")
            
            try:
                ax = plot_cortical(
                    data={name: 1},
                    custom_atlas_path=atlas_dir,
                    cmap='binary', vminmax=[0, 1],
                    export_path=plot_file
                )
            except Exception as e:
                print(f"  -> failed to plot {name}: {e}")
                
    print(f"\nqc complete! check the '{qc_dir}' folder for the report and images.")


### SUBCORTICAL

def _local_thickness(inside):
    """
    half-thickness (voxels) at each point of a region: the radius of the largest ball that
    fits inside the region and holds the point. 0 outside the region.
    """
    depth = ndimage.distance_transform_edt(inside)
    thickness = np.zeros(inside.shape)
    for r in range(1, int(depth.max()) + 1):
        thickness[(ndimage.distance_transform_edt(depth < r) <= r) & inside] = r
    return thickness


def _region_mesh(mask, affine, blur=1.0, smooth_i=30, smooth_f=0.5):
    """
    surface mesh of one region of a label volume, with the region's volume.

    the mask is blurred and the surface is drawn at the level that keeps the
    region's voxel volume, so the mesh is smooth without shrinking. this also
    joins voxels that touch only at an edge or a corner, which marching cubes on
    the plain mask would split into separate dots. laplacian smoothing then
    removes the facets left by marching cubes, and the volume is restored.

    a blur wider than 1 voxel is used only where the region is thick: a wide blur
    shortens thin tails and ends, so parts up to 1.5 voxels in half-thickness keep a
    blur of 1, parts from 3 voxels get the full blur, and the surface moves smoothly
    between the two in between. thin parts that reach away from the thick body (tails)
    keep at least their 1-voxel surface, also where they join the body.
    """
    pad = 2 + int(np.ceil(4 * blur))
    idx = np.argwhere(mask)
    start = idx.min(0)
    sub = mask[tuple(slice(a, b + 1) for a, b in zip(start, idx.max(0)))]
    field = np.pad(sub.astype(float), pad)
    volume = mask.sum() * abs(np.linalg.det(affine[:3, :3]))

    def surface(field, level):
        # 'lorensen' gives closed meshes, the default 'lewiner' can leave pinholes
        verts, faces, _, _ = measure.marching_cubes(field, level=level, method='lorensen')
        verts_mni = nib.affines.apply_affine(affine, verts + start - pad)
        return pv.PolyData(verts_mni, np.column_stack((np.full(len(faces), 3), faces)).flatten())

    def volume_level(field):
        # the level whose surface has the region's volume (lower level, larger surface)
        low, high = 1e-3, field.max() * 0.999
        for _ in range(12):
            level = (low + high) / 2
            if abs(surface(field, level).volume) > volume:
                low = level
            else:
                high = level
        return (low + high) / 2

    if blur > 1:
        inside = field > 0
        thickness = _local_thickness(inside)
        # weight of the wide blur, by half-thickness (1.5 to 3 voxels), carried a little
        # outside the region and softened, so bumps next to a thick body count as thick
        spread = ndimage.gaussian_filter(ndimage.grey_dilation(thickness, size=5), 1.0)
        weight = np.clip((ndimage.gaussian_filter(spread, 1.5) - 1.5) / 1.5, 0, 1)
        # both blurred fields scaled so their surfaces sit at 1, then mixed
        fine, wide = ndimage.gaussian_filter(field, 1.0), ndimage.gaussian_filter(field, blur)
        fine, wide = fine / volume_level(fine), wide / volume_level(wide)
        field = (1 - weight) * fine + weight * wide
        # tails: thin parts still thin further than 2 blur widths from the thick body. they
        # keep at least their 1-voxel surface, also at the neck, which the wide blur near
        # the body would pinch off. thin rims right next to the body are not tails
        thick = thickness >= 3
        if thick.any():
            away = ndimage.distance_transform_edt(~thick)
            pieces = ndimage.label(inside & ~thick & (away > 1.5), np.ones((3, 3, 3)))[0]
            tails = np.isin(pieces, np.unique(pieces[away > 2 * blur])) & (pieces > 0)
            if tails.any():
                reach = ndimage.binary_dilation(tails, iterations=int(np.ceil(2 * blur)))
                keep = ndimage.gaussian_filter(reach.astype(float), 1.0)
                field = field + keep * np.maximum(fine - field, 0)
        mesh = surface(field, volume_level(field))
        # the mix can leave specks off thin parts: extra pieces under 1% of the region go
        n_parts = ndimage.label(sub, np.ones((3, 3, 3)))[1]
        bodies = list(mesh.split_bodies().as_polydata_blocks())
        if len(bodies) > n_parts:
            bodies.sort(key=lambda b: -abs(b.volume))
            total = sum(abs(b.volume) for b in bodies)
            mesh = pv.merge([b for i, b in enumerate(bodies)
                             if i < n_parts or abs(b.volume) >= 0.01 * total]).clean()
    elif blur > 0:
        field = ndimage.gaussian_filter(field, blur)
        mesh = surface(field, volume_level(field))
    else:
        mesh = surface(field, 0.5)

    # very thin regions collapse when smoothed: smooth them less
    n_iter = smooth_i
    while n_iter >= 1:
        smoothed = mesh.smooth(n_iter=n_iter, relaxation_factor=smooth_f)
        if abs(smoothed.volume) > 0.5 * volume:
            mesh = smoothed
            break
        n_iter //= 2
    return restore_volume(mesh, volume)



def _taubin(points, neighbours, move, n_iter, lam=0.5, mu=-0.53):
    """taubin smoothing (no shrinking) of the points `move`, over the neighbour matrix."""
    degree = np.asarray(neighbours.sum(1)).ravel()
    degree[degree == 0] = 1
    weights = sp.diags(1 / degree) @ neighbours
    move = move[:, None]
    for _ in range(n_iter):
        for factor in (lam, mu):
            points = points + factor * move * (weights @ points - points)
    return points


def _smooth_network(points, faces, labels, n_iter):
    """
    smooths a surface network whose faces carry the two labels they separate.

    the curves where the label pair changes (the borders seen from outside, and the lines
    where three walls meet) are smoothed along themselves first, with their junctions fixed.
    then the rest is smoothed with the curves fixed. every region uses the same points, so
    the walls stay shared.
    """
    n = len(points)
    pair_id = np.unique(np.sort(labels, axis=1), axis=0, return_inverse=True)[1].ravel()
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    face_id = np.tile(np.arange(len(faces)), 3)
    key = edges[:, 0].astype(np.int64) * n + edges[:, 1]
    order = np.argsort(key, kind='stable')
    key, edges, face_id = key[order], edges[order], face_id[order]
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    unique_edges = edges[starts]

    def adjacency(e):
        return sp.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                             shape=(n, n)).tocsr()

    # an edge is on a curve if its faces do not all separate the same two labels
    on_curve = (np.minimum.reduceat(pair_id[face_id], starts) !=
                np.maximum.reduceat(pair_id[face_id], starts))
    curves = adjacency(unique_edges[on_curve])
    curve_degree = np.asarray(curves.sum(1)).ravel()
    points = _taubin(points, curves, curve_degree == 2, n_iter)
    surface = adjacency(unique_edges)
    surface.data[:] = 1
    return _taubin(points, surface, curve_degree == 0, n_iter)


def _group_meshes(data, affine, ids, step=0.5, sigma=1.5, smooth_i=100, blur=1.0, outline_smooth=(30, 0.5)):
    """
    {id: mesh} for regions that are parts of one structure, meshed together.

    the structure's outline is meshed first, like a single region, so it is as smooth as
    the other meshes. the space inside it, sampled on a fine grid (`step` mm), is then cut
    into the regions: each point goes to the region it is deepest in or nearest to, using
    distance maps blurred by `sigma` voxels, which are shifted until each region has its
    own volume. vtk's surface nets mesh all regions at once, so neighbours share their
    wall faces exactly, and the borders are smoothed along themselves. the outer surface
    is then put back on the outline, which the grid would leave in terraces on shallow slopes.
    outline_smooth is (smooth_i, smooth_f) for the outline, as for single regions.
    """
    from vtkmodules.util.numpy_support import numpy_to_vtk
    from vtkmodules.vtkCommonCore import VTK_INT
    from vtkmodules.vtkCommonDataModel import vtkImageData
    try:
        from vtkmodules.vtkFiltersCore import vtkSurfaceNets3D
    except ImportError:
        raise ImportError("meshing regions in groups needs vtk 9.3 or newer.")

    ids = list(ids)
    union = np.isin(data, ids)
    shape = _orient_outward(_region_mesh(union.astype(np.uint8), affine, blur, *outline_smooth))

    # fine grid around the structure, with the signed distance to its outline (mm, + inside)
    lo, hi = np.array(shape.bounds[::2]) - 2, np.array(shape.bounds[1::2]) + 2
    dims = np.ceil((hi - lo) / step).astype(int) + 1
    grid = pv.ImageData(dimensions=dims, spacing=(step,) * 3, origin=lo)
    inside = -np.asarray(grid.compute_implicit_distance(shape)['implicit_distance'])
    # move the outline so the inside has the structure's voxel volume (sampling it on the
    # grid and cutting it into regions each lose a little; +2.5% for the cut)
    target = 1.025 * union.sum() * abs(np.linalg.det(affine[:3, :3]))
    low, high = -2.0, 2.0
    for _ in range(20):
        mid = (low + high) / 2
        if ((inside + mid) > 0).sum() * step ** 3 > target:
            high = mid
        else:
            low = mid
    offset = (low + high) / 2
    inside = inside + offset

    # each region's signed distance (voxels, + inside), blurred, sampled at the grid points
    nz = np.argwhere(union)
    a, b = np.maximum(nz.min(0) - 6, 0), np.minimum(nz.max(0) + 7, data.shape)
    sub = data[a[0]:b[0], a[1]:b[1], a[2]:b[2]]
    voxels = nib.affines.apply_affine(np.linalg.inv(affine), np.asarray(grid.points)).T - a[:, None]
    territory = []
    for k in ids:
        mask = sub == k
        dist = ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)
        territory.append(ndimage.map_coordinates(ndimage.gaussian_filter(dist.astype(np.float32), sigma),
                                                 voxels, order=1, mode='nearest'))
    territory = np.stack(territory)

    # shift each region's map until its share of the inside matches its voxel volume, so
    # the blur smooths the borders without large regions taking over small ones
    if len(ids) > 1:
        counts = np.array([(sub == k).sum() for k in ids], float)
        target = counts / counts.sum() * (inside > 0).sum()
        values = territory[:, inside > 0]
        bias = np.zeros(len(ids))
        for _ in range(60):
            won = np.bincount((values + bias[:, None]).argmax(0), minlength=len(ids))
            bias += 0.3 * (np.log(target) - np.log(np.maximum(won, 0.5)))
        territory += bias[:, None]

    # one label grid, meshed at once
    labels = np.where(inside > 0, np.asarray(ids)[territory.argmax(0)], 0).astype(np.int32)
    image = vtkImageData()
    image.SetDimensions(*[int(x) for x in dims])
    image.SetSpacing(step, step, step)
    image.SetOrigin(*lo)
    image.GetPointData().SetScalars(numpy_to_vtk(labels, deep=True, array_type=VTK_INT))
    nets = vtkSurfaceNets3D()
    nets.SetInputData(image)
    nets.SetNumberOfLabels(len(ids))
    for i, k in enumerate(ids):
        nets.SetLabel(i, int(k))
    nets.SetBackgroundLabel(0)
    nets.SetOutputMeshTypeToTriangles()
    nets.SmoothingOn()
    nets.SetNumberOfIterations(40)
    nets.SetRelaxationFactor(0.5)
    if hasattr(nets, 'SetConstraintScale'):
        nets.SetConstraintScale(0.5)
    nets.Update()
    net = pv.wrap(nets.GetOutput())
    pairs = np.asarray(net.cell_data['BoundaryLabels'])
    if smooth_i:
        net = pv.PolyData(_smooth_network(np.asarray(net.points), net.faces.reshape(-1, 4)[:, 1:],
                                          pairs, smooth_i), faces=net.faces)

    # the outer surface back on the outline (moved by the volume offset). only short moves:
    # a far closest point lies across a crevice, on another part of the outline
    outer = np.unique(net.faces.reshape(-1, 4)[(pairs == 0).any(1)][:, 1:])
    points = np.asarray(net.points).copy()
    cells, closest = shape.find_closest_cell(points[outer], return_closest_point=True)
    target = closest + offset * np.asarray(shape.cell_data['Normals'])[cells]
    near = np.linalg.norm(target - points[outer], axis=1) < 1.2 * step
    points[outer[near]] = target[near]
    net = pv.PolyData(points, faces=net.faces)

    # a region's mesh: the faces that have it on one side
    meshes = {}
    net_faces = net.faces.reshape(-1, 4)
    for k in ids:
        # copies of the points: a view would point into a mesh that is freed when replaced
        part = pv.PolyData(np.array(net.points), faces=net_faces[(pairs == k).any(1)].ravel())
        # twice: the first pass can leave faces that collapsed to lines or points
        for _ in range(2):
            part = pv.PolyData(np.array(part.points), faces=part.faces).clean()
        if part.n_cells:
            meshes[k] = _orient_outward(part)
    return meshes


def _save_compact(mesh, path):
    """
    saves a region mesh at about half the size: float32 points (well under a micrometre off),
    32-bit face indices and point normals only. plots compute anything else they need.
    """
    mesh = mesh.copy()
    mesh.cell_data.clear()
    mesh.points = np.asarray(mesh.points, dtype=np.float32)
    if hasattr(mesh.GetPolys(), 'ConvertTo32BitStorage'):
        mesh.GetPolys().ConvertTo32BitStorage()
    mesh.save(path)


def build_subcortical_atlas(nii_path, labels_dict, out_dir, include_list=None, exclude_list=None,
                            smooth_i=30, smooth_f=0.5, blur=1.0, groups=None):
    """
    extracts 3D subcortical meshes from a volumetric nifti atlas.

    each region's mask is blurred and turned into a surface mesh with the marching
    cubes algorithm, at the level that keeps the region's volume. laplacian
    smoothing then removes the remaining facets, and the meshes are saved as .vtk
    files. regions keep their volume, so small regions do not shrink, and voxels
    that touch only diagonally are not split into separate pieces.

    parameters
    ----------
    nii_path : str
        absolute path to the 3D nifti volume.
    labels_dict : dict
        dictionary mapping integer region IDs to string names (e.g., {1: 'thalamus_l'}).
    out_dir : str
        directory where the .vtk mesh files will be saved.
    include_list : list of str, optional
        keywords of regions to strictly include. all other regions are ignored.
    exclude_list : list of str, optional
        keywords of regions to strictly exclude. all other regions are kept.
    smooth_i : int, optional
        number of iterations for laplacian mesh smoothing. default is 30.
        thin regions that would collapse get fewer.
    smooth_f : float, optional
        relaxation factor for laplacian mesh smoothing (0.0 to 1.0). default is 0.5.
    blur : float, optional
        width (sigma, in voxels) of the gaussian blur applied to each region's mask
        before meshing. default is 1.0; 0 meshes the voxels as they are. a wider blur
        smooths irregular labels (e.g. from a single brain's segmentation) but is used only
        where a region is thick, so thin tails and ends keep their length. also used for
        the outline of each group.
    groups : dict or list of lists, optional
        regions that are parts of one structure (e.g. the nuclei of the thalamus), as lists
        of region names, optionally keyed by a group name. the regions of a group are meshed
        together: the structure's outline is as smooth as a single region's, and neighbouring
        regions share their walls exactly, without gaps or overlaps. plots then draw one
        outline around the structure and a line between its regions. meshing separately
        smooths each region on its own, so touching regions can overlap or leave gaps.
        regions that are not in a group are meshed on their own. a region's mesh is open
        where three regions meet. needs vtk 9.3 or newer. default is None (all separate).

    raises
    ------
    ValueError
        if both include_list and exclude_list are provided, or a region is in more than one
        group or not in the atlas.
    """
    if include_list and exclude_list:
        raise ValueError("please provide either 'include_list' or 'exclude_list', not both.")
        
    os.makedirs(out_dir, exist_ok=True)
    
    # apply the include/exclude filters to the provided dictionary
    targets = {}
    for rid, name in labels_dict.items():
        if include_list:
            if not any(inc in name for inc in include_list):
                continue
        elif exclude_list:
            if any(exc in name for exc in exclude_list):
                continue
                
        targets[rid] = name
                    
    print(f"filtered down to {len(targets)} subcortical regions to extract.")

    # load the nifti volume and its affine matrix
    img = nib.load(nii_path)
    data = img.get_fdata().round()
    affine = img.affine

    # regions meshed together: {region id: mesh}
    grouped, in_group = {}, set()
    if groups:
        group_lists = list(groups.values()) if isinstance(groups, dict) else list(groups)
        ids_by_name = {name: rid for rid, name in targets.items()}
        seen = set()
        for members in group_lists:
            unknown = [n for n in members if n not in ids_by_name]
            if unknown:
                raise ValueError(f"groups: regions not in the atlas (or filtered out): {unknown}")
            repeated = {n for n in members if list(members).count(n) > 1}
            if repeated:
                raise ValueError(f"groups: regions listed twice in one group: {sorted(repeated)}")
            twice = seen.intersection(members)
            if twice:
                raise ValueError(f"groups: regions in more than one group: {sorted(twice)}")
            seen.update(members)
            ids = [ids_by_name[n] for n in members if np.any(data == ids_by_name[n])]
            if len(ids) < 2:
                continue  # a group of one is meshed like the others
            print(f"extracting together: {', '.join(targets[i] for i in ids)}...")
            grouped.update(_group_meshes(data, affine, ids, blur=blur, outline_smooth=(smooth_i, smooth_f)))
            in_group.update(ids)

    # loop through targets, extract meshes, and save
    for rid, name in targets.items():
        # create a binary mask for just this region
        mask = (data == rid).astype(np.uint8)
        
        # skip if empty
        if np.sum(mask) == 0:
            print(f"[WARNING] {name} is empty in the volume!")
            continue

        if rid in grouped:
            mesh = grouped[rid]
        elif rid in in_group:
            print(f"[WARNING] {name} got no space of its own in its group. dropping from atlas.")
            continue
        else:
            print(f"extracting: {name} (id {rid})...")
            mesh = _region_mesh(mask, affine, blur, smooth_i, smooth_f)
            mesh.compute_normals(inplace=True)

        # we remove super small structures which would not be visible
        if mesh.n_points < 4 or abs(mesh.volume) < 0.01:
            print(f"[WARNING] {name} is too small to form a 3D mesh (volume: {abs(mesh.volume):.4f} mm³). dropping from atlas.")
            continue
        
        # save as a vtk file
        out_file = os.path.join(out_dir, f"{name}.vtk")
        _save_compact(mesh, out_file)
    
    # file for ordering the labels
    lut_path = os.path.join(out_dir, "atlas_LUT.txt")
    with open(lut_path, 'w') as f:
        for rid, name in targets.items():
            f.write(f"{rid} {name}\n")

    print(f"\nsubcortical atlas successfully saved to: {out_dir}")

def qc_custom_subcortical_atlas(atlas_dir):
    """
    generates a quality control report for a custom subcortical atlas.
    
    reads the generated .vtk meshes, calculates their geometric properties 
    (vertices, faces, volume), saves a summary text file, and generates 
    individual static plots for every region to help identify corrupt meshes 
    or anatomical artifacts.

    parameters
    ----------
    atlas_dir : str
        absolute path to the custom atlas directory containing the .vtk files.
    """
    
    qc_dir = os.path.join(atlas_dir, "qc_report")
    os.makedirs(qc_dir, exist_ok=True)
    
    # find all vtk files in the atlas directory
    vtk_files = glob.glob(os.path.join(atlas_dir, "*.vtk"))
    
    if not vtk_files:
        print(f"no .vtk files found in {atlas_dir}. cannot run qc.")
        return
        
    print(f"starting qc for {len(vtk_files)} subcortical meshes...\n")
    
    report_path = os.path.join(qc_dir, "_mesh_properties.txt")
    
    with open(report_path, 'w') as f_out:
        # header for our text report
        f_out.write("region_name\tvertices\tfaces\tvolume_mm3\n")
        f_out.write("-" * 55 + "\n")
        
        for vtk_path in sorted(vtk_files):
            filename = os.path.basename(vtk_path)
            region_name = os.path.splitext(filename)[0]
            
            # read mesh to extract physical properties
            try:
                mesh = pv.read(vtk_path)
                n_verts = mesh.n_points
                n_faces = mesh.n_cells
                volume = mesh.volume
            except Exception as e:
                print(f"  -> error reading {filename}: {e}")
                f_out.write(f"{region_name}\tERROR\tERROR\tERROR\n")
                continue
                
            f_out.write(f"{region_name}\t{n_verts}\t{n_faces}\t{volume:.2f}\n")
            print(f"[{region_name}] vertices: {n_verts} | volume: {volume:.1f} mm³")
            
            # check for empty or severely corrupted meshes
            if n_verts == 0:
                print(f"[WARNING] {region_name} mesh is empty! skipping plot.")
                continue
            
            plot_file = os.path.join(qc_dir, f"{region_name}.png")
            
            try:
                ax = plot_subcortical(
                    data={region_name: 1},
                    custom_atlas_path=atlas_dir,
                    cmap='binary', vminmax=[0, 1],
                    nan_alpha=0.2,
                    export_path=plot_file
                )
            except Exception as e:
                print(f"  -> failed to plot {region_name}: {e}")
                
    print(f"\nqc complete! check the '{qc_dir}' folder for the report and images.")