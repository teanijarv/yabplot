import numpy as np
import pandas as pd
import nibabel as nib
import pyvista as pv
import matplotlib.pyplot as plt
import os
import warnings

def load_gii(gii_path):
    """Load GIfTI geometry (vertices, faces)."""
    mesh = nib.load(gii_path)
    verts = mesh.darrays[0].data
    faces = mesh.darrays[1].data
    return verts, faces

def smooth_keep_volume(mesh, n_iter, relaxation_factor):
    """
    Laplacian smoothing that keeps the volume of a closed mesh.

    Plain Laplacian smoothing pulls a closed surface toward its centre, so small
    regions shrink and gaps open between neighbours. After smoothing, the surface
    is pushed out along its normals by the distance that brings back the starting
    volume. Pushing once at the end keeps the surface smooth: pushing after every
    step brings the voxel steps back as bumps. Open meshes are smoothed without
    this correction.
    """
    volume = abs(mesh.volume)
    mesh = mesh.smooth(n_iter=n_iter, relaxation_factor=relaxation_factor)
    if mesh.n_open_edges > 0 or volume == 0:
        return mesh
    return restore_volume(mesh, volume)

def restore_volume(mesh, volume, steps=3):
    """
    Push a closed mesh out (or in) along its normals until it has the given volume.

    Only small corrections are made: a mesh that has lost or gained more than
    half its volume is left as it is, because pushing it that far would fold it.
    """
    for _ in range(steps):
        current = abs(mesh.volume)
        if not 0.5 < current / volume < 2:
            break
        mesh = mesh.compute_normals(cell_normals=False, auto_orient_normals=True,
                                    split_vertices=False)
        mesh.points = mesh.points + (volume - current) / mesh.area * mesh.point_data['Normals']
    return mesh

def load_gii2pv(gii_path, smooth_i=0, smooth_f=0.1):
    """
    Load GIfTI and convert to PyVista format with optional smoothing.

    Parameters
    ----------
    smooth_i : int
        Number of smoothing iterations (e.g. 15).
    smooth_f : float
        Relaxation factor (0.0 to 1.0, e.g. 0.6). Closed meshes keep their volume.
    """
    verts, faces = load_gii(gii_path)

    # create pyvista mesh
    faces_pv = np.hstack([np.full((faces.shape[0], 1), 3), faces]).flatten().astype(int)
    mesh = pv.PolyData(verts, faces_pv)

    # apply smoothing
    if smooth_i > 0:
        mesh = smooth_keep_volume(mesh, smooth_i, smooth_f)

    return mesh

def array_to_gifti(arr, out_path):
    """Save a 1D numpy array as a GIFTI metric file.

    Parameters
    ----------
    arr : np.ndarray
        1D array of shape (n_vertices,).
    out_path : str
        Output path, e.g. 'input.L.func.gii'.
    """
    darray = nib.gifti.GiftiDataArray(arr.astype(np.float32))
    img = nib.gifti.GiftiImage(darrays=[darray])
    nib.save(img, out_path)

def prep_data(data, regions, atlas, category):
    """Standardize input data to dictionary."""
    if isinstance(data, pd.DataFrame):
        if data.shape[1] >= 2:
            data = dict(zip(data.iloc[:, 0], data.iloc[:, 1]))
        else:
            data = data.iloc[:, 0].to_dict()
    elif isinstance(data, pd.Series):
        data = data.to_dict()
    elif isinstance(data, (list, np.ndarray, tuple)):
        if len(data) != len(regions):
            raise ValueError(
                f"Data length mismatch! Atlas '{atlas}' has {len(regions)} regions, "
                f"but input data has {len(data)}. "
                f"For partial data, use a dictionary, pd.Series, or pd.DataFrame. "
                f"Use `yabplot.get_atlas_regions('{atlas}', '{category}')` to see expected order."
            )
        # map strictly by order
        data = dict(zip(regions, data))

    # names that are not regions of the atlas would be left grey without a word
    if isinstance(data, dict) and regions is not None:
        known = set(regions)
        unknown = [k for k in data if k not in known]
        if unknown:
            which = f"atlas '{atlas}'" if atlas else "the custom atlas"
            hint = f"('{atlas}', '{category}')" if atlas else ""
            listed = ', '.join(repr(k) for k in unknown[:10]) + (', ...' if len(unknown) > 10 else '')
            warnings.warn(
                f"{len(unknown)} of {len(data)} names are not regions of {which} and are left out: "
                f"{listed}. Use `yabplot.get_atlas_regions{hint}` to see its region names."
            )
            data = {k: v for k, v in data.items() if k in known}

    #resolve any present tsf paths:
    if isinstance(data, dict):
        data = {
            key: load_tsf(value) if isinstance(value, (str, os.PathLike)) else value
            for key, value in data.items()
        }

    return data

def widen_equal_limits(vmin, vmax):
    """equal color limits are stretched to 0, so the value gets the end of the colormap on its
    side of 0 and the colors match the colorbar (vtk would draw the low end for any value)."""
    if vmin != vmax: return vmin, vmax
    if vmin > 0: return 0, vmax
    if vmin < 0: return vmin, 0
    return -0.1, 0.1

def generate_distinct_colors(n_colors, seed=42):
    """Generate visually distinct colors using Golden Ratio."""
    # its own generator, so the user's np.random is left alone (same colors as np.random.seed)
    colors = []
    hue = np.random.RandomState(seed).rand()
    for _ in range(n_colors):
        hue = (hue + 0.618033988749895) % 1.0
        colors.append(plt.cm.hsv(hue)[:3])
    return colors

def parse_lut(lut_path):
    """parses LUT to color array and name list."""

    # load and sort by ID to ensure strict order (1..N); '#' starts a comment, ID 0 is the background
    df = pd.read_csv(lut_path, sep=r'\s+', header=None, comment='#')
    df = df[df[0] != 0].sort_values(by=0)

    ids = df[0].values
    names = df[1].tolist()
    rgb = df.iloc[:, 2:5].values / 255.0

    max_id = ids.max()

    lut_colors = np.full((max_id + 1, 3), 0.5)
    lut_names_list = ["Unknown"] * (max_id + 1)

    lut_colors[ids] = rgb
    for idx, name in zip(ids, names):
        lut_names_list[idx] = name

    return ids, lut_colors, lut_names_list, max_id


def load_tsf(tsf_path: str) -> np.ndarray:
    """
    Reads an MRtrix3 .tsf (track scalar file). Useful for users who
    have already computed tractometry metrics using MRtrix3's `tcksample`
    command and want to plot the resulting values in yabplot.

    Parameters
    ----------
    tsf_path : str
        absolute path to the .tsf file.

    Returns
    -------
    numpy.ndarray
        1D array of scalar values for the streamlines.
    """
    if not os.path.isfile(tsf_path):
        raise FileNotFoundError(f"File not found: {tsf_path}")

    header: dict[str, str] = {}
    data_offset: int | None = None

    with open(tsf_path, "rb") as fh:
        # first line must be the magic string
        magic_line = fh.readline().decode("ascii", errors="replace").strip()
        if not magic_line.lower().startswith("mrtrix track scalars"):
            raise ValueError(
                "Not a valid MRtrix TSF file (missing 'mrtrix track scalars' magic)."
            )
        header["magic"] = magic_line

        while True:
            line = fh.readline()
            if not line:
                raise ValueError("Unexpected end of file while reading header.")
            line = line.decode("ascii", errors="replace").strip()
            if line == "END":
                break

            # parse "key: value" pairs
            colon_pos = line.find(":")
            if colon_pos > 0:
                key = line[:colon_pos].strip()
                value = line[colon_pos + 1 :].strip()
                header[key] = value

                # capture the data offset
                if key.lower() == "file":
                    parts = value.split()
                    data_offset = int(parts[-1])

        if data_offset is None:
            raise ValueError("Could not determine data offset from header.")

        # read the binary data
        fh.seek(data_offset)
        raw_bytes = fh.read()

    # determine byte order from header
    datatype = header.get("datatype", "Float32LE").lower()
    byte_order = ">" if datatype.endswith("be") else "<"

    if "64" in datatype:
        dtype = np.dtype(f"{byte_order}f8")
    else:
        dtype = np.dtype(f"{byte_order}f4")

    # trim any trailing bytes that don't fill a complete element
    element_size = dtype.itemsize
    usable = len(raw_bytes) - (len(raw_bytes) % element_size)
    raw_data = np.frombuffer(raw_bytes[:usable], dtype=dtype)

    # split into per-streamline vectors
    inf_mask = np.isinf(raw_data)
    inf_indices = np.where(inf_mask)[0]
    if inf_indices.size > 0:
        raw_data = raw_data[: inf_indices[0]]

    nan_mask = np.isnan(raw_data)
    return raw_data[~nan_mask]
