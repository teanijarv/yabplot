import os
import pytest
import numpy as np
import nibabel as nib
import pyvista as pv
from scipy.spatial import cKDTree
from yabplot.atlas_builder import build_subcortical_atlas, _to_int_labels

pv.OFF_SCREEN = True


def test_to_int_labels_rounds_not_truncates():
    """Label IDs stored as imprecise floats must round to the nearest integer.

    Surface/volume label files often store integer region IDs as floats, so a
    label of 3 can read back as 2.9999. A plain ``astype(int)`` truncates toward
    zero (-> 2), silently misassigning vertices; ``_to_int_labels`` must round
    (-> 3). This guards the cortical atlas builder against that regression.
    """
    # float32 round-trip of integer labels 1..3, plus a near-1 mask value
    raw = np.array([1.0, 2.0, 3.0], dtype=np.float32) + np.float32(1e-7)
    out = _to_int_labels(raw.astype(np.float64))
    assert out.tolist() == [1, 2, 3], "imprecise float labels should round, not truncate"

    # explicit truncation trap: 2.9999 -> 3 (round), not 2 (truncate)
    assert _to_int_labels(np.array([2.9999, 0.9999])).tolist() == [3, 1]

    # already-integer input is unchanged, and the result is flattened 1-D
    two_d = np.array([[10, 11], [12, 13]])
    assert _to_int_labels(two_d).tolist() == [10, 11, 12, 13]


def _make_atlas_nifti(tmp_path, label_id, label_value, dtype=np.float64):
    """Create a synthetic atlas NIfTI with a sphere of voxels set to label_value."""
    shape = (20, 20, 20)
    data = np.zeros(shape, dtype=dtype)
    cz, cy, cx = 10, 10, 10
    z, y, x = np.ogrid[:shape[0], :shape[1], :shape[2]]
    region_mask = (z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2 <= 5 ** 2
    data[region_mask] = label_value
    path = str(tmp_path / f"atlas_{label_id}.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    return path


def test_build_subcortical_atlas_creates_vtk_and_lut(tmp_path):
    """Verify that VTK mesh and atlas_LUT.txt are created for a matching region."""
    nii_path = _make_atlas_nifti(tmp_path, label_id=10, label_value=10.0)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {10: "thalamus_l"}, out_dir, smooth_i=0)

    assert os.path.isfile(os.path.join(out_dir, "thalamus_l.vtk"))
    assert os.path.isfile(os.path.join(out_dir, "atlas_LUT.txt"))


def test_build_subcortical_atlas_rounds_float_labels(tmp_path):
    """Check that float-imprecise label values are correctly matched after .round().

    NIfTI volumes often store integer labels as float32, which can lead to slight 
    imprecision when read back as float64 (using, e.g., nibabel.load). For example, 
    a label value of 10.0 stored as float32 may be read back as 10.000000953674316 in float64.
    Without .round(), the mask `data == rid` misses these voxels and produces no mesh. 
    This test confirms the rounding fix is in effect.
    
    """
    # float32(10) + float32(1e-6) → 10.000001 in float32 → 10.000000953674316 in float64
    label_value = np.float32(10.0) + np.float32(1e-6)
    nii_path = _make_atlas_nifti(tmp_path, label_id=10, label_value=label_value, dtype=np.float32)

    # Confirm the fixture actually has float-imprecise values (not exactly 10)
    loaded_vals = np.unique(nib.load(nii_path).get_fdata())
    loaded_vals = loaded_vals[loaded_vals != 0]
    assert not np.all(loaded_vals == 10), (
        "fixture should have float-imprecise label values to test rounding"
    )

    out_dir = str(tmp_path / "out")
    build_subcortical_atlas(nii_path, {10: "thalamus_l"}, out_dir, smooth_i=0)

    assert os.path.isfile(os.path.join(out_dir, "thalamus_l.vtk")), (
        "thalamus_l.vtk not created — .round() may be missing from the get_fdata() call"
    )


def test_build_subcortical_atlas_smoothing_keeps_volume(tmp_path):
    """Default smoothing must not shrink small regions (issue #19).

    Plain Laplacian smoothing (15 iterations, 0.6) pulled small parcels toward their
    centre, leaving ~25% of their volume and gaps between neighbours.
    """
    nii_path = _make_atlas_nifti(tmp_path, label_id=10, label_value=10.0)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {10: "thalamus_l"}, out_dir)

    mesh = pv.read(os.path.join(out_dir, "thalamus_l.vtk"))
    n_voxels = (nib.load(nii_path).get_fdata() == 10).sum()
    assert abs(mesh.volume) / n_voxels > 0.85


def test_build_subcortical_atlas_joins_diagonal_voxels(tmp_path):
    """Blocks that touch only at an edge are one region, not separate dots."""
    data = np.zeros((20, 20, 20))
    data[4:8, 4:8, 4:10] = 10
    data[8:12, 8:12, 4:10] = 10  # meets the first block only along an edge
    nii_path = str(tmp_path / "diagonal.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), nii_path)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {10: "region"}, out_dir)

    mesh = pv.read(os.path.join(out_dir, "region.vtk"))
    assert mesh.connectivity().point_data["RegionId"].max() == 0


def test_build_subcortical_atlas_missing_region_skips(tmp_path):
    """Verify that a label absent from the volume produces no VTK file."""
    nii_path = _make_atlas_nifti(tmp_path, label_id=10, label_value=10.0)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {99: "phantom"}, out_dir, smooth_i=0)

    assert not os.path.isfile(os.path.join(out_dir, "phantom.vtk"))


def test_build_subcortical_atlas_both_filters_raises(tmp_path):
    """Verify that providing both include_list and exclude_list raises ValueError."""
    nii_path = _make_atlas_nifti(tmp_path, label_id=10, label_value=10.0)

    with pytest.raises(ValueError):
        build_subcortical_atlas(
            nii_path,
            {10: "thalamus_l"},
            str(tmp_path / "out"),
            include_list=["thalamus"],
            exclude_list=["cerebellum"],
        )


def test_build_subcortical_atlas_groups_share_walls(tmp_path):
    """Verify that grouped regions share their wall faces and keep about their volume."""
    data = np.zeros((30, 30, 30))
    data[8:22, 8:22, 8:15], data[8:22, 8:22, 15:22] = 1, 2
    data[2:6, 2:6, 2:6] = 3
    nii_path = str(tmp_path / "groups.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), nii_path)
    out_dir = str(tmp_path / "out")
    names = {1: "lower", 2: "upper", 3: "alone"}

    build_subcortical_atlas(nii_path, names, out_dir, groups={"block": ["lower", "upper"]})

    meshes = {n: pv.read(os.path.join(out_dir, f"{n}.vtk")) for n in names.values()}
    lower, upper = (np.asarray(meshes[n].cell_centers().points) for n in ("lower", "upper"))
    shared = cKDTree(upper).query(lower)[0] < 1e-4
    assert shared.sum() > 100
    for n in ("lower", "upper"):
        assert abs(abs(meshes[n].volume) - 14 * 14 * 7) / (14 * 14 * 7) < 0.15

    with pytest.raises(ValueError, match="not in the atlas"):
        build_subcortical_atlas(nii_path, names, out_dir, groups=[["lower", "nowhere"]])
    with pytest.raises(ValueError, match="more than one group"):
        build_subcortical_atlas(nii_path, names, out_dir, groups=[["lower", "upper"], ["upper", "alone"]])
    with pytest.raises(ValueError, match="twice in one group"):
        build_subcortical_atlas(nii_path, names, out_dir, groups=[["lower", "upper", "lower"]])


def test_build_subcortical_atlas_wide_blur_keeps_thin_tail(tmp_path):
    """Verify that a blur over 1 voxel smooths thick parts but keeps a thin tail's length."""
    data = np.zeros((50, 30, 30))
    data[5:20, 7:23, 7:23] = 1   # thick block
    data[20:42, 14:17, 14:17] = 1  # thin tail, 3 voxels across (a blur of 2 everywhere cuts it off)
    nii_path = str(tmp_path / "tail.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), nii_path)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {1: "tailed"}, out_dir, blur=2.0)

    mesh = pv.read(os.path.join(out_dir, "tailed.vtk"))
    assert mesh.bounds[1] > 39.5  # the tail ends at voxel 41
    assert abs(abs(mesh.volume) - data.sum()) / data.sum() < 0.05
    assert len(mesh.split_bodies()) == 1


@pytest.mark.parametrize("shape", ["boxes", "ellipsoids"])
def test_build_subcortical_atlas_group_meshes_face_out(tmp_path, shape):
    """Verify that grouped meshes enclose a positive volume, with no patch of faces flipped."""
    from yabplot.mesh import _flipped_faces
    if shape == "boxes":
        data = np.zeros((30, 30, 30))
        data[8:22, 8:22, 8:15], data[8:22, 8:22, 15:22] = 1, 2
    else:
        # two touching ellipsoids, where vtk's orientation left a flipped patch
        i, j, k = np.indices((60, 60, 60)) - 30
        data = np.zeros((60, 60, 60))
        data[((i + 6) / 10) ** 2 + (j / 7) ** 2 + (k / 7) ** 2 < 1] = 1
        data[((i - 6) / 10) ** 2 + (j / 7) ** 2 + (k / 7) ** 2 < 1] = 2
    nii_path = str(tmp_path / "groups.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), nii_path)
    out_dir = str(tmp_path / "out")

    build_subcortical_atlas(nii_path, {1: "lower", 2: "upper"}, out_dir,
                            groups=[["lower", "upper"]], blur=2.0 if shape == "boxes" else 1.0)

    for label, name in ((1, "lower"), (2, "upper")):
        mesh = pv.read(os.path.join(out_dir, f"{name}.vtk"))
        p, f = np.asarray(mesh.points), mesh.faces.reshape(-1, 4)[:, 1:]
        signed = np.einsum('ij,ij->i', p[f[:, 0]], np.cross(p[f[:, 1]], p[f[:, 2]])).sum() / 6
        assert signed > 0
        assert not _flipped_faces(f).any()
        assert abs(signed - (data == label).sum()) / (data == label).sum() < 0.1
