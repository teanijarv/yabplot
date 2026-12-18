import pytest
import numpy as np
import pyvista as pv
from yabplot.mesh import load_nii_as_mesh, make_cortical_mesh, get_region_boundaries

def test_load_nii_as_mesh(synthetic_nifti):
    """Verify that marching cubes mesh extraction works on a NIfTI volume."""
    mesh = load_nii_as_mesh(synthetic_nifti, threshold=5.0, blur_sigma=0, smooth_i=0)
    assert isinstance(mesh, pv.PolyData)
    assert mesh.n_points > 0
    assert mesh.n_cells > 0

def test_make_cortical_mesh():
    """Verify that a manual mesh can be constructed from vertex and face arrays."""
    verts = np.array([[0,0,0], [1,0,0], [0,1,0], [0,0,1]], dtype=np.float32)
    faces = np.array([[0,1,2], [0,1,3], [0,2,3], [1,2,3]], dtype=np.int64)
    scalars = np.array([1, 2, 3, 4], dtype=np.float32)
    mesh = make_cortical_mesh(verts, faces, scalars, scalar_name='TestData')

    assert isinstance(mesh, pv.PolyData)
    assert mesh.n_points == 4
    assert mesh.n_cells == 4
    assert 'TestData' in mesh.point_data
    assert np.all(mesh.point_data['TestData'] == scalars)

def test_get_region_boundaries():
    """Verify that a region border is traced between the two regions, not along mesh edges."""
    plane = pv.Plane(i_size=10, j_size=10, i_resolution=10, j_resolution=10).triangulate()
    verts, faces = plane.points, plane.faces.reshape(-1, 4)[:, 1:]
    # region 1 ends at x=-1 and region 2 starts at x=0
    labels = np.where(verts[:, 0] < -0.5, 1, 2)

    lines = get_region_boundaries(verts, faces, labels)
    assert lines.n_lines > 0
    assert np.all((lines.points[:, 0] > -1) & (lines.points[:, 0] < 0))
    assert get_region_boundaries(verts, faces, labels, region_ids=[3]) is None


def test_puzzle_pieces_zero_is_data():
    """A value of 0 is data, only NaN is missing (zeros were drawn in nan_color)."""
    from yabplot.mesh import get_puzzle_pieces
    plane = pv.Plane(i_resolution=4, j_resolution=4).triangulate()
    verts, faces = plane.points, plane.faces.reshape(-1, 4)[:, 1:]
    vals = np.where(verts[:, 0] < 0, 0.0, 1.0)
    _, pieces = get_puzzle_pieces(verts, faces, vals)
    assert set(np.unique(pieces[0]['Data'])) == {0.0, 1.0}


def test_subdivide_matches_vtk():
    """The sparse steps of the subdivision give the values that vtk itself interpolates."""
    from yabplot.mesh import _subdivide
    sphere = pv.Sphere(theta_resolution=12, phi_resolution=12)
    verts, faces = sphere.points, sphere.faces.reshape(-1, 4)[:, 1:]
    vals = np.random.default_rng(0).random((len(verts), 3))
    sub, (step1, step2) = _subdivide(verts, faces)
    mesh = make_cortical_mesh(verts, faces, vals[:, 0])
    mesh['v'] = vals
    ref = mesh.subdivide(2, subfilter='linear')
    assert np.array_equal(sub.points, ref.points)
    assert np.allclose(step2 @ (step1 @ vals), ref['v'])


def _box_pair():
    """two boxes that share the wall at x=0 (the second mirrors the first)."""
    left = pv.Box(bounds=(-10, 0, -5, 5, -5, 5), level=2).triangulate()
    right = left.reflect((1, 0, 0), point=(0, 0, 0))
    return left, right


def test_find_region_contacts_shared_walls():
    """Regions with a shared wall make one closed structure, with a border line along the wall's rim."""
    from yabplot.mesh import find_region_contacts
    contacts = find_region_contacts(list(_box_pair()))
    assert len(contacts['surfaces']) == 1
    assert contacts['surfaces'][0].n_open_edges == 0
    lines = contacts['lines']
    assert lines is not None
    assert np.allclose(lines.points[:, 0], 0, atol=1e-6)
    # the rim of the 10 x 10 wall, once
    assert np.isclose(lines.compute_cell_sizes()['Length'].sum(), 40, atol=1e-6)


def test_find_region_contacts_separate_meshes():
    """Regions meshed apart stay separate structures and get a line where they overlap."""
    from yabplot.mesh import find_region_contacts, make_structure_outline
    a = pv.Sphere(radius=10, theta_resolution=60, phi_resolution=60)
    b = a.translate((18, 0, 0))
    far = a.translate((100, 0, 0))
    contacts = find_region_contacts([a, b, far])
    assert len(contacts['surfaces']) == 3
    assert contacts['lines'] is not None
    assert contacts['neighbours'][2] is None
    # the outline of the first sphere has no part inside the second
    shell = make_structure_outline(contacts, 0, 1.0)
    inside = np.linalg.norm(shell.points[np.unique(shell.faces.reshape(-1, 4)[:, 1:])] - (18, 0, 0), axis=1) < 10
    assert not inside.any()


def test_flipped_faces():
    """A patch of faces wound the other way is found, and a clean mesh has none."""
    from yabplot.mesh import _flipped_faces
    faces = pv.Sphere().triangulate().faces.reshape(-1, 4)[:, 1:].copy()
    assert not _flipped_faces(faces).any()
    patch = np.arange(10)
    faces[patch] = faces[patch][:, ::-1]
    assert set(np.flatnonzero(_flipped_faces(faces))) == set(patch)
