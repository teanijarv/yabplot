import numpy as np
import nibabel as nib
import pyvista as pv
import pytest

import yabplot.data as yd
from yabplot.mesh import load_bmesh
from yabplot.plotting import _render_cortical_views
from yabplot.projection import project_vol2surf

pv.OFF_SCREEN = True


def _save_gii(mesh, path):
    faces = mesh.faces.reshape(-1, 4)[:, 1:]
    nib.save(nib.gifti.GiftiImage(darrays=[
        nib.gifti.GiftiDataArray(mesh.points.astype(np.float32), intent="NIFTI_INTENT_POINTSET"),
        nib.gifti.GiftiDataArray(faces.astype(np.int32), intent="NIFTI_INTENT_TRIANGLE")]), str(path))


@pytest.fixture
def fake_bmesh(tmp_path, monkeypatch):
    """A local 'pial_cb' resource (cortex + cerebellum_brainstem per side) and a cortex-only 'pial'."""
    cortex = {'L': pv.Sphere(center=(-30, 0, 0), radius=20), 'R': pv.Sphere(center=(30, 0, 0), radius=20)}
    extra = {'L': pv.Cube(center=(-10, -60, -30), x_length=10, y_length=10, z_length=10).triangulate(),
             'R': pv.Cube(center=(10, -60, -30), x_length=10, y_length=10, z_length=10).triangulate()}
    dirs = {'pial': tmp_path / 'bmesh-pial', 'pial_cb': tmp_path / 'bmesh-pial_cb'}
    for name, d in dirs.items():
        d.mkdir()
        for h in 'LR':
            _save_gii(cortex[h], d / f'fs_LR.32k.{h}.pial.surf.gii')
            if name.endswith('_cb'):
                _save_gii(extra[h], d / f'cerebellum_brainstem.{h}.pial.surf.gii')
    monkeypatch.setattr(yd, '_resolve_resource_path', lambda name, category, custom_path=None: str(dirs[name]))
    return cortex, extra


def test_surface_paths_are_cortex_only(fake_bmesh):
    """A *_cb mesh's surface paths are its cortex files, never the cerebellum and brainstem."""
    lh, rh = yd.get_surface_paths('pial_cb', 'bmesh')
    assert lh.endswith('fs_LR.32k.L.pial.surf.gii')
    assert rh.endswith('fs_LR.32k.R.pial.surf.gii')
    extras = yd._get_bmesh_extra_paths('pial_cb')
    assert [p.split('/')[-1] for p in extras['L']] == ['cerebellum_brainstem.L.pial.surf.gii']
    assert [p.split('/')[-1] for p in extras['R']] == ['cerebellum_brainstem.R.pial.surf.gii']
    assert yd._get_bmesh_extra_paths('pial') == {'L': [], 'R': []}


def test_load_bmesh_adds_extras(fake_bmesh):
    """load_bmesh adds the extra parts to each side, unless cortex_only."""
    cortex, extra = fake_bmesh
    full = load_bmesh('pial_cb')
    for h in 'LR':
        assert full[h].n_points == cortex[h].n_points + extra[h].n_points
    only = load_bmesh('pial_cb', cortex_only=True)
    plain = load_bmesh('pial')
    for h in 'LR':
        assert only[h].n_points == cortex[h].n_points
        assert plain[h].n_points == cortex[h].n_points


def test_project_vol2surf_uses_cortex_only(fake_bmesh, synthetic_nifti):
    """Projected data has one value per cortex vertex, also for a *_cb mesh."""
    cortex, _ = fake_bmesh
    lh, rh = project_vol2surf(synthetic_nifti, bmesh='pial_cb', mask_medial_wall=False)
    assert len(lh) == cortex['L'].n_points
    assert len(rh) == cortex['R'].n_points


def test_cortical_render_draws_extras(fake_bmesh):
    """The extra parts are drawn in a cortical plot, one actor per side shown."""
    cortex, extra = fake_bmesh

    def n_actors(extra_meshes):
        v, f = cortex['L'].points, cortex['L'].faces.reshape(-1, 4)[:, 1:]
        vals = np.where(np.arange(len(v)) % 2, 1.0, np.nan)
        pl = _render_cortical_views(v, f, vals, v, f, vals, False, None, True, None, ['left_lateral'], None, None,
                                    'viridis', [None, None], 'white', 'default', 1.2, None, 'object', None,
                                    extra_meshes=extra_meshes)
        n = len(pl.renderers[0].actors)   # the view (the last renderer holds the colorbar)
        pl.close()
        return n

    assert n_actors({'L': extra['L'], 'R': extra['R']}) == n_actors(None) + 1
