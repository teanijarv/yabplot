import inspect
import time

import matplotlib.image as mpimg
import numpy as np
import pytest
import yabplot as yab
from fastapi.testclient import TestClient

import app as web
import atlases
import detect
import options
from jobs import find_problem
from samples import SAMPLES


@pytest.mark.parametrize("name, plot, atlas", [
    ('cortical', 'cortical', 'schaefer100'), ('subcortical', 'subcortical', 'aseg'), ('tracts', 'tracts', 'xtract_tiny'),
    ('connectome', 'connectome', 'schaefer100'), ('voxelwise', 'voxelwise', None), ('labels', 'vertexwise', None),
    ('vertexwise', 'vertexwise', None), ('wrong names', 'cortical', 'aparc')])
def test_suggestions(tmp_path, name, plot, atlas):
    """Verify the first suggestion for every example, and that names that do not fit are reported."""
    info = detect.read_files(tmp_path, SAMPLES[name][0](tmp_path))
    first = detect.suggest(tmp_path, info)[0]
    assert (first['plot'], first['atlas']) == (plot, atlas)
    unknown = {u['name']: u['hint'] for u in detect.match(tmp_path, info, plot, atlas)['unknown']}
    assert unknown == ({'rh_postcentral': 'R_postcentral', 'L-superiorfrontal': 'L_superiorfrontal',
                        'L_hippocampus': None, 'total_volume': None} if name == 'wrong names' else {})


@pytest.mark.parametrize("plot", options.PLOTS)
def test_controls_are_yabplot_parameters(plot):
    """Verify that every control is a parameter of the function, and that defaults are left out of the code."""
    params = inspect.signature(options.PLOTS[plot]).parameters
    controls = options.describe()['plots'][plot]['controls']
    assert {c['param'] for c in controls} <= set(params)
    defaults = {c['param']: c['default'] for c in controls}
    assert options.arguments(plot, defaults, has_data=True) == options.arguments(plot, defaults, has_data=False) == {}


def test_subcortical_connectome_has_region_names(tmp_path):
    """Verify that a matrix without names is labelled in the order of the atlas."""
    np.save(tmp_path / 'm.npy', np.eye(14))
    info = detect.read_files(tmp_path, ['m.npy'])
    fit = detect.match(tmp_path, info, 'connectome', 'aseg')
    names = {}
    code = options.python_code('connectome', 'aseg', info, fit, {}).split('yab.plot_connectome')[0]
    exec(code.replace("'m.npy'", repr(str(tmp_path / 'm.npy'))), names)
    assert list(names['matrix'].index) == list(names['matrix'].columns) == yab.get_atlas_regions('aseg', 'subcortical')


def test_render_is_the_same_as_in_python(tmp_path):
    """Verify the way from an upload to the figure."""
    path = tmp_path / 'values.csv'
    path.write_text('region,value\nLeft-Thalamus,1\nRight-Putamen,2\n')
    with TestClient(web.app) as client:
        upload = client.post('/api/upload', files={'files': path.open('rb')}).json()['upload']
        job = client.post('/api/render', json={'upload': upload, 'plot': 'subcortical', 'atlas': 'aseg',
                                               'options': {'views': ['superior'], 'cmap': 'viridis'}}).json()
        while job['state'] in ('queued', 'running'):
            time.sleep(0.2)
            job = client.get(f"/api/jobs/{job['id']}").json()
        assert job['state'] == 'done', job['error']
        (tmp_path / 'app.png').write_bytes(client.get(f"/api/jobs/{job['id']}/output").content)
    yab.plot_subcortical({'Left-Thalamus': 1, 'Right-Putamen': 2}, atlas='aseg', views=['superior'], cmap='viridis',
                         export_path=str(tmp_path / 'python.png'))
    assert np.array_equal(mpimg.imread(tmp_path / 'app.png'), mpimg.imread(tmp_path / 'python.png'))


def test_gpu_reset_is_a_failed_render(tmp_path):
    """Verify that a figure is not trusted after a GPU reset, as tracts can be missing from it, nor after the system
    stopped the render for lack of memory."""
    (tmp_path / 'figure.png').touch()
    (tmp_path / 'result.json').write_text('{"error": null, "warnings": []}')
    log = tmp_path / 'log.txt'
    log.write_text('some other message')
    assert find_problem('figure', tmp_path, 0) is None
    log.write_text('GLDRendererMetal command buffer completion error: victim of GPU error/recovery')
    assert 'graphics card' in find_problem('figure', tmp_path, 0)
    log.write_text('some other message')
    assert 'memory' in find_problem('figure', tmp_path, -9)


def test_online_leaves_out_heavy_atlases():
    """Verify that the online version neither offers nor draws the atlases that take minutes."""
    web.go_online()
    try:
        with TestClient(web.app) as client:
            offered = client.get('/api/options').json()
            assert offered['online'] and 'xtract_medium' not in [a['name'] for a in offered['atlases']['tracts']]
            job = client.post('/api/render', json={'plot': 'tracts', 'atlas': 'xtract_medium'})
            assert job.status_code == 422 and 'takes minutes' in job.json()['detail']
    finally:
        web.app.state.online = False
        atlases.hidden.clear()
