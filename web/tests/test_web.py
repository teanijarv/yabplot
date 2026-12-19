import inspect
import io
import re
import time
from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pandas as pd
import pytest
import yabplot as yab
from fastapi.testclient import TestClient
from PIL import Image
from scipy import ndimage

import app as web
import atlases
import detect
import options
import render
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
    assert unknown == ({'L_hippocampus': None, 'total_volume': None} if name == 'wrong names' else {})


def test_renames():
    """Verify that names written differently are renamed, but not close spellings, as those can swap the hemispheres,
    nor a name whose region has a value already."""
    names = ['lh_cuneus_thickness', 'rh-Precuneus', 'L_cuneu', 'L_insula', 'lh_insula']
    assert detect.renames(names, atlases.regions('cortical', 'aparc')) == {
        'lh_cuneus_thickness': 'L_cuneus', 'rh-Precuneus': 'R_precuneus'}


@pytest.mark.parametrize("plot", options.PLOTS)
def test_controls_are_yabplot_parameters(plot):
    """Verify that every control is a parameter of the function, and that defaults are left out of the code."""
    params = inspect.signature(options.PLOTS[plot]).parameters
    controls = options.describe()['plots'][plot]['controls']
    assert {c['param'] for c in controls} <= set(params)
    defaults = {c['param']: c['default'] for c in controls}
    assert options.arguments(plot, defaults, has_data=True) == options.arguments(plot, defaults, has_data=False) == {}


def test_every_parameter_is_shown_or_left_out():
    """Verify that a new parameter of yabplot is not missed: each one is a control, or left out on purpose."""
    shown = {f.__name__: {c['param'] for c in options.CONTROLS[p]} for p, f in options.PLOTS.items()}
    for c in [c for ctls in options.SOURCE_CONTROLS.values() for c in ctls if 'function' in c]:
        shown.setdefault(c['function'], set()).add(c.get('arg', c['param']))
    for function, params in shown.items():
        missing = set(inspect.signature(getattr(yab, function)).parameters) - params - options.SET_BY_APP - options.LEFT_OUT
        assert not missing, f'{function}: add {missing} to CONTROLS or LEFT_OUT in options.py'


def test_subcortical_connectome_has_region_names(tmp_path):
    """Verify that a matrix without names is labelled in the order of the atlas, also for the subcortical aal3,
    which plot_connectome only draws when told its category."""
    np.save(tmp_path / 'm.npy', np.eye(80))
    info = detect.read_files(tmp_path, ['m.npy'])
    fit = detect.match(tmp_path, info, 'connectome', 'aal3', category='subcortical')
    names = {}
    code = options.python_code('connectome', 'aal3', info, fit, {}, category=fit['category'])
    assert "category='subcortical'" in code
    exec(code.split('yab.plot_connectome')[0].replace("'m.npy'", repr(str(tmp_path / 'm.npy'))), names)
    assert list(names['matrix'].index) == list(names['matrix'].columns) == yab.get_atlas_regions('aal3', 'subcortical')


def test_render_is_the_same_as_in_python(tmp_path):
    """Verify the way from an upload to the figure, with an Excel file and names that are renamed, and that the
    data is deleted: its copy when the render ends, the upload when the page asks."""
    path = tmp_path / 'values.xlsx'
    pd.DataFrame({'region': ['Left Thalamus', 'Right-Putamen'], 'value': [1, 2]}).to_excel(path, index=False)
    with TestClient(web.app) as client:
        upload = client.post('/api/upload', files={'files': path.open('rb')}).json()['upload']
        job = client.post('/api/render', json={'upload': upload, 'plot': 'subcortical', 'atlas': 'aseg', 'rename': True,
                                               'options': {'views': ['superior'], 'cmap': 'viridis'}}).json()
        while job['state'] in ('queued', 'running'):
            time.sleep(0.2)
            job = client.get(f"/api/jobs/{job['id']}").json()
        assert job['state'] == 'done', job['error']
        (tmp_path / 'app.png').write_bytes(client.get(f"/api/jobs/{job['id']}/output").content)
        assert [p.name for p in web.app.state.queue.jobs[job['id']].folder.iterdir()] == ['figure.png']
        client.delete(f'/api/upload/{upload}')
        assert client.post('/api/match', json={'upload': upload, 'plot': 'subcortical'}).status_code == 404
    yab.plot_subcortical({'Left-Thalamus': 1, 'Right-Putamen': 2}, atlas='aseg', views=['superior'], cmap='viridis',
                         export_path=str(tmp_path / 'python.png'))
    app, python = mpimg.imread(tmp_path / 'app.png'), mpimg.imread(tmp_path / 'python.png')
    # yabplot's own figures differ by 1/255 in a few pixels from one run to the next
    assert app.shape == python.shape and np.abs(app - python).max() < 1.5 / 255 and (app != python).mean() < 1e-3


SCENE_PAGE = """<script type="importmap">{"imports": {"three": "/static/vendor/three/three.module.min.js"}}</script>
<style>body {margin: 0} canvas {width: 600px; height: 600px}</style><div id="box"></div>
<script type="module">import {showScene} from '/static/viewer.js'
showScene(document.getElementById('box'), '/scene.gltf', {start: null}).then(() => window.done = true)</script>"""


def test_3d_view_looks_like_the_figure(tmp_path, monkeypatch):
    """Verify that the 3D view draws yabplot's styles as yabplot does: from the same camera, the image of the browser
    is the same as yabplot's apart from the edges. Needs Chromium: uv run --project web playwright install chromium"""
    sync_api = pytest.importorskip('playwright.sync_api')
    monkeypatch.chdir(tmp_path)
    static = Path(render.__file__).parent / 'static'
    def serve(route):
        path = route.request.url.removeprefix('http://scene')
        if path == '/': return route.fulfill(body=SCENE_PAGE, content_type='text/html')
        route.fulfill(path=static / path.removeprefix('/static/') if path.startswith('/static/') else tmp_path / 'scene.gltf')

    with sync_api.sync_playwright() as pw:
        try: browser = pw.chromium.launch()
        except sync_api.Error: pytest.skip('Chromium is not installed')
        page = browser.new_page(viewport={'width': 600, 'height': 600})
        page.route('http://scene/**', serve)
        for style, bmesh_style in [('toon', 'default'), ('soft', 'glass'), ('sculpted', 'default')]:
            plotter = yab.plot_subcortical({'Left-Thalamus': 1, 'Left-Putamen': 2, 'Left-Hippocampus': 3}, atlas='aseg',
                                           style=style, bmesh_style=bmesh_style, views=['left_lateral'], display_type='object')
            plotter.window_size = [600, 720]
            figure = plotter.screenshot(return_img=True)[:600]  # above the color bar
            render.export_scene(plotter)
            page.goto('http://scene/')
            page.wait_for_function('window.done')
            view = np.asarray(Image.open(io.BytesIO(page.locator('canvas').screenshot())).convert('RGB'))

            seen = figure.min(axis=2) < 250, view.min(axis=2) < 250
            assert (seen[0] & seen[1]).sum() / (seen[0] | seen[1]).sum() > 0.98, style
            # the two smooth the edges differently
            gray = figure.mean(axis=2)
            edges = ndimage.binary_dilation((np.hypot(ndimage.sobel(gray, 0), ndimage.sobel(gray, 1)) > 40) | (seen[0] ^ seen[1]), iterations=2)
            difference = np.abs(figure.astype(int) - view).max(axis=2)[seen[0] & ~edges]
            assert difference.mean() < 2 and np.percentile(difference, 95) < 6, style
        browser.close()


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
            assert offered['online'] and 'bundleseg_large' not in [a['name'] for a in offered['atlases']['tracts']]
            job = client.post('/api/render', json={'plot': 'tracts', 'atlas': 'bundleseg_large'})
            assert job.status_code == 422 and 'takes minutes' in job.json()['detail']
    finally:
        web.app.state.online = False
        atlases.hidden.clear()


def test_every_atlas_is_on_the_licence_page():
    """Verify that a new atlas of yabplot gets its licence and what to cite on the page about licences."""
    page = (Path(web.__file__).parent / 'static' / 'licences.html').read_text()
    missing = {a for _, a, _ in atlases.all_atlases() if re.sub(r'_(tiny|small|medium|large)$', '', a) not in page}
    assert not missing, f'add {missing} to static/licences.html'
