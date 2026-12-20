import gzip
import inspect
import io
import re
import time
from functools import partial
from pathlib import Path

import matplotlib.image as mpimg
import nibabel as nib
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
from counts import Counts
from jobs import Job, Queue, find_problem
from samples import SAMPLES


@pytest.mark.parametrize("name", [n for n, s in SAMPLES.items() if s['make']])
def test_examples(tmp_path, name):
    """Verify that the plot of every example is one the app suggests for its file, the first one for a table or
    matrix, that all names fit its atlas, and that its options make a figure."""
    s = SAMPLES[name]
    info = detect.read_files(tmp_path, s['make'](tmp_path))
    suggested = [(f['plot'], f['atlas']) for f in detect.suggest(tmp_path, info)]
    assert (s['plot'], s.get('atlas')) in (suggested if info['kind'] == 'nifti' else suggested[:1])
    fit = detect.match(tmp_path, info, s['plot'], s.get('atlas'), rename=True)
    assert not fit['error'] and not fit['unknown'] and fit['renamed'] == (name == 'FreeSurfer names')
    options.arguments(s['plot'], s['options'], has_data=True)


def test_names_that_do_not_fit(tmp_path):
    """Verify that names that are not in the atlas are reported, without a hint when none is close."""
    (tmp_path / 'm.csv').write_text('region,t\nL_cuneus,1\nL_insula,2\nL_hippocampus,3\ntotal_volume,4\n')
    info = detect.read_files(tmp_path, ['m.csv'])
    assert detect.match(tmp_path, info, 'cortical', 'aparc')['unknown'] == [
        {'name': 'L_hippocampus', 'hint': None}, {'name': 'total_volume', 'hint': None}]


def test_renames():
    """Verify that names written differently are renamed, but not close spellings, as those can swap the hemispheres,
    nor a name whose region has a value already."""
    names = ['lh_cuneus_thickness', 'rh-Precuneus', 'L_cuneu', 'L_insula', 'lh_insula']
    assert detect.renames(names, atlases.regions('cortical', 'aparc')) == {
        'lh_cuneus_thickness': 'L_cuneus', 'rh-Precuneus': 'R_precuneus'}


@pytest.mark.parametrize("files, n", [
    # aparcstats2table writes a table for each hemisphere, with a row per person. eTIV is in both
    ({'lh.txt': 'lh.aparc\tlh_cuneus_area\tlh_insula_area\teTIV\nmean\t1\t2\t9\n',
      'rh.txt': 'rh.aparc\trh_cuneus_area\trh_insula_area\teTIV\nmean\t3\t4\t9\n'}, 4),
    ({'l.csv': 'region,t\nlh_cuneus,1\nlh_insula,2\n', 'r.csv': 'region,t\nrh_cuneus,3\nrh_insula,4\n'}, 4),
    ({'sides.csv': 'label,hemi,t\ncuneus,left,1\ninsula,left,2\ncuneus,right,3\ninsula,right,4\n'}, 4)])
def test_left_and_right(tmp_path, monkeypatch, files, n):
    """Verify that two tables, or a column for the hemisphere, give every region its value, and that the python code does
    the same."""
    monkeypatch.chdir(tmp_path)
    for name, text in files.items(): Path(name).write_text(text)
    info = detect.read_files(tmp_path, list(files))
    fit = detect.match(tmp_path, info, 'cortical', 'aparc', rename=True)
    assert fit['known'] == n and not fit['error']
    names = {}
    exec(options.python_code('cortical', 'aparc', info, fit, {}, column=info['value_columns'][0]['index']).split('yab.plot_cortical')[0], names)
    assert {k: v for k, v in names['data'].items() if k != 'eTIV' and k != 'index'} == {'L_cuneus': 1, 'L_insula': 2, 'R_cuneus': 3, 'R_insula': 4}


@pytest.mark.parametrize("plot", options.PLOTS)
def test_controls_are_yabplot_parameters(plot):
    """Verify that every control is a parameter of the function, and that only what starts differently than in
    yabplot is in the code."""
    params = inspect.signature(options.PLOTS[plot]).parameters
    assert {c['param'] for c in options.describe()['plots'][plot]['controls']} <= set(params)
    for has_data in (True, False):
        args = options.arguments(plot, {}, has_data)
        assert args['layout'] == (2, 2) and set(args) <= {'layout', *options.START}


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


@pytest.mark.parametrize("name, data", [('cortical thickness', 'data'), ('language network', 'lh'), ('opioid receptors', 'values')])
def test_only_values_between_limits(tmp_path, monkeypatch, name, data):
    """Verify that the code leaves out the values outside of the limits, in a table, on the surface and in a volume."""
    monkeypatch.chdir(tmp_path)
    s, names = SAMPLES[name], {}
    info = detect.read_files(tmp_path, s['make'](tmp_path))
    fit = detect.match(tmp_path, info, s['plot'], s.get('atlas'))
    limits = {'cortical': [None, -0.3], 'vertexwise': [5, None], 'voxelwise': [40, 60]}[s['plot']]
    exec(options.python_code(s['plot'], s.get('atlas'), info, fit, {}, {'keep': limits}, column=1).split(f"yab.plot_{s['plot']}")[0], names)
    kept = nib.load('cut.nii').get_fdata() if data == 'values' else np.array(list(names['data'].values()) if data == 'data' else names['lh'])
    kept = kept[np.isfinite(kept) & (kept != 0)]
    lo, hi = limits
    assert len(kept) > 5 and (lo is None or kept.min() >= lo) and (hi is None or kept.max() <= hi)


def test_render_is_the_same_as_in_python(tmp_path):
    """Verify the way from an upload to the figure and its 3D scene, with an Excel file and names that are renamed,
    and that the data is deleted: its copy when the render ends, the upload when the page asks."""
    path = tmp_path / 'values.xlsx'
    pd.DataFrame({'region': ['Left Thalamus', 'Right-Putamen'], 'value': [1, 2]}).to_excel(path, index=False)
    with TestClient(web.app) as client:
        upload = client.post('/api/upload', files={'files': path.open('rb')}).json()['upload']
        job = client.post('/api/render', json={'upload': upload, 'plot': 'subcortical', 'atlas': 'aseg', 'rename': True,
                                               'options': {'views': ['superior'], 'nan_color': '#cccccc'}}).json()
        while job['state'] in ('queued', 'running') or job['scene'] in ('waiting', 'making'):
            time.sleep(0.2)
            job = client.get(f"/api/jobs/{job['id']}").json()
        assert job['state'] == job['scene'] == 'done', job['error'] or job['scene_error']
        scene = client.get(f"/api/jobs/{job['id']}/scene").content  # the client unpacks it, as a browser does
        assert scene[:4] == b'glTF' and len(scene) == job['scene_size']
        (tmp_path / 'app.png').write_bytes(client.get(f"/api/jobs/{job['id']}/output").content)
        assert {p.name for p in web.app.state.queue.jobs[job['id']].folder.iterdir()} == {'figure.png', 'scene.glb.gz'}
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
const data = await (await fetch('/scene.glb')).arrayBuffer()
showScene(document.getElementById('box'), data, {start: null}).then(save => { window.save = save; window.done = true })</script>"""


def test_3d_view_looks_like_the_figure(tmp_path, monkeypatch):
    """Verify that the 3D view draws yabplot's styles as yabplot does: from the same camera, the image of the browser
    is the same as yabplot's apart from the edges. Needs Chromium: uv run --project web playwright install chromium"""
    sync_api = pytest.importorskip('playwright.sync_api')
    monkeypatch.chdir(tmp_path)
    static = Path(render.__file__).parent / 'static'
    def serve(route):
        path = route.request.url.removeprefix('http://scene')
        if path == '/': return route.fulfill(body=SCENE_PAGE, content_type='text/html')
        if path == '/scene.glb': return route.fulfill(body=gzip.decompress((tmp_path / 'scene.glb.gz').read_bytes()))
        route.fulfill(path=static / path.removeprefix('/static/'))

    with sync_api.sync_playwright() as pw:
        try: browser = pw.chromium.launch()
        except sync_api.Error: pytest.skip('Chromium is not installed')
        page = browser.new_page(viewport={'width': 600, 'height': 600})
        page.route('http://scene/**', serve)
        # a voxelwise plot draws its layers in an order of its own. two blobs, 30 mm above the middle and 40 mm apart
        x, y, z = np.indices((46, 55, 46)) * 4 - np.array([90, 126, 72]).reshape(3, 1, 1, 1)
        blobs = sum(np.exp(-(x ** 2 + (y - side) ** 2 + (z - 30) ** 2) / 300) for side in (-30, 10))
        nib.save(nib.Nifti1Image(blobs, nib.affines.from_matvec(np.eye(3) * 4, [-90, -126, -72])), 'blobs.nii')
        aseg = partial(yab.plot_subcortical, {'Left-Thalamus': 1, 'Left-Putamen': 2, 'Left-Hippocampus': 3}, 'aseg')
        for plot, style, bmesh_style in [(aseg, 'toon', 'default'), (aseg, 'soft', 'glass'), (aseg, 'soft', 'default'),
                                         (aseg, 'sculpted', 'default'), (aseg, 'flat', 'default'),
                                         (partial(yab.plot_voxelwise, 'blobs.nii', 0.2), 'toon', 'default')]:
            plotter = plot(style=style, bmesh_style=bmesh_style, views=['left_lateral'], display_type='object')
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
        # the saved view is transparent, and looks the same on white
        page.evaluate("save().then(png => { const link = document.createElement('a'); link.href = URL.createObjectURL(png); link.download = 'view.png'; link.id = 'saved'; document.body.append(link) })")
        with page.expect_download() as download: page.evaluate("document.getElementById('saved').click()")
        saved = Image.open(download.value.path()).convert('RGBA')
        on_white = Image.alpha_composite(Image.new('RGBA', saved.size, 'white'), saved).convert('RGB').resize((600, 600), Image.BOX)
        assert saved.getpixel((0, 0))[3] == 0 and np.abs(np.asarray(on_white).astype(int) - view).mean() < 1
        browser.close()


def test_gpu_reset_is_a_failed_render(tmp_path):
    """Verify that a figure is not trusted after a GPU reset, as tracts can be missing from it, nor after the system
    stopped the render for lack of memory."""
    (tmp_path / 'figure.png').touch()
    (tmp_path / 'plot.json').write_text('{"error": null, "warnings": []}')
    log = tmp_path / 'log.txt'
    log.write_text('some other message')
    assert find_problem(tmp_path, 0) is None
    log.write_text('GLDRendererMetal command buffer completion error: victim of GPU error/recovery')
    assert 'graphics card' in find_problem(tmp_path, 0)
    log.write_text('some other message')
    assert 'memory' in find_problem(tmp_path, -9)


def test_load_is_what_a_new_figure_waits_for(tmp_path):
    """Verify that the figures before a new one are counted with the seconds they have left, also one whose 3D view is
    still being made, but not the last one of the same page, which a new one replaces."""
    queue, now = Queue(tmp_path, max_waiting=2), time.time()
    for created, state, scene, started in [(1, 'done', 'done', 0), (2, 'done', 'making', now - 6), (3, 'queued', 'waiting', None), (4, 'queued', 'waiting', None)]:
        job = Job(tmp_path, [], 10, id=str(created), state=state, scene=scene, created=created, started=started)
        queue.jobs[job.id] = job
    assert queue.before() == {'ahead': 3, 'wait': 24} and queue.busy()
    assert queue.before(mine='4') == {'ahead': 2, 'wait': 14}
    status = queue.status(queue.jobs['3'])
    assert (status['ahead'], status['wait']) == (1, 4)
    # the page about the server has the numbers of a day, the last hour at the end
    for what, waited, hours_ago in [('done', 0, 30), ('done', 8, 1.5), ('done', 2, 0), ('refused', 0, 0)]:
        queue.note(what, waited, took=5)
        queue.past[-1]['at'] -= hours_ago * 3600
    day = queue.last_day()
    assert day['hours'] == [0] * 22 + [1, 1] and (day['done'], day['refused'], day['waited'], day['longest']) == (2, 1, 5, 8)


def test_totals_survive_a_restart(tmp_path):
    """Verify that a server adds to the totals of the one before it, also while both run, that a damaged table is not
    overwritten, and that nothing is kept without the folder."""
    old, new = Counts(tmp_path), Counts(tmp_path)
    Queue(tmp_path, counts=old).note('done', 8, 5, ['plot cortical', 'atlas aparc'])
    Queue(tmp_path, counts=new).note('done', 2, 5, ['plot voxelwise'])
    old.save(), new.save()
    totals = Counts(tmp_path).totals()
    assert (totals['done'], totals['waited'], totals['longest']) == (2, 5, 8) and len(totals['months']) == 1
    assert sorted(totals['plots']) == [['cortical', 1], ['voxelwise', 1]] and totals['atlases'] == [['aparc', 1]]
    (tmp_path / 'counts.csv').write_text('damaged\n1')
    new.add({'page opened': 1})
    new.save()
    assert (tmp_path / 'counts.csv').read_text() == 'damaged\n1' and new.new
    assert Counts(tmp_path / 'missing').totals() is None and not (tmp_path / 'missing').exists()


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


def test_every_atlas_is_on_the_sources_page():
    """Verify that a new atlas of yabplot gets its licence and what to cite on the page about sources."""
    page = (Path(web.__file__).parent / 'static' / 'sources.html').read_text()
    missing = {a for _, a, _ in atlases.all_atlases() if re.sub(r'_(tiny|small|medium|large)$', '', a) not in page}
    assert not missing, f'add {missing} to static/sources.html'
