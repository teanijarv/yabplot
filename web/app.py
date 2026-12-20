"""
Local web app for yabplot: uv run --project web web/app.py

Uploads and figures only live in a temporary folder, which is deleted when the server stops.
With --online it has the limits of a public server (see LIMITS and atlases.HEAVY).
"""

import argparse
import asyncio
import json
import re
import secrets
import shutil
import tempfile
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from pathlib import Path

import yabplot as yab
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import atlases
import detect
import options
from atlases import all_atlases
from counts import Counts
from jobs import FIGURE, SCENE, Queue
from samples import SAMPLES, settings

HERE = Path(__file__).parent
ASSETS = HERE.parent / 'docs' / 'assets'
# a public server is shared and has no graphics card: renders take longer and others wait.
# keep: seconds without use before files are deleted, as visitors' files should not stay long
LIMITS = {'local': {'max_upload': 500e6, 'timeout': 20 * 60, 'max_waiting': None, 'keep': 60 * 60},
          'online': {'max_upload': 100e6, 'timeout': 5 * 60, 'max_waiting': 5, 'keep': 15 * 60}}


def limits():
    return LIMITS['online' if app.state.online else 'local']


def go_online():
    """Uses the limits of a public server and leaves out the atlases that take minutes to draw."""
    app.state.online = True
    atlases.hidden.update(atlases.HEAVY)


@asynccontextmanager
async def lifespan(app):
    root = Path(tempfile.mkdtemp(prefix='yabplot-web-'))
    app.state.uploads = root / 'uploads'
    app.state.uploads.mkdir()
    app.state.counts = Counts(app.state.counts_folder)
    app.state.queue = Queue(root / 'jobs', timeout=limits()['timeout'], max_waiting=limits()['max_waiting'], counts=app.state.counts)

    async def clean_up():
        keep = limits()['keep']
        while True:
            await asyncio.sleep(60)
            app.state.queue.forget(keep)
            app.state.counts.save()
            for folder in app.state.uploads.iterdir():
                if time.time() - folder.stat().st_mtime > keep: shutil.rmtree(folder, ignore_errors=True)
    cleaner = asyncio.create_task(clean_up())
    yield
    cleaner.cancel()
    await app.state.queue.stop()
    app.state.counts.save()
    shutil.rmtree(root, ignore_errors=True)


app = FastAPI(title='yabplot', lifespan=lifespan, docs_url=None, redoc_url=None)
app.state.online = False
app.state.counts_folder = None


@app.middleware('http')
async def no_cache(request, call_next):
    # browsers ask again each time (a short "not changed" if it is the same), so after an update
    # nobody sees the old page, or the new page with the old app.js
    response = await call_next(request)
    response.headers['Cache-Control'] = 'no-cache'
    return response


class Settings(BaseModel):
    upload: str | None = None
    plot: str
    atlas: str | None = None
    category: str | None = None  # for an atlas name that is both cortical and subcortical (aal3)
    column: int | None = None
    rename: bool = False  # the user agreed to rename names that are written differently
    options: dict = {}
    source: dict = {}


def upload_folder(id):
    folder = app.state.uploads / id
    if not re.fullmatch(r'[\w-]+', id) or not folder.is_dir():
        raise HTTPException(404, 'the file is no longer here. upload it again.')
    folder.touch()
    return folder


def load_info(folder):
    return json.loads((folder / '.info.json').read_text())


def describe_upload(folder, names):
    info = detect.read_files(folder, names)
    (folder / '.info.json').write_text(json.dumps(info))
    suggestions = [] if info.get('needs') else detect.suggest(folder, info)
    # without a suggestion, the plot and atlas that the file looks closest to
    closest = {} if suggestions or info.get('needs') else detect.no_suggestion(info)
    # every atlas the names fit, for the atlas menu
    fits = [f for _, f in detect.fits(info)] if suggestions and info['kind'] not in ('nifti', 'gifti') else []
    # files that can join it, in the words of the page
    side = detect.missing_side(info)
    add = 'surface files' if info.get('needs') else f'the table of the {side} hemisphere' if side else None
    return {'upload': folder.name, 'files': names, 'add': add, 'kind': info['kind'], 'summary': detect.summary(info),
            'plots': detect.plots_for(info), 'columns': info.get('value_columns', []), 'suggestions': suggestions, 'fits': fits,
            'builtin_mesh': bool(info.get('builtin_mesh')), 'needs': info.get('needs'),
            'problem': closest.get('problem'), 'closest': {k: closest[k] for k in ('plot', 'atlas', 'category')} if 'plot' in closest else None}


def new_folder():
    folder = app.state.uploads / secrets.token_urlsafe(16)
    folder.mkdir()
    return folder


def clean_name(name):
    """The original file name without anything that could lead to another folder."""
    # browsers send a double quote as %22
    name = (name or '').replace('%22', '"')
    name = re.sub(r'[\x00-\x1f]', '', re.split(r'[\\/]', name)[-1]).strip().lstrip('.')
    return name[-150:] or 'file'


@app.get('/api/options')
def get_options():
    # the page asks this once, when it is opened
    app.state.counts.add({'page opened': 1})
    offered = {c: [{'name': a, 'regions': len(r), 'longest': max(map(len, r))} for _, a, r in all_atlases([c])]
               for c in ('cortical', 'subcortical', 'tracts')}
    return {**options.describe(), 'atlases': offered, 'categories': options.CATEGORIES,
            'online': app.state.online, 'max_upload': limits()['max_upload'], 'keep': limits()['keep'],
            'default_atlas': options.DEFAULT_ATLAS, 'types': detect.TYPES, 'version': yab.__version__,
            'seconds': options.SECONDS,
            'samples': [{'name': n, 'text': s['text']} for n, s in SAMPLES.items()]}


@app.post('/api/upload')
async def upload(files: list[UploadFile], request: Request, add_to: str | None = None):
    """Saves and describes files. With add_to they join an earlier upload, e.g. the surfaces of a GIfTI file
    or the table of the other hemisphere."""
    old = upload_folder(add_to) if add_to else None
    folder, size, max_upload = new_folder(), 0, limits()['max_upload']
    try:
        names = []
        for name in load_info(old)['files'] if old else []:
            shutil.copy(old / name, folder / name)
            names.append(name)
        for f in files:
            name = clean_name(f.filename)
            detect.check_type(name)
            with open(folder / name, 'wb') as out:
                while chunk := await f.read(1 << 20):
                    size += len(chunk)
                    if size > max_upload: raise HTTPException(413, f'the files are larger than {max_upload / 1e6:.0f} MB.')
                    out.write(chunk)
            if name not in names: names.append(name)
        return await asyncio.to_thread(describe_upload, folder, names)
    except Exception as e:
        shutil.rmtree(folder, ignore_errors=True)
        if isinstance(e, detect.FileError): raise HTTPException(422, str(e)) from None
        raise


@app.post('/api/sample/{name}')
def sample(name: str):
    if name not in SAMPLES: raise HTTPException(404, 'there is no such example.')
    example, folder = SAMPLES[name], new_folder()
    try: upload = describe_upload(folder, example['make'](folder)) if example['make'] else {'upload': None}
    # ValueError: the file is not the one it was
    except (OSError, ValueError): raise HTTPException(503, 'the data of this example could not be downloaded. try again later.') from None
    # what the page starts from, in place of the first suggestion
    return {**upload, 'start': settings(example)}


def atlas_regions(plot, atlas, category):
    if plot not in options.CATEGORIES: raise HTTPException(404, 'this plot has no atlas.')
    try: category = detect.category_of(plot, atlas, category)
    except detect.FileError as e: raise HTTPException(404, str(e)) from None
    return category, atlases.regions(category, atlas)


@app.get('/api/atlas/{plot}/{atlas}')
def atlas_names(plot: str, atlas: str, category: str | None = None):
    return atlas_regions(plot, atlas, category)[1]


@app.get('/api/atlas/{plot}/{atlas}/template.csv')
def atlas_template(plot: str, atlas: str, category: str | None = None):
    """A table with every name of the atlas and an empty column for the values."""
    category, names = atlas_regions(plot, atlas, category)
    lines = ['tract,value' if category == 'tracts' else 'region,value'] + [f'{n},' for n in names]
    return Response('\n'.join(lines) + '\n', media_type='text/csv',
                    headers={'Content-Disposition': f'attachment; filename="{atlas}_template.csv"'})


@app.delete('/api/upload/{id}')
def delete_upload(id: str):
    """Deletes an upload the page no longer needs: another file is used, or the tab is closed."""
    shutil.rmtree(upload_folder(id))


@app.get('/api/upload/{id}/{name}')
def get_file(id: str, name: str):
    folder = upload_folder(id)
    if name not in load_info(folder)['files']: raise HTTPException(404, 'there is no such file.')
    return FileResponse(folder / name, filename=name)


def check_settings(s):
    if s.plot not in options.PLOTS: raise HTTPException(422, 'choose a plot.')
    info = folder = None
    if s.upload:
        folder = upload_folder(s.upload)
        info = load_info(folder)
        columns = [c['index'] for c in info.get('value_columns', [])]
        if columns and s.column not in columns: s.column = columns[0]
    elif s.plot in ('voxelwise', 'vertexwise'):
        raise HTTPException(422, f'a {s.plot} plot needs a file.')
    if s.plot in options.CATEGORIES:
        s.atlas = s.atlas or options.DEFAULT_ATLAS[s.plot]
        try: s.category = detect.category_of(s.plot, s.atlas, s.category)
        except detect.FileError as e: raise HTTPException(422, str(e)) from None
    return folder, info


@app.post('/api/match')
def match(s: Settings):
    """How the file fits the chosen plot and atlas."""
    folder, info = check_settings(s)
    if not info: return None
    return detect.match(folder, info, s.plot, s.atlas, s.column, s.rename, s.category)


@app.post('/api/render')
async def render(s: Settings):
    folder, info = check_settings(s)
    fit = await asyncio.to_thread(detect.match, folder, info, s.plot, s.atlas, s.column, s.rename, s.category) if info else None
    if fit and fit['error']: raise HTTPException(422, fit['error'])
    if app.state.queue.busy():
        app.state.queue.note('refused')
        raise HTTPException(503, 'many figures are waiting already. try again in a minute.')
    try:
        code, scene = (options.python_code(s.plot, s.atlas, info, fit, s.options, s.source, s.column, view3d, s.category)
                       for view3d in (False, True))
        expected = options.seconds(s.plot, s.atlas, s.options)
    except (ValueError, TypeError, KeyError) as e: raise HTTPException(422, str(e)) from None
    # what yabplot may have to download first
    bmesh = s.source.get('surface') or s.options.get('bmesh') or s.options.get('bmesh_type') or 'midthickness'
    resources = [f'bmesh-{bmesh}'] if bmesh in options.BMESHES else []
    if s.plot in options.CATEGORIES: resources.insert(0, f'{s.category}-{s.atlas}')
    job = app.state.queue.add(code, scene, [folder / n for n in info['files']] if info else [], resources, expected,
                              [f'plot {s.plot}'] + [f'atlas {s.atlas}'] * (s.plot in options.CATEGORIES))
    return {**app.state.queue.status(job), 'code': code}


@app.get('/api/load')
def load(mine: str | None = None):
    """How busy the server is: what a new figure of a page would wait for, without the last one of that page."""
    return {**app.state.queue.before(mine=mine), 'full': app.state.queue.busy()}


@app.get('/api/server')
def server():
    """For the page about the server: what it does now, and numbers of the last 24 hours."""
    return {**load(), **app.state.queue.last_day(), 'online': app.state.online}


@app.get('/api/totals')
def totals():
    """For the same page: the numbers since the app went online, or None if this server does not keep them."""
    return app.state.counts.totals()


def get_job(id):
    job = app.state.queue.jobs.get(id)
    if job is None: raise HTTPException(404, 'this figure is no longer here. plot again.')
    return job


@app.get('/api/jobs/{id}')
def job_status(id: str):
    return app.state.queue.status(get_job(id))


@app.delete('/api/jobs/{id}')
async def cancel_job(id: str):
    job = get_job(id)
    app.state.queue.cancel(job)
    return app.state.queue.status(job)


@app.get('/api/jobs/{id}/output')
def job_output(id: str):
    job = get_job(id)
    if job.state != 'done': raise HTTPException(409, 'the figure is not ready.')
    return FileResponse(job.folder / FIGURE, media_type='image/png')


@app.get('/api/jobs/{id}/scene')
def job_scene(id: str):
    job = get_job(id)
    if job.scene != 'done': raise HTTPException(409, 'the 3D view is not ready.')
    return FileResponse(job.folder / SCENE, media_type='model/gltf-binary', headers={'Content-Encoding': 'gzip'})


@app.get('/favicon.svg')
def favicon():
    return FileResponse(ASSETS / 'favicon.svg')


app.mount('/', StaticFiles(directory=HERE / 'static', html=True), name='static')


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description='yabplot in the browser')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--no-browser', action='store_true', help='do not open a browser window')
    parser.add_argument('--online', action='store_true', help='limits for a public server, e.g. no atlases that take minutes')
    parser.add_argument('--counts', metavar='FOLDER', help='keep totals per day in this folder, if it is there (counts.csv)')
    args = parser.parse_args()
    if args.online: go_online()
    app.state.counts_folder = args.counts
    if args.counts: print(f'totals are kept in {args.counts}' if Counts(args.counts).file else f'no totals are kept: {args.counts} is missing, or cannot be written')
    if not args.no_browser:
        threading.Timer(1.5, webbrowser.open, [f'http://{args.host}:{args.port}']).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level='warning')


if __name__ == '__main__':
    print('starting yabplot, press ctrl+c to stop')
    main()
