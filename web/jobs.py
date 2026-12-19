"""Render queue. Every render is a separate process, so it can be stopped and cannot take the server down."""

import asyncio
import json
import os
import re
import secrets
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from yabplot.data import GOODBOY

RENDER = Path(__file__).parent / 'render.py'
OUTPUT = {'figure': 'figure.png', 'scene': 'scene.gltf'}
MAX_SCENE = 200e6  # bytes, more than this is too heavy for a browser tab

# after a GPU reset the figure is saved without an error, but parts of it can be missing
GPU_RESET = re.compile(r'GLDRendererMetal|command buffer completion error|victim of GPU error', re.I)
# yabplot prints this and leaves the region or tract out
NOT_LOADED = re.compile(r'failed to load \w+ mesh.*')


@dataclass
class Job:
    folder: Path
    kind: str
    resources: list
    id: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    state: str = 'queued'  # queued, running, done, failed, cancelled
    error: str = None
    warnings: list = field(default_factory=list)
    created: float = field(default_factory=time.time)
    started: float = None
    ended: float = None
    process: object = None

    def status(self):
        missing = [r for r in self.resources if not is_downloaded(r)] if self.state == 'running' else []
        seconds = (self.ended or time.time()) - (self.started or self.created)
        return {'id': self.id, 'state': self.state, 'error': self.error, 'warnings': self.warnings,
                'downloading': missing[0] if missing else None, 'seconds': round(seconds, 1)}


def is_downloaded(resource):
    """True if yabplot already has this atlas or mesh, e.g. 'tracts-xtract_tiny'."""
    stamp = Path(GOODBOY.path) / resource / '.registry_hash'
    return stamp.exists() and stamp.read_text().strip() == GOODBOY.registry.get(f'{resource}.zip')


def find_problem(kind, folder, returncode):
    """Reason why a finished render cannot be trusted, or None."""
    log = (folder / 'log.txt').read_text(errors='replace')
    if GPU_RESET.search(log):
        return 'the graphics card was reset during the render, so parts of the figure may be missing. render it again, ' \
               'or use a smaller tract atlas or fewer views.'
    # stopped by the system, as render.py asks to be the first to go when the memory runs out
    if returncode == -9: return 'the server ran out of memory for this figure. try fewer views or a smaller atlas.'
    if returncode != 0 or not (folder / 'result.json').exists():
        return f'the render stopped unexpectedly (exit code {returncode}). it may have run out of memory.'
    error = json.loads((folder / 'result.json').read_text())['error']
    if error: return error
    if m := NOT_LOADED.search(log): return f'part of the atlas is missing from the figure: {m[0]}'
    output = folder / OUTPUT[kind]
    if not output.exists(): return 'the render finished without a figure.'
    if kind == 'scene' and output.stat().st_size > MAX_SCENE:
        return f'the 3D scene is too large for a browser ({output.stat().st_size / 1e6:.0f} MB). use a smaller atlas, ' \
               "or display_type='interactive' in python."
    return None


class Queue:
    def __init__(self, root, at_once=1, timeout=20 * 60, max_waiting=None):
        self.root, self.jobs, self.tasks = root, {}, set()
        self.slots = asyncio.Semaphore(at_once)
        self.timeout, self.max_waiting = timeout, max_waiting

    def busy(self):
        """True if no more renders can wait."""
        waiting = sum(j.state == 'queued' for j in self.jobs.values())
        return self.max_waiting is not None and waiting >= self.max_waiting

    def status(self, job):
        """The state of a job, with the number of renders before it."""
        ahead = sum(j.state in ('queued', 'running') and j.created < job.created for j in self.jobs.values())
        return {**job.status(), 'ahead': ahead if job.state == 'queued' else 0}

    def add(self, kind, code, files, resources):
        job = Job(self.root / secrets.token_hex(8), kind, resources)
        job.folder.mkdir(parents=True)
        (job.folder / 'plot.py').write_text(code, encoding='utf-8')
        for f in files: shutil.copy(f, job.folder / f.name)
        self.jobs[job.id] = job
        task = asyncio.create_task(self._run(job))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job

    async def _run(self, job):
        try:
            async with self.slots:
                if job.state == 'cancelled': return
                job.state, job.started = 'running', time.time()
                with open(job.folder / 'log.txt', 'wb') as log:
                    job.process = await asyncio.create_subprocess_exec(
                        sys.executable, str(RENDER), job.kind, cwd=job.folder, stdout=log, stderr=log,
                        env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONIOENCODING': 'utf-8'})
                    # cancelled while the process was starting
                    if job.state == 'cancelled': job.process.kill()
                    try: await asyncio.wait_for(job.process.wait(), self.timeout)
                    except asyncio.TimeoutError:
                        job.process.kill()
                        await job.process.wait()
                        job.error = f'stopped after {self.timeout // 60} minutes. use a smaller atlas or fewer views.'
                job.ended = time.time()
                if job.state == 'cancelled': return
                job.error = job.error or find_problem(job.kind, job.folder, job.process.returncode)
                if (job.folder / 'result.json').exists():
                    job.warnings = json.loads((job.folder / 'result.json').read_text())['warnings']
                job.state = 'failed' if job.error else 'done'
        finally:
            # the copy of the data goes when the render ends, only the figure or 3D scene stays
            for path in job.folder.iterdir():
                if not (job.state == 'done' and path.name == OUTPUT[job.kind]):
                    shutil.rmtree(path) if path.is_dir() else path.unlink()

    def cancel(self, job):
        if job.state not in ('queued', 'running'): return
        job.state, job.ended = 'cancelled', time.time()
        if job.process and job.process.returncode is None: job.process.kill()

    def forget(self, older_than):
        """Deletes the files of finished jobs."""
        for job in [j for j in self.jobs.values() if j.ended and time.time() - j.ended > older_than]:
            shutil.rmtree(job.folder, ignore_errors=True)
            del self.jobs[job.id]

    async def stop(self):
        for job in self.jobs.values(): self.cancel(job)
        await asyncio.gather(*self.tasks, return_exceptions=True)
