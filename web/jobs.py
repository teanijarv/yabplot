"""
Render queue. Every render is a separate process, so it can be stopped and cannot take the server down.

A render makes the figure and then its 3D scene. The job is done when the figure is there, and `scene` tells how far
the 3D scene is.
"""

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
FIGURE, SCENE = 'figure.png', 'scene.glb.gz'

# after a GPU reset the figure is saved without an error, but parts of it can be missing
GPU_RESET = re.compile(r'GLDRendererMetal|command buffer completion error|victim of GPU error', re.I)
# yabplot prints this and leaves the region or tract out
NOT_LOADED = re.compile(r'failed to load \w+ mesh.*')


@dataclass
class Job:
    folder: Path
    resources: list
    id: str = field(default_factory=lambda: secrets.token_urlsafe(16))
    state: str = 'queued'  # queued, running, done, failed, cancelled
    error: str = None
    scene: str = None  # waiting (for the figure), making, done, failed, or None for a plot without a 3D view
    scene_error: str = None
    scene_size: int = None  # bytes, before the compression
    warnings: list = field(default_factory=list)
    created: float = field(default_factory=time.time)
    started: float = None
    ended: float = None
    process: object = None

    def working(self):
        """True until the job gives its place to the next one."""
        return self.state in ('queued', 'running') or self.scene == 'making'

    def status(self):
        missing = [r for r in self.resources if not is_downloaded(r)] if self.state == 'running' else []
        seconds = (self.ended or time.time()) - (self.started or self.created)
        return {'id': self.id, 'state': self.state, 'error': self.error, 'warnings': self.warnings,
                'downloading': missing[0] if missing else None, 'seconds': round(seconds, 1),
                'scene': self.scene, 'scene_error': self.scene_error, 'scene_size': self.scene_size}


def is_downloaded(resource):
    """True if yabplot already has this atlas or mesh, e.g. 'tracts-xtract_tiny'."""
    stamp = Path(GOODBOY.path) / resource / '.registry_hash'
    return stamp.exists() and stamp.read_text().strip() == GOODBOY.registry.get(f'{resource}.zip')


def find_problem(folder, returncode, script='plot', output=FIGURE):
    """Reason why a finished figure (or with 'scene' and SCENE the 3D scene) cannot be trusted, or None.
    The return code is None while the render goes on with the 3D scene."""
    log = (folder / 'log.txt').read_text(errors='replace')
    if GPU_RESET.search(log):
        return 'the graphics card was reset during the render, so parts of the figure may be missing. plot again, ' \
               'or use a smaller tract atlas or fewer views.'
    # stopped by the system, as render.py asks to be the first to go when the memory runs out
    if returncode == -9: return 'the server ran out of memory. try fewer views or a smaller atlas.'
    if returncode or not (folder / f'{script}.json').exists():
        return f'the render stopped unexpectedly (exit code {returncode}). it may have run out of memory.'
    error = json.loads((folder / f'{script}.json').read_text())['error']
    if error: return error
    if m := NOT_LOADED.search(log): return f'part of the atlas is missing from the figure: {m[0]}'
    if not (folder / output).exists(): return 'the render finished without a figure.'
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
        ahead = sum(j.working() and j.created < job.created for j in self.jobs.values())
        return {**job.status(), 'ahead': ahead if job.state == 'queued' else 0}

    def add(self, code, scene_code, files, resources):
        job = Job(self.root / secrets.token_hex(8), resources, scene='waiting' if scene_code else None)
        job.folder.mkdir(parents=True)
        (job.folder / 'plot.py').write_text(code, encoding='utf-8')
        if scene_code: (job.folder / 'scene.py').write_text(scene_code, encoding='utf-8')
        for f in files: shutil.copy(f, job.folder / f.name)
        self.jobs[job.id] = job
        task = asyncio.create_task(self._run(job))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return job

    async def _wait_for(self, job, file):
        """Waits until the render has written a file or has ended. Returns why it was stopped, or None."""
        while not (job.folder / file).exists() and job.process.returncode is None:
            if time.time() - job.started > self.timeout:
                job.process.kill()
                await job.process.wait()
                return f'stopped after {self.timeout // 60} minutes. use a smaller atlas or fewer views.'
            await asyncio.sleep(0.1)

    async def _run(self, job):
        try:
            async with self.slots:
                if job.state == 'cancelled': return
                job.state, job.started = 'running', time.time()
                with open(job.folder / 'log.txt', 'wb') as log:
                    job.process = await asyncio.create_subprocess_exec(
                        sys.executable, str(RENDER), cwd=job.folder, stdout=log, stderr=log,
                        # unbuffered, as the log is read while the render goes on with the 3D scene
                        env={**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONIOENCODING': 'utf-8', 'PYTHONUNBUFFERED': '1'})
                    # cancelled while the process was starting
                    if job.state == 'cancelled': job.process.kill()
                    job.error = await self._wait_for(job, 'plot.json')
                    if job.state == 'cancelled': return
                    job.ended = time.time()
                    job.error = job.error or find_problem(job.folder, job.process.returncode)
                    if (job.folder / 'plot.json').exists():
                        job.warnings = json.loads((job.folder / 'plot.json').read_text())['warnings']
                    job.state = 'failed' if job.error else 'done'
                    if job.error or not job.scene: return
                    job.scene = 'making'
                    stopped = await self._wait_for(job, 'scene.json')
                    if job.scene == 'cancelled': return
                    job.scene_error = stopped or find_problem(job.folder, job.process.returncode, 'scene', SCENE)
                    if not job.scene_error: job.scene_size = json.loads((job.folder / 'scene.json').read_text())['size']
                    job.scene = 'failed' if job.scene_error else 'done'
        finally:
            if job.process:
                if job.process.returncode is None: job.process.kill()
                await job.process.wait()
            # the copy of the data goes when the render ends, only the figure and the 3D scene stay
            keep = {FIGURE: job.state == 'done', SCENE: job.scene == 'done'}
            for path in job.folder.iterdir():
                if not keep.get(path.name): shutil.rmtree(path) if path.is_dir() else path.unlink()

    def cancel(self, job):
        if not job.working(): return
        # a figure that is done stays, only its 3D scene is given up
        if job.state == 'done': job.scene = 'cancelled'
        else: job.state, job.ended = 'cancelled', time.time()
        if job.process and job.process.returncode is None: job.process.kill()

    def forget(self, older_than):
        """Deletes the files of finished jobs."""
        for job in [j for j in self.jobs.values() if j.ended and time.time() - j.ended > older_than]:
            shutil.rmtree(job.folder, ignore_errors=True)
            del self.jobs[job.id]

    async def stop(self):
        for job in self.jobs.values(): self.cancel(job)
        await asyncio.gather(*self.tasks, return_exceptions=True)
