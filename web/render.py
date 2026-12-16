"""
Runs the generated code in its own process: python render.py figure|scene

Started by jobs.py in a folder that holds plot.py and the data files.
"""

import json
import sys
import traceback
import warnings
from pathlib import Path


def export_scene(plotter):
    """Saves the 3D scene as glTF, with the colors as they are in the figure."""
    for renderer in plotter.renderers:
        for actor in renderer.actors.values():
            mapper = getattr(actor, 'mapper', None)
            # viewers multiply the data colors with the color of the actor, which is light blue by default
            if mapper is not None and mapper.scalar_visibility: actor.prop.color = 'white'
    plotter.export_gltf('scene.gltf')
    plotter.close()


def go_first():
    """Asks Linux to stop this render, not the server, when the memory runs out."""
    try: Path('/proc/self/oom_score_adj').write_text('1000')
    except OSError: pass  # not on linux


def main(kind):
    go_first()
    result = {'error': None, 'warnings': []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            names = {'__name__': '__main__'}
            exec(compile(Path('plot.py').read_text(encoding='utf-8'), 'plot.py', 'exec'), names)
            if kind == 'scene': export_scene(names['plotter'])
        except Exception as e:
            traceback.print_exc()
            # yabplot explains wrong input with these, anything else is unexpected
            expected = isinstance(e, (ValueError, RuntimeError, FileNotFoundError))
            result['error'] = str(e) if expected else f'{type(e).__name__}: {e}'
    result['warnings'] = list(dict.fromkeys(
        str(w.message).removeprefix('[WARNING] ') for w in caught
        if 'yabplot' in Path(w.filename).parts and issubclass(w.category, UserWarning)))
    Path('result.json').write_text(json.dumps(result), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
