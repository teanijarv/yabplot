"""
Runs the generated code in its own process: python render.py

Started by jobs.py in a folder that holds the data files, plot.py, which draws the figure, and scene.py, which makes
the 3D scene (not for every plot). The figure comes first, and the page shows it while the scene is made. In one
process the scene needs no second start of python and finds the atlas in memory.
"""

import base64
import gzip
import json
import struct
import traceback
import warnings
from pathlib import Path

import numpy as np
from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkRenderingCore import VTK_RESOLVE_POLYGON_OFFSET, vtkActor, vtkMapper
from yabplot.scene import get_view_configs


MAX_SCENE = 200e6  # bytes, more than this is too heavy for a browser tab


def export_scene(plotter):
    """Saves the 3D scene as scene.glb.gz. glTF has no place for yabplot's styles, so the lighting of every mesh,
    the lights, the camera and the views are added to it as 'extras' for viewer.js."""
    view = plotter.renderers[0]  # the others hold the color bar
    actors = [a for a in view.actors.values() if isinstance(a, vtkActor) and a.GetVisibility()]
    meshes = [mesh_settings(a) for a in actors]
    camera = view.camera
    scene = {
        'lights': [{'direction': light_direction(light), 'color': [c * light.intensity for c in light.diffuse_color.float_rgb]}
                   for light in view.lights if light.on],
        'two_sided': bool(view.GetTwoSidedLighting()),
        'clipping_expansion': view.GetClippingRangeExpansion(),
        'camera': {'position': camera.position, 'focal_point': camera.focal_point, 'up': camera.up,
                   'parallel_scale': camera.parallel_scale},
        'views': {name: {'pos': cfg['pos'], 'up': cfg['up']} for name, cfg in get_view_configs(None).items()},
    }
    for actor in actors:
        # glTF calls the normals NORMAL (pyvista renames them only when it rotates the scene). VTK leaves them
        # out with flat shading
        normals = actor.mapper.GetInput().GetPointData().GetArray('Normals')
        if normals and actor.prop.interpolation.name != 'FLAT': normals.SetName('NORMAL')
    plotter.export_gltf('scene.gltf', rotate_scene=False)
    plotter.close()

    gltf = json.loads(Path('scene.gltf').read_text())
    nodes = [n for n in gltf['nodes'] if 'mesh' in n]
    counts = [gltf['accessors'][gltf['meshes'][n['mesh']]['primitives'][0]['attributes']['POSITION']]['count'] for n in nodes]
    if counts != [a.mapper.GetInput().GetNumberOfPoints() for a in actors]:
        raise RuntimeError('the meshes of the 3D scene could not be matched with those of the figure.')
    for node, settings in zip(nodes, meshes): node['extras'] = settings

    gltf['scenes'][0]['extras'] = scene
    return pack(gltf)


def pack(gltf):
    """Writes the scene as binary glTF, compressed, and returns its size before that. Positions are rounded to
    1/256 mm and normals to 1/128, which cannot be seen but makes the file of a cortical figure 18 MB, not 72."""
    buffers = [bytearray(base64.b64decode(b['uri'].split(',', 1)[1])) for b in gltf['buffers']]
    for mesh in gltf['meshes']:
        for name, steps in (('POSITION', 256), ('NORMAL', 128)):
            if name not in mesh['primitives'][0]['attributes']: continue
            accessor = gltf['accessors'][mesh['primitives'][0]['attributes'][name]]
            view = gltf['bufferViews'][accessor['bufferView']]
            values = np.frombuffer(buffers[view['buffer']], '<f4', accessor['count'] * 3,
                                   view.get('byteOffset', 0) + accessor.get('byteOffset', 0))
            values[:] = np.round(values * steps) / steps
    # one binary part with all buffers, each padded to 4 bytes
    starts, data = [], bytearray()
    for b in buffers:
        starts.append(len(data))
        data += b + bytes(-len(b) % 4)
    for view in gltf['bufferViews']: view.update(byteOffset=view.get('byteOffset', 0) + starts[view['buffer']], buffer=0)
    gltf['buffers'] = [{'byteLength': len(data)}]
    text = json.dumps(gltf).encode()
    text += b' ' * (-len(text) % 4)
    size = 28 + len(text) + len(data)
    if size > MAX_SCENE:
        raise RuntimeError(f'the 3D scene is too large for a browser ({size / 1e6:.0f} MB). use a smaller atlas '
                           "or a higher threshold, or display_type='interactive' in python.")
    with gzip.open('scene.glb.gz', 'wb', compresslevel=1) as f:
        f.write(struct.pack('<4sIII4s', b'glTF', 2, size, len(text), b'JSON') + text)
        f.write(struct.pack('<I4s', len(data), b'BIN\0') + data)
    return size


def mesh_settings(actor):
    """How VTK lights and draws a mesh: the settings of yabplot's style."""
    prop, mapper = actor.prop, actor.mapper
    shaders = actor.GetShaderProperty()
    code = {'//VTK::Light::Impl': '', '//VTK::Depth::Impl': ''}
    for i in range(shaders.GetNumberOfShaderReplacements()):
        name, first, value, every = reference(''), reference(False), reference(''), reference(False)
        shaders.GetNthShaderReplacement(i, name, first, value, every)
        # yabplot only adds code after the lighting and the depth of the fragment shader
        if shaders.GetNthShaderReplacementTypeAsString(i) != 'Fragment' or name.get() not in code:
            raise RuntimeError(f'unknown shader replacement {name.get()}')
        code[name.get()] += value.get().removeprefix(name.get())
    factor, units = reference(0.0), reference(0.0)
    mapper.GetCoincidentTopologyPolygonOffsetParameters(factor, units)
    offset = vtkMapper.GetResolveCoincidentTopology() == VTK_RESOLVE_POLYGON_OFFSET
    return {
        'lighting': bool(prop.lighting),
        'ambient': prop.ambient, 'diffuse': prop.diffuse, 'specular': prop.specular, 'specular_power': prop.specular_power,
        'ambient_color': prop.ambient_color.float_rgb, 'diffuse_color': prop.diffuse_color.float_rgb,
        'specular_color': prop.specular_color.float_rgb,
        'opacity': prop.opacity, 'translucent': bool(actor.GetForceTranslucent()),
        'flat': prop.interpolation.name == 'FLAT',
        'culling': prop.culling,  # 'front' for outlines: only their far side is seen
        'polygon_offset': [factor.get(), units.get()] if offset else None,
        'shader': code['//VTK::Light::Impl'] or None,
        'depth_shader': code['//VTK::Depth::Impl'] or None,  # of the outline of the context brain, behind everything
    }


def light_direction(light):
    """Direction from a light that moves with the camera, in camera coordinates."""
    if light.light_type.name not in ('HEADLIGHT', 'CAMERA_LIGHT'):
        raise RuntimeError(f'the 3D view has no {light.light_type.name}')
    if light.light_type.name == 'HEADLIGHT': return [0.0, 0.0, -1.0]
    direction = [f - p for f, p in zip(light.focal_point, light.position)]
    length = sum(d * d for d in direction) ** 0.5
    return [d / length for d in direction]


def go_first():
    """Asks Linux to stop this render, not the server, when the memory runs out."""
    try: Path('/proc/self/oom_score_adj').write_text('1000')
    except OSError: pass  # not on linux


def run(script):
    """Runs one of the two scripts and writes what came of it next to it (plot.json, scene.json)."""
    result = {'error': None, 'warnings': []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        try:
            names = {'__name__': '__main__'}
            exec(compile(script.read_text(encoding='utf-8'), script.name, 'exec'), names)
            if script.stem == 'scene': result['size'] = export_scene(names['plotter'])
        except Exception as e:
            traceback.print_exc()
            # yabplot explains wrong input with these, anything else is unexpected
            expected = isinstance(e, (ValueError, RuntimeError, FileNotFoundError))
            result['error'] = str(e) if expected else f'{type(e).__name__}: {e}'
    # names that are not in the atlas are listed on the page before the plot
    result['warnings'] = list(dict.fromkeys(
        str(w.message).removeprefix('[WARNING] ') for w in caught
        if 'yabplot' in Path(w.filename).parts and issubclass(w.category, UserWarning)
        and ' names are not regions of ' not in str(w.message)))
    # under its name only once it is whole, as the server looks for it
    Path('result.tmp').write_text(json.dumps(result), encoding='utf-8')
    Path('result.tmp').rename(script.with_suffix('.json'))
    return result['error'] is None


if __name__ == '__main__':
    go_first()
    if run(Path('plot.py')) and Path('scene.py').exists(): run(Path('scene.py'))
