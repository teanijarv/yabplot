"""
Runs the generated code in its own process: python render.py figure|scene

Started by jobs.py in a folder that holds plot.py and the data files.
"""

import json
import sys
import traceback
import warnings
from pathlib import Path

from vtkmodules.vtkCommonCore import reference
from vtkmodules.vtkRenderingCore import VTK_RESOLVE_POLYGON_OFFSET, vtkActor, vtkMapper
from yabplot.scene import get_view_configs


def export_scene(plotter):
    """Saves the 3D scene as glTF. glTF has no place for yabplot's styles, so the lighting of every mesh,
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
    Path('scene.gltf').write_text(json.dumps(gltf))


def mesh_settings(actor):
    """How VTK lights and draws a mesh: the settings of yabplot's style."""
    prop, mapper = actor.prop, actor.mapper
    shaders = actor.GetShaderProperty()
    code = []
    for i in range(shaders.GetNumberOfShaderReplacements()):
        name, first, value, every = reference(''), reference(False), reference(''), reference(False)
        shaders.GetNthShaderReplacement(i, name, first, value, every)
        # yabplot only adds code after the lighting of the fragment shader
        if shaders.GetNthShaderReplacementTypeAsString(i) != 'Fragment' or name.get() != '//VTK::Light::Impl':
            raise RuntimeError(f'unknown shader replacement {name.get()}')
        code.append(value.get().removeprefix('//VTK::Light::Impl'))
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
        'shader': ''.join(code) or None,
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
    # names that are not in the atlas are listed on the page before the plot
    result['warnings'] = list(dict.fromkeys(
        str(w.message).removeprefix('[WARNING] ') for w in caught
        if 'yabplot' in Path(w.filename).parts and issubclass(w.category, UserWarning)
        and ' names are not regions of ' not in str(w.message)))
    Path('result.json').write_text(json.dumps(result), encoding='utf-8')


if __name__ == '__main__':
    main(sys.argv[1])
