import os
import functools
import numpy as np
import pyvista as pv
import warnings
from collections import OrderedDict

from .mesh import make_outline_mesh, find_region_contacts, make_structure_outline

# 2D-looking styles, these have an outline by default
OUTLINED_STYLES = ('flat', 'toon')

# shading that is not possible with the lighting parameters, done for each pixel on the graphics card.
# normalVCVSOutput is the direction of the surface as seen from the camera (z = towards the camera)
SHADERS = {
    # two steps of shadow, with the light from the upper left
    'toon': '''
        float light = dot(normalVCVSOutput, normalize(vec3(-0.35, 0.45, 1.0)));
        float shade = 0.80 + 0.11 * smoothstep(0.335, 0.365, light) + 0.09 * smoothstep(0.665, 0.695, light);
        gl_FragData[0].rgb = ambientColor * shade;
    ''',
    # darker where the surface turns away
    'soft': '''
        gl_FragData[0].rgb = ambientColor * mix(0.5, 1.0, smoothstep(0.0, 0.85, abs(normalVCVSOutput.z)));
    ''',
    # clear in the middle, darker and less transparent towards the edges
    'glass': '''
        float rim = pow(1.0 - abs(normalVCVSOutput.z), 2.5);
        gl_FragData[0] = vec4(0.5 * ambientColor, min(gl_FragData[0].a * (0.2 + 3.7 * rim), 1.0));
    ''',
    # context brain in 'toon': the two steps of shadow, stronger so they show through
    'toon_context': '''
        float light = dot(normalVCVSOutput, normalize(vec3(-0.35, 0.45, 1.0)));
        float shade = 0.50 + 0.275 * smoothstep(0.335, 0.365, light) + 0.225 * smoothstep(0.665, 0.695, light);
        gl_FragData[0].rgb = ambientColor * shade;
    ''',
    # context brain in 'soft': a haze, denser towards the edges
    'haze': '''
        float rim = pow(1.0 - abs(normalVCVSOutput.z), 2.0);
        gl_FragData[0] = vec4(ambientColor, min(gl_FragData[0].a * (0.5 + 4.0 * rim), 1.0));
    ''',
}

# context brain per style: its shader, and an outline around the outside or also along the folds
CONTEXT_SHADERS = {'toon': 'toon_context', 'soft': 'haze'}
CONTEXT_OUTLINES = {'toon': 'outside', 'flat': 'folds'}

def get_shading_preset(style_name):
    """
    Returns a dictionary of lighting parameters for pyvista.add_mesh.

    Styles:
    - 'default': Balanced, no shine.
    - 'matte':   (Soft) High ambient, low contrast. Good for reading atlas colors.
    - 'sculpted':(Hard) Stronger shadows, higher contrast. Good for showing anatomy.
    - 'soft':    Darker towards the edges and folds, without a light direction (see SHADERS).
    - 'flat':    No lighting, only the colors.
    - 'toon':    Stepped shadows, like in a cartoon (see SHADERS).
    """
    # ambient + 0.9 * diffuse is about 1, so that the brightest parts show the true color
    presets = {
        'default': {
            'lighting': True,
            'specular': 0.0,
            'ambient': 0.65,
            'diffuse': 0.4,
            'specular_power': 15
        },
        # very bright shadows
        'matte': {
            'lighting': True,
            'specular': 0.0,
            'ambient': 0.82,
            'diffuse': 0.2,
            'specular_power': 0
        },
        # slight shime, dark shadows, strong directional light
        'sculpted': {
            'lighting': True,
            'specular': 0.05,
            'ambient': 0.46,
            'diffuse': 0.6,
            'specular_power': 10
        },
        # flat 2D
        'flat': {
            'lighting': False,
            'ambient': 1.0,
            'diffuse': 0.0,
            'specular': 0.0
        },
        # only the plain color, the shading is added by a shader
        'soft': {
            'lighting': True,
            'ambient': 1.0,
            'diffuse': 0.0,
            'specular': 0.0
        },
        'toon': {
            'lighting': True,
            'ambient': 1.0,
            'diffuse': 0.0,
            'specular': 0.0
        }
    }

    if style_name not in presets:
        print(f"Warning: Style '{style_name}' not found. Using 'default'. Options: {list(presets.keys())}")
        return presets['default']

    return presets[style_name]

def get_view_configs(view_names):
    all_views = {
        'left_lateral':  {'pos': (-1, 0, 0), 'up': (0, 0, 1), 'side': 'L'},
        'right_lateral': {'pos': (1, 0, 0),  'up': (0, 0, 1), 'side': 'R'},
        'left_medial':   {'pos': (1, 0, 0),  'up': (0, 0, 1), 'side': 'L'},
        'right_medial':  {'pos': (-1, 0, 0), 'up': (0, 0, 1), 'side': 'R'},
        'superior':      {'pos': (0, 0, 1),  'up': (0, 1, 0), 'side': 'both'},
        'inferior':      {'pos': (0, 0, -1), 'up': (0, 1, 0), 'side': 'both'},
        'anterior':      {'pos': (0, 1, 0),  'up': (0, 0, 1), 'side': 'both'},
        'posterior':     {'pos': (0, -1, 0), 'up': (0, 0, 1), 'side': 'both'}
    }
    if view_names is None: return all_views
    # your own cameras: {name: {'pos': (x, y, z), 'up': (x, y, z), 'side': 'L' | 'R' | 'both'}}
    if isinstance(view_names, dict):
        for name, cfg in view_names.items():
            if not isinstance(cfg, dict) or not {'pos', 'up'} <= set(cfg) or \
                    cfg.get('side', 'both') not in ('L', 'R', 'both'):
                raise ValueError(f"view {name!r} must be a dict with 'pos', 'up' and optionally "
                                 f"'side' ('L', 'R' or 'both'), e.g. "
                                 f"{{'pos': (-1, 1, 0.5), 'up': (0, 0, 1), 'side': 'both'}}.")
        return {name: {'side': 'both', **cfg} for name, cfg in view_names.items()}
    if isinstance(view_names, str): view_names = [view_names]
    unknown = [k for k in view_names if k not in all_views]
    if unknown or not view_names:
        raise ValueError(f"unknown views {unknown}. Options: {list(all_views)}, "
                         f"or a dict of your own cameras.")
    return {k: all_views[k] for k in view_names}

def prepare_plotter(ax, display_type, sel_views, layout, figsize, view_width=3.5, cbar=True):
    """
    consolidates the logic for setting up the matplotlib figure/axis
    and determining the optimal pyvista window size.
    view_width: inches per view of an automatic matplotlib figure (wider leaves room for labels).
    cbar: only checked here, before a figure is made.
    """
    import matplotlib.pyplot as plt

    # reject unknown display types with a clear message
    valid_types = ['matplotlib', 'interactive', 'pyvista', 'object']
    if display_type not in valid_types:
        raise ValueError(
            f"invalid display_type {display_type!r}. supported options are: "
            f"{', '.join(repr(t) for t in valid_types)}. "
            f"for the older 'static' or 'none' behavior, use 'pyvista'."
        )
    if cbar not in (True, False, 'hidden'):
        raise ValueError(f"invalid cbar {cbar!r}. supported options are: True, False, 'hidden'.")

    # handle legacy pixel values (safety check)
    if figsize is not None:
        if figsize[0] > 100 or figsize[1] > 100:
            import warnings
            warnings.warn(
                f"figsize {figsize} seems to be in pixels (legacy). "
                f"automatically converting to inches (dividing by 100)."
            )
            figsize = (figsize[0] / 100, figsize[1] / 100)

    # handle case where user provides their own matplotlib axis
    if ax is not None:
        display_type = 'matplotlib'
        # detect the aspect ratio of the user's axis to prevent distortion
        try:
            bbox = ax.get_window_extent().transformed(ax.figure.dpi_scale_trans.inverted())
            ax_w, ax_h = bbox.width, bbox.height
            # use 1500px as a high-quality base for the render
            scale_f = 1500 / max(ax_w, ax_h)
            figsize = (int(ax_w * scale_f), int(ax_h * scale_f))
        except:
            # fallback if axis geometry isn't available yet
            figsize = (1000, 600)

    # handle automatic matplotlib figure creation
    if display_type == 'matplotlib' and ax is None:
        if figsize is not None:
            # respect explicit user figsize (inches)
            fig_w, fig_h = figsize
            figsize_px = (int(fig_w * 200), int(fig_h * 200))
        else:
            # calculate optimal figsize based on views
            n_v = len(sel_views)
            if layout: nr, nc = layout
            else:
                if n_v <= 1: nr, nc = 1, 1
                elif n_v <= 4: nr, nc = 1, n_v
                elif n_v <= 6: nr, nc = 2, 3
                else: nr, nc = int(np.ceil(n_v/4)), 4
            # base unit: 3.5x3 inches per subplot
            fig_w, fig_h = nc * view_width, nr * 3.0
            figsize_px = (int(fig_w * 200), int(fig_h * 200))

        # use 150 dpi for manageable notebook display size
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
        figsize = figsize_px

    # handle non-matplotlib modes with provided figsize
    elif figsize is not None and display_type != 'matplotlib':
        # convert user inches to pyvista pixels
        figsize = (int(figsize[0] * 200), int(figsize[1] * 200))

    return ax, display_type, figsize

@functools.cache
def edge_smoothing():
    # 'fxaa', or 'ssaa' where vtk draws through egl/osmesa (linux without a screen): pyvista swaps
    # fxaa for ssaa there anyway, with a warning on every figure
    from pyvista.plotting.utilities.gl_checks import uses_egl
    return 'ssaa' if uses_egl() else 'fxaa'

def setup_plotter(sel_views, layout, figsize, display_type, needs_bottom_row=True, cbar=True):
    """
    initializes the pyvista plotter with the correct shape and window size. the bottom row for the
    colorbars is left out with cbar=False, and kept empty with cbar='hidden'.
    """
    if cbar == 'hidden': needs_bottom_row = True
    elif not cbar: needs_bottom_row = False

    n = len(sel_views)
    if layout is None:
        if n <= 1: base_layout = (1, 1)
        elif n <= 4: base_layout = (1, n)
        elif n <= 6: base_layout = (2, 3)
        else: base_layout = (int(np.ceil(n/4)), 4)
    else: base_layout = layout

    nrows_geo, ncols_geo = base_layout

    # calculate cell-based window size if not provided
    cell_w, cell_h = 300, 250

    if needs_bottom_row and display_type != 'matplotlib':
        nrows, ncols = nrows_geo + 1, ncols_geo
        groups = [(nrows - 1, slice(0, ncols))]
        row_weights = [1.0] * nrows_geo + [0.2]
        win_w = ncols * cell_w
        win_h = (nrows_geo * cell_h) + (cell_h * 0.2)
    else:
        nrows, ncols = nrows_geo, ncols_geo
        groups = None
        row_weights = None
        win_w = ncols * cell_w
        win_h = nrows * cell_h

    actual_size = figsize if figsize is not None else (int(win_w), int(win_h))

    # ensure high quality by forcing off-screen for non-interactive modes
    plotter = pv.Plotter(shape=(nrows, ncols), groups=groups, row_weights=row_weights,
                         off_screen=(display_type != 'interactive'),
                         window_size=actual_size, border=False)
    plotter.set_background('white')
    # pyvista's 8x multisampling doubles the render time without a graphics card, and there drops
    # the see-through brain behind depth-peeled meshes. the scale=5 screenshot of 'matplotlib' is
    # smooth without it; the window-size pictures of 'pyvista' and 'object' get the cheap fxaa
    if display_type == 'matplotlib': plotter.disable_anti_aliasing()
    elif display_type != 'interactive': plotter.enable_anti_aliasing(edge_smoothing())
    return plotter, ncols, nrows

def add_shader(actor, name):
    """
    Adds the shading of SHADERS to an actor. Does nothing for the styles that only need lighting parameters.
    """
    if name not in SHADERS: return
    # plain lines have no surface to shade, they keep their colors
    if actor.mapper.dataset.n_lines > 0 and not actor.prop.render_lines_as_tubes: return
    actor.prop.interpolation = 'phong'
    actor.prop.lighting = True
    actor.prop.ambient, actor.prop.diffuse, actor.prop.specular = 1.0, 0.0, 0.0
    actor.GetShaderProperty().AddFragmentShaderReplacement(
        '//VTK::Light::Impl', True, '//VTK::Light::Impl\n' + SHADERS[name], False)

def add_mesh_once(plotter, actors, mesh, style=None, **kwargs):
    """
    Adds a mesh to the active view, with the shading of `style`. A mesh that is already in another
    view gets the same actor again, so the graphics card keeps one copy of it and not one per view.
    actors: a dict for the plot, that holds the actors by mesh (keep the meshes for the plot), or
    None for an actor in each view.
    """
    actor = actors.get(id(mesh)) if actors is not None else None
    if actor is None:
        actor = plotter.add_mesh(mesh, **kwargs)
        add_shader(actor, style)
        if actors is not None:
            actors[id(mesh)] = actor
    else:
        plotter.add_actor(actor, reset_camera=False)
    return actor

def shared_actors(display_type):
    """the dict for add_mesh_once. in 'interactive' the browser may draw the scene (vtk.js), so each
    view keeps its own actors there."""
    return {} if display_type != 'interactive' else None

def add_context_to_view(plotter, bmesh, view_side, alpha, color, bmesh_style='default', style=None,
                        outline=True, **kwargs):
    """
    Adds context mesh. Lighting parameters of `style` are passed via **kwargs. Returns the added actors.

    Styles:
    - 'default': The same transparency everywhere, in the look of `style` (CONTEXT_SHADERS,
                 CONTEXT_OUTLINES). outline=False leaves out the outlines.
    - 'glass':   Clear in the middle and darker towards the edges.
    """
    if bmesh_style not in ('default', 'glass'):
        print(f"Warning: Context brain style '{bmesh_style}' not found. Using 'default'. Options: ['default', 'glass']")
    actors = []
    if not bmesh: return actors
    shader = 'glass' if bmesh_style == 'glass' else CONTEXT_SHADERS.get(style)
    lines = CONTEXT_OUTLINES.get(style) if outline and bmesh_style != 'glass' else None
    for h, mesh in bmesh.items():
        if (view_side == 'L' and h == 'R') or (view_side == 'R' and h == 'L'): continue
        actor = plotter.add_mesh(mesh, color=color, opacity=alpha,
                                 smooth_shading=True, show_edges=False,
                                 **kwargs)
        if shader == 'glass':
            actor.prop.culling = 'back'
        # transparency set in the shader
        if shader in ('glass', 'haze'):
            actor.ForceTranslucentOn()
        add_shader(actor, shader)
        actors.append(actor)
        if lines:
            actors += add_context_outline(plotter, mesh, color, folds=(lines == 'folds'))
    return actors

def push_back(actor, near, far):
    """
    Draws an actor behind everything else by moving its depth from [0, 1] into [near, far].
    """
    actor.GetShaderProperty().AddFragmentShaderReplacement(
        '//VTK::Depth::Impl', True,
        f'//VTK::Depth::Impl\ngl_FragDepth = {near} + {far - near} * gl_FragCoord.z;\n', False)

# outline shells of the last context brains, kept with their mesh so its id isn't reused
_CONTEXT_SHELLS = OrderedDict()
_CONTEXT_SHELLS_LIMIT = 8

def add_context_outline(plotter, mesh, color, folds=False, line_width=0.5):
    """
    Outline of the context brain behind the data: a copy of the brain that only writes depth, and
    the outline shell in a darker `color`. Only the outer outline shows, or also the folds with
    `folds`. Returns the added actors.
    """
    key = (id(mesh), mesh.n_points, hash(np.asarray(mesh.points)[::101].tobytes()), line_width)
    if key in _CONTEXT_SHELLS:
        _CONTEXT_SHELLS.move_to_end(key)
    else:
        _CONTEXT_SHELLS[key] = (mesh, make_outline_mesh(mesh, line_width))
        if len(_CONTEXT_SHELLS) > _CONTEXT_SHELLS_LIMIT:
            _CONTEXT_SHELLS.popitem(last=False)
    shell = _CONTEXT_SHELLS[key][1]

    # own name, the default (from the mesh) would take the fill's place in plotter.actors
    brain = plotter.add_mesh(mesh, color=color, lighting=False, reset_camera=False,
                             name=f'context_depth_{id(mesh)}')
    # alpha 0 isn't drawn at all
    brain.GetShaderProperty().AddFragmentShaderReplacement(
        '//VTK::Light::Impl', True, '//VTK::Light::Impl\ngl_FragData[0].a = 0.0001;\n', False)
    push_back(brain, 0.998, 0.999)
    # translucent pass, an opaque line breaks the depth peeling of the fill
    line = plotter.add_mesh(shell, color=np.array(pv.Color(color).float_rgb) * 0.65, lighting=False,
                            culling='front', reset_camera=False)
    line.ForceTranslucentOn()
    push_back(line, *((0.998, 0.999) if folds else (0.999, 1.0)))
    # same framing as without outline
    line.UseBoundsOff()
    return [brain, line]

def get_outline_kwargs(outline, style, line_width=0.6):
    """
    Returns the settings of the outline as a dictionary, or None if there should be no outline.
    """
    if outline is None:
        outline = style in OUTLINED_STYLES
    if outline is False:
        return None
    kwargs = {'color': 'black', 'line_width': line_width, 'lighting': False}
    if isinstance(outline, dict):
        kwargs.update(outline)
    return kwargs

def add_outline_to_view(plotter, mesh, line_width, depth_offset=0, culling='front', border_width=None,
                        shell=None, **kwargs):
    """
    Adds an outline around a closed mesh: a slightly larger copy that only shows its far side,
    so it looks right from any angle.

    With a depth_offset (about 200 per mm) the outline is drawn as if it was further away. This way
    tubes that run close to each other get one common outline instead of one each.
    shell: the larger copy, if already made with make_outline_mesh (for a mesh in several views).
    """
    if shell is None:
        shell = make_outline_mesh(mesh, line_width)
    actor = plotter.add_mesh(shell, culling=culling, reset_camera=False, **kwargs)
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, depth_offset)
    # same camera framing with and without an outline
    actor.UseBoundsOff()
    return actor

def add_region_outlines_to_view(plotter, meshes, line_width, border_width=None, depth_offset=-60,
                                **kwargs):
    """
    Adds one outline around each structure and a line along the borders between its regions.
    Widths are in mm for a view of the whole brain and scale with the view, so call it after
    the camera is set. Returns the added actors.
    """
    contacts = find_region_contacts(meshes)
    scale = 2 * plotter.camera.parallel_scale / 200
    actors = []

    for k in range(len(contacts['surfaces'])):
        shell = make_structure_outline(contacts, k, line_width * scale)
        if shell.n_cells == 0:
            continue
        actor = plotter.add_mesh(shell, culling='front', reset_camera=False, **kwargs)
        actor.UseBoundsOff()
        actors.append(actor)

    if contacts['lines'] is not None:
        width = (0.6 * line_width if border_width is None else border_width) * scale
        tubes = contacts['lines'].strip().tube(radius=width / 2, n_sides=6)
        actor = plotter.add_mesh(tubes, reset_camera=False, **kwargs)
        actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
        actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, depth_offset)
        actor.UseBoundsOff()
        actors.append(actor)
    return actors

def set_camera(plotter, view_cfg, zoom=1.0, distance=200):
    plotter.camera.position = tuple(p * distance for p in view_cfg['pos'])
    plotter.camera.focal_point = (0, 0, 0)
    plotter.camera.up = view_cfg['up']
    plotter.camera.parallel_projection = True
    plotter.reset_camera()
    plotter.camera.zoom(zoom)

def add_colorbars(plotter, mappers, titles):
    """
    Adds unified, cleanly formatted colorbars to the bottom row of the plot.
    """
    plotter.subplot(plotter.shape[0] - 1, 0)
    num_bars = len(mappers)

    # calculate dynamic sizing based on window aspect ratio
    width_px, height_px = plotter.window_size
    aspect_ratio = width_px / height_px
    cb_width = 0.35 if aspect_ratio > 1.5 else 0.60
    pos_x = (1.0 - cb_width) / 2.0
    cb_height = 0.2

    if num_bars == 1:
        positions_y = [0.15]
        cb_height = 0.4
    elif num_bars == 2:
        positions_y = [0.5, 0.01]
    else:
        positions_y = np.linspace(0.35, 0.05, num_bars)

    for i, (mapper, title) in enumerate(zip(mappers, titles)):
        plotter.add_scalar_bar(
            mapper=mapper, title=title, vertical=False,
            position_x=pos_x, position_y=positions_y[i],
            height=cb_height, width=cb_width, color='black',
            title_font_size=7, label_font_size=7, n_labels=3, fmt="%g"
        )

def take_screenshot(plotter, size, max_size=16384):
    """
    a screenshot of the plotter at `size` (width, height in pixels, any size), drawn once in a
    window of that size. faster than vtk's tiles (its scale), above all without a graphics card,
    where every tile draws all meshes again. past max_size pixels, or when the graphics card could
    not draw that size, it is drawn in tiles at the next whole scale (so it comes out bigger).
    """
    w, h = plotter.window_size
    if max(size) <= max_size:
        # pyvista's window_size would also draw the scene
        plotter.render_window.SetSize(*size)
        plotter.render()
        img = plotter.screenshot(transparent_background=True, return_img=True)
        plotter.render_window.SetSize(w, h)
        # the background is white, a picture that failed is black
        if img[..., :3].any():
            return img
    plotter.render()
    scale = int(np.ceil(max(size[0] / w, size[1] / h)))
    return plotter.screenshot(transparent_background=True, return_img=True, scale=scale)

def draws_lines(plotter):
    """whether the plotter draws lines (tracts), whose width is in pixels and not in mm."""
    for renderer in plotter.renderers:
        for actor in renderer.actors.values():
            mesh = getattr(getattr(actor, 'mapper', None), 'dataset', None)
            if isinstance(mesh, pv.PolyData) and mesh.n_lines > 0:
                return True
    return False

def shrink_screenshot(img, k):
    """averages k x k pixel blocks of a screenshot, each channel on its own as matplotlib's imshow
    does, so the figure looks as if imshow had shrunk it. imshow mixes the color under transparent
    pixels (the white background) into the edges, so it has to stay white."""
    if k <= 1: return img
    h, w = img.shape[0] // k * k, img.shape[1] // k * k
    total = np.zeros((h // k, w // k, img.shape[2]), np.uint16)
    for i in range(k):
        for j in range(k):
            total += img[i:h:k, j:w:k]
    return ((total + k * k // 2) // (k * k)).astype(np.uint8)

def finalize_plot(plotter, export_path, display_type, ax=None, cbar=True, cbar_info=None,
                  cbar_kwargs=None, labels=None):
    """
    finalizes the plot by rendering, saving, and returning the requested object.
    cbar: True, False or 'hidden'. a hidden colorbar is not drawn but keeps its room, so the brain
    has the same size and place as in a plot with a colorbar.
    cbar_info: one dict per colorbar, with its mapper, cmap, vminmax and optional title.
    labels: the region labels from labels.start_labels, written on the figure (matplotlib) or shown
    on a click (interactive and object).
    """
    from .labels import find_label_anchors, draw_labels, enable_click_names

    cbar_info = cbar_info if cbar else []
    if cbar == 'hidden':
        # the room of the colorbars, or of one if the plot has none
        cbar_info = cbar_info or [{}]
    elif cbar_info and display_type != 'matplotlib':
        add_colorbars(plotter, [c['mapper'] for c in cbar_info],
                      [c.get('title', '') for c in cbar_info])

    if labels and display_type in ('interactive', 'object'):
        enable_click_names(plotter, labels)
    elif labels and display_type == 'pyvista':
        warnings.warn("labels are not drawn with display_type='pyvista'. Use 'matplotlib' to write "
                      "them on the figure, or 'interactive' to see a region's name on a click.")

    # matplotlib mode: returns (fig, ax) or just ax
    if display_type == 'matplotlib':
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        # take screenshot of the 3d scene, with about twice the pixels the axes get at 300 dpi
        # (matplotlib 3.11 takes much longer to draw bigger pictures): 5 times the window, made
        # `shrink` times smaller
        w, h = plotter.window_size
        box = ax.get_window_extent()
        px_per_inch = ax.figure.dpi * 5 * max(w / box.width, h / box.height)
        shrink = min(16, max(1, int(px_per_inch / 600)))  # the sums fit uint16 up to 16
        if draws_lines(plotter):
            # lines a pixel wide (tracts) need more samples: drawn 5 times bigger, averaged below
            # (after the plotter is closed, which takes less memory)
            plotter.render()
            img = plotter.screenshot(transparent_background=True, return_img=True, scale=5)
            scale = 5 / shrink
        else:
            # surfaces are drawn at the size they are shown (the size shrink_screenshot gives),
            # fxaa smooths their edges
            plotter.enable_anti_aliasing(edge_smoothing())
            img = take_screenshot(plotter, (w * 5 // shrink, h * 5 // shrink))
            scale = img.shape[1] / w
            shrink = 1
        label_views = find_label_anchors(plotter, labels['views']) if labels and ax is not None else None
        plotter.close()

        # convert to matplotlib figure/axis
        ret_ax = ax
        ret_fig = None
        if img is not None and ax is not None:
            img = shrink_screenshot(img, shrink)
            ax.imshow(img)
            ax.axis('off')
            ret_fig = ax.get_figure()

        # add matplotlib colorbar(s)
        if cbar_info and ax is not None:
            try:
                import cmocean
            except ImportError:
                cmocean = None

            from mpl_toolkits.axes_grid1 import make_axes_locatable
            divider = make_axes_locatable(ax)

            for i, info in enumerate(cbar_info):
                cax_pad = 0.3 if i == 0 else 0.8
                cax_container = divider.append_axes("right", size="1%", pad=cax_pad)
                cax_container.axis('off')
                if cbar == 'hidden':
                    continue

                cmap_name = info.get('cmap', 'coolwarm')
                vminmax = info.get('vminmax', [0, 1])
                title = info.get('title', '')
                vmin = vminmax[0] if vminmax[0] is not None else 0
                vmax = vminmax[1] if vminmax[1] is not None else 1

                # attempt to find colormap (including cmocean)
                cmap_obj = None
                try:
                    cmap_obj = plt.get_cmap(cmap_name)
                except:
                    if cmocean and hasattr(cmocean.cm, str(cmap_name)):
                        cmap_obj = getattr(cmocean.cm, str(cmap_name))
                    else:
                        cmap_obj = plt.get_cmap('coolwarm')

                norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
                sm = cm.ScalarMappable(cmap=cmap_obj, norm=norm)
                sm.set_array([])

                cb_height = 0.4
                cb_bottom = (1.0 - cb_height) / 2.0
                cax = cax_container.inset_axes([0, cb_bottom, 1.0, cb_height])

                cbar_opts = {}
                cbar_opts.update(cbar_kwargs or {})
                colorbar = plt.colorbar(sm, cax=cax, **cbar_opts)

                if title:
                    colorbar.set_label(title, fontsize=7)
                colorbar.ax.tick_params(labelsize=7)

        # labels go on last, once the colorbars have taken their room from the axes
        if label_views is not None and ret_fig is not None:
            locator = ax.get_axes_locator()
            if locator:
                canvas = ret_fig.canvas
                renderer = canvas.get_renderer() if hasattr(canvas, 'get_renderer') else ret_fig._get_renderer()
                ax.apply_aspect(locator(ax, renderer))
            else:
                ax.apply_aspect()
            draw_labels(ax, labels, label_views, scale=scale)

        # save the full matplotlib figure if path provided
        if export_path and ret_fig is not None:
            ret_fig.savefig(export_path, bbox_inches='tight', dpi=300, transparent=True)

        return ret_ax

    # interactive mode: opens trame browser viewer
    elif display_type == 'interactive':
        # saving here captures only the 3d scene
        if export_path:
            # outside jupyter the window is not open yet, so there is nothing to capture
            if plotter.off_screen:
                plotter.screenshot(export_path, transparent_background=True, scale=5)
            else:
                warnings.warn(
                    "export_path is ignored with display_type='interactive' outside of jupyter. "
                    "to save the figure, use display_type='matplotlib' or 'pyvista'."
                )
        return plotter.show(jupyter_backend='trame')

    # pyvista mode: returns static jupyter widget (legacy behavior)
    elif display_type == 'pyvista':
        if export_path:
            plotter.screenshot(export_path, transparent_background=True, scale=5)
        out = plotter.show(jupyter_backend='static')
        plotter.close()
        return out

    # object mode: returns raw plotter for manual control
    elif display_type == 'object':
        # user handles rendering/saving themselves
        return plotter
