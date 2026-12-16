import os
import numpy as np
import pyvista as pv
import warnings

from .mesh import (make_outline_mesh, scatter_dots, find_visible_points, find_region_contacts,
                   make_structure_outline)

# 2D-looking styles, these have an outline by default
OUTLINED_STYLES = ('flat', 'toon', 'sketch')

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
}

def get_shading_preset(style_name):
    """
    Returns a dictionary of lighting parameters for pyvista.add_mesh.

    Styles:
    - 'default': Balanced, no shine.
    - 'matte':   (Soft) High ambient, low contrast. Good for reading atlas colors.
    - 'sculpted':(Hard) Stronger shadows, higher contrast. Good for showing anatomy.
    - 'glossy':  (Shiny) Wet/Plastic look with specular highlights.
    - 'soft':    Darker towards the edges and folds, without a light direction (see SHADERS).
    - 'flat':    No lighting, only the colors.
    - 'toon':    Stepped shadows, like in a cartoon (see SHADERS).
    - 'sketch':  Same as 'flat', the plots add the drawing on top of it.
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
        # strong shine, sharp highlights
        'glossy': {
            'lighting': True,
            'specular': 0.3,
            'ambient': 0.46,
            'diffuse': 0.6,
            'specular_power': 30
        },
        # flat 2D
        'flat': {
            'lighting': False,
            'ambient': 1.0,
            'diffuse': 0.0,
            'specular': 0.0
        },
        # flat 2D under the drawn lines and dots
        'sketch': {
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
    return {k: all_views[k] for k in view_names if k in all_views}

def prepare_plotter(ax, display_type, sel_views, layout, figsize):
    """
    consolidates the logic for setting up the matplotlib figure/axis
    and determining the optimal pyvista window size.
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
            fig_w, fig_h = nc * 3.5, nr * 3.0
            figsize_px = (int(fig_w * 200), int(fig_h * 200))

        # use 150 dpi for manageable notebook display size
        fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=150)
        figsize = figsize_px

    # handle non-matplotlib modes with provided figsize
    elif figsize is not None and display_type != 'matplotlib':
        # convert user inches to pyvista pixels
        figsize = (int(figsize[0] * 200), int(figsize[1] * 200))

    return ax, display_type, figsize

def setup_plotter(sel_views, layout, figsize, display_type, needs_bottom_row=True):
    """
    initializes the pyvista plotter with the correct shape and window size.
    """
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

def add_context_to_view(plotter, bmesh, view_side, alpha, color, bmesh_style='default', **kwargs):
    """
    Adds context mesh. Lighting parameters are passed via **kwargs. Returns the added actors.

    Styles:
    - 'default': The same transparency everywhere.
    - 'glass':   Clear in the middle and darker towards the edges.
    """
    if bmesh_style not in ('default', 'glass'):
        print(f"Warning: Context brain style '{bmesh_style}' not found. Using 'default'. Options: ['default', 'glass']")
    actors = []
    if not bmesh: return actors
    for h, mesh in bmesh.items():
        if (view_side == 'L' and h == 'R') or (view_side == 'R' and h == 'L'): continue
        actor = plotter.add_mesh(mesh, color=color, opacity=alpha,
                                 smooth_shading=True, show_edges=False,
                                 **kwargs)
        if bmesh_style == 'glass':
            actor.prop.culling = 'back'
            actor.ForceTranslucentOn()
            add_shader(actor, 'glass')
        actors.append(actor)
    return actors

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

def add_outline_to_view(plotter, mesh, line_width, depth_offset=0, culling='front', border_width=None, **kwargs):
    """
    Adds an outline around a closed mesh: a slightly larger copy that only shows its far side,
    so it looks right from any angle.

    With a depth_offset (about 200 per mm) the outline is drawn as if it was further away. This way
    tubes that run close to each other get one common outline instead of one each.
    border_width (lines between touching regions) is not used here: there are no neighbours.
    """
    actor = plotter.add_mesh(make_outline_mesh(mesh, line_width), culling=culling, reset_camera=False, **kwargs)
    actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
    actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0, depth_offset)
    # same camera framing with and without an outline
    actor.UseBoundsOff()
    return actor

def add_region_outlines_to_view(plotter, meshes, line_width, border_width=None, depth_offset=-60,
                                **kwargs):
    """
    Adds outlines to regions that can touch each other (see `find_region_contacts`): one
    outline around each structure, cut where it would show inside a neighbour, and a line
    along the borders between regions. Returns the added actors.

    The widths (in mm, border_width by default 0.6 times line_width) are for a view 200 mm
    high, about a whole brain, and are scaled with the view, so the lines look as thick when
    a few small regions fill it. Call it after the camera is set. The borders are drawn as if
    they were depth_offset closer (about 200 per mm), so the surface does not cover them.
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

def add_drawing_to_view(plotter, mesh, view_pos, line_width=0.7, color='black', opacity=1.0,
                        dots=True, see_through=False):
    """
    Draws a surface for the 'sketch' style: an outline where it turns out of sight and
    small dots where it turns away from the camera. The drawing only fits the given view.
    With a line_width of 0 only the dots are drawn.

    With see_through, the hidden parts are left out here, as there is no solid surface
    in the scene that would cover them. Returns the added actors.
    """
    view_pos = np.array(view_pos, dtype=float)
    kwargs = dict(color=color, opacity=opacity, lighting=False, reset_camera=False)
    actors = []

    # 1 = facing the camera, 0 = seen edge-on
    mesh = mesh.triangulate()
    mesh['Facing'] = mesh.point_normals @ view_pos

    if line_width > 0:
        outline = mesh.contour([0], scalars='Facing')
        if see_through and outline.n_points > 0:
            # keep only the lines whose points are all visible
            outline['Visible'] = find_visible_points(mesh, outline.points, view_pos).astype(float)
            outline = outline.remove_cells(outline.point_data_to_cell_data()['Visible'] < 1)
        if outline.n_lines > 0:
            tube = outline.strip().tube(radius=line_width / 2, n_sides=8)
            actors.append(plotter.add_mesh(tube, **kwargs))

    if dots:
        points = scatter_dots(mesh, (1 - np.abs(mesh['Facing'])) ** 3)
        if see_through and len(points) > 0:
            points = points[find_visible_points(mesh, points, view_pos)]
        if len(points) > 0:
            # slightly in front of the surface so that they are not hidden by it
            disc = pv.Polygon(radius=0.08, normal=view_pos, n_sides=6)
            discs = pv.PolyData(points + 0.3 * view_pos).glyph(geom=disc, scale=False, orient=False)
            actors.append(plotter.add_mesh(discs, **kwargs))

    return actors

def add_context_drawing_to_view(plotter, bmesh, view_cfg):
    """
    Draws the context mesh for the 'sketch' style, on top of the transparent one.
    """
    actors = []
    if not bmesh: return actors
    for h, mesh in bmesh.items():
        if (view_cfg['side'] == 'L' and h == 'R') or (view_cfg['side'] == 'R' and h == 'L'): continue
        actors += add_drawing_to_view(plotter, mesh, view_cfg['pos'], line_width=0.5,
                                      color='#555555', opacity=0.5, see_through=True)
    return actors

def set_camera(plotter, view_cfg, zoom=1.0, distance=200):
    plotter.camera.position = tuple(p * distance for p in view_cfg['pos'])
    plotter.camera.focal_point = (0, 0, 0)
    plotter.camera.up = view_cfg['up']
    plotter.camera.parallel_projection = True
    plotter.reset_camera()
    plotter.camera.zoom(zoom)

def add_colorbars(plotter, mappers, titles, nrows, figsize):
    """
    Adds unified, cleanly formatted colorbars to the bottom row of the plot.
    """
    plotter.subplot(nrows - 1, 0)

    if figsize is None:
        figsize = plotter.window_size

    valid_mappers = [m for m in mappers if m is not None]
    valid_titles = [t for m, t in zip(mappers, titles) if m is not None]
    num_bars = len(valid_mappers)

    if num_bars == 0:
        return

    # calculate dynamic sizing based on window aspect ratio
    width_px, height_px = figsize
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

    for i, (mapper, title) in enumerate(zip(valid_mappers, valid_titles)):
        plotter.add_scalar_bar(
            mapper=mapper, title=title, vertical=False,
            position_x=pos_x, position_y=positions_y[i],
            height=cb_height, width=cb_width, color='black',
            title_font_size=7, label_font_size=7, n_labels=3, fmt="%g"
        )

def finalize_plot(plotter, export_path, display_type, ax=None, cbar_info=None, cbar_kwargs=None):
    """
    finalizes the plot by rendering, saving, and returning the requested object.
    """

    # matplotlib mode: returns (fig, ax) or just ax
    if display_type == 'matplotlib':
        import matplotlib.pyplot as plt
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        # take screenshot of the 3d scene
        plotter.render()
        img = plotter.screenshot(transparent_background=True, return_img=True, scale=5)
        plotter.close()

        # convert to matplotlib figure/axis
        ret_ax = ax
        ret_fig = None
        if img is not None and ax is not None:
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

                cax_pad = 0.3 if i == 0 else 0.8
                cax_container = divider.append_axes("right", size="1%", pad=cax_pad)
                cax_container.axis('off')
                cb_height = 0.4
                cb_bottom = (1.0 - cb_height) / 2.0
                cax = cax_container.inset_axes([0, cb_bottom, 1.0, cb_height])

                cbar_opts = {}
                cbar_opts.update(cbar_kwargs or {})
                cbar = plt.colorbar(sm, cax=cax, **cbar_opts)

                if title:
                    cbar.set_label(title, fontsize=7)
                cbar.ax.tick_params(labelsize=7)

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
