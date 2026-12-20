import os
import gc
import re
import random
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
import pyvista as pv
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, to_rgba, to_rgba_array
from matplotlib.pyplot import get_cmap
from scipy import ndimage
from scipy.ndimage import gaussian_filter

from .data import (
    get_surface_paths, _get_bmesh_extra_paths, _resolve_resource_path, _find_cortical_files,
    _find_subcortical_files, _find_tract_files, get_atlas_regions,
    get_available_resources
)

from .utils import (
    load_gii, load_gii2pv, prep_data,
    generate_distinct_colors, parse_lut, widen_equal_limits
)

from .mesh import (
    map_values_to_surface, get_puzzle_pieces, apply_internal_blur,
    apply_dilation, get_smooth_mask, lines_from_streamlines,
    make_cortical_mesh, load_bmesh, extract_polydata, get_region_boundaries, make_outline_mesh,
    _CONTACT_CACHE
)

from .scene import (
    get_view_configs, prepare_plotter, setup_plotter, add_context_to_view,
    set_camera, finalize_plot, get_shading_preset,
    add_shader, get_outline_kwargs, add_outline_to_view, add_region_outlines_to_view, add_mesh_once,
    shared_actors, _CONTEXT_SHELLS
)

from .labels import start_labels, add_label_mesh, label_view_width, region_ids_per_cell, labels_off


def _build_contour_layers(contours, lh_v, lh_f, rh_v, rh_f,
                           tar_labels, lh_vals_raw, rh_vals_raw,
                           lut_ids, lut_names, n_lh):
    """Build a list of (lh_mesh, rh_mesh, kwargs) contour render layers.

    ``contours`` accepts:
    - ``True``: all regions, default style.
    - style-dict (values are primitives): all regions, custom style.
    - list / bool ndarray: those regions, default style.
    - region-dict (all values are dicts): per-region style for listed regions only.

    The lines are drawn as thin tubes (``line_width`` is their diameter in mm), so
    they look the same in every display mode and figure size.
    """
    _BASE = {'color': 'black', 'line_width': 1.0, 'opacity': 1.0, 'include_nan': True,
             'lighting': False}

    # a single region name
    if isinstance(contours, str):
        contours = [contours]

    # name → label-ID lookup (lut_names is a dense list indexed by label ID)
    name_to_id = {name: lid for lid, name in enumerate(lut_names)
                  if name and name != 'Unknown'}

    def _pop_include_nan(d):
        d = d.copy()
        return d.pop('include_nan', _BASE['include_nan']), d

    def _names_to_ids(names):
        unknown = [str(n) for n in names if n not in name_to_id]
        if unknown:
            warnings.warn(f"contours: ignoring region names that are not in the atlas: {unknown}")
        return {name_to_id[n] for n in names if n in name_to_id}

    is_region_dict = (isinstance(contours, dict) and
                      bool(contours) and
                      all(isinstance(v, dict) for v in contours.values()))

    if isinstance(contours, dict) and not is_region_dict and any(isinstance(v, dict) for v in contours.values()):
        raise ValueError(
            "contours dict must be either a style dict (e.g. {'color': 'white'}) or a dict "
            "of region names mapped to style dicts, not a mix of both."
        )

    if contours is True:
        inc_nan, pv_kw = _pop_include_nan(_BASE.copy())
        groups = [(None, inc_nan, pv_kw)]

    elif isinstance(contours, dict) and not is_region_dict:
        inc_nan, pv_kw = _pop_include_nan({**_BASE, **contours})
        groups = [(None, inc_nan, pv_kw)]

    elif is_region_dict:
        from collections import defaultdict
        base_inc_nan, base_pv = _pop_include_nan(_BASE.copy())
        kwargs_groups = defaultdict(list)
        _names_to_ids(contours)  # warns about names that are not in the atlas
        for rname, rkwargs in contours.items():
            inc_nan, pv_kw = _pop_include_nan({**base_pv, 'include_nan': base_inc_nan, **rkwargs})
            key = (tuple(sorted(pv_kw.items())), inc_nan)
            rid = name_to_id.get(rname)
            if rid is not None:
                kwargs_groups[key].append(rid)
        groups = [(set(ids), inc_nan, dict(kw)) for (kw, inc_nan), ids in kwargs_groups.items()]

    else:
        # list of names or boolean mask
        inc_nan, pv_kw = _pop_include_nan(_BASE.copy())
        cr = np.asarray(contours)
        if cr.dtype == bool:
            if len(cr) != len(lut_ids):
                raise ValueError(
                    f"Contours mask length mismatch! The atlas LUT defines {len(lut_ids)} regions, "
                    f"but the mask has {len(cr)}."
                )
            region_ids = {int(i) for i in lut_ids[cr]}
        else:
            region_ids = _names_to_ids(cr)
        groups = [(region_ids, inc_nan, pv_kw)]

    layers = []
    for region_ids_set, inc_nan, pv_kw in groups:
        pv_kw = pv_kw.copy()
        radius = pv_kw.pop('line_width') / 2
        lh_c = get_region_boundaries(lh_v, lh_f, tar_labels[:n_lh],
                                      values=lh_vals_raw, include_nan=inc_nan,
                                      region_ids=region_ids_set)
        rh_c = get_region_boundaries(rh_v, rh_f, tar_labels[n_lh:],
                                      values=rh_vals_raw, include_nan=inc_nan,
                                      region_ids=region_ids_set)
        # thin tubes instead of pixel-wide lines, so the width scales with the brain
        lh_c, rh_c = [c if c is None else c.strip().tube(radius=radius, n_sides=8)
                      for c in (lh_c, rh_c)]
        if lh_c is not None or rh_c is not None:
            layers.append((lh_c, rh_c, pv_kw))
    return layers


def _render_cortical_views(lh_v, lh_f, lh_vals, rh_v, rh_f, rh_vals, is_cat,
                           ax, cbar, cbar_kwargs,
                           views, layout, figsize, cmap, vminmax, nan_color,
                           style, zoom, proc_vertices, display_type, export_path,
                           lut_colors=None, max_id=None,
                           contour_layers=None, outline=None, extra_meshes=None,
                           labels=None, vertex_regions=None):
    """Internal helper to render cortical data. extra_meshes ({'L', 'R'}) are drawn in nan_color.
    labels: the region labels from start_labels, with vertex_regions {'L', 'R'}: the region index of
    each vertex (-1 for none)."""
    extra_meshes = extra_meshes or {}

    # setup colors and vminmax
    n_colors = 256
    if is_cat:
        _lut_colors = to_rgba_array(lut_colors)
        _lut_colors[0] = to_rgba(nan_color)
        cmap = ListedColormap(_lut_colors)
        n_colors = len(_lut_colors)
        vmin, vmax = 0, max_id
    else:
        all_vals = np.concatenate([lh_vals, rh_vals])
        vmin = vminmax[0] if vminmax[0] is not None else np.nanmin(all_vals)
        vmax = vminmax[1] if vminmax[1] is not None else np.nanmax(all_vals)
        vmin, vmax = widen_equal_limits(vmin, vmax)

    # process vertices
    results = []
    for v, f, raw in [(lh_v, lh_f, lh_vals), (rh_v, rh_f, rh_vals)]:
        if proc_vertices == 'sharp':
            # only NaN is missing data; label 0 is the background of atlases and label data
            if is_cat: raw = np.where(np.asarray(raw) == 0, np.nan, raw)
            base, pieces = get_puzzle_pieces(v, f, raw)
            results.append((base, pieces))
        else:
            v_proc = apply_internal_blur(f, raw, iterations=3, weight=0.3) if proc_vertices == 'blur' else raw
            dilated = apply_dilation(f, v_proc, iterations=4)
            o_guide = get_smooth_mask(f, np.where(np.isnan(raw), 0.0, 1.0), iterations=4)

            mesh = make_cortical_mesh(v, f, dilated)
            mesh['Slice_Mask'] = o_guide
            data_p = mesh.clip_scalar(scalars='Slice_Mask', value=0.5, invert=False)
            base_p = mesh.clip_scalar(scalars='Slice_Mask', value=0.5, invert=True)
            if base_p.n_points > 0: base_p['Data'] = np.full(base_p.n_points, np.nan)
            results.append((base_p, [data_p]))
    (lh_base, lh_parts), (rh_base, rh_parts) = results

    # plotter setup
    sel_views = get_view_configs(views)
    ax, display_type, figsize = prepare_plotter(ax, display_type, sel_views, layout, figsize,
                                                label_view_width(labels), cbar)
    plotter, ncols, nrows = setup_plotter(sel_views, layout, figsize, display_type,
                                          needs_bottom_row=not is_cat, cbar=cbar)
    shading_params = get_shading_preset(style)
    outline_kwargs = get_outline_kwargs(outline, style)
    scalar_bar_mapper = None
    # each mesh gets one actor, shown in every view of its hemisphere (see add_mesh_once)
    actors = shared_actors(display_type)
    # the outline of each hemisphere and of the parts that get no data, made once
    if outline_kwargs:
        width = outline_kwargs['line_width']
        brain_shells = {'L': make_outline_mesh(make_cortical_mesh(lh_v, lh_f, lh_vals), width),
                        'R': make_outline_mesh(make_cortical_mesh(rh_v, rh_f, rh_vals), width)}
        extra_shells = {h: make_outline_mesh(m, width) for h, m in extra_meshes.items()}

    for i, (name, cfg) in enumerate(sel_views.items()):
        plotter.subplot(i // ncols, i % ncols)

        view_bases = []
        view_pieces = []
        if cfg['side'] in ['L', 'both']:
            if lh_base.n_points > 0: view_bases.append(lh_base)
            view_pieces.extend(lh_parts)
        if cfg['side'] in ['R', 'both']:
            if rh_base.n_points > 0: view_bases.append(rh_base)
            view_pieces.extend(rh_parts)

        # brain meshes, and the parts that get no data
        view_extras = [m for h, m in extra_meshes.items() if cfg['side'] in [h, 'both']]
        for b_mesh in view_bases + view_extras:
            add_mesh_once(plotter, actors, b_mesh, style, color=nan_color, smooth_shading=True,
                          **shading_params)

        # data vertices
        for p_mesh in view_pieces:
            if p_mesh.n_points == 0: continue
            interp = (proc_vertices == 'blur')

            actor = add_mesh_once(
                plotter, actors, p_mesh, style, scalars='Data', cmap=cmap, clim=(vmin, vmax),
                n_colors=n_colors, nan_color=nan_color, show_scalar_bar=False,
                smooth_shading=True, interpolate_before_map=interp, **shading_params
            )
            if scalar_bar_mapper is None: scalar_bar_mapper = actor.mapper

        # draw region boundary contours if requested
        if contour_layers:
            for lh_c, rh_c, ckw in contour_layers:
                for c_mesh, side_key in [(lh_c, 'L'), (rh_c, 'R')]:
                    if c_mesh is None:
                        continue
                    if cfg['side'] in [side_key, 'both']:
                        add_mesh_once(plotter, actors, c_mesh, **ckw)

        # draw the outline
        if outline_kwargs:
            for shells in (brain_shells, extra_shells):
                for side_key, shell in shells.items():
                    if cfg['side'] in [side_key, 'both']:
                        add_outline_to_view(plotter, None, shell=shell, **outline_kwargs)

        # which region each pixel shows, for the labels
        if labels:
            for v, f, side_key in [(lh_v, lh_f, 'L'), (rh_v, rh_f, 'R')]:
                if cfg['side'] in [side_key, 'both']:
                    ids = vertex_regions[side_key]
                    add_label_mesh(labels, plotter.renderer, make_cortical_mesh(v, f, ids),
                                   cell_regions=region_ids_per_cell(f, ids))
            for e_mesh in view_extras:
                add_label_mesh(labels, plotter.renderer, e_mesh)

        set_camera(plotter, cfg, zoom=zoom)
        plotter.hide_axes()

    cbar_info = []
    if not is_cat and scalar_bar_mapper:
        cbar_info.append({'mapper': scalar_bar_mapper, 'cmap': cmap, 'vminmax': [vmin, vmax]})

    return finalize_plot(plotter, export_path, display_type, ax=ax, cbar=cbar, cbar_info=cbar_info,
                         cbar_kwargs=cbar_kwargs, labels=labels)


def get_base_name(name):
    """Strip one hemisphere suffix or prefix to get the base region name."""
    n = name.lower()
    for suffix in ['_l', '_r', '-lh', '-rh']:
        if n.endswith(suffix):
            return name[:len(name)-len(suffix)]
    for prefix in ['l-', 'r-', 'l_', 'r_']:
        if n.startswith(prefix):
            return name[len(prefix):]
    for word in ['left_', 'right_', 'left-', 'right-']:
        if n.startswith(word):
            return name[len(word):]
    return name


### PLOT FOR ATLAS-BASED CORTICAL DATA ###

def plot_cortical(data=None, atlas=None, custom_atlas_path=None,
                  ax=None, cbar=True, cbar_kwargs=None, views=None, layout=None,
                  bmesh='midthickness', figsize=None, cmap='coolwarm', vminmax=[None, None],
                  nan_color=(1.0, 1.0, 1.0), style='default', zoom=1.2, proc_vertices='sharp',
                  display_type='matplotlib', export_path=None, contours=False, outline=None,
                  labels=None, label_style='callouts', label_kwargs=None):
    """
    Visualize data on the cortical surface using a specified atlas.

    This function maps scalar values to cortical regions (parcellations) on a standard
    surface mesh (Conte69). It supports both pre-existing atlases and custom local atlases.

    Parameters
    ----------
    data : dict, list, numpy.ndarray, pandas.Series, pandas.DataFrame, optional
        Data to map onto the cortex.
        If dict/pd.Series/pd.DataFrame: Keys must match region names in the atlas (see `yabplot.get_atlas_regions`).
        If array/list: Must match the exact length and order of the atlas regions.
        If None: The atlas is plotted with categorical colors (one color per region).
    atlas : str, optional
        Name of the standard atlas to use (e.g., 'schaefer_100',
        see 'yabplot.get_available_resources' for more).
        Defaults to 'aparc' if neither atlas nor custom_atlas_path is provided.
    custom_atlas_path : str, optional
        Path to a local directory containing custom atlas files. The directory must
        contain a CSV mapping regions to vertices and a LUT text file. If provided, `atlas` is ignored.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbar. False leaves it out. 'hidden' leaves its room empty, so the
        brain has the same size and place as in a plot with a colorbar, e.g. to line up brains that
        share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : str, list of str or dict, optional
        Views to display: a preset or a list of presets ('left_lateral', 'right_medial', etc.),
        or your own cameras as a dict ``{name: {'pos': (x, y, z), 'up': (x, y, z), 'side': 'L'}}``
        ('pos' is the direction the camera looks from; 'side' is the hemisphere shown, 'L', 'R'
        or 'both', the default). Defaults to all views.
    layout : tuple (rows, cols), optional
        Grid layout for subplots. If None, automatically calculated based on the number of views.
    bmesh : str
        Name of the background context brain mesh (e.g., 'midthickness', 'white', 'swm', etc).
        Default is 'midthickness'. The ``*_cb`` meshes (e.g., 'midthickness_cb') add the
        cerebellum and brainstem, drawn in `nan_color`; the data goes on the cortex only.
    figsize : tuple (width, height), optional
        Window size in inches. If None, automatically calculated based on the number of views and layout.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for continuous data. Ignored if `data` is None. Default is 'coolwarm'.
    vminmax : list [min, max], optional
        Manual lower and upper bounds for the colormap. If [None, None],
        bounds are inferred from the data range.
    nan_color : tuple or str, optional
        Color for regions with missing (NaN) data or the medial wall, and for the cerebellum
        and brainstem of a ``*_cb`` bmesh. Default is white.
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default.
    zoom : float, optional
        Camera zoom level. >1.0 zooms in, <1.0 zooms out. Default is 1.2.
    proc_vertices : str or None, optional
        Whether to process the vertices edges according to geometry of bmesh.
        Set to None to not perform.
        'blur': Applies simple blurring between different color vertices (only with `data`).
        'sharp': Applies sharpening of the resolution of different color vertices (default).
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        'matplotlib': returns a matplotlib figure and axis (default).
        'interactive': opens an interactive trame viewer in the browser.
        'pyvista': returns a static jupyter widget (legacy behavior).
        'object': returns the raw pyvista plotter object.
    export_path : str, optional
        If provided, saves the final figure to this path (e.g., 'figure.png').
    contours : bool, dict, list, str, or numpy.ndarray, optional
        Draw boundary lines between atlas regions. Default ``False``. Four forms:

        - ``True``: all regions, default style (black, 1 mm wide, opaque).
        - **style dict** (values are primitives): all regions, custom style.
          Keys: ``color``, ``line_width`` (width in mm on the surface, default ``1.0``),
          ``opacity``, ``include_nan``.
          ``include_nan=False`` suppresses borders between two NaN regions while
          keeping outlines around regions that have data. Default ``True``.
        - **list** of region name strings (or a single name) or **bool ndarray**
          (one value per region, in the same order as array ``data``):
          those regions only, default style.
        - **region dict** (values are dicts): only the listed regions, each
          style dict merged with the global defaults. Same keys as style dict.
    outline : bool or dict, optional
        Draw an outline around the brain and its folds (`contours` is for the borders between
        regions). By default it is drawn for the 2D-looking styles ('flat' and 'toon')
        and left out for the others. Use True or False to choose, or a dict to change its look,
        e.g. ``{'color': 'gray', 'line_width': 1.0}`` (width in mm, default is black and 0.6).
    labels : bool, str, list, numpy.ndarray or dict, optional
        Write region names on the figure. Default None (no labels). True labels every region that
        shows in a view; a name, a list of names or a bool array (one value per region, in the order
        of `yabplot.get_atlas_regions`) labels those; a dict ``{name: text}`` labels those with your
        own text. A label goes on each view where its region is visible. With
        display_type='interactive', a click on a region shows its name (and value) instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the names beside the brain, each with a line to its region. In a
        figure yabplot makes, the views get wider to make room. 'names': the names on the regions; a
        name that would cover another is left out. 'numbers': a number on each region (its place in
        `yabplot.get_atlas_regions`, from 1) and a key below the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter.
    """

    # atlas and categorical check
    if atlas is None and custom_atlas_path is None:
        atlas = 'aparc'
    is_cat = (data is None)
    # 'blur' mixes neighbouring label ids, which would draw wrong regions on the edges
    if is_cat and proc_vertices not in ('sharp', None):
        raise ValueError("proc_vertices must be 'sharp' or None for an atlas without data.")

    # load brain mesh, and the cerebellum and brainstem of a *_cb mesh
    b_lh_path, b_rh_path = get_surface_paths(bmesh, 'bmesh')
    lh_v, lh_f = load_gii(b_lh_path)
    rh_v, rh_f = load_gii(b_rh_path)
    extra_meshes = {h: pv.merge([load_gii2pv(p) for p in paths])
                    for h, paths in _get_bmesh_extra_paths(bmesh).items() if paths}

    # resolve atlas
    atlas_dir = _resolve_resource_path(atlas, 'cortical', custom_path=custom_atlas_path)
    check_name = None if custom_atlas_path else atlas
    csv_path, lut_path = _find_cortical_files(atlas_dir, strict_name=check_name)

    # load mapping data
    tar_labels = np.loadtxt(csv_path, dtype=int)
    lut_ids, lut_colors, lut_names, max_id = parse_lut(lut_path)
    names = [lut_names[i] for i in lut_ids]

    # map data (names that are not regions of the atlas are left out with a warning)
    if isinstance(data, (dict, pd.Series, pd.DataFrame)):
        data = prep_data(data, names, atlas, 'cortical')
    all_vals = map_values_to_surface(data, tar_labels, lut_ids, lut_names)
    lh_vals_raw = all_vals[:len(lh_v)]
    rh_vals_raw = all_vals[len(lh_v):]

    # compute region boundary contours
    contour_layers = None
    if contours is not False and contours is not None:
        n_lh = len(lh_v)
        contour_layers = _build_contour_layers(
            contours, lh_v, lh_f, rh_v, rh_f,
            tar_labels, lh_vals_raw, rh_vals_raw,
            lut_ids, lut_names, n_lh
        )

    # labels: the region of each vertex, in the order of get_atlas_regions
    region_labels = start_labels(
        labels, names, label_style, label_kwargs,
        values=dict(zip(names, map_values_to_surface(data, lut_ids, lut_ids, lut_names)))
        if data is not None else None)
    vertex_regions = None
    if region_labels:
        id_to_index = np.full(max_id + 1, -1)
        id_to_index[lut_ids] = np.arange(len(lut_ids))
        inside = (tar_labels >= 0) & (tar_labels <= max_id)
        index = np.where(inside, id_to_index[np.clip(tar_labels, 0, max_id)], -1)
        vertex_regions = {'L': index[:len(lh_v)], 'R': index[len(lh_v):]}

    # render
    return _render_cortical_views(
        lh_v, lh_f, lh_vals_raw, rh_v, rh_f, rh_vals_raw, is_cat, ax, cbar, cbar_kwargs,
        views, layout, figsize, cmap, vminmax, nan_color, style,
        zoom, proc_vertices, display_type, export_path, lut_colors, max_id,
        contour_layers, outline, extra_meshes, region_labels, vertex_regions
    )



### PLOT FOR VERTEX-WISE CORTICAL DATA ###

def plot_vertexwise(lh, rh, scalars='Data',
                    ax=None, cbar=True, cbar_kwargs=None, views=None, layout=None, figsize=None,
                    cmap='coolwarm', vminmax=[None, None], nan_color=(1.0, 1.0, 1.0), style='default', zoom=1.2,
                    display_type='matplotlib', export_path=None, lut=None, proc_vertices='sharp', outline=None,
                    labels=None, label_style='callouts', label_kwargs=None):
    """
    Visualize arbitrary per-vertex scalar data on a user-supplied brain mesh.

    Unlike `plot_cortical`, this function requires no atlas. The user provides
    PyVista PolyData meshes with per-vertex scalar data stored under the key specified
    by `scalars`.

    Parameters
    ----------
    lh : pyvista.PolyData
        Left hemisphere mesh containing a (N,) float array under ``lh[scalars]``.
    rh : pyvista.PolyData
        Right hemisphere mesh containing a (N,) float array under ``rh[scalars]``.
    scalars : str, optional
        The string key corresponding to the scalar data array in the PyVista
        point data dictionary. Default is 'Data'.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbar. False leaves it out. 'hidden' leaves its room empty, so the
        brain has the same size and place as in a plot with a colorbar, e.g. to line up brains that
        share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : str, list of str or dict, optional
        Views to display: a preset or a list of presets ('left_lateral', 'right_medial', etc.),
        or your own cameras as a dict ``{name: {'pos': (x, y, z), 'up': (x, y, z), 'side': 'L'}}``
        ('pos' is the direction the camera looks from; 'side' is the hemisphere shown, 'L', 'R'
        or 'both', the default). Defaults to all views.
    layout : tuple (rows, cols), optional
        Grid layout for subplots. If None, auto-calculated.
    figsize : tuple (width, height), optional
        Window size in inches. If None, automatically calculated based on the number of views and layout.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap. Default is 'coolwarm'.
    vminmax : list [min, max], optional
        Colormap bounds. If [None, None], inferred from data range.
    nan_color : tuple or str, optional
        Color for NaN vertices. Default is white.
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default.
    zoom : float, optional
        Camera zoom level. Default is 1.2.
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        'matplotlib': returns a matplotlib figure and axis (default).
        'interactive': opens an interactive trame viewer in the browser.
        'pyvista': returns a static jupyter widget (legacy behavior).
        'object': returns the raw pyvista plotter object.
    export_path : str, optional
        If provided, saves the figure to this path.
    lut : list, numpy.ndarray or 'auto', optional
        Lookup table for categorical data (e.g., labels or clusters), where ``lut[i]``
        is the color of label ``i``. Label 0 is treated as background and drawn with
        `nan_color`, so ``lut[0]`` is not used. If 'auto', a distinct color is generated
        for each label. When provided, `cmap` and `vminmax` are ignored and no colorbar
        is drawn. Default is None (data is treated as continuous).
    proc_vertices : str or None, optional
        Whether to process the vertices edges between labels. Only used when `lut` is
        provided (continuous data is always plotted as is).
        Set to None to not perform.
        'sharp': Applies sharpening of the resolution of different color vertices (default).
    outline : bool or dict, optional
        Draw an outline around the brain and its folds. By default it is drawn for the 2D-looking
        styles ('flat' and 'toon') and left out for the others. Use True or False to choose,
        or a dict to change its look, e.g. ``{'color': 'gray', 'line_width': 1.0}`` (width in mm,
        default is black and 0.6).
    labels : bool or dict, optional
        Only with `lut`: write the label values on the figure. Default None (no labels). True writes
        each label value (e.g. 1, 2) and a list of values writes those; a dict ``{value: text}``
        names the values in it, e.g. ``{1: 'cluster 1', 2: 'cluster 2'}``. A label goes on each
        view where its label is visible. With display_type='interactive', a click on a label shows
        its text instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the texts beside the brain, each with a line to its label. In a figure
        yabplot makes, the views get wider to make room. 'names': the texts on the labels; one that
        would cover another is left out. 'numbers': the label value on each label and a key below
        the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter.

    See Also
    --------
    yabplot.mesh.load_vertexwise_mesh

    Examples
    --------
    >>> from yabplot.mesh import load_vertexwise_mesh
    >>> lh, rh = load_vertexwise_mesh(
    ...     fsaverage.pial_left, fsaverage.pial_right,
    ...     d_values_lh, d_values_rh
    ... )
    >>> # If your data was injected under the default 'Data' key
    >>> plot_vertexwise(lh, rh, views=['left_lateral', 'right_lateral'])
    >>>
    >>> # If your data was injected under a custom key
    >>> lh['thickness'] = lh_thick_array
    >>> rh['thickness'] = rh_thick_array
    >>> plot_vertexwise(lh, rh, scalars='thickness', cmap='inferno')
    >>>
    >>> # If your data are labels (e.g., clusters 1 and 2), color label i with lut[i]
    >>> plot_vertexwise(lh, rh, scalars='clusters', lut=['white', 'red', 'blue'])
    """

    # extract v, f, raw from PyVista meshes
    lh_v, lh_f = extract_polydata(lh)
    lh_vals_raw = lh[scalars]
    rh_v, rh_f = extract_polydata(rh)
    rh_vals_raw = rh[scalars]

    # categorical mode is opt-in: label i is colored with lut[i]
    is_cat = lut is not None
    max_id = None
    if is_cat:
        # labels must be whole numbers (NaN is allowed and treated as background)
        label_values = np.concatenate([lh_vals_raw, rh_vals_raw])
        label_values = label_values[~np.isnan(label_values)]
        if not np.all(label_values == np.round(label_values)):
            raise ValueError("lut requires whole-number labels (e.g., 0, 1, 2) but data contains other values.")
        max_label = int(label_values.max()) if label_values.size else 0
        if isinstance(lut, str) and lut == 'auto':
            lut = generate_distinct_colors(max_label + 1, seed=42)
        if max_label >= len(lut):
            raise ValueError(f"lut has {len(lut)} colors but data contains label {max_label}.")
        # color range must span the whole lut (not the data) to keep label i on lut[i]
        max_id = len(lut) - 1
        # 'blur' mixes neighbouring label ids, which would draw wrong labels on the edges
        if proc_vertices not in ('sharp', None):
            raise ValueError("proc_vertices must be 'sharp' or None.")
    else:
        # edge processing works per label, so continuous data is plotted as is
        proc_vertices = None

    # labels name the label values (0 is the background); their number is the value itself
    region_labels, vertex_regions = None, None
    if not labels_off(labels):
        if not is_cat:
            raise ValueError("labels needs a lut: they name the label values of categorical data.")
        values = sorted({int(v) for v in label_values if v > 0})
        if isinstance(labels, dict):
            given = {int(k): str(t) for k, t in labels.items()}
        elif isinstance(labels, (bool, np.bool_)):
            given = {v: str(v) for v in values}
        else:
            given = {int(k): str(int(k)) for k in np.atleast_1d(labels)}
        unknown = sorted(set(given) - set(values))
        if unknown:
            warnings.warn(f"labels: ignoring label values that are not in the data: {unknown}")
        # a region per label value, named by its text when it has one
        names = [given.get(v, str(v)) for v in values]
        region_labels = start_labels(
            [given[v] for v in values if v in given], names, label_style, label_kwargs,
            numbers=dict(zip(names, values)))
        lookup = np.full(max_label + 1, -1)
        lookup[values] = np.arange(len(values))
        vertex_regions = {}
        for side, raw in (('L', lh_vals_raw), ('R', rh_vals_raw)):
            raw = np.nan_to_num(np.asarray(raw, dtype=float), nan=0).astype(int)
            vertex_regions[side] = np.where(raw > 0, lookup[np.clip(raw, 0, max_label)], -1)

    # render
    return _render_cortical_views(
        lh_v, lh_f, lh_vals_raw, rh_v, rh_f, rh_vals_raw, is_cat, ax, cbar, cbar_kwargs,
        views, layout, figsize, cmap, vminmax, nan_color, style,
        zoom, proc_vertices, display_type, export_path, lut_colors=lut, max_id=max_id,
        outline=outline, labels=region_labels, vertex_regions=vertex_regions
    )



### PLOT FOR ATLAS-BASED SUBCORTICAL DATA ###

def plot_subcortical(data=None, atlas=None, custom_atlas_path=None,
                     ax=None, cbar=True, cbar_kwargs=None, views=None, layout=None,
                     figsize=None, cmap=None, vminmax=[None, None], nan_color='#cccccc',
                     nan_alpha=1.0, style='default', bmesh='midthickness',
                     bmesh_alpha=0.15, bmesh_color='lightgray', zoom=1.2, display_type='matplotlib',
                     export_path=None, custom_atlas_proc=dict(smooth_i=15, smooth_f=0.6),
                     atlas_color_seed=42, plot_regions_separately=False,
                     shared_hemisphere_colors=False, outline=None, bmesh_style='default',
                     labels=None, label_style='callouts', label_kwargs=None):
    """
    Visualize data on the subcortical structures using a specified atlas.

    Renders volumetric structures as 3D meshes. Supports pre-existing atlases and
    on-the-fly conversion of GIfTI surfaces to smooth meshes for custom atlases.

    Parameters
    ----------
    data : dict, list, numpy.ndarray, pandas.Series, pandas.DataFrame, optional
        Scalar values for each subcortical region.
        If dict/pd.Series/pd.DataFrame: Values according to region names.
        If array/list: Must strictly match the sorted order of regions in the atlas.
    atlas : str, optional
        Name of the standard atlas to use (e.g., 'musus_100',
        see 'yabplot.get_available_resources' for more).
        Defaults to 'aseg' if neither atlas nor custom_atlas_path is provided.
    custom_atlas_path : str, optional
        Path to a local directory containing .vtk or .gii mesh files for each region.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbar. False leaves it out. 'hidden' leaves its room empty, so the
        brain has the same size and place as in a plot with a colorbar, e.g. to line up brains that
        share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : str, list of str or dict, optional
        Views to display: a preset or a list of presets ('left_lateral', 'right_medial', etc.),
        or your own cameras as a dict ``{name: {'pos': (x, y, z), 'up': (x, y, z), 'side': 'L'}}``
        ('pos' is the direction the camera looks from; 'side' is the hemisphere shown, 'L', 'R'
        or 'both', the default). Defaults to all views.
    layout : tuple (rows, cols), optional
        Grid layout for subplots. If None, automatically calculated based on the number of views.
    figsize : tuple (width, height), optional
        Window size in inches. If None, automatically calculated based on the number of views and layout.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for continuous data. Defaults to 'coolwarm' when `data` is given.
        If `data` is None (atlas mode), `cmap` is unused by default and regions get
        randomly-seeded distinct colors; pass a colormap (name or object) to instead
        sample region colors from that colormap's gradient.
    vminmax : list [min, max], optional
        Manual lower and upper bounds for the colormap. If [None, None],
        bounds are inferred from the data range.
    nan_color : str or tuple, optional
        Color for regions with no data (NaN). Default is light grey '#cccccc'.
    nan_alpha : float, optional
        Opacity (0.0 to 1.0) for regions with no data. Set to 0.0 to hide them.
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default.
    bmesh : pyvista.PolyData or dict, optional
        Configure background context brain mesh. Accepts a string
        (e.g., 'midthickness', 'white', 'swm', etc; 'midthickness_cb' etc. add the cerebellum
        and brainstem), single PolyData (used for both hemispheres)
        or a dict with 'L'/'R' keys. Default is 'midthickness'.
    bmesh_alpha : float, optional
        Opacity of the context brain mesh. Default is 0.15.
    bmesh_color : str, optional
        Color of the context brain mesh.
    zoom : float, optional
        Camera zoom level. >1.0 zooms in, <1.0 zooms out. Default is 1.2.
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        'matplotlib': returns a matplotlib figure and axis (default).
        'interactive': opens an interactive trame viewer in the browser.
        'pyvista': returns a static jupyter widget (legacy behavior).
        'object': returns the raw pyvista plotter object.
    export_path : str, optional
        If provided, saves the final figure to this path (e.g., 'figure.png').
        With `plot_regions_separately`, it is instead the directory that the
        per-region PNGs are saved to.
    custom_atlas_proc : dict, optional
        Parameters for processing custom GIfTI files.
        Keys: 'smooth_i' (iterations) and 'smooth_f' (relaxation factor).
        Default is {'smooth_i': 15, 'smooth_f': 0.6}.
    atlas_color_seed : int, optional
        Seed controlling the categorical color arrangement in atlas (no-data) mode.
        With the default palette it seeds the distinct-color generator; with a
        colormap it seeds a shuffle so gradient-adjacent regions get contrasting
        colors. Change it to get a different, reproducible arrangement. Ignored when
        `data` is given. Default is 42.
    plot_regions_separately : bool, optional
        If True, renders each region + view combination on its own instead of a single
        combined figure. If ``export_path`` is set, it is always treated as a directory
        (created if missing): one transparent-background PNG per region + view is saved
        there (named ``{region}_{view_face}.png``, useful for SVG tracing pipelines)
        and None is returned. ``view_face`` is the view name without ``left_``/``right_``;
        midline regions keep the full view name. Otherwise one matplotlib figure per
        region + view is opened and the axes are returned as a list.
        All renders share the same camera framing, so regions keep their relative
        position and size, and the same size: `figsize` if given, else 3.5 x 3 inches.
        `ax`, `layout`, `display_type`, `cbar` and `cbar_kwargs` are not used in this mode
        and no colorbar is drawn. Default is False.
    shared_hemisphere_colors : bool, optional
        If True, bilateral region pairs (e.g. ``putamen_l`` / ``putamen_r``) are drawn
        in the same color, so each structure reads as one color across both hemispheres.
        Pairs are matched by name after removing one hemisphere tag (case-insensitive):
        a ``_l``/``_r`` or ``-lh``/``-rh`` suffix, or a ``l-``/``r-``, ``l_``/``r_``,
        ``left_``/``right_`` or ``left-``/``right-`` prefix. Regions named in any other
        way keep their own color.
        Only applies in atlas (no-data) mode; ignored when `data` is given. If False
        (default), every region is assigned its own independent color.
    outline : bool or dict, optional
        Draw an outline around the regions, and a line where two regions touch. By default it is
        drawn for the 2D-looking styles ('flat' and 'toon') and left out for the others.
        Use True or False to choose, or a dict to change its look, e.g.
        ``{'color': 'gray', 'line_width': 1.0, 'border_width': 0.5}`` (default black, 0.6 and
        0.6 times `line_width`). Widths are in mm for a view of the whole brain and scale with the
        view. Regions made transparent with `nan_alpha` get no outline. With
        `plot_regions_separately`, each region gets its own outline, and 'flat' has none by default.
    bmesh_style : {'default', 'glass'}, optional
        Look of the context brain. 'default' has the same transparency everywhere and the look of
        `style` ('toon' and 'flat' add an outline behind the data, not with ``outline=False`` or in
        'interactive'), 'glass' is clear in the middle and darker towards the edges, so it covers
        less of the data.
    labels : bool, str, list, numpy.ndarray or dict, optional
        Write region names on the figure. Default None (no labels). True labels every region that
        shows in a view; a name, a list of names or a bool array (one value per region, in the order
        of `yabplot.get_atlas_regions`) labels those; a dict ``{name: text}`` labels those with your
        own text. A label goes on each view where its region is visible. Regions made transparent
        with `nan_alpha` get no label. Not used with `plot_regions_separately`. With
        display_type='interactive', a click on a region shows its name (and value) instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the names beside the brain, each with a line to its region. In a
        figure yabplot makes, the views get wider to make room. 'names': the names on the regions; a
        name that would cover another is left out. 'numbers': a number on each region (its place in
        `yabplot.get_atlas_regions`, from 1) and a key below the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter.
        with `plot_regions_separately`, returns None if `export_path` is set,
        otherwise a list of matplotlib axes (one per region + view).
    """

    # defaults
    if atlas is None and custom_atlas_path is None:
        atlas = 'aseg'

    # load context brain mesh (if requested) or accept mesh directly
    ctx_meshes = load_bmesh(bmesh)

    # load regional atlas meshes
    # resolve atlas path (either download or custom directory)
    atlas_dir = _resolve_resource_path(atlas, 'subcortical', custom_path=custom_atlas_path)

    # locate mesh files, returns dict: {'Left_Thalamus': '/path/to/Left_Thalamus.vtk', ...}
    file_map = _find_subcortical_files(atlas_dir)
    rmesh_names = get_atlas_regions(atlas, 'subcortical', custom_atlas_path)

    # load meshes from cache or disk
    meshes = {}
    for name, fpath in file_map.items():
        mesh = _retrieve_static_mesh('subcortical', fpath, **custom_atlas_proc)
        if mesh:
            meshes[name] = mesh

    # prepare colors and map data
    if data is not None:
        cmap = cmap if cmap is not None else 'coolwarm'
        d_data = prep_data(data, rmesh_names, atlas, 'subcortical')
        valid_vals = [v for v in d_data.values() if pd.notna(v)]
        vmin = vminmax[0] if vminmax[0] is not None else (min(valid_vals) if valid_vals else 0)
        vmax = vminmax[1] if vminmax[1] is not None else (max(valid_vals) if valid_vals else 1)
        c_vlim = list(widen_equal_limits(vmin, vmax))
    else:
        # determine the key for each region: base name (hemisphere-shared) or the raw name
        color_keys = (
            list(dict.fromkeys(get_base_name(n) for n in rmesh_names))
            if shared_hemisphere_colors
            else list(dict.fromkeys(rmesh_names))
        )

        # generate one color per unique key
        if cmap is None:
            key_colors = generate_distinct_colors(len(color_keys), seed=atlas_color_seed)
        else:
            # get_cmap accepts either a colormap name (str) or a Colormap object
            cmap_obj = get_cmap(cmap)
            key_colors = [tuple(c[:3]) for c in cmap_obj(np.linspace(0, 1, len(color_keys)))]
            random.Random(atlas_color_seed).shuffle(key_colors)
        color_map = dict(zip(color_keys, key_colors))

        lookup = get_base_name if shared_hemisphere_colors else (lambda n: n)
        d_atlas_colors = {name: color_map[lookup(name)] for name in rmesh_names}
        c_vlim = [0, 1]

    # setup views and shading (shared by both code paths)
    sel_views = get_view_configs(views)

    # get shading parameters from style
    shading_params = get_shading_preset(style)
    # the separate images of the 'flat' style are often traced, so they only get an outline on request
    if outline is None and plot_regions_separately and style == 'flat':
        outline = False
    outline_kwargs = get_outline_kwargs(outline, style)

    if plot_regions_separately:
        if not labels_off(labels):
            warnings.warn("labels are not drawn with plot_regions_separately: each image already shows one region.")
        # per-region output; export_path is always a directory here
        do_export = export_path is not None
        if do_export:
            out_dir = export_path
            os.makedirs(out_dir, exist_ok=True)

        # every render has the same size. 'object' makes prepare_plotter only convert
        # figsize to pixels, so no figure is created for the unused combined layout
        _, _, region_size = prepare_plotter(None, 'object', sel_views, layout, figsize)
        region_window_size = list(region_size) if region_size is not None else [700, 600]
        region_axes = []

        for view_name, cfg in sel_views.items():
            print(f"Rendering view: {view_name}...")

            for target_name in list(meshes.keys()):
                is_left, is_right = _get_side_tokens(target_name)
                if cfg['side'] == 'L' and is_right and not is_left:
                    continue
                if cfg['side'] == 'R' and is_left and not is_right:
                    continue

                if is_left != is_right:
                    view_face = view_name.replace('left_', '').replace('right_', '')
                else:
                    view_face = view_name

                indiv_plotter = pv.Plotter(off_screen=True, window_size=region_window_size)
                indiv_plotter.set_background('white')
                add_context_to_view(indiv_plotter, ctx_meshes, cfg['side'], bmesh_alpha, bmesh_color,
                                    bmesh_style, style, outline is not False, **shading_params)

                region_actors = {}
                for name, mesh in meshes.items():
                    n_is_left, n_is_right = _get_side_tokens(name)
                    if cfg['side'] == 'L' and n_is_right and not n_is_left:
                        continue
                    if cfg['side'] == 'R' and n_is_left and not n_is_right:
                        continue

                    props = shading_params.copy()
                    if data is not None:
                        val = d_data.get(name, np.nan) if pd.notna(d_data.get(name)) else np.nan
                        has_val = not np.isnan(val)
                        mesh['Data'] = np.full(mesh.n_points, val)
                        props.update({
                            'scalars': 'Data', 'cmap': cmap, 'clim': c_vlim,
                            'nan_color': nan_color, 'opacity': 1.0 if has_val else nan_alpha,
                            'show_scalar_bar': False,
                        })
                    else:
                        props.update({'color': d_atlas_colors[name], 'opacity': 1.0})

                    region_actors[name] = indiv_plotter.add_mesh(mesh, **props)
                    add_shader(region_actors[name], style)

                # frame the camera on all regions before hiding the non-targets, so each
                # region keeps its true position and size (hidden actors are not framed)
                set_camera(indiv_plotter, cfg, zoom=zoom)
                for name, actor in region_actors.items():
                    actor.SetVisibility(name == target_name)
                if outline_kwargs and region_actors[target_name].prop.opacity == 1:
                    add_outline_to_view(indiv_plotter, meshes[target_name], **outline_kwargs)
                indiv_plotter.hide_axes()

                if do_export:
                    out_file = os.path.join(out_dir, f'{target_name}_{view_face}.png')
                    indiv_plotter.screenshot(out_file, transparent_background=True)
                    indiv_plotter.close()
                    print(f"  Saved → {out_file}")
                else:
                    img = indiv_plotter.screenshot(transparent_background=True, return_img=True)
                    indiv_plotter.close()
                    _, region_ax = plt.subplots()
                    region_ax.imshow(img)
                    region_ax.set_title(f'{target_name} ({view_name})', fontsize=8)
                    region_ax.axis('off')
                    region_axes.append(region_ax)

        return None if do_export else region_axes

    # setup plotter (combined / normal path)
    region_labels = start_labels(labels, rmesh_names, label_style, label_kwargs,
                                 values=d_data if data is not None else None)
    ax, display_type, figsize = prepare_plotter(ax, display_type, sel_views, layout, figsize,
                                                label_view_width(region_labels), cbar)
    # the context outline needs vtk shaders, which the browser (vtk.js) in 'interactive' may skip
    ctx_outline = outline is not False and display_type != 'interactive'
    needs_bottom = (data is not None)
    plotter, ncols, nrows = setup_plotter(sel_views, layout, figsize, display_type,
                                          needs_bottom_row=needs_bottom, cbar=cbar)
    scalar_bar_mapper = None

    # pre-calculate side tokens for all meshes to avoid regex in loops
    side_info = {n: _get_side_tokens(n) for n in meshes.keys()}
    # each region gets one actor, shown in every view (see add_mesh_once)
    actors = shared_actors(display_type)

    # plotting loop
    for i, (view_name, cfg) in enumerate(sel_views.items()):
        plotter.subplot(i // ncols, i % ncols)

        # add context
        add_context_to_view(plotter, ctx_meshes, cfg['side'], bmesh_alpha, bmesh_color,
                            bmesh_style, style, ctx_outline, **shading_params)

        # add regions
        outlined = []
        for name, mesh in meshes.items():
            # side filtering using pre-calculated tokens
            is_left, is_right = side_info[name]
            if cfg['side'] == 'L' and is_right and not is_left: continue
            if cfg['side'] == 'R' and is_left and not is_right: continue

            # determine properties for this mesh
            props = shading_params.copy()

            if data is not None:
                val = d_data.get(name, np.nan) if pd.notna(d_data.get(name)) else np.nan
                has_val = not np.isnan(val)

                mesh['Data'] = np.full(mesh.n_points, val)

                props.update({
                    'scalars': 'Data', 'cmap': cmap, 'clim': c_vlim,
                    'nan_color': nan_color, 'opacity': 1.0 if has_val else nan_alpha,
                    'show_scalar_bar': False
                })
            else:
                color = d_atlas_colors[name]
                props.update({'color': color, 'opacity': 1.0})

            actor = add_mesh_once(plotter, actors, mesh, style, **props)
            # an outline would shine through transparent regions
            if outline_kwargs and props['opacity'] == 1:
                outlined.append(mesh)
            if region_labels and props['opacity'] == 1:
                add_label_mesh(region_labels, plotter.renderer, mesh, region=name)

            if data is not None and scalar_bar_mapper is None and 'scalars' in props:
                 scalar_bar_mapper = actor.mapper

        set_camera(plotter, cfg, zoom=zoom)
        # after the camera, the line width follows the view size
        if outlined:
            add_region_outlines_to_view(plotter, outlined, **outline_kwargs)
        plotter.hide_axes()

    # colorbar
    cbar_info = []
    if needs_bottom and scalar_bar_mapper:
        cbar_info.append({'mapper': scalar_bar_mapper, 'cmap': cmap, 'vminmax': c_vlim})

    return finalize_plot(plotter, export_path, display_type, ax=ax, cbar=cbar, cbar_info=cbar_info,
                         cbar_kwargs=cbar_kwargs, labels=region_labels)



### PLOT FOR ATLAS-BASED WHITE MATTER TRACT DATA ###

from collections import OrderedDict

# global cache for static geometry (subcortical/tracts) with lru logic
_STATIC_CACHE = OrderedDict()
_STATIC_CACHE_LIMIT = 100 # max individual meshes to keep in ram

def clear_cache():
    """manually clears the global geometry cache to free ram."""
    global _STATIC_CACHE
    _STATIC_CACHE.clear()
    _CONTACT_CACHE.clear()
    _CONTEXT_SHELLS.clear()
    gc.collect()
    print("geometry cache cleared.")

def _get_side_tokens(name):
    """pre-calculates side identity for a given mesh name."""
    tokens = [t for t in re.split(r'[^a-z0-9]+', name.lower()) if t]
    left, right = {'left', 'l', 'lh'}, {'right', 'r', 'rh'}
    # a side word at the start or end wins (R-Pu.l is the right lateral pulvinar)
    for t in tokens[:1] + tokens[-1:]:
        if t in left or t in right:
            return t in left, t in right
    return bool(left & set(tokens)), bool(right & set(tokens))

def _retrieve_static_mesh(category, fpath, **kwargs):
    """retrieves a mesh from lru cache or loads from disk."""
    global _STATIC_CACHE
    # keyed by file path and smoothing, so two atlases with the same region names don't mix
    cache_id = (category, os.path.abspath(fpath), tuple(sorted(kwargs.items())))

    # check ram cache and move to end (mru)
    if cache_id in _STATIC_CACHE:
        _STATIC_CACHE.move_to_end(cache_id)
        return _STATIC_CACHE[cache_id]

    # load from disk
    try:
        if category == 'tracts':
            tractogram = nib.streamlines.load(fpath)
            points, lines, tangents = lines_from_streamlines(tractogram.streamlines)
            if len(points) == 0: return None
            mesh = pv.PolyData(points, lines=lines)
            mesh.point_data['tangents'] = np.abs(tangents)
        else:
            # subcortical
            if fpath.endswith('.vtk'):
                mesh = pv.read(fpath)
            elif fpath.endswith('.gii'):
                mesh = load_gii2pv(fpath, **kwargs)
            else:
                return None

        # store in lru cache
        _STATIC_CACHE[cache_id] = mesh
        if len(_STATIC_CACHE) > _STATIC_CACHE_LIMIT:
            _STATIC_CACHE.popitem(last=False) # drop oldest

        return mesh

    except Exception as e:
        print(f"failed to load {category} mesh {fpath}: {e}")
        return None

def plot_tracts(data=None, atlas=None, custom_atlas_path=None,
                ax=None, cbar=True, cbar_kwargs=None, views=None, layout=None,
                figsize=None, cmap='coolwarm', alpha=1.0, vminmax=[None, None],
                nan_color='#BDBDBD', nan_alpha=1.0, style='default',
                bmesh='midthickness', bmesh_alpha=0.15, bmesh_color='lightgray',
                zoom=1.2, orientation_coloring=False, display_type='matplotlib',
                tract_kwargs=dict(render_lines_as_tubes=True, line_width=1.2),
                export_path=None, outline=None, bmesh_style='default',
                labels=None, label_style='callouts', label_kwargs=None):
    """
    Visualize data on the white matter tractography bundles using a specified atlas.

    Renders streamlines from .trk files. Can color tracts by scalar values,
    categorically, or by local fiber orientation.

    Parameters
    ----------
    data : dict, list, numpy.ndarray, pandas.Series, pandas.DataFrame, optional
        Scalar values for each tract, or mrtrix3 derived .tsf file path for each tract.
        If dict: Keys must match tract names.
        If array/list: Must strictly match the sorted list of tracts in the atlas.
        If None: Tracts are colored by category (distinct colors) or orientation.
    atlas : str, optional
        Name of the standard tract atlas (e.g., 'hcp1065_small',
        see 'yabplot.get_available_resources' for more).
        Defaults to 'xtract_tiny'.
    custom_atlas_path : str, optional
        Path to a local directory containing .trk files for each tract.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbar. False leaves it out. 'hidden' leaves its room empty, so the
        brain has the same size and place as in a plot with a colorbar, e.g. to line up brains that
        share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : str, list of str or dict, optional
        Views to display: a preset or a list of presets ('left_lateral', 'right_medial', etc.),
        or your own cameras as a dict ``{name: {'pos': (x, y, z), 'up': (x, y, z), 'side': 'L'}}``
        ('pos' is the direction the camera looks from; 'side' is the hemisphere shown, 'L', 'R'
        or 'both', the default). Defaults to all views.
    layout : tuple (rows, cols), optional
        Grid layout for subplots. If None, automatically calculated based on the number of views.
    figsize : tuple (width, height), optional
        Window size in inches. If None, automatically calculated based on the number of views and layout.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for continuous data. Ignored if `data` is None. Default is 'coolwarm'.
    alpha : float, optional
        Opacity of the tracts (0.0 to 1.0).
    vminmax : list [min, max], optional
        Manual lower and upper bounds for the colormap. If [None, None],
        bounds are inferred from the data range.
    nan_color : str, optional
        Color for tracts with missing data (NaN). Default is grey '#BDBDBD'.
    nan_alpha : float, optional
        Opacity (0.0 to 1.0) for regions with no data. Set to 0.0 to hide them.
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default.
    bmesh : pyvista.PolyData or dict, optional
        Configure background context brain mesh. Accepts a string
        (e.g., 'midthickness', 'white', 'swm', etc; 'midthickness_cb' etc. add the cerebellum
        and brainstem), single PolyData (used for both hemispheres)
        or a dict with 'L'/'R' keys. Default is 'midthickness'.
    bmesh_alpha : float, optional
        Opacity of the context brain mesh. Default is 0.15.
    bmesh_color : str, optional
        Color of the context brain mesh.
    zoom : float, optional
        Camera zoom level. >1.0 zooms in, <1.0 zooms out. Default is 1.2.
    orientation_coloring : bool, optional
        If True, ignores `data` and colors fibers based on their local directional
        orientation (Red=L/R, Green=A/P, Blue=S/I).
    tract_kwargs : dict, optional
        Additional arguments passed to PyVista's `add_mesh`.
        Default configures tubes: `{'render_lines_as_tubes': True, 'line_width': 1.2}`.
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        'matplotlib': returns a matplotlib figure and axis (default).
        'interactive': opens an interactive trame viewer in the browser.
        'pyvista': returns a static jupyter widget (legacy behavior).
        'object': returns the raw pyvista plotter object.
    export_path : str, optional
        If provided, saves the final figure to this path (e.g., 'figure.png').
    outline : bool or dict, optional
        Draw an outline around the tracts. By default it is drawn for the 2D-looking
        styles ('flat' and 'toon') and left out for the others. Use True or False to choose,
        or a dict to change its look, e.g. ``{'color': 'gray', 'line_width': 1.0}`` (width in mm,
        default is black and 0.35). To leave room for it, only up to every 5th streamline is
        shown, as a thicker tube. The size of a bundle then does not tell its number of
        streamlines, and `line_width` in `tract_kwargs` has no effect. Transparent tracts get
        no outline.
    bmesh_style : {'default', 'glass'}, optional
        Look of the context brain. 'default' has the same transparency everywhere and the look of
        `style` ('toon' and 'flat' add an outline behind the data, not with ``outline=False`` or in
        'interactive'), 'glass' is clear in the middle and darker towards the edges, so it covers
        less of the data.
    labels : bool, str, list, numpy.ndarray or dict, optional
        Write tract names on the figure. Default None (no labels). True labels every tract that
        shows in a view; a name, a list of names or a bool array (one value per tract, in the order
        of `yabplot.get_atlas_regions`) labels those; a dict ``{name: text}`` labels those with your
        own text. A label goes on each view where its tract is visible. Transparent tracts (`alpha`
        or `nan_alpha` below 1) get no label. With display_type='interactive', a click on a tract
        shows its name (and value) instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the names beside the brain, each with a line to its tract. In a figure
        yabplot makes, the views get wider to make room. 'names': the names on the tracts; a name
        that would cover another is left out. 'numbers': a number on each tract (its place in
        `yabplot.get_atlas_regions`, from 1) and a key below the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter.
    """

    # defaults
    if atlas is None and custom_atlas_path is None:
        atlas = 'xtract_tiny'

    # resolve atlas path (either download or custom directory)
    atlas_dir = _resolve_resource_path(atlas, 'tracts', custom_path=custom_atlas_path)

    # locate tract files, returns dict eg {'CST_L': '/path/to/CST_L.trk', ...}
    file_map = _find_tract_files(atlas_dir)
    tract_names = get_atlas_regions(atlas, 'tracts', custom_atlas_path)

    # prepare colors and map data
    if data is not None:
        d_data = prep_data(data, tract_names, atlas, 'tracts')
        all_vals = []
        for v in d_data.values():
            v_arr = np.atleast_1d(v)
            all_vals.append(v_arr[~np.isnan(v_arr)])

        if all_vals:
            valid_vals = np.concatenate(all_vals)
            vmin = vminmax[0] if vminmax[0] is not None else (np.min(valid_vals) if len(valid_vals) else 0)
            vmax = vminmax[1] if vminmax[1] is not None else (np.max(valid_vals) if len(valid_vals) else 1)
        else:
            vmin, vmax = 0, 1
        c_vlim = list(widen_equal_limits(vmin, vmax))
    # categorical/orientation mode
    else:
        colors = generate_distinct_colors(len(tract_names), seed=42)
        d_atlas_colors = {name: color for name, color in zip(tract_names, colors)}
        c_vlim = [0, 1]

    # load context brain mesh (if requested)
    ctx_meshes = load_bmesh(bmesh)

    # setup plotter
    sel_views = get_view_configs(views)
    region_labels = start_labels(labels, tract_names, label_style, label_kwargs,
                                 values=d_data if data is not None else None)
    ax, display_type, figsize = prepare_plotter(ax, display_type, sel_views, layout, figsize,
                                                label_view_width(region_labels), cbar)

    needs_bottom = (data is not None and not orientation_coloring)
    plotter, ncols, nrows = setup_plotter(sel_views, layout, figsize, display_type,
                                           needs_bottom_row=needs_bottom, cbar=cbar)
    for ren in plotter.renderers:
        ren.enable_depth_peeling(number_of_peels=10)
    shading_params = get_shading_preset(style)
    outline_kwargs = get_outline_kwargs(outline, style, line_width=0.35)
    # the context outline needs vtk shaders, which the browser (vtk.js) in 'interactive' may skip
    ctx_outline = outline is not False and display_type != 'interactive'
    scalar_bar_mapper = None

    # pre-calculate side tokens for all tracts to avoid regex in loops

    side_info = {n: _get_side_tokens(n) for n in tract_names}
    # the tubes of each tract and their outline, with `outline`
    tubes = {}
    # one copy of each tract and one actor, shown in every view (see add_mesh_once)
    tract_meshes = {}
    actors = shared_actors(display_type)

    # plotting
    for i, (view_name, cfg) in enumerate(sel_views.items()):
        plotter.subplot(i // ncols, i % ncols)

        # add context
        add_context_to_view(plotter, ctx_meshes, cfg['side'], bmesh_alpha, bmesh_color, bmesh_style,
                            style, ctx_outline, **shading_params)

        # add tracts
        for name in tract_names:
            # optimization: early exit for hidden tracts
            has_value = False
            val = np.nan

            if data is not None and not orientation_coloring:
                # check data
                if name in d_data and d_data[name] is not None:
                    val = d_data[name]
                    if np.isscalar(val) and np.isnan(val):
                        has_value = False
                    elif not np.isscalar(val) and np.all(np.isnan(val)):
                        has_value = False
                    else:
                        has_value = True
                else:
                    has_value = False

                if not has_value and nan_alpha == 0:
                    continue

            # side filtering using pre-calculated tokens
            is_left, is_right = side_info[name]
            if cfg['side'] == 'L' and is_right and not is_left: continue
            if cfg['side'] == 'R' and is_left and not is_right: continue

            # load mesh from lru cache
            fpath = file_map.get(name)
            if not fpath: continue
            base_mesh = _retrieve_static_mesh('tracts', fpath)
            if base_mesh is None: continue

            if name not in tract_meshes:
                tract_meshes[name] = base_mesh.copy(deep=False)
            pv_mesh = tract_meshes[name]
            # start with style presets, then override with tract_kwargs and dynamic props
            props = shading_params.copy()
            props.update(tract_kwargs)

            if orientation_coloring:
                pv_mesh['Data'] = pv_mesh.point_data['tangents']

                props.update({
                    'scalars': 'Data', 'rgb': True, 'opacity': alpha
                })

            elif data is not None:
                if np.isscalar(val):
                    pv_mesh['Data'] = np.full(pv_mesh.n_points, val)
                elif len(val) == 1:
                    pv_mesh['Data'] = np.full(pv_mesh.n_points, val[0])
                elif len(val) == pv_mesh.n_points:
                    pv_mesh['Data'] = val
                else:
                    raise ValueError(
                        f"Data shape mismatch for tract '{name}'. Must be a scalar "
                        f"or a 1D array matching the number of points. "
                        f"Array shape: {np.shape(val)}, mesh points: {pv_mesh.n_points}"
                    )

                current_opacity = alpha if has_value else nan_alpha

                props.update({
                    'scalars': 'Data', 'cmap': cmap, 'clim': c_vlim,
                    'nan_color': nan_color, 'opacity': current_opacity, 'show_scalar_bar': False
                })

            else:
                color = d_atlas_colors[name]
                props.update({
                    'color': color, 'opacity': alpha
                })

            # fewer but thicker streamlines, so that there is room for the outline (made once, for
            # all views)
            if outline_kwargs:
                if name not in tubes:
                    step = int(np.clip(pv_mesh.n_lines // 20, 1, 5))
                    tube = pv_mesh.remove_cells(np.arange(pv_mesh.n_cells) % step != 0)
                    tube = tube.tube(radius=0.4, n_sides=6)
                    # an outline would shine through transparent tracts
                    shell = make_outline_mesh(tube, outline_kwargs['line_width']) if props['opacity'] == 1 else None
                    tubes[name] = (tube, shell)
                pv_mesh, shell = tubes[name]
                if shell is not None:
                    add_outline_to_view(plotter, pv_mesh, depth_offset=800, shell=shell, **outline_kwargs)

            actor = add_mesh_once(plotter, actors, pv_mesh, style, **props)
            if region_labels and props['opacity'] == 1:
                add_label_mesh(region_labels, plotter.renderer, pv_mesh, region=name, line_width=3)

            if data is not None and not orientation_coloring and scalar_bar_mapper is None and 'scalars' in props:
                scalar_bar_mapper = actor.mapper

        set_camera(plotter, cfg, zoom=zoom, distance=150)
        plotter.hide_axes()

    # colorbar
    cbar_info = []
    if needs_bottom and scalar_bar_mapper:
        cbar_info.append({'mapper': scalar_bar_mapper, 'cmap': cmap, 'vminmax': c_vlim})

    # finalize
    ret_val = finalize_plot(plotter, export_path, display_type, ax=ax, cbar=cbar,
                            cbar_info=cbar_info, cbar_kwargs=cbar_kwargs, labels=region_labels)

    if display_type != 'interactive':
        del plotter
        gc.collect()

    return ret_val


### PLOT FOR ATLAS-BASED CONNECTOME DATA ###

def _extract_centroids(category, atlas, custom_atlas_path, bmesh_type):
    """calculates 3d spatial centers for all regions in a given atlas."""
    centroids, region_names, atlas_colors = {}, [], {}

    if category == 'subcortical':
        atlas_dir = _resolve_resource_path(atlas, 'subcortical', custom_path=custom_atlas_path)
        file_map = _find_subcortical_files(atlas_dir)
        # same order as get_atlas_regions and plot_subcortical, so matrix rows land on the right nodes
        region_names = get_atlas_regions(atlas, 'subcortical', custom_atlas_path)

        # generate fallback distinct colors for subcortical regions (keyed by sorted name, so they stay stable)
        gen_colors = generate_distinct_colors(len(region_names), seed=42)
        atlas_colors = {n: c for n, c in zip(sorted(region_names), gen_colors)}

        # calculate center of mass for each 3d volumetric mesh
        for name, fpath in file_map.items():
            mesh = pv.read(fpath) if fpath.endswith('.vtk') else load_gii2pv(fpath)
            centroids[name] = mesh.center_of_mass()

    elif category == 'cortical':
        atlas_dir = _resolve_resource_path(atlas, 'cortical', custom_path=custom_atlas_path)
        check_name = None if custom_atlas_path else atlas
        csv_path, lut_path = _find_cortical_files(atlas_dir, strict_name=check_name)
        labels = np.loadtxt(csv_path, dtype=int)

        # extract default atlas categorical colors using the standard parser
        _, lut_hex, lut_names, _ = parse_lut(lut_path)
        atlas_colors = {rname: rhex for rname, rhex in zip(lut_names, lut_hex)}

        # parse raw txt file to safely map region IDs to region names
        true_lut = {}
        with open(lut_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0].isdigit():
                    true_lut[int(parts[0])] = parts[1]

        # load raw geometric vertices to calculate spatial centers
        lh_path, rh_path = get_surface_paths(bmesh_type, 'bmesh')
        lh_v, _ = load_gii(lh_path)
        rh_v, _ = load_gii(rh_path)
        all_verts = np.vstack((lh_v, rh_v))

        # compute the mean coordinate (centroid) of all vertices belonging to each region,
        # in ID order like get_atlas_regions, so matrix rows land on the right nodes
        for rid, rname in sorted(true_lut.items()):
            if rid == 0: continue   # the background, as in parse_lut

            mask = (labels == rid)
            if np.any(mask):
                centroids[rname] = all_verts[mask].mean(axis=0)
            else:
                # assign nan coordinates to tiny regions that fall completely between vertices
                import warnings
                warnings.warn(f"region '{rname}' (ID {rid}) has 0 vertices on this surface. it will be hidden.")
                centroids[rname] = np.array([np.nan, np.nan, np.nan])

            region_names.append(rname)

    return centroids, region_names, atlas_colors


def _parse_node_metrics(metric, mat, actual_thresh, directed, n_nodes, region_names):
    """
    parses the user's input into node scalar values.
    handles constants, internal graph metrics ('strength'), and external data arrays.
    """
    # 1. constant value (e.g., node_size=2.0)
    if isinstance(metric, (int, float)):
        return np.full(n_nodes, float(metric)), False, None

    # 2. internal graph metric
    elif isinstance(metric, str):
        if metric == 'strength':
            # calculate sum of surviving edge weights for each node (safely ignoring nans)
            with np.errstate(invalid='ignore'):
                m_t = np.where(np.abs(mat) > actual_thresh, np.abs(mat), 0)
            res = np.sum(m_t, axis=1) + (np.sum(m_t, axis=0) if directed else 0)
            return res, True, 'strength'
        else:
            raise ValueError(
                f"invalid metric string '{metric}'. the only supported internal graph "
                f"metric string is 'strength'. to use custom data, pass an array, dict, "
                f"list, or pandas object. for a constant size, pass an int or float."
            )

    # 3. external custom data (dict, series, dataframe, list, or array)
    elif isinstance(metric, dict):
        res = np.array([metric.get(n, 0.0) for n in region_names])
        return res, True, "data"
    elif isinstance(metric, pd.Series):
        res = metric.reindex(region_names).fillna(0).values if set(region_names).intersection(metric.index) else metric.values
        return res, True, "data"
    elif isinstance(metric, pd.DataFrame):
        res = metric.reindex(region_names).iloc[:, 0].fillna(0).values if set(region_names).intersection(metric.index) else metric.iloc[:, 0].values
        return res, True, "data"
    elif isinstance(metric, (list, np.ndarray)):
        res = np.array(metric)
        return res, True, "data"

    # 4. fallback safety net
    raise ValueError(
        f"Unrecognized data type for node metric: {type(metric).__name__}. "
        f"expected int, float, str ('strength'), dict, list, array, or pandas object."
    )


def _build_edges(mat, actual_thresh, directed, centroids, region_names, edge_curve, edge_thickness, edge_scaling):
    """constructs the 3d polydata tubes representing the connectome edges."""
    n_nodes = len(region_names)

    # identify indices of surviving edges based on the absolute threshold
    with np.errstate(invalid='ignore'):
        if directed:
            row_idx, col_idx = np.where((np.abs(mat) > actual_thresh) & (~np.eye(n_nodes, dtype=bool)))
        else:
            row_idx, col_idx = np.where(np.triu(np.abs(mat) > actual_thresh, k=1))

    if len(row_idx) == 0:
        return None, None, None

    surviving_weights = [abs(mat[i, j]) for i, j in zip(row_idx, col_idx)]
    if not surviving_weights:
        return None, None, None

    w_min, w_max = min(surviving_weights), max(surviving_weights)

    all_points, all_lines, all_scalars, all_radii = [], [], [], []
    pt_offset = 0

    # if edge_curve is 0, use 2 points (straight line). otherwise, use 10 points (smooth bezier curve)
    t = np.linspace(0, 1, 10 if edge_curve != 0.0 else 2)[:, None]

    for i, j in zip(row_idx, col_idx):
        val = mat[i, j]
        p1, p2 = centroids[region_names[i]], centroids[region_names[j]]

        # safely skip drawing edges connected to missing/nan regions
        if np.any(np.isnan(p1)) or np.any(np.isnan(p2)):
            continue

        # calculate 3d geometry of the edge
        if edge_curve != 0.0:
            # quadratic bezier curve math
            mid, vec = (p1 + p2) / 2.0, p2 - p1
            dist = np.linalg.norm(vec)
            if directed:
                # push curve outwards along the Z-axis cross product
                cross = np.cross(vec, np.array([0, 0, 1]))
                arc_mid = mid + (cross / np.linalg.norm(cross)) * (dist * edge_curve) if np.linalg.norm(cross) > 0 else mid
            else:
                # push curve inwards towards the origin
                norm_mid = np.linalg.norm(mid)
                arc_mid = mid - (mid / norm_mid) * (dist * edge_curve) if norm_mid > 0 else mid
            curve_pts = (1-t)**2 * p1 + 2*(1-t)*t * arc_mid + t**2 * p2
        else:
            # simple straight line between two points
            curve_pts = np.vstack((p1, p2))

        n_pts = len(curve_pts)
        all_points.append(curve_pts)
        all_lines.append([n_pts] + list(range(pt_offset, pt_offset + n_pts)))
        all_scalars.extend([val] * n_pts)

        # calculate physical radius of the tube
        if edge_thickness == 'weight':
            # normalize thickness between 0.1 and 0.9 based on connection strength
            norm_w = 0.1 + 0.8 * ((abs(val) - w_min) / (w_max - w_min)) if w_max > w_min else 1.0
            all_radii.extend([norm_w * edge_scaling] * n_pts)
        else:
            # constant user-provided thickness
            all_radii.extend([float(edge_thickness) * edge_scaling] * n_pts)

        pt_offset += n_pts

    if not all_points:
        return None, None, None

    # combine all individual edge segments into a single pyvista mesh
    edges_poly = pv.PolyData(np.vstack(all_points), lines=np.concatenate(all_lines))
    edges_poly.point_data['Connectivity'] = all_scalars
    edges_poly.point_data['TubeRadius'] = all_radii

    # extrude the lines into 3d tubes using the calculated radii
    return edges_poly.tube(scalars='TubeRadius', absolute=True), np.nanmin(all_scalars), np.nanmax(all_scalars)


def plot_connectome(matrix=None, atlas=None, custom_atlas_path=None,
                    ax=None, cbar=True, cbar_kwargs=None, views=None, layout=None,
                    figsize=None, node_color='strength', node_size='strength', node_cmap='binary',
                    node_vminmax=[None, None], edge_threshold='95%', edge_thickness='weight',
                    edge_scaling=1.0, edge_cmap='coolwarm', edge_color=None, edge_alpha=1.0,
                    edge_vminmax=[None, None], edge_curve=0.1, directed=False,
                    style='default', bmesh_type='midthickness', bmesh_alpha=0.15,
                    bmesh_color='lightgray', zoom=1.2, display_type='matplotlib', export_path=None,
                    outline=None, bmesh_style='default', labels=None, label_style='callouts', label_kwargs=None,
                    category=None):
    """
    visualizes an n x n connectivity matrix as a 3d network in the brain.

    calculates spatial centroids for atlas regions and renders connectivity weights
    as 3d tubes (edges) and spheres (nodes) within a transparent brain hull.

    parameters
    ----------
    matrix : numpy.ndarray or pandas.dataframe, optional
        the (n, n) connectivity matrix. if none, only nodes are plotted.
        nan values are handled gracefully.
    atlas : str, optional
        name of the atlas mapping the regions (e.g., 'aparc', 'aseg').
    custom_atlas_path : str, optional
        path to custom atlas files if bypassing the built-in registry.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbars. False leaves them out. 'hidden' leaves their room empty, so
        the brain has the same size and place as in a plot with colorbars, e.g. to line up brains
        that share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : list of str, optional
        list of views to render (e.g., ['left_lateral', 'superior']).
    layout : tuple, optional
        plotter grid layout (nrows, ncols). auto-generated if none.
    figsize : tuple, optional
        window size in inches (width, height). If None, automatically calculated based on layout.
    node_color : str, array, dict, optional
        can be 'atlas' (default categorical colors), 'strength' (graph metric), a static
        color string ('red'), or a custom data array/dict of matching length.
        default is 'strength' (when no matrix is provided, then 'atlas' is used).
    node_size : float, str, array, dict, optional
        constant float radius, 'strength' (graph metric),
        or a custom data array/dict to scale node sizes.
        default is 'strength' (when no matrix is provided, then 'atlas' is used).
    node_cmap : str, optional
        colormap name for mapped node colors. default is 'binary'.
    node_vminmax : list, optional
        [vmin, vmax] for node colormap clipping.
    edge_threshold : float or str, optional
        minimum absolute weight to display an edge. strings like '90%'
        calculate percentiles of the matrix. default is '95%'.
    edge_thickness : float or str, optional
        'weight' to scale by connection strength, or a constant float.
    edge_scaling : float, optional
        global multiplier for edge tube thickness. default is 1.0.
    edge_cmap : str, optional
        colormap name for edges. default is 'coolwarm'.
    edge_color : str, optional
        constant color for all edges, overriding the colormap.
    edge_alpha : float, optional
        opacity of the edges (0.0 to 1.0). default is 1.0.
    edge_vminmax : list, optional
        [vmin, vmax] for edge colormap clipping.
    edge_curve : float, optional
        amount of bend applied to edges. 0.0 draws straight lines. default is 0.1.
    directed : bool, optional
        if true, renders asymmetrical connections (full matrix instead of upper triangle).
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default.
    bmesh_type : str, optional
        surface to render as context (e.g., 'midthickness', or 'midthickness_cb' with the
        cerebellum and brainstem). default is 'midthickness'. Nodes are placed on the cortex.
    bmesh_alpha : float, optional
        Opacity of the context brain mesh. Default is 0.15.
    bmesh_color : str, optional
        color of the context brain hull. default is 'lightgray'.
    zoom : float, optional
        camera zoom level. default is 1.2.
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        'matplotlib': returns a matplotlib figure and axis (default).
        'interactive': opens an interactive trame viewer in the browser.
        'pyvista': returns a static jupyter widget (legacy behavior).
        'object': returns the raw pyvista plotter object.
    export_path : str, optional
        path to save the exported image.
    outline : bool or dict, optional
        Draw an outline around the nodes. By default it is drawn for the 2D-looking
        styles ('flat' and 'toon') and left out for the others. Use True or False to choose,
        or a dict to change its look, e.g. ``{'color': 'gray', 'line_width': 1.0}`` (width in mm,
        default is black and 0.4).
    bmesh_style : {'default', 'glass'}, optional
        Look of the context brain. 'default' has the same transparency everywhere and the look of
        `style` ('toon' and 'flat' add an outline behind the data, not with ``outline=False`` or in
        'interactive'), 'glass' is clear in the middle and darker towards the edges, so it covers
        less of the data.
    labels : bool, str, list, numpy.ndarray or dict, optional
        Write node (region) names on the figure. Default None (no labels). True labels every node
        that shows in a view; a name, a list of names or a bool array (one value per node, in the
        order of the matrix rows) labels those; a dict ``{name: text}`` labels those with your own
        text. A label goes on each view where its node is visible. Nodes of size 0 get no label.
        With many nodes, pass a list of the ones to name. With display_type='interactive', a click
        on a node shows its name (and value) instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the names beside the brain, each with a line to its node. In a figure
        yabplot makes, the views get wider to make room. 'names': the names on the nodes (beside
        them); a name that would cover another is left out. 'numbers': a number on each node (its
        place in the matrix rows, from 1) and a key below the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).
    category : str or None, optional
        Which kind of atlas `atlas` is, 'cortical' or 'subcortical'. Only needed for names that
        are both, like 'aal3' (cortical unless given). Found from the files for `custom_atlas_path`.

    returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter.
    """

    # detect atlas category and validate inputs
    bmesh_type = bmesh_type or 'midthickness'
    if category not in (None, 'cortical', 'subcortical'):
        raise ValueError("category must be 'cortical' or 'subcortical'.")
    found = []
    if custom_atlas_path and category is None:
        # the files can also be a folder down, as for the other plots
        files = [f for _, _, names in os.walk(custom_atlas_path) for f in names]
        if any(f.endswith('.csv') for f in files): category = 'cortical'
        elif any(f.endswith('.vtk') or f.endswith('.gii') for f in files): category = 'subcortical'
        else: raise ValueError("could not detect atlas type in custom path.")
    elif not custom_atlas_path:
        atlas = atlas or 'aparc'
        resources = get_available_resources()
        found = [c for c in ('cortical', 'subcortical') if atlas in resources.get(c, [])]
        if not found: raise ValueError(f"atlas '{atlas}' not found in registry.")
        if category is not None and category not in found:
            raise ValueError(f"atlas '{atlas}' is not a {category} atlas.")
        category = category or found[0]

    # load visual context brain
    bmesh = load_bmesh(bmesh_type) if bmesh_type else {}

    # compute spatial centers
    centroids, region_names, atlas_colors = _extract_centroids(category, atlas, custom_atlas_path, bmesh_type)

    # matrix parsing and nan-proof thresholding
    n_nodes = len(region_names)
    if matrix is not None:
        if isinstance(matrix, pd.DataFrame):
            mat = matrix.reindex(index=region_names, columns=region_names).values if set(region_names).intersection(matrix.index) else matrix.values
        else:
            mat = np.array(matrix, dtype=float)

        if mat.shape != (n_nodes, n_nodes):
            other = [c for c in found if c != category]
            hint = f" '{atlas}' is also a {other[0]} atlas: pass category='{other[0]}'." if other else ""
            raise ValueError(f"matrix shape {mat.shape} does not match atlas regions ({n_nodes}).{hint}")

        if isinstance(edge_threshold, str) and edge_threshold.endswith('%'):
            perc = float(edge_threshold.strip('%'))
            # the percentile of the edges that can be drawn: both directions when directed
            edges = mat[~np.eye(n_nodes, dtype=bool)] if directed else mat[np.triu_indices_from(mat, k=1)]
            edges = np.abs(edges)
            valid_edges = edges[~np.isnan(edges)]
            actual_thresh = np.percentile(valid_edges, perc) if len(valid_edges) > 0 else 0
        else:
            actual_thresh = float(edge_threshold)
    else:
        mat, actual_thresh = np.zeros((n_nodes, n_nodes)), 1.0

    # build node geometry
    node_cloud = pv.PolyData(np.array([centroids[n] for n in region_names]))

    # parse node sizes (constant, 'strength', or custom data array)
    raw_sizes, is_size_mapped, _ = _parse_node_metrics(node_size, mat, actual_thresh, directed, n_nodes, region_names)
    if is_size_mapped:
        s_min, s_max = np.nanmin(raw_sizes), np.nanmax(raw_sizes)
        # scale radii between 0 and 4 based on the data
        node_cloud.point_data['Radius'] = 0.0 + 4.0 * (raw_sizes - s_min) / (s_max - s_min) if s_max > s_min else np.full(n_nodes, 2.0)
    else:
        node_cloud.point_data['Radius'] = raw_sizes

    # parse node colors
    is_node_mapped, color_name = False, None
    n_vmin, n_vmax = None, None

    # without a matrix there is no strength to color by: the atlas colors, unless others are given
    if matrix is None and isinstance(node_color, str) and node_color == 'strength':
        node_color = 'atlas'

    if isinstance(node_color, str) and node_color == 'atlas':
        # use default atlas categorical colors
        node_cloud.point_data['Color'] = np.array(
            [np.array(to_rgba(atlas_colors.get(n, '#cccccc'))[:3]) * 255 for n in region_names]
        ).astype(np.uint8)
        rgb_mode = True

    elif isinstance(node_color, str) and node_color != 'strength':
        # use a constant user-provided color string (e.g., 'red')
        node_cloud.point_data['Color'] = np.array(
            [np.array(to_rgba(node_color)[:3]) * 255 for _ in region_names]
        ).astype(np.uint8)
        rgb_mode = True

    elif isinstance(node_color, dict) and node_color and isinstance(next(iter(node_color.values())), str):
        # use a custom dictionary mapping regions to specific color strings
        node_cloud.point_data['Color'] = np.array(
            [np.array(to_rgba(node_color.get(n, 'white'))[:3]) * 255 for n in region_names]
        ).astype(np.uint8)
        rgb_mode, is_node_mapped = True, False

    else:
        # map scalar values (like 'strength' or custom data) to a colormap
        raw_colors, is_color_mapped, color_name = _parse_node_metrics(node_color, mat, actual_thresh, directed, n_nodes, region_names)
        node_cloud.point_data['Color'] = raw_colors
        rgb_mode, is_node_mapped = False, True

        n_vmin = node_vminmax[0] if node_vminmax[0] is not None else np.nanmin(raw_colors)
        n_vmax = node_vminmax[1] if node_vminmax[1] is not None else np.nanmax(raw_colors)
        n_vmin, n_vmax = widen_equal_limits(n_vmin, n_vmax)

    nodes_mesh = node_cloud.glyph(
        scale='Radius', geom=pv.Sphere(radius=1.0, theta_resolution=16, phi_resolution=16), orient=False
    )

    # build edge geometry
    merged_edges, e_vmin, e_vmax = None, None, None
    if matrix is not None:
        merged_edges, e_vmin, e_vmax = _build_edges(
            mat, actual_thresh, directed, centroids, region_names,
            edge_curve, edge_thickness, edge_scaling
        )
        if e_vmin is not None:
            e_vmin = edge_vminmax[0] if edge_vminmax[0] is not None else e_vmin
            e_vmax = edge_vminmax[1] if edge_vminmax[1] is not None else e_vmax
            e_vmin, e_vmax = widen_equal_limits(e_vmin, e_vmax)

    # scene layout configuration
    sel_views = get_view_configs(views)
    region_labels = start_labels(labels, region_names, label_style, label_kwargs)
    ax, display_type, figsize = prepare_plotter(ax, display_type, sel_views, layout, figsize,
                                                label_view_width(region_labels), cbar)

    is_edge_mapped = (merged_edges is not None) and (edge_color is None)
    # node sizes and edge widths get no colorbar
    needs_bottom = is_node_mapped or is_edge_mapped

    plotter, ncols, nrows = setup_plotter(sel_views, layout, figsize, display_type,
                                          needs_bottom_row=needs_bottom, cbar=cbar)
    shading_params = get_shading_preset(style)
    outline_kwargs = get_outline_kwargs(outline, style, line_width=0.4)
    # the context outline needs vtk shaders, which the browser (vtk.js) in 'interactive' may skip
    ctx_outline = outline is not False and display_type != 'interactive'
    node_mapper, edge_mapper = None, None

    # one sphere per node for the labels, the names go beside the nodes
    if region_labels:
        region_labels['beside'] = True
        node_spheres = {n: pv.Sphere(radius=r, center=c, theta_resolution=12, phi_resolution=12)
                        for n, c, r in zip(region_names, node_cloud.points, node_cloud['Radius'])
                        if r > 0 and not np.any(np.isnan(c))}

    # render loop over views
    for i, (view_name, cfg) in enumerate(sel_views.items()):
        plotter.subplot(i // ncols, i % ncols)
        add_context_to_view(plotter, bmesh, cfg['side'], bmesh_alpha, bmesh_color, bmesh_style,
                            style, ctx_outline, **shading_params)

        if outline_kwargs:
            add_outline_to_view(plotter, nodes_mesh, **outline_kwargs)

        # render nodes
        node_props = shading_params.copy()
        node_props.update({'scalars': 'Color', 'rgb': rgb_mode, 'show_scalar_bar': False})
        if not rgb_mode: node_props.update({'cmap': node_cmap, 'clim': [n_vmin, n_vmax]})

        n_actor = plotter.add_mesh(nodes_mesh, **node_props)
        add_shader(n_actor, style)
        if region_labels:
            for n, sphere in node_spheres.items():
                add_label_mesh(region_labels, plotter.renderer, sphere, region=n)
        if not rgb_mode and node_mapper is None: node_mapper = n_actor.mapper

        # render edges
        if merged_edges is not None:
            edge_props = shading_params.copy()
            edge_props.update({'opacity': edge_alpha, 'show_scalar_bar': False})
            if edge_color is not None:
                edge_props.update({'color': edge_color})
            else:
                edge_props.update({'scalars': 'Connectivity', 'cmap': edge_cmap, 'clim': [e_vmin, e_vmax]})

            e_actor = plotter.add_mesh(merged_edges, **edge_props)
            add_shader(e_actor, style)
            if edge_color is None and edge_mapper is None: edge_mapper = e_actor.mapper

        set_camera(plotter, cfg, zoom=zoom)
        plotter.hide_axes()

    # colorbars
    cbar_info = []
    if needs_bottom:
        # use concise titles for colorbars to prevent layout squeezing
        edge_title = "edge weights" if is_edge_mapped else "edges"
        node_title = f"node {color_name}" if is_node_mapped and color_name else "nodes"

        if edge_mapper is not None:
            cbar_info.append({'mapper': edge_mapper, 'cmap': edge_cmap, 'vminmax': [e_vmin, e_vmax],
                              'title': edge_title})
        if node_mapper is not None:
            cbar_info.append({'mapper': node_mapper, 'cmap': node_cmap, 'vminmax': [n_vmin, n_vmax],
                              'title': node_title})

    return finalize_plot(plotter, export_path=export_path, display_type=display_type, ax=ax,
                         cbar=cbar, cbar_info=cbar_info, cbar_kwargs=cbar_kwargs, labels=region_labels)


### PLOT FOR VOXEL-WISE DATA ###

def plot_voxelwise(nii_path, threshold='95%', n_levels=20, ax=None, cbar=True, cbar_kwargs=None, 
                   views=None, layout=None, figsize=None, cmap='coolwarm', 
                   vminmax=[None, None], blur_sigma=0.0, smooth_i=0, smooth_f=0.0,
                   style='default', bmesh='midthickness', bmesh_alpha=0.15, 
                   bmesh_color='lightgray', ignore_bmesh=True, zoom=1.2, 
                   display_type='matplotlib', export_path=None, outline=None, bmesh_style='default',
                   labels=None, label_style='callouts', label_kwargs=None, min_cluster_size=20):
    """
    Visualize 3D voxelwise data from a NIfTI file by extracting it as surface meshes.

    This function extracts topographical shells (isosurfaces) from a volumetric image
    and renders them within a transparent brain mesh and makes the high-intensity
    layers with higher priority and more visible.

    Parameters
    ----------
    nii_path : str
        Path to the NIfTI file to visualize.
    threshold : float or str, optional
        Value below which voxels are hidden. Can be a float or a percentage
        string like '95%'. Default is '95%'.
    n_levels : int, optional
        Number of nested isosurfaces to generate. Higher values show more detail
        of the internal intensity gradient. Default is 20.
    ax : matplotlib.axes.Axes, optional
        Matplotlib axis to render into if display_type is 'matplotlib'.
    cbar : bool or 'hidden', optional
        Whether to draw the colorbar. False leaves it out. 'hidden' leaves its room empty, so the
        brain has the same size and place as in a plot with a colorbar, e.g. to line up brains that
        share one colorbar. Default is True.
    cbar_kwargs : dict, optional
        Arguments passed to the colorbar (`matplotlib.pyplot.colorbar`).
    views : list of str, optional
        Views to display (e.g. 'left_lateral', 'superior'). Defaults to all views.
    layout : tuple (rows, cols), optional
        Grid layout for subplots. If None, auto-calculated.
    figsize : tuple (width, height), optional
        Window size in inches.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap for the continuous voxel data.
    vminmax : list [min, max], optional
        Colormap bounds. If [None, None], uses robust 1st/99th percentiles.
    blur_sigma : float, optional
        Gaussian blur (voxel units) applied before thresholding for smoother geometry.
    smooth_i : int, optional
        Number of Laplacian smoothing iterations for the extracted mesh.
    smooth_f : float, optional
        Relaxation factor for mesh smoothing.
    style : str, optional
        3D-looking ('default', 'matte', 'sculpted', 'soft') or 2D-looking style ('flat', 'toon').
        The 2D-looking ones have an `outline` by default. The data itself always keeps its exact
        colors, so the style only changes the context brain and the lines that are drawn on the data.
    bmesh : str, dict, or pyvista.PolyData, optional
        Background context brain mesh. Accepts the name of a built-in mesh
        (e.g. 'midthickness', 'pial', or 'pial_cb' with the cerebellum and brainstem; see
        `get_available_resources('bmesh')`), a single PolyData, a dict with 'L'/'R' keys, or
        None to hide it.
        The built-in meshes are in MNI152NLin6Asym space (see Notes).
        Default is 'midthickness'.
    bmesh_alpha : float, optional
        Opacity of the context brain mesh. Default is 0.15.
    bmesh_color : str, optional
        Color of the context brain mesh.
    ignore_bmesh : bool, optional
        If True (default), data renders on top of brain regardless of depth (X-ray).
        If False, brain surface correctly obscures the internal data.
    zoom : float, optional
        Camera zoom level. Default is 1.2.
    display_type : {'matplotlib', 'interactive', 'pyvista', 'object'}, optional
        Rendering backend and return type. Default is 'matplotlib'.
    export_path : str, optional
        If provided, saves the final figure to this path.
    outline : bool or dict, optional
        Draw an outline around the clusters, and thinner lines inside of them at every few
        levels, like in a contour map. By default it is drawn for the 2D-looking
        styles ('flat' and 'toon') and left out for the others. Use True or False to choose,
        or a dict to change its look, e.g. ``{'color': 'gray', 'line_width': 1.0}`` (width in mm,
        default is black and 0.6).
    bmesh_style : {'default', 'glass'}, optional
        Look of the context brain. 'default' has the same transparency everywhere and the look of
        `style` ('toon' and 'flat' add an outline behind the data, not with ``outline=False`` or in
        'interactive'), 'glass' is clear in the middle and darker towards the edges, so it covers
        less of the data.
    labels : bool, list or dict, optional
        Label the clusters: groups of touching voxels beyond the threshold (positive and negative
        apart), numbered by size from the biggest. Default None (no labels). True writes the
        coordinate of each cluster's peak (x, y, z in mm, in the space of the image); a list gives
        your own text, biggest cluster first; a dict ``{number: text}`` names the clusters in it. A
        label goes on each view where its cluster is visible. With display_type='interactive', a
        click on a cluster shows its number, peak coordinate and peak value instead.
    label_style : {'callouts', 'names', 'numbers'}, optional
        'callouts' (default): the texts beside the brain, each with a line to its cluster. In a
        figure yabplot makes, the views get wider to make room. 'names': the texts on the clusters;
        one that would cover another is left out. 'numbers': the cluster number on each cluster and
        a key below the figure.
    label_kwargs : dict, optional
        Look of the labels: 'fontsize' (in points, default 5), 'color' (of the text, default black),
        'halo' (outline around the text, default white, None for none), 'line_color' and
        'line_width' (of the callout lines, default '#333333' and 0.4).
    min_cluster_size : int, optional
        Clusters with fewer voxels get no label. Default is 20.

    Returns
    -------
    matplotlib.axes.Axes or pyvista.Plotter or IPython.display.DisplayObject
        returns based on display_type:
        - 'matplotlib': returns a matplotlib axes object.
        - 'interactive': returns a trame browser viewer.
        - 'pyvista': returns a static jupyter widget.
        - 'object': returns the raw pyvista plotter object.

    Notes
    -----
    The volume is placed using the affine stored in the NIfTI header. It is not
    resampled or registered, so it can be in any space, but it only lines up with
    the context brain if both are in the same space.

    The built-in meshes are group-average cortical surfaces from the Human
    Connectome Project (fs_LR 32k) in MNI152NLin6Asym space, without cerebellum
    or brainstem. For data in another space (e.g. MNI152NLin2009cAsym from
    fMRIPrep, or a subject's native space), build a matching context brain with
    `load_nii_as_mesh`, for instance from a brain mask, and pass it as `bmesh`.
    """

    # load and validate data
    img = nib.load(nii_path)
    data = img.get_fdata()

    if data.ndim > 3:
        warnings.warn(f"[WARNING] detected {data.ndim}d nifti volume. using the first volume (index 0).")
        data = data[..., 0]

    data = np.nan_to_num(data, nan=0.0)

    # resolve threshold
    if isinstance(threshold, str) and threshold.endswith('%'):
        perc = float(threshold.strip('%'))
        valid_vals = np.abs(data[data != 0.0])
        actual_threshold = np.percentile(valid_vals, perc) if valid_vals.size > 0 else 1e-6
    else:
        actual_threshold = float(threshold) if threshold is not None else 1e-6

    # resolve color limits
    valid_original_mask = (np.abs(data) >= actual_threshold)
    if np.any(valid_original_mask):
        surviving = data[valid_original_mask]
        has_negative = np.any(surviving < -actual_threshold)

        if has_negative:
            limit = max(np.percentile(np.abs(surviving), 99), actual_threshold * 1.1)
            vmin_auto, vmax_auto = -limit, limit
        else:
            vmin_auto = np.percentile(surviving, 1)
            vmax_auto = np.percentile(surviving, 99)

        if vmin_auto == vmax_auto:
            vmin_auto, vmax_auto = np.min(surviving), np.max(surviving)
    else:
        raise ValueError(f"No voxels found above threshold {actual_threshold}.")

    vmin = vminmax[0] if vminmax[0] is not None else vmin_auto
    vmax = vminmax[1] if vminmax[1] is not None else vmax_auto

    # mesh extraction via nested isosurfaces
    data_to_contour = gaussian_filter(data, sigma=float(blur_sigma)) if blur_sigma > 0 else data
    grid = pv.ImageData()
    grid.dimensions = data.shape
    grid.point_data['Data'] = data_to_contour.flatten(order='F')

    # generate levels for both positive and negative (if applicable)
    pos_levels = np.linspace(actual_threshold, vmax, int(n_levels)) if vmax > actual_threshold else []
    neg_levels = np.linspace(-actual_threshold, vmin, int(n_levels)) if vmin < -actual_threshold else []
    shell_meshes = [] # List of (mesh, level_value)
    for val in pos_levels:
        mesh = grid.contour(isosurfaces=[val], scalars='Data')
        if mesh.n_points > 0:
            mesh.transform(img.affine, inplace=True)
            if smooth_i and smooth_i > 0:
                mesh = mesh.smooth(n_iter=int(smooth_i), relaxation_factor=float(smooth_f))
            shell_meshes.append((mesh, val))
    for val in neg_levels:
        mesh = grid.contour(isosurfaces=[val], scalars='Data')
        if mesh.n_points > 0:
            mesh.transform(img.affine, inplace=True)
            if smooth_i and smooth_i > 0:
                mesh = mesh.smooth(n_iter=int(smooth_i), relaxation_factor=float(smooth_f))
            shell_meshes.append((mesh, val))

    if not shell_meshes:
        raise ValueError("Extracted mesh has no vertices. Adjust threshold or blur_sigma.")

    # clusters for the labels: their outer surface, and their peak
    region_labels = None
    if not labels_off(labels):
        clusters = _voxel_clusters(data, data_to_contour, actual_threshold, img.affine, min_cluster_size)
        peaks = ['({:.0f}, {:.0f}, {:.0f})'.format(*c['peak_mm']) for c in clusters]
        # the name, shown on a click, has the number and the peak; the text is what is written
        names = [f'cluster {i + 1} {p}' for i, p in enumerate(peaks)]
        if isinstance(labels, dict):
            unknown = [k for k in labels if not 1 <= int(k) <= len(names)]
            if unknown:
                warnings.warn(f"labels: there are {len(names)} clusters, ignoring {unknown}")
            texts = {names[int(k) - 1]: str(t) for k, t in labels.items() if 1 <= int(k) <= len(names)}
        elif isinstance(labels, (bool, np.bool_)):
            texts = dict(zip(names, peaks))
        elif isinstance(labels, (list, tuple, np.ndarray)) and np.asarray(labels).dtype != bool:
            texts = dict(zip(names, map(str, labels)))
        else:
            raise ValueError("labels in plot_voxelwise must be True, a list of texts or a dict "
                             "{cluster number: text}.")
        region_labels = start_labels(texts, names, label_style, label_kwargs,
                                     values={n: c['peak_value'] for n, c in zip(names, clusters)})
        cluster_meshes = dict(zip(names, (c['surface'] for c in clusters)))

    # plotter setup
    sel_views = get_view_configs(views)
    ax, display_type, figsize = prepare_plotter(ax, display_type, sel_views, layout, figsize,
                                                label_view_width(region_labels), cbar)

    plotter, ncols, nrows = setup_plotter(sel_views, layout, figsize, display_type, cbar=cbar)
    for ren in plotter.renderers:
        ren.enable_depth_peeling(number_of_peels=20)
    shading_params = get_shading_preset(style)
    outline_kwargs = get_outline_kwargs(outline, style)
    # the context outline needs vtk shaders, which the browser (vtk.js) in 'interactive' may skip
    ctx_outline = outline is not False and display_type != 'interactive'
    scalar_bar_mapper = None

    # outline of the clusters and thinner lines every few levels, like a contour map
    line_step = max(1, int(n_levels) // 5)
    line_levels = {val: 1.0 if i == 0 else 0.5 for levels in (pos_levels, neg_levels)
                   for i, val in enumerate(levels[::line_step])}

    # load context brain mesh
    ctx_meshes = load_bmesh(bmesh)
    # each shell for the side of a view, and its outline
    side_shells = {}

    # rendering loop
    for i, (view_name, cfg) in enumerate(sel_views.items()):
        plotter.subplot(i // ncols, i % ncols)

        # base depth offset: push entire voxel group relative to brain
        voxel_group_base = -20000.0 if ignore_bmesh else 20000.0
        # the outlines go between the shells, so only the adding order should matter
        if outline_kwargs: voxel_group_base *= 5

        def set_depth_offset(actor, offset):
            actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(offset, offset)

        # helper to add shells from low to peak intensity
        # adding cores last ensures peak visibility in painter's algorithm
        def add_voxel_data():
            nonlocal scalar_bar_mapper
            sorted_shells = sorted(shell_meshes, key=lambda x: abs(x[1]))
            for s_idx, (mesh, val) in enumerate(sorted_shells):
                # hemisphere filtering, and the outline of the shell (both made once per side)
                if (s_idx, cfg['side']) not in side_shells:
                    m_plot = mesh
                    if cfg['side'] == 'L':
                        m_plot = mesh.clip(normal='x', origin=(0,0,0), invert=True)
                    elif cfg['side'] == 'R':
                        m_plot = mesh.clip(normal='x', origin=(0,0,0), invert=False)
                    line = None
                    if outline_kwargs and val in line_levels and m_plot.n_points > 0:
                        line = make_outline_mesh(m_plot, outline_kwargs['line_width'] * line_levels[val])
                    side_shells[s_idx, cfg['side']] = (m_plot, line)
                m_plot, line = side_shells[s_idx, cfg['side']]

                if m_plot.n_points == 0: continue

                # higher priority = closer to the camera, so peak cores are always on top
                local_priority = voxel_group_base - (100.0 * (s_idx + 1))

                # added before its shell, so that only the edge of the outline is left to see
                if line is not None:
                    line = add_outline_to_view(plotter, m_plot, culling=False, shell=line, **outline_kwargs)
                    set_depth_offset(line, local_priority)

                actor = plotter.add_mesh(
                    m_plot, scalars='Data', cmap=cmap, clim=(vmin, vmax),
                    opacity=1.0, show_scalar_bar=False, smooth_shading=True,
                    lighting=False, name=f"voxels_{i}_{s_idx}"
                )

                set_depth_offset(actor, local_priority)

                if scalar_bar_mapper is None:
                    scalar_bar_mapper = actor.mapper

        def add_brain():
            for actor in add_context_to_view(plotter, ctx_meshes, cfg['side'], bmesh_alpha, bmesh_color,
                                             bmesh_style, style, ctx_outline, **shading_params):
                set_depth_offset(actor, 0.0)

        # relative addition order
        if ignore_bmesh:
            add_brain()
            add_voxel_data()
        else:
            add_voxel_data()
            add_brain()

        if region_labels:
            for name, c_mesh in cluster_meshes.items():
                if cfg['side'] in ('L', 'R'):
                    c_mesh = c_mesh.clip(normal='x', origin=(0, 0, 0), invert=(cfg['side'] == 'L'))
                add_label_mesh(region_labels, plotter.renderer, c_mesh, region=name)

        set_camera(plotter, cfg, zoom=zoom)
        plotter.hide_axes()

    # colorbar setup
    cbar_info = []
    if scalar_bar_mapper:
        cbar_info.append({'mapper': scalar_bar_mapper, 'cmap': cmap, 'vminmax': [vmin, vmax],
                          'title': "voxel values"})

    return finalize_plot(plotter, export_path, display_type, ax=ax, cbar=cbar, cbar_info=cbar_info,
                         cbar_kwargs=cbar_kwargs, labels=region_labels)


def _voxel_clusters(data, data_to_contour, threshold, affine, min_size):
    """groups of touching voxels beyond the threshold (positive and negative apart), biggest
    first: a list of dicts with their outer 'surface', 'peak_mm' and 'peak_value'."""
    clusters = []
    for sign in (1, -1):
        found, _ = ndimage.label(sign * data >= threshold, structure=np.ones((3, 3, 3)))
        for k, box in enumerate(ndimage.find_objects(found), start=1):
            # one voxel of room around the cluster, so its surface is closed
            box = tuple(slice(max(b.start - 1, 0), b.stop + 1) for b in box)
            inside = found[box] == k
            size = int(inside.sum())
            if size < min_size:
                continue
            grid = pv.ImageData(dimensions=inside.shape, origin=[b.start for b in box])
            grid.point_data['v'] = np.where(inside, sign * data_to_contour[box], 0.0).flatten(order='F')
            surface = grid.contour(isosurfaces=[threshold], scalars='v')
            if surface.n_points == 0:
                continue
            surface.transform(affine, inplace=True)
            # the highest voxel; of several as high (e.g. a mask), the one nearest their middle
            vals = np.where(inside, sign * data[box], -np.inf)
            top = np.argwhere(vals == vals.max())
            peak = top[np.argmin(np.linalg.norm(top - top.mean(axis=0), axis=1))]
            peak_vox = peak + [b.start for b in box]
            clusters.append({'size': size, 'surface': surface,
                             'peak_mm': affine[:3, :3] @ peak_vox + affine[:3, 3],
                             'peak_value': float(data[tuple(peak_vox)])})
    return sorted(clusters, key=lambda c: -c['size'])
