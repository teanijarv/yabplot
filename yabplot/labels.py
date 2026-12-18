import warnings
import numpy as np
import pyvista as pv
from scipy import ndimage
from vtkmodules.vtkRenderingCore import vtkTextActor

# region labels: the names of regions written on a figure, or shown on a click.
# where a region shows is found by drawing each view once more, off screen, with every region in
# its own flat color (an "ID" picture). a label goes on the pixel deepest inside the visible part
# of its region, so it lands on the region even when it is partly hidden, and a region that is
# hidden in a view gets no label there.

LABEL_STYLES = ('callouts', 'names', 'numbers')

# look of the text and lines; label_kwargs can change any of these
_DEFAULTS = {
    'fontsize': 5, 'color': 'black', 'halo': 'white', 'halo_width': 1.5,
    'line_color': '#333333', 'line_width': 0.4, 'dot_size': 1.6,
}

# codes in the ID picture: 0 is the background, 1 hides what is behind it but gets no label,
# region k (an index into the names) is drawn as k + 2
_BACKGROUND, _OCCLUDER, _FIRST = 0, 1, 2


### THE LABELS OF A FIGURE ###

def labels_off(labels):
    """whether `labels` asks for no labels (None or False)."""
    return labels is None or (isinstance(labels, (bool, np.bool_)) and not labels)


def start_labels(labels, names, style='callouts', kwargs=None, numbers=None, values=None):
    """
    the labels of one figure as a dict, or None without labels. `labels` is True (all regions), a
    name, a list of names, a bool array (one value per region), a bool pandas Series indexed by
    name, or a dict {name: text}. what each view shows is added with `add_label_mesh`.
    numbers: {name: number} for the 'numbers' style (default: the place in `names`, from 1).
    values: {name: value}, shown with the name on a click.
    """
    if labels_off(labels):
        return None
    if style not in LABEL_STYLES:
        raise ValueError(f"label_style must be one of {LABEL_STYLES}, not {style!r}.")
    unknown = set(kwargs or {}) - set(_DEFAULTS)
    if unknown:
        raise ValueError(f"unknown label_kwargs {sorted(unknown)}, use any of {sorted(_DEFAULTS)}.")

    if isinstance(labels, (bool, np.bool_)):
        wanted = {n: n for n in names}
    elif isinstance(labels, dict):
        wanted = {str(n): str(t) for n, t in labels.items()}
    elif hasattr(labels, 'index') and hasattr(labels, 'items') and getattr(labels, 'dtype', None) == bool:
        # a pandas Series of bools (e.g. p < 0.05) picks by its index, like data does
        wanted = {str(n): str(n) for n, keep in labels.items() if keep}
    else:
        arr = np.asarray([labels] if isinstance(labels, str) else labels)
        if arr.dtype == bool:
            if len(arr) != len(names):
                raise ValueError(f"labels mask has {len(arr)} values, the atlas has {len(names)} regions.")
            wanted = {n: n for n, keep in zip(names, arr) if keep}
        else:
            wanted = {str(n): str(n) for n in arr}
    unknown = [n for n in wanted if n not in set(names)]
    if unknown:
        warnings.warn(f"labels: ignoring names that are not regions of the atlas: {unknown}")
    texts = {n: t for n, t in wanted.items() if n in set(names)}

    return {
        'names': list(names),
        'texts': texts,                                 # {name: text} of the regions to label
        'style': style,
        'look': {**_DEFAULTS, **(kwargs or {})},
        'numbers': numbers or {n: i + 1 for i, n in enumerate(names)},
        'values': {} if values is None else values,
        'named': len(texts) < len(names),               # some regions were picked: warn if one is not shown
        'beside': False,                                # text next to the region (nodes), not on it
        'index': {n: i for i, n in enumerate(names)},
        'views': {},                                    # renderer: [(mesh, codes, line_width)]
    }


def add_label_mesh(labels, renderer, mesh, region=None, cell_regions=None, line_width=None):
    """adds what a view shows: one region, a region index per cell (-1 for none), or (neither)
    a mesh that only hides what is behind it."""
    layers = labels['views'].setdefault(renderer, [])
    if mesh is None or mesh.n_cells == 0:
        return
    if cell_regions is not None:
        cell_regions = np.asarray(cell_regions)
        codes = np.where(cell_regions < 0, _OCCLUDER, cell_regions + _FIRST)
    elif region in labels['index']:
        codes = np.full(mesh.n_cells, labels['index'][region] + _FIRST)
    else:
        codes = np.full(mesh.n_cells, _OCCLUDER)
    layers.append((mesh, codes, line_width))


def label_view_width(labels, base=3.5):
    """inches per view of an automatic figure: callouts get room for the longest text on both
    sides of the brain."""
    if labels is None or labels['style'] != 'callouts' or not labels['texts']:
        return base
    longest = max(len(line) for t in labels['texts'].values() for line in t.split('\n'))
    return base + 2 * (longest * labels['look']['fontsize'] * 0.55 / 72 + 0.1)


def region_ids_per_cell(faces, vertex_regions):
    """the region of each triangle: the one two of its corners share, else its first corner's."""
    a, b, c = (vertex_regions[faces[:, k]] for k in range(3))
    return np.where(b == c, b, a)


### WHERE EACH REGION SHOWS ###

def _code_to_rgb(codes):
    codes = np.asarray(codes, dtype=np.int64)
    return np.stack([codes & 255, (codes >> 8) & 255, (codes >> 16) & 255], axis=-1).astype(np.uint8)


def _rgb_to_code(img):
    img = img[..., :3].astype(np.int64)
    return img[..., 0] | (img[..., 1] << 8) | (img[..., 2] << 16)


def _id_plotter():
    """an off-screen plotter for ID pictures: flat colors, no smoothing of the edges."""
    p = pv.Plotter(off_screen=True, lighting=None)
    p.disable_anti_aliasing()
    p.render_window.SetMultiSamples(0)
    p.set_background('black')
    return p


def _paint_ids(p, renderer, window_size, layers):
    """the codes seen in the view of `renderer`, drawn with the ID plotter `p`, and where the view
    starts in the window (x, y from the top left)."""
    vp = renderer.GetViewport()
    p.window_size = (max(1, int(round((vp[2] - vp[0]) * window_size[0]))),
                     max(1, int(round((vp[3] - vp[1]) * window_size[1]))))
    p.clear_actors()
    for mesh, codes, line_width in layers:
        m = mesh.copy(deep=False)
        m.cell_data['_id_rgb'] = _code_to_rgb(codes)
        p.add_mesh(m, scalars='_id_rgb', rgb=True, preference='cell', lighting=False,
                   show_scalar_bar=False, reset_camera=False, line_width=line_width or 1)
    cam = renderer.GetActiveCamera()
    p.camera.position = cam.GetPosition()
    p.camera.focal_point = cam.GetFocalPoint()
    p.camera.up = cam.GetViewUp()
    p.camera.parallel_projection = bool(cam.GetParallelProjection())
    p.camera.parallel_scale = cam.GetParallelScale()
    p.camera.view_angle = cam.GetViewAngle()
    p.renderer.ResetCameraClippingRange()
    p.render()  # after the first picture, screenshot reads the window without drawing it again
    img = p.screenshot(return_img=True, transparent_background=False)
    return _rgb_to_code(img), (vp[0] * window_size[0], (1 - vp[3]) * window_size[1])


def _other_spots(dist, codes, box, code, r, n=6):
    """a few more places deep inside a region, apart from each other, for when a label does not
    fit at the best one."""
    d = np.where(codes[box] == code, dist[box], 0)
    ys, xs = np.nonzero(d >= max(2.0, 0.45 * r))
    order = np.argsort(-d[ys, xs])
    sep = max(r, 6.0) ** 2
    picked = []
    for x, y in zip(xs[order], ys[order]):
        if all((x - px) ** 2 + (y - py) ** 2 >= sep for px, py in picked):
            picked.append((x, y))
            if len(picked) > n:
                break
    return [(x + box[1].start, y + box[0].start) for x, y in picked[1:]]


def find_label_anchors(plotter, layer_views, min_area=20):
    """
    for each view, where each visible region shows best. returns a list with one dict per view:
    ``cell``    the view's rectangle (x0, y0, x1, y1) in window pixels, y down from the top;
    ``extent``  the rectangle around everything drawn in the view (None if nothing is);
    ``regions`` {region index: anchor}, an anchor being a dict of ``xy`` (the pixel deepest
                inside the visible part of the region), ``radius`` (its distance to the region's
                edge, the room for a label) and ``others`` (more spots deep inside).
    positions are in window pixels: multiply them by the scale of the screenshot. regions with
    fewer than `min_area` visible pixels are left out. call it while the plotter is open.
    """
    out = []
    p = _id_plotter()
    for renderer, layers in layer_views.items():
        codes, (x0, y0) = _paint_ids(p, renderer, plotter.window_size, layers)
        h, w = codes.shape

        # distance of every pixel to the nearest edge between two codes, or the border
        edge = np.zeros(codes.shape, dtype=bool)
        dx, dy = codes[:, 1:] != codes[:, :-1], codes[1:, :] != codes[:-1, :]
        edge[:, 1:] |= dx
        edge[:, :-1] |= dx
        edge[1:, :] |= dy
        edge[:-1, :] |= dy
        edge[[0, -1], :] = True
        edge[:, [0, -1]] = True
        dist = ndimage.distance_transform_edt(~edge)

        present = np.unique(codes)
        present = present[present >= _FIRST]
        regions = {}
        if len(present):
            areas = ndimage.sum_labels(np.ones(codes.shape), codes, present)
            tops = ndimage.maximum_position(dist, codes, present)
            radii = ndimage.maximum(dist, codes, present)
            boxes = ndimage.find_objects(codes)
            for code, area, (yy, xx), r in zip(present, areas, tops, radii):
                if area < min_area:
                    continue
                others = _other_spots(dist, codes, boxes[code - 1], code, r)
                regions[int(code) - _FIRST] = {
                    'xy': (x0 + xx + 0.5, y0 + yy + 0.5), 'radius': float(r),
                    'others': [(x0 + ox + 0.5, y0 + oy + 0.5) for ox, oy in others]}
        ys, xs = np.nonzero(codes != _BACKGROUND)
        extent = (x0 + xs.min(), y0 + ys.min(), x0 + xs.max() + 1, y0 + ys.max() + 1) if len(xs) else None
        out.append({'cell': (x0, y0, x0 + w, y0 + h), 'extent': extent, 'regions': regions})
    p.close()
    return out


### DRAWING IN MATPLOTLIB ###

def draw_labels(ax, labels, views, scale):
    """writes the labels on `ax`, which shows the screenshot of the plotter at `scale`. `views`
    comes from `find_label_anchors`."""
    names, texts, look = labels['names'], labels['texts'], labels['look']
    labelled = set()
    for view in views:
        view['regions'] = {names[i]: a for i, a in view['regions'].items() if names[i] in texts}
        if labels['style'] == 'callouts':
            labelled |= _draw_callouts(ax, view, texts, scale, look)
        elif labels['style'] == 'numbers':
            numbers = {n: str(labels['numbers'][n]) for n in texts}
            labelled |= _draw_on_regions(ax, view, numbers, scale, {**look, 'fontweight': 'bold'},
                                         labels['beside'])
        else:
            labelled |= _draw_on_regions(ax, view, texts, scale, look, labels['beside'])
    if labels['style'] == 'numbers':
        _draw_key(ax, sorted((labels['numbers'][n], texts[n]) for n in labelled), look)
    missing = [n for n in texts if n not in labelled]
    if labels['named'] and missing:
        warnings.warn(f"labels: these regions are hidden in every view or there was no room "
                      f"for their label: {missing}")


def _px_per_point(ax):
    """image pixels (data units of the axes) per typographic point."""
    d = ax.transData.transform([(0, 0), (1, 0)])
    return (ax.figure.dpi / 72) / abs(d[1, 0] - d[0, 0])


def _text_kwargs(look, **extra):
    import matplotlib.patheffects as pe
    kw = {'fontsize': look['fontsize'], 'color': look['color'], 'clip_on': False, 'zorder': 5}
    if look['halo']:
        kw['path_effects'] = [pe.withStroke(linewidth=look['halo_width'], foreground=look['halo'])]
    kw.update(extra)
    return kw


def _draw_on_regions(ax, view, texts, scale, look, beside=False):
    """text centred on each region (or `beside` it, for nodes), the regions with the most room
    first. a text that would cover an earlier one tries the region's other spots, then is left
    out. returns the names that got a label."""
    placed, done = [], set()
    for name, a in sorted(view['regions'].items(), key=lambda kv: -kv[1]['radius']):
        for x, y in [a['xy']] + ([] if beside else a['others']):
            if beside:
                pos, align = ((x + a['radius'] + 1.5) * scale, y * scale), 'left'
            else:
                pos, align = (x * scale, y * scale), 'center'
            t = ax.text(*pos, texts[name], ha=align, va='center',
                        **_text_kwargs(look, fontweight=look.get('fontweight', 'normal')))
            bb = t.get_window_extent().expanded(1.04, 1.0)
            if any(bb.overlaps(b) for b in placed):
                t.remove()
                continue
            placed.append(bb)
            done.add(name)
            break
    return done


def _spread(desired, heights, lo, hi):
    """centres for labels of the given heights, as near the desired ones as they can be without
    overlapping: each group of touching labels is centred on where its labels want to be. all
    stay within [lo, hi]."""
    desired, heights = np.asarray(desired, dtype=float), np.asarray(heights, dtype=float)
    order = np.argsort(desired)
    d, h = desired[order], heights[order]
    stacked = np.cumsum(h) - h / 2          # centres when stacked from 0

    def top(i, j):
        # the top edge that centres labels i..j-1, stacked, on where they want to be
        return np.mean(d[i:j] - (stacked[i:j] - stacked[i] + h[i] / 2))

    groups = [(i, i + 1) for i in range(len(d))]
    tops = [top(i, j) for i, j in groups]
    merged = True
    while merged:
        merged = False
        for k in range(len(groups) - 1):
            (i, j), (_, l) = groups[k], groups[k + 1]
            if tops[k] + h[i:j].sum() > tops[k + 1]:
                groups[k:k + 2], tops[k:k + 2] = [(i, l)], [top(i, l)]
                merged = True
                break
    pos = np.concatenate([t + stacked[i:j] - stacked[i] + h[i] / 2 for t, (i, j) in zip(tops, groups)])
    # keep inside the bounds, pushing the others along
    pos = np.maximum(pos, lo + stacked)
    pos = np.minimum(pos, hi - (h.sum() - stacked))
    out = np.empty_like(pos)
    out[order] = pos
    return out


def _crosses(p1, p2, q1, q2):
    """whether the segments p1-p2 and q1-q2 cross."""
    def turn(a, b, c):
        return np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
    return turn(p1, p2, q1) * turn(p1, p2, q2) < 0 and turn(q1, q2, p1) * turn(q1, q2, p2) < 0


def _uncross(names, ys, heights, x_text, regions, scale, passes=10):
    """sorts the labels from top to bottom and swaps neighbours whose lines cross. the two
    labels of a swap keep the space they took together."""
    order = np.argsort(ys)
    names, ys = [names[i] for i in order], [ys[i] for i in order]
    for _ in range(passes):
        swapped = False
        for i in range(len(names) - 1):
            a, b = (np.array(regions[n]['xy']) * scale for n in names[i:i + 2])
            if _crosses((x_text, ys[i]), a, (x_text, ys[i + 1]), b):
                top = ys[i] - heights[names[i]] / 2
                bottom = ys[i + 1] + heights[names[i + 1]] / 2
                names[i], names[i + 1] = names[i + 1], names[i]
                ys[i] = top + heights[names[i]] / 2
                ys[i + 1] = bottom - heights[names[i + 1]] / 2
                swapped = True
        if not swapped:
            break
    return names, ys


def _draw_callouts(ax, view, texts, scale, look):
    """texts in a column left and right of what the view shows, each with a line to its region.
    returns the names that got a label."""
    regions = view['regions']
    if not regions:
        return set()
    ppt = _px_per_point(ax)
    line_h = look['fontsize'] * 1.3 * ppt
    gap = 6 * ppt
    ex0, _, ex1, _ = [v * scale for v in view['extent']]
    _, cy0, _, cy1 = [v * scale for v in view['cell']]
    sides = {'left': [], 'right': []}
    for n, a in regions.items():
        sides['left' if a['xy'][0] * scale < (ex0 + ex1) / 2 else 'right'].append(n)

    for side, names in sides.items():
        if not names:
            continue
        sign = 1 if side == 'left' else -1          # from the text towards the brain
        x_text = ex0 - gap if side == 'left' else ex1 + gap
        heights = {n: line_h * (texts[n].count('\n') + 1) for n in names}
        ys = _spread([regions[n]['xy'][1] * scale for n in names], [heights[n] for n in names],
                     cy0 + line_h / 2, cy1 - line_h / 2)
        names, ys = _uncross(names, list(ys), heights, x_text, regions, scale)
        for n, y in zip(names, ys):
            rx, ry = (v * scale for v in regions[n]['xy'])
            ax.text(x_text, y, texts[n], ha='right' if side == 'left' else 'left', va='center',
                    **_text_kwargs(look))
            # a short level part next to the text, then straight to the region
            ax.plot([x_text + sign * gap * 0.15, x_text + sign * gap * 0.5, rx], [y, y, ry],
                    color=look['line_color'], lw=look['line_width'], solid_capstyle='round',
                    zorder=4, clip_on=False)
            ax.plot(rx, ry, 'o', ms=look['dot_size'], color=look['line_color'],
                    mec=look['halo'] or 'none', mew=0.3, zorder=4, clip_on=False)
    return set(regions)


def _draw_key(ax, entries, look):
    """'number  name' entries below the image, in as many columns as fit, each on one line."""
    if not entries:
        return
    entries = [(k, n.replace('\n', ' ')) for k, n in entries]
    dpp = ax.figure.dpi / 72                     # display pixels per point
    ax_bb = ax.get_window_extent()
    fs = look['fontsize']
    probe = [ax.text(0, 0, f"{k}  {n}", fontsize=fs) for k, n in entries]
    widest = max(t.get_window_extent().width for t in probe)
    for t in probe:
        t.remove()
    col_w = widest + 2 * fs * dpp
    nrows = int(np.ceil(len(entries) / max(1, int(ax_bb.width // col_w))))
    line_h = 1.35 * fs * dpp
    h_frac = nrows * line_h / ax_bb.height
    kax = ax.inset_axes([0, -h_frac - 0.02, 1, h_frac])
    kax.axis('off')
    kax.set_xlim(0, ax_bb.width)
    kax.set_ylim(nrows * line_h, 0)
    for i, (k, n) in enumerate(entries):
        col, row = divmod(i, nrows)
        x, y = col * col_w, (row + 0.5) * line_h
        kax.text(x + 1.6 * fs * dpp, y, str(k), fontsize=fs, ha='right', va='center', fontweight='bold')
        kax.text(x + 2.2 * fs * dpp, y, n, fontsize=fs, ha='left', va='center')


### THE INTERACTIVE WINDOW ###

def enable_click_names(plotter, labels, font_size=14):
    """in an interactive window, a click (not a drag) on a region writes its name, and its value
    if it has one, next to the mouse. a click elsewhere takes it away."""
    state = {'press': None, 'text': None}

    def on_press(*_):
        state['press'] = plotter.iren.get_event_position()

    def on_release(*_):
        pos = plotter.iren.get_event_position()
        press, state['press'] = state['press'], None
        if press is None or (pos[0] - press[0]) ** 2 + (pos[1] - press[1]) ** 2 > 9:
            return  # the view was turned, not clicked
        if state['text'] is not None:
            state['text'][0].RemoveViewProp(state['text'][1])
            state['text'] = None
        name, renderer = region_at(plotter, labels, *pos)
        if name is not None:
            text = name
            value = labels['values'].get(name)
            if value is not None and np.isscalar(value) and np.isfinite(value):
                text += f'  {value:.3g}'
            state['text'] = (renderer, _click_text(plotter, renderer, pos, text, font_size))
        plotter.render()

    plotter.iren.add_observer('LeftButtonPressEvent', on_press)
    plotter.iren.add_observer('LeftButtonReleaseEvent', on_release)


def region_at(plotter, labels, x, y):
    """the name of the region seen at window pixel (x, y), counted from the bottom left, and the
    renderer of that view. the view is drawn again, so it is right after a turn."""
    W, H = plotter.window_size
    for renderer, layers in labels['views'].items():
        vp = renderer.GetViewport()
        if vp[0] * W <= x < vp[2] * W and vp[1] * H <= y < vp[3] * H:
            break
    else:
        return None, None
    p = _id_plotter()
    codes, _ = _paint_ids(p, renderer, (W, H), layers)
    p.close()
    h, w = codes.shape
    code = codes[int(np.clip(h - 1 - (y - vp[1] * H), 0, h - 1)),
                 int(np.clip(x - vp[0] * W, 0, w - 1))]
    index = code - _FIRST
    return (labels['names'][index] if 0 <= index < len(labels['names']) else None), renderer


def _click_text(plotter, renderer, pos, text, font_size):
    """a text with a white background next to the mouse, or to its left near the right edge."""
    W, H = plotter.window_size
    vp = renderer.GetViewport()
    x, y = pos[0] - vp[0] * W, pos[1] - vp[1] * H
    left = x > (vp[2] - vp[0]) * W * 0.6
    actor = vtkTextActor()
    actor.SetInput(text)
    tp = actor.GetTextProperty()
    tp.SetFontSize(font_size)
    tp.SetColor(0, 0, 0)
    tp.SetBackgroundColor(1, 1, 1)
    tp.SetBackgroundOpacity(0.85)
    tp.SetJustification(2 if left else 0)
    tp.SetVerticalJustificationToBottom()
    actor.SetPosition(x - 10 if left else x + 10, y + 6)
    renderer.AddViewProp(actor)
    return actor
