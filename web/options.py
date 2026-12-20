"""
The controls of each plot, and the python code that draws the figure.

Only the kind of each control is described here. Names and defaults are the ones of the yabplot functions,
apart from the few in START.
"""

import inspect
import math
import re

import cmocean  # noqa: F401 (registers its colormaps)
import matplotlib as mpl
import yabplot as yab
from matplotlib.colors import to_hex
from yabplot.scene import get_view_configs

PLOTS = {
    'cortical': yab.plot_cortical,
    'subcortical': yab.plot_subcortical,
    'tracts': yab.plot_tracts,
    'connectome': yab.plot_connectome,
    'vertexwise': yab.plot_vertexwise,
    'voxelwise': yab.plot_voxelwise,
}
CATEGORIES = {'cortical': ['cortical'], 'subcortical': ['subcortical'], 'tracts': ['tracts'],
              'connectome': ['cortical', 'subcortical']}
DEFAULT_ATLAS = {'cortical': 'aparc', 'subcortical': 'aseg', 'tracts': 'xtract_tiny', 'connectome': 'aparc'}

VIEWS = list(get_view_configs(None))
# where the app starts from something else than yabplot: half the views, as they take time, one colormap, and
# white for no data in every plot. the python code on the page has them written out
START = {'views': ['left_lateral', 'right_lateral', 'left_medial', 'right_medial'],
         'cmap': 'viridis', 'edge_cmap': 'viridis', 'nan_color': '#ffffff'}
# every view of a connectome has both hemispheres, so the medial ones are the lateral ones again
CONNECTOME_VIEWS = ['left_lateral', 'right_lateral', 'superior', 'anterior']
STYLES = ['default', 'matte', 'sculpted', 'soft', 'flat', 'toon']
BMESHES = yab.get_available_resources('bmesh')
# a volume can only be sampled where the cortex really is, so not on the inflated meshes
ANATOMICAL = [b for b in BMESHES if 'inflated' not in b]
INTERPOLATIONS = ['linear', 'nearest']

CMAP_GROUPS = {
    'sequential': ['viridis', 'plasma', 'inferno', 'magma', 'cividis', 'Greys', 'Purples', 'Blues', 'Greens',
                   'Oranges', 'Reds', 'YlOrBr', 'YlOrRd', 'OrRd', 'PuRd', 'RdPu', 'BuPu', 'GnBu', 'PuBu', 'YlGnBu',
                   'PuBuGn', 'BuGn', 'YlGn', 'binary', 'gray', 'bone', 'pink', 'hot', 'afmhot', 'copper'],
    'diverging': ['coolwarm', 'RdBu', 'RdYlBu', 'RdYlGn', 'PiYG', 'PRGn', 'BrBG', 'PuOr', 'RdGy', 'Spectral',
                  'bwr', 'seismic', 'berlin', 'managua', 'vanimo'],
    'other': ['turbo', 'twilight', 'hsv', 'jet'],
    'cmocean': ['thermal', 'haline', 'solar', 'ice', 'deep', 'dense', 'algae', 'matter', 'turbid', 'speed',
                'amp', 'tempo', 'rain', 'balance', 'delta', 'curl', 'diff', 'tarn', 'phase', 'topo', 'oxy'],
}
CMAP_GROUPS = {g: [n for n in names if g == 'cmocean' or n in mpl.colormaps] for g, names in CMAP_GROUPS.items()}
CMAPS = {n for names in CMAP_GROUPS.values() for n in names}


def control(param, kind, label, **extra):
    return {'param': param, 'kind': kind, 'label': label, **extra}


def _camera(**extra):
    return [control('views', 'views', 'views', **extra),
            control('layout', 'pair', 'layout', names=['rows', 'columns'], integer=True, min=1, max=8, more=True),
            control('figsize', 'pair', 'figure size, inches', names=['width', 'height'], min=1, max=40, more=True),
            control('zoom', 'number', 'zoom', min=0.1, max=10, step=0.1, more=True),
            control('cbar', 'choice', 'color bar', choices=[True, False, 'hidden'], names=['on', 'off', 'off, keep its room'],
                    more=True, when='data')]


def _look():
    return [control('style', 'choice', 'style', choices=STYLES),
            control('outline', 'choice', 'outline', choices=[None, True, False], more=True,
                    names=['set by style', 'on', 'off'])]


def _labels(label, when=None):
    return [control('labels', 'choice', label, choices=[None, True], names=['off', 'on'], when=when),
            control('label_style', 'choice', 'label style', choices=['callouts', 'names', 'numbers'], needs='labels')]


def _brain(param='bmesh', none=True):
    return [control(param, 'choice', 'background brain', choices=BMESHES + ([None] if none else []),
                    names=BMESHES + ['none']),
            control('bmesh_alpha', 'number', 'brain opacity', min=0, max=1, step=0.05, more=True),
            control('bmesh_color', 'color', 'brain color', more=True),
            control('bmesh_style', 'choice', 'brain style', choices=['default', 'glass'], more=True)]


# 'when' limits a control to figures with or without data, 'needs' to figures where another control is on, and
# 'start' is where it starts in this plot, if not from START or yabplot's default
CONTROLS = {
    'cortical': [
        control('cmap', 'cmap', 'colormap', when='data'),
        control('vminmax', 'limits', 'color limits', when='data'),
        *_camera(), *_look(),
        control('bmesh', 'choice', 'brain surface', choices=BMESHES),
        control('contours', 'contours', 'region borders'),
        *_labels('region names'),
        control('nan_color', 'color', 'color of no data', more=True),
        control('proc_vertices', 'choice', 'region edges', choices=['sharp', 'blur', None],
                names=['sharp', 'blur', 'none'], more=True, when='data'),
    ],
    'subcortical': [
        control('cmap', 'cmap', 'colormap', when='data'),
        control('cmap', 'cmap', 'colormap', when='nodata', start=None),  # the colors of the atlas
        control('vminmax', 'limits', 'color limits', when='data'),
        *_camera(), *_look(), *_labels('region names'), *_brain(),
        control('nan_color', 'color', 'color of no data', more=True, when='data'),
        control('nan_alpha', 'number', 'opacity of no data', min=0, max=1, step=0.05, more=True, when='data'),
        control('shared_hemisphere_colors', 'bool', 'same colors left and right', when='nodata'),
        control('atlas_color_seed', 'number', 'color seed', integer=True, min=0, max=9999, step=1, more=True,
                when='nodata'),
    ],
    'tracts': [
        control('cmap', 'cmap', 'colormap', when='data'),
        control('vminmax', 'limits', 'color limits', when='data'),
        control('orientation_coloring', 'bool', 'color by direction', when='nodata'),
        *_camera(), *_look(), *_labels('tract names'), *_brain(),
        control('alpha', 'number', 'tract opacity', min=0, max=1, step=0.05, more=True),
        control('tract_kwargs', 'line_width', 'streamline width', min=0.1, max=20, step=0.1, more=True),
        control('nan_color', 'color', 'color of no data', more=True, when='data'),
        control('nan_alpha', 'number', 'opacity of no data', min=0, max=1, step=0.05, more=True, when='data'),
    ],
    'connectome': [
        control('edge_threshold', 'threshold', 'edge threshold', when='data'),
        control('edge_cmap', 'cmap', 'edge colormap', when='data'),
        control('edge_vminmax', 'limits', 'edge color limits', when='data'),
        control('directed', 'bool', 'directed', when='data'),
        *_camera(start=CONNECTOME_VIEWS), *_look(), *_labels('node names', when='data'), *_brain('bmesh_type', none=False),
        control('edge_color', 'color', 'one color for all edges', optional=True, more=True, when='data'),
        control('edge_alpha', 'number', 'edge opacity', min=0, max=1, step=0.05, more=True, when='data'),
        control('edge_thickness', 'word_or_number', 'edge thickness', word='weight', min=0, max=20, more=True,
                when='data'),
        control('edge_scaling', 'number', 'edge scaling', min=0, max=20, step=0.1, more=True, when='data'),
        control('edge_curve', 'number', 'edge curve', min=-2, max=2, step=0.05, more=True, when='data'),
        control('node_color', 'node_color', 'node color', more=True, when='data'),
        control('node_size', 'word_or_number', 'node size', word='strength', min=0, max=20, more=True, when='data'),
        control('node_cmap', 'cmap', 'node colormap', more=True, when='data'),
        control('node_vminmax', 'limits', 'node color limits', more=True, when='data'),
    ],
    'vertexwise': [
        control('cmap', 'cmap', 'colormap'),
        control('vminmax', 'limits', 'color limits'),
        control('lut', 'choice', 'values are', choices=[None, 'auto'], names=['continuous', 'labels']),
        *_camera(), *_look(),
        control('nan_color', 'color', 'color of no data', more=True),
    ],
    'voxelwise': [
        control('threshold', 'threshold', 'threshold'),
        control('cmap', 'cmap', 'colormap'),
        control('vminmax', 'limits', 'color limits'),
        *_camera(), *_look(), *_labels('cluster peaks'), *_brain(),
        control('ignore_bmesh', 'bool', 'draw data over the brain'),
        control('n_levels', 'number', 'number of surfaces', integer=True, min=1, max=100, step=1, more=True),
        control('blur_sigma', 'number', 'blur, voxels', min=0, max=10, step=0.1, more=True),
        control('smooth_i', 'number', 'smoothing steps', integer=True, min=0, max=500, step=1, more=True),
        control('smooth_f', 'number', 'smoothing strength', min=0, max=1, step=0.05, more=True),
    ],
}

# rough seconds of a figure on SciLifeLab Serve (2 cores), measured 2026-12-20, for the time shown before plotting and
# while the figure is drawn: a start, then each view, more with labels. tracts by the size of the atlas. the page
# corrects them by how long its own figures took. scene: the 3D view after it, for the figures that wait for it
SECONDS = {'start': {'cortical': 2, 'subcortical': 1.5, 'connectome': 1, 'voxelwise': 2, 'vertexwise': 1.5, 'tracts': 4},
           'view': {'cortical': 1.4, 'subcortical': 1, 'connectome': 1.1, 'voxelwise': 3, 'vertexwise': 0.9},
           'tracts': {'tiny': 10, 'small': 12, 'medium': 19, 'large': 32}, 'labels': 1, 'scene': 2}


def seconds(plot, atlas, options):
    """Rough seconds until a render is done, for those who wait for it. estimate() in app.js does the same for the figure."""
    views = len(set(options.get('views', START['views'])) & set(VIEWS))
    each = SECONDS['tracts'].get(atlas.split('_')[-1], SECONDS['tracts']['medium']) if plot == 'tracts' else SECONDS['view'][plot]
    return SECONDS['start'][plot] + views * (each + SECONDS['labels'] * bool(options.get('labels'))) + SECONDS['scene']

# an edit of the data before yabplot gets it: the values outside of these limits are left out
KEEP = control('keep', 'limits', 'only values', default=[None, None])
# settings of the steps before the plot
SOURCE_CONTROLS = {
    'surface': [
        control('surface', 'choice', 'brain surface', choices=BMESHES, default='midthickness', arg='name'),
        control('sample_at', 'choice', 'sample the volume at', choices=ANATOMICAL, function='project_vol2surf', arg='bmesh'),
        control('interpolation', 'choice', 'interpolation', choices=INTERPOLATIONS, function='project_vol2surf'),
        control('mask_medial_wall', 'bool', 'leave out the medial wall', function='project_vol2surf', more=True),
        KEEP,
    ],
    'tracts': [
        control('interpolation', 'choice', 'interpolation', choices=INTERPOLATIONS, function='project_vol2tract_atlas'),
        KEEP,
    ],
    'values': [KEEP],
}


# the parameters that are not controls. the tests fail on a parameter of yabplot that is neither a control nor here,
# so that a new one is not missed
SET_BY_APP = {'data', 'matrix', 'lh', 'rh', 'scalars', 'nii_path', 'atlas', 'display_type', 'export_path',
              'category'}  # of plot_connectome, for aal3
LEFT_OUT = {
    'ax', 'cbar_kwargs',  # the app saves the whole figure, with yabplot's color bar
    'custom_atlas_path', 'custom_atlas_proc', 'plot_regions_separately',  # not included (README)
    'proc_vertices',  # of plot_vertexwise: only used for labels, where its default fits. a control for cortical
    'label_kwargs', 'min_cluster_size',  # the look of the labels and which clusters get one: the defaults fit
    'labels', 'label_style',  # of plot_vertexwise: they only write the numbers of a lut. controls for the others
}


def default_of(function, param):
    return inspect.signature(function).parameters[param].default


def _for_form(ctl, value):
    """A default value as the form shows it."""
    kind = ctl['kind']
    if kind == 'color': return None if value is None else to_hex(value)
    if kind == 'line_width': return value['line_width']
    if kind in ('limits', 'pair'): return list(value) if value else [None, None]
    if kind == 'views': return VIEWS
    if kind == 'contours': return {'on': value, 'color': '#000000', 'line_width': 1.0, 'include_nan': True}
    return value


def start_of(plot, ctl):
    """The value a control starts from, as the form shows it."""
    if 'start' in ctl: return ctl['start']
    return START.get(ctl['param'], _for_form(ctl, default_of(PLOTS[plot], ctl['param'])))


def source_kind(plot, info):
    """Which of SOURCE_CONTROLS a file needs for a plot."""
    if not info or plot == 'connectome': return None  # which has a threshold for its edges
    if plot == 'vertexwise' and (info['kind'] == 'nifti' or info.get('builtin_mesh')): return 'surface'
    if plot == 'tracts' and info['kind'] == 'nifti': return 'tracts'
    return 'values'


def _source_default(ctl):
    return ctl['default'] if 'default' in ctl else default_of(getattr(yab, ctl['function']), ctl.get('arg', ctl['param']))


def describe():
    """Everything the page needs to draw the forms."""
    plots = {p: {'function': f.__name__,
                 'controls': [{**c, 'default': start_of(p, c)} for c in CONTROLS[p]]}
             for p, f in PLOTS.items()}
    sources = {k: [{**c, 'default': _source_default(c)} for c in ctls] for k, ctls in SOURCE_CONTROLS.items()}
    stops = {}
    for group, names in CMAP_GROUPS.items():
        for n in names:
            cmap = mpl.colormaps[f'cmo.{n}' if group == 'cmocean' else n]
            stops[n] = [to_hex(cmap(i / 11)) for i in range(12)]
    return {'plots': plots, 'sources': sources, 'views': VIEWS, 'cmaps': CMAP_GROUPS, 'cmap_colors': stops}


### CHECKING THE SETTINGS ###

def _number(ctl, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{ctl['label']}: enter a number.")
    lo, hi = ctl.get('min', -math.inf), ctl.get('max', math.inf)
    if not lo <= value <= hi: raise ValueError(f"{ctl['label']}: enter a number from {lo} to {hi}.")
    if ctl.get('integer'):
        if value != int(value): raise ValueError(f"{ctl['label']}: enter a whole number.")
        return int(value)
    return value


def _color(ctl, value):
    if not (isinstance(value, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', value)):
        raise ValueError(f"{ctl['label']}: not a color.")
    return value.lower()


def check(ctl, value, default):
    """Turns the value of a form field into the argument for yabplot, or raises a readable error."""
    kind, label = ctl['kind'], ctl['label']
    if kind == 'choice':
        # compared with the type, as 1 == True
        if not any(value == c and type(value) is type(c) for c in ctl['choices']):
            raise ValueError(f"{label}: choose one of {ctl['choices']}.")
        return value
    if kind == 'bool':
        if not isinstance(value, bool): raise ValueError(f'{label}: must be on or off.')
        return value
    if kind == 'number': return _number(ctl, value)
    if kind == 'color':
        if value is None and ctl.get('optional'): return None
        value = _color(ctl, value)
        return default if default is not None and value == to_hex(default) else value
    if kind == 'cmap':
        if value is None and default is None: return None
        name = value[:-2] if isinstance(value, str) and value.endswith('_r') else value
        if name not in CMAPS: raise ValueError(f'{label}: there is no colormap {value!r}.')
        return value
    if kind == 'limits':
        lo, hi = (None if v is None else _number({'label': label}, v) for v in value)
        if lo is not None and hi is not None and lo >= hi:
            raise ValueError(f'{label}: the lower limit must be below the upper one.')
        return [lo, hi]
    if kind == 'pair':
        if all(v is None for v in value): return None
        if any(v is None for v in value):
            raise ValueError(f"{label}: fill in both {ctl['names'][0]} and {ctl['names'][1]}, or neither.")
        a, b = (_number(ctl, v) for v in value)
        return (a, b)
    if kind == 'views':
        views = [v for v in VIEWS if v in value]
        if not views: raise ValueError('views: choose at least one.')
        return None if views == VIEWS else views
    if kind == 'threshold':
        if isinstance(value, str) and (m := re.fullmatch(r'(\d+(\.\d+)?)%', value.strip())) and float(m[1]) <= 100:
            return value.strip()
        try: return _number({'label': label}, float(value))
        except (TypeError, ValueError):
            raise ValueError(f"{label}: enter a number, or a percentage such as '95%'.") from None
    if kind == 'word_or_number':
        return value if value == ctl['word'] else _number(ctl, value)
    if kind == 'node_color':
        return value if value in ('strength', 'atlas') else _color(ctl, value)
    if kind == 'line_width':
        return {**default, 'line_width': _number(ctl, value)}
    if kind == 'contours':
        if not value['on']: return False
        style = {'color': _color(ctl, value['color']), 'include_nan': bool(value['include_nan']),
                 'line_width': _number({'label': 'border width', 'min': 0.1, 'max': 10}, value['line_width'])}
        base = _for_form(ctl, False)
        return {k: v for k, v in style.items() if v != base[k]} or True
    raise ValueError(f'unknown kind of control: {kind}')


def arguments(plot, options, has_data):
    """The arguments that differ from the defaults of the plot function."""
    args = {}
    for ctl in CONTROLS[plot]:
        param = ctl['param']
        if ctl.get('when') == ('nodata' if has_data else 'data'): continue
        default = default_of(PLOTS[plot], param)
        value = check(ctl, options.get(param, start_of(plot, ctl)), default)
        if value != default or type(value) is not type(default): args[param] = value
        # limits are the same as a list or tuple, and 1 is the same as 1.0
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value == default: args.pop(param, None)

    if plot == 'subcortical' and not has_data and args.get('cmap') and args['cmap'].removesuffix('_r') not in mpl.colormaps:
        raise ValueError('colormap: the cmocean colormaps can only be used with data here.')
    if 'lut' in args:
        args.pop('cmap', None)
        args.pop('vminmax', None)
    for ctl in CONTROLS[plot]:
        if ctl.get('needs') and not args.get(ctl['needs']): args.pop(ctl['param'], None)
    n_views = len(args.get('views') or VIEWS)
    # yabplot puts four views in a row, where they are small on a screen. also in static/brains.js
    if n_views == 4: args.setdefault('layout', (2, 2))
    if args.get('layout') and math.prod(args['layout']) < n_views:
        rows, cols = args['layout']
        raise ValueError(f'layout: {rows} x {cols} has room for {rows * cols} views, but {n_views} are selected.')
    return args


def source_arguments(kind, source):
    values = {}
    for ctl in SOURCE_CONTROLS.get(kind, []):
        default = _source_default(ctl)
        values[ctl['param']] = check(ctl, source.get(ctl['param'], default), default)
    return values


### THE PYTHON CODE ###

def _call(name, args, kwargs, width=100):
    """A function call, on one line if it fits."""
    parts = list(args) + [f'{k}={v}' for k, v in kwargs.items()]
    line = f"{name}({', '.join(parts)})"
    if len(line) <= width: return line
    return f'{name}(\n' + ''.join(f'    {p},\n' for p in parts) + ')'


def _table_code(info, how, column):
    """Code that reads a table and turns it into `data`."""
    lines = _read_code(info, 'table')
    if how == 'wide':
        label = next(c['label'] for c in info['value_columns'] if c['index'] == column)
        return lines + [f"data = table.select_dtypes('number').iloc[{column}].to_dict()  # {label}"]
    col = lambda i: f'table[{info["columns"][i]!r}]'
    if how == 'name':
        names = col(info['name_column'])
        if info['side_column'] is not None:
            lines.append(f"names = {col(info['side_column'])} + '_' + {names}")
            names = 'names'
        return lines + [f'data = dict(zip({names}, {col(column)}))']
    return lines + [f'data = {col(column)}.to_numpy()']


def _rename_code(match, data):
    """Code that gives the names of the file the names of the atlas, if the user asked for it."""
    if not match or not match.get('renamed'): return []
    pairs = ''.join(f"    {r['name']!r}: {r['to']!r},\n" for r in match['renames'])
    rename = ('matrix = matrix.rename(index=rename, columns=rename)' if data == 'matrix'
              else 'data = {rename.get(name, name): value for name, value in data.items()}')
    return ['', '# the names in the file, as yabplot calls them', 'rename = {\n' + pairs + '}', rename]


def _cut_code(limits, data, imports, file=None, threshold=None):
    """Code that leaves out the values outside of the limits. data: 'names' (a value per name), 'tracts' (an array per
    name), 'array', 'surface' (lh and rh) or 'volume' (a file)."""
    lo, hi = limits
    if lo is None and hi is None: return []
    if data != 'names': imports.add('import numpy as np')
    if data == 'volume': imports.add('import nibabel as nib')
    title = '# only values ' + ' '.join([f'from {lo}'] * (lo is not None) + [f'to {hi}'] * (hi is not None))
    # a threshold cuts between two voxels, which looks smoother, so a limit that it covers only has to choose the side
    if isinstance(threshold, (int, float)):
        if lo and 0 < lo <= threshold: lo = 0
        if hi and 0 > hi >= -threshold: hi = 0

    def where(values, empty='np.nan'):
        tests = [f'{values} {sign} {limit}' for sign, limit in (('>=', lo), ('<=', hi)) if limit is not None]
        test = tests[0] if len(tests) == 1 else f'({tests[0]}) & ({tests[1]})'
        return f'np.where({test}, {values}, {empty})'

    test = f'value >= {lo}' if hi is None else f'value <= {hi}' if lo is None else f'{lo} <= value <= {hi}'
    code = {
        'names': [f'data = {{name: value for name, value in data.items() if {test}}}'],
        'tracts': [f"data = {{name: {where('values')} for name, values in data.items()}}"],
        'array': [f"data = {where('data')}"],
        'surface': [f"lh, rh = ({where('values')} for values in (lh, rh))"],
        'volume': [f'volume = nib.load({file!r})', 'values = volume.get_fdata()',
                   f"nib.save(nib.Nifti1Image({where('values', 0)}, volume.affine), 'cut.nii')"],
    }
    return [title, *code[data]]


def _read_code(info, name):
    """Code that reads a table, or two as one, as _read_table in detect.py does."""
    calls, note = [], ''
    for file, read in zip(info['files'], info['read']):
        excel = file.lower().endswith('.xlsx')
        if excel: note = '  # needs openpyxl'
        calls.append(_call('pd.read_excel' if excel else 'pd.read_csv', [repr(file)], {k: repr(v) for k, v in read.items()}, width=1000))
    if len(calls) == 1: return [f'{name} = {calls[0]}{note}']
    how = 'ignore_index=True' if info['join'] == 'rows' else 'axis=1'
    lines = [f'{name} = pd.concat([{note}\n' + ''.join(f'    {c},\n' for c in calls) + f'], {how})']
    if info['join'] == 'columns':
        lines.append(f'{name} = {name}.loc[:, ~{name}.columns.duplicated()].reset_index()  # what is in both files only once')
    return lines


def python_code(plot, atlas, info, match, options, source=None, column=None, view3d=False, category=None):
    """The script that draws the figure. With view3d it leaves a pyvista plotter in `plotter` instead."""
    source = source or {}
    kwargs, imports, lines, args = {}, set(), [], []
    values = source_arguments(source_kind(plot, info), source)
    plot_args = arguments(plot, options, has_data=bool(info))

    if plot == 'vertexwise':
        if info['kind'] == 'nifti':
            extra = {'bmesh': repr(values['sample_at']), 'interpolation': repr(values['interpolation']),
                     'mask_medial_wall': repr(values['mask_medial_wall'])}
            for k in list(extra):
                if extra[k] == repr(default_of(yab.project_vol2surf, k)): del extra[k]
            lines.append('lh, rh = ' + _call('yab.project_vol2surf', [repr(info['files'][0])], extra))
        else:
            imports |= {'import nibabel as nib'}
            for side in ('lh', 'rh'):
                if info['data'].get(side):
                    lines.append(f"{side} = nib.load({info['data'][side]!r}).darrays[{int(column or 0)}].data")
                else:
                    imports.add('import numpy as np')
                    lines.append(f"{side} = np.full({info['vertices'][side]}, np.nan)  # no file for this hemisphere")
        lines += _cut_code(values['keep'], 'surface', imports)
        if 'surface' in values:
            lines.append(f"lh_path, rh_path = yab.data.get_surface_paths({values['surface']!r}, 'bmesh')")
            paths = ['lh_path', 'rh_path']
        else:
            paths = [repr(info['surfaces']['lh']), repr(info['surfaces']['rh'])]
        lines.append('lh_mesh, rh_mesh = ' + _call('yab.load_vertexwise_mesh', paths + ['lh', 'rh'], {}))
        args = ['lh_mesh', 'rh_mesh']
    elif plot == 'voxelwise':
        lines += _cut_code(values['keep'], 'volume', imports, info['files'][0], plot_args.get('threshold'))
        args = [repr('cut.nii' if lines else info['files'][0])]
    elif plot == 'connectome' and info:
        if info['kind'] == 'npy':
            imports.add('import numpy as np')
            lines.append(f"matrix = np.load({info['files'][0]!r})")
            values_of = 'matrix'
        else:
            lines += _read_code(info, 'matrix')
            values_of = 'matrix.to_numpy()'
        imports.add('import pandas as pd')
        if match['how'] == 'name':
            # one side is enough to know the labels
            if not info['row_labels']: lines.append('matrix.index = matrix.columns')
            if not info['column_labels']: lines.append('matrix.columns = matrix.index')
            lines += _rename_code(match, 'matrix')
        else:
            lines.append(f'regions = yab.get_atlas_regions({atlas!r}, {match["category"]!r})')
            lines.append(f'matrix = pd.DataFrame({values_of}, index=regions, columns=regions)')
        kwargs['matrix'] = 'matrix'
    elif info:
        if info['kind'] == 'nifti':
            extra = {} if values['interpolation'] == 'linear' else {'interpolation': repr(values['interpolation'])}
            lines.append('data = ' + _call('yab.project_vol2tract_atlas', [repr(info['files'][0])],
                                           {'atlas': repr(atlas), **extra}))
            lines += _cut_code(values['keep'], 'tracts', imports)
        elif info['kind'] == 'npy':
            imports.add('import numpy as np')
            lines.append(f"data = np.load({info['files'][0]!r}).ravel()")
            lines += _cut_code(values['keep'], 'array', imports)
        else:
            imports.add('import pandas as pd')
            lines += _table_code(info, match['how'], column) + _rename_code(match, 'data')
            lines += _cut_code(values['keep'], 'array' if match['how'] == 'order' else 'names', imports)
        kwargs['data'] = 'data'

    if plot in CATEGORIES: kwargs['atlas'] = repr(atlas)
    if plot == 'connectome' and all(atlas in yab.get_available_resources(c) for c in CATEGORIES[plot]):
        kwargs['category'] = repr(category)
    if view3d:
        # the 3D view has neither a color bar nor labels
        for k in ('layout', 'figsize', 'cbar', 'labels', 'label_style'): plot_args.pop(k, None)
        # a view that shows both sides
        plot_args.update(views=['superior'], display_type='object')
    else:
        plot_args['export_path'] = 'figure.png'
    kwargs.update({k: repr(v) for k, v in plot_args.items()})

    call = _call(f'yab.{PLOTS[plot].__name__}', args, kwargs, width=80)
    if view3d: call = 'plotter = ' + call
    head = sorted(imports) + ['import yabplot as yab']
    return '\n'.join(head + [''] + lines + ([''] if lines else []) + [call]) + '\n'
