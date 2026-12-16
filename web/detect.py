"""
Works out what an uploaded file is and which plots fit it.

`read_files` describes the files, `match` compares them with one atlas and `suggest` ranks the options.
"""

import csv
import re
from difflib import get_close_matches
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yabplot as yab

from atlases import all_atlases, hidden, regions
from options import CATEGORIES

TABLE_TYPES = ('.csv', '.tsv', '.txt')
TYPES = TABLE_TYPES + ('.npy', '.nii', '.nii.gz', '.gii', '.gii.gz')
FS_LR = 32492  # vertices per hemisphere of the built-in brain meshes
SIZES = {'tiny': 0, 'small': 1, 'medium': 2, 'large': 3}


class FileError(ValueError):
    """A problem with the file that the user can understand and fix."""


def file_type(name):
    return next((t for t in sorted(TYPES, key=len, reverse=True) if name.lower().endswith(t)), None)


def plural(n, word):
    return f'{n} {word}' + ('' if n == 1 else 's')


### TABLES ###

def _is_number(text):
    try: float(text)
    except ValueError: return False
    return True


def _table_format(path):
    """Finds the arguments for pandas.read_csv."""
    raw, read = path.read_bytes()[:500_000], {}
    if raw[:4] == b'PK\x03\x04' or raw[:4] == b'\xd0\xcf\x11\xe0':
        raise FileError('this is an Excel file. save it as CSV first (file > save as).')
    if b'\0' in raw: raise FileError('this is not a text file. tables must be CSV or TSV.')
    try: text = raw.decode('utf-8-sig', errors='strict' if len(raw) < 500_000 else 'ignore')
    except UnicodeDecodeError:
        read['encoding'] = 'latin-1'
        text = raw.decode('latin-1')
    lines = [line for line in text.splitlines() if line.strip()][:50]
    if not lines: raise FileError('the file is empty.')

    # the separator that splits every line into the same number of cells
    def n_cells(sep):
        n = {len(row) for row in csv.reader(lines, delimiter=sep)}
        return n.pop() if len(n) == 1 else 0
    sep = max([',', ';', '\t'], key=n_cells)
    if n_cells(sep) < 2:
        sep = ','
        split = [line.split() for line in lines]
        if len({len(r) for r in split}) == 1 and len(split[0]) > 1 and all(_is_number(c) for c in split[-1][1:]):
            sep = r'\s+'
        elif used := [s for s in (',', ';', '\t') if any(s in line for line in lines)]:
            n = [len(r) for r in csv.reader(lines, delimiter=used[0])]
            bad = next(i for i, k in enumerate(n) if k != n[0])
            raise FileError(f'row {bad + 1} has {plural(n[bad], "column")}, but the first row has {n[0]}.')
    rows = split if sep == r'\s+' else list(csv.reader(lines, delimiter=sep))
    if sep != ',': read['sep'] = sep

    # decimal commas, as Excel writes them in many languages
    cells = [c.strip() for r in rows[1:] for c in r]
    if sep != ',' and any(re.fullmatch(r'-?\d+,\d+', c) for c in cells) and not any(re.fullmatch(r'-?\d+\.\d+', c) for c in cells):
        read['decimal'] = ','

    # the first row holds names if it has no numbers, or if it counts the columns (as pandas writes it)
    first = [c.strip().replace(',', '.') if 'decimal' in read else c.strip() for c in rows[0]]
    counting = first[1:] == [str(i) for i in range(len(first) - 1)] and first[0] == ''
    if not counting and any(_is_number(c) for c in first): read['header'] = None
    return read


def _read(path, read, **kwargs):
    try: return pd.read_csv(path, **read, **kwargs)
    except (pd.errors.ParserError, UnicodeDecodeError) as e:
        raise FileError(f'could not read the table: {e}') from None


def _as_numbers(values, label, first_row):
    """The values as floats, or an error that points to the first cell that is not a number."""
    numbers = pd.to_numeric(values, errors='coerce')
    bad = np.flatnonzero(numbers.isna() & values.notna())
    if len(bad):
        raise FileError(f'{label}, row {bad[0] + first_row}: "{values.iloc[bad[0]]}" is not a number.')
    return numbers.astype(float)


def _first_row(info):
    """Row of the first values, as a spreadsheet counts them."""
    return 1 if info['read'].get('header', 0) is None else 2


def _describe_table(path):
    read = _table_format(path)
    table = _read(path, read)
    if len(table) == 0: raise FileError('the table has a header but no rows.')
    info = {'kind': 'table', 'read': read, 'rows': len(table)}

    numeric, text = [], []
    for i, c in enumerate(table.columns):
        share = pd.to_numeric(table[c], errors='coerce').notna().sum() / max(table[c].notna().sum(), 1)
        (numeric if share > 0.5 else text).append(i)

    # square, with or without a column of labels
    n, n_cols = table.shape
    labelled = n_cols == n + 1 and (0 in text or str(table.columns[0]).startswith('Unnamed'))
    if n >= 3 and (labelled or (n_cols == n and not text)):
        matrix = table.iloc[:, 1:] if labelled else table
        for c in matrix.columns: _as_numbers(matrix[c], f'column "{c}"', _first_row(info))
        if labelled: read['index_col'] = 0
        row_labels = [str(v) for v in table.iloc[:, 0]] if labelled and 0 in text else []
        column_labels = [] if read.get('header', 0) is None or all(str(c).isdigit() for c in matrix.columns) \
            else [str(c) for c in matrix.columns]
        return {**info, 'kind': 'matrix', 'row_labels': row_labels, 'column_labels': column_labels,
                **_describe_matrix(matrix.to_numpy(dtype=float))}

    if not numeric:
        raise FileError(f'none of the {plural(n_cols, "column")} holds numbers '
                        f'({", ".join(str(c) for c in table.columns[:5])}).')

    # the column whose names fit an atlas best holds the region names
    def best(names): return max((_score(names, r) for _, _, r in all_atlases()), default=0)
    names = {i: best(table.iloc[:, i].dropna().astype(str)) for i in text}
    name_column = max(names, key=names.get) if names else None
    header = [str(table.columns[i]) for i in numeric]
    if best(header) > (names[name_column] if names else 0):
        return {**info, 'wide': True, 'names': header, 'value_columns':
                [{'index': i, 'label': f'row {i + _first_row(info)}'} for i in range(min(n, 500))]}

    # columns that only count the rows are not data
    def counts(i):
        v = pd.to_numeric(table.iloc[:, i], errors='coerce').to_numpy()
        return len(v) > 1 and (np.array_equal(v, np.arange(len(v))) or np.array_equal(v, np.arange(len(v)) + 1))
    values = [i for i in numeric if not counts(i)] or numeric
    columns = [c if isinstance(c, str) else int(c) for c in table.columns]
    label = (lambda i: columns[i]) if read.get('header', 0) is not None else (lambda i: f'column {i + 1}')
    return {**info, 'wide': False, 'columns': columns, 'name_column': name_column,
            'names': [] if name_column is None else [str(v) for v in table.iloc[:, name_column]],
            'value_columns': [{'index': i, 'label': label(i)} for i in values]}


def _describe_matrix(m):
    if not np.isfinite(m).any(): raise FileError('the matrix has no numbers in it.')
    return {'rows': len(m), 'symmetric': bool(np.allclose(m, m.T, equal_nan=True))}


### OTHER FILES ###

def _describe_npy(path):
    try: a = np.load(path, allow_pickle=False)
    except ValueError: raise FileError('could not read the array. it must be a plain numeric array saved with np.save.') from None
    if a.dtype.kind not in 'fiu': raise FileError(f'the array holds {a.dtype} values, not numbers.')
    if a.ndim == 2 and a.shape[0] == a.shape[1] and len(a) >= 3:
        return {'kind': 'npy', 'matrix': True, 'row_labels': [], 'column_labels': [], **_describe_matrix(a.astype(float))}
    if max(a.shape, default=0) != a.size or a.size == 0:
        raise FileError(f'the array has the shape {a.shape}. it must be a list of values or a square matrix.')
    return {'kind': 'npy', 'matrix': False, 'rows': int(a.size)}


def _describe_nifti(path):
    try:
        img = nib.load(path)
        if isinstance(img, nib.Cifti2Image):
            raise FileError('this is a CIFTI file. split it into GIfTI files first, e.g. with '
                            '"wb_command -cifti-separate", and upload the left and right one.')
        if len(img.shape) < 3 or min(img.shape[:3]) < 2:
            raise FileError(f'the image has the shape {img.shape}, which is not a 3D volume.')
        data = np.asanyarray(img.dataobj[(..., *[0] * (len(img.shape) - 3))]).astype(float)
    except FileError: raise
    except Exception: raise FileError('could not read the image. it may be damaged, or not a NIfTI file.') from None
    values = data[np.isfinite(data) & (data != 0)]
    if values.size == 0: raise FileError('all voxels are 0 or empty.')
    info = {'kind': 'nifti', 'shape': list(img.shape), 'range': [float(values.min()), float(values.max())],
            'labels': 0, 'notes': []}

    # labels are whole numbers, and neighboring voxels mostly have the same one
    if np.array_equal(values, np.round(values)) and values.min() > 0:
        a, b = data[:-1], data[1:]
        both = (a > 0) & (b > 0)
        n = len(np.unique(values))
        if n <= 2000 and both.any() and (a[both] == b[both]).mean() > 0.5: info['labels'] = n

    if len(img.shape) > 3:
        info['notes'].append(f'the file has {plural(img.shape[3], "volume")}. only the first one is drawn.')
    meshes = yab.mesh.load_bmesh('midthickness')
    points = np.vstack([meshes['L'].points, meshes['R'].points])
    voxels = nib.affines.apply_affine(np.linalg.inv(img.affine), points)
    outside = ((voxels < -0.5) | (voxels > np.array(img.shape[:3]) - 0.5)).any(axis=1).mean()
    if outside > 0.02:
        info['notes'].append(f'{outside:.0%} of the built-in brain lies outside of this volume. yabplot places volumes by '
                             'their header, so the volume must be in MNI space (MNI152NLin6Asym) to line up.')
    return info


def _hemisphere(img, name):
    meta = [img.meta, *[d.meta for d in img.darrays]]
    for m in meta:
        structure = str(m.get('AnatomicalStructurePrimary', ''))
        if 'Left' in structure: return 'lh'
        if 'Right' in structure: return 'rh'
    tokens = set(re.split(r'[^a-z0-9]+', name.lower()))
    left, right = tokens & {'l', 'lh', 'left'}, tokens & {'r', 'rh', 'right'}
    if bool(left) == bool(right):
        raise FileError(f'{name}: cannot tell if this is the left or right hemisphere. '
                        'put ".L." or ".R." in the file name.')
    return 'lh' if left else 'rh'


def _describe_gifti(folder, names):
    info = {'kind': 'gifti', 'data': {}, 'surfaces': {}, 'vertices': {}, 'labels': 0, 'notes': []}
    maps, biggest = [], 0
    for name in names:
        try: img = nib.load(folder / name)
        except Exception: raise FileError(f'{name}: could not read the file. it may be damaged, or not a GIfTI file.') from None
        surface = bool(img.get_arrays_from_intent('NIFTI_INTENT_POINTSET'))
        side, group = _hemisphere(img, name), info['surfaces' if surface else 'data']
        if side in group: raise FileError(f'{group[side]} and {name} are both for the same hemisphere.')
        group[side] = name
        n = len(img.darrays[0].data)
        if info['vertices'].setdefault(side, n) != n:
            raise FileError(f'{name} has {n} vertices, but the other file for this hemisphere has {info["vertices"][side]}.')
        if not surface:
            if any(d.data.ndim != 1 for d in img.darrays): raise FileError(f'{name}: expected one value per vertex.')
            maps.append(len(img.darrays))
            values = np.concatenate([d.data for d in img.darrays])
            values = values[np.isfinite(values)]
            if len(values) and values.min() >= 0 and np.array_equal(values, np.round(values)) and len(np.unique(values)) <= 2000:
                biggest = max(biggest, int(values.max()))
                info['labels'] = max(info['labels'], len(np.unique(values[values != 0])))
            else: info['labels'] = -10 ** 6

    if not maps: raise FileError('these are only surfaces. add a file with the values too (.func.gii, .shape.gii or .label.gii).')
    if len(set(maps)) > 1: raise FileError('the left and right files have a different number of maps.')
    # a color is made for every number up to the highest label
    info['labels'] = info['labels'] if info['labels'] > 0 and biggest <= 50_000 else 0
    info['value_columns'] = [{'index': i, 'label': f'map {i + 1}'} for i in range(maps[0])]

    n = next(iter(info['vertices'].values()))
    for side in ('lh', 'rh'): info['vertices'].setdefault(side, n)
    info['builtin_mesh'] = not info['surfaces'] and set(info['vertices'].values()) == {FS_LR}
    if not info['builtin_mesh'] and len(info['surfaces']) < 2:
        info['needs'] = (f'the values are for a surface with {n} vertices per hemisphere, and the built-in ones have {FS_LR}. '
                         'add the left and right surface files (.surf.gii) that belong to them.')
        if n == FS_LR: info['needs'] = 'add the surface file (.surf.gii) of the other hemisphere too, or none to use a built-in brain.'
    missing = [s for s in ('lh', 'rh') if s not in info['data']]
    if missing: info['notes'].append(f'there is no file for the {"left" if missing == ["lh"] else "right"} hemisphere, so it stays empty.')
    return info


def read_files(folder, names):
    """Describes the uploaded files as a dictionary, which is all that the other functions need."""
    types = {n: file_type(n) for n in names}
    for n, t in types.items():
        if t is None: raise FileError(f'{n}: this type of file is not supported. use one of {", ".join(TYPES)}.')
    if all('.gii' in t for t in types.values()):
        info = _describe_gifti(folder, names)
    elif len(names) > 1:
        raise FileError('upload one file at a time. only GIfTI files go together (left and right hemisphere).')
    else:
        path, t = folder / names[0], types[names[0]]
        read = _describe_table if t in TABLE_TYPES else _describe_npy if t == '.npy' else _describe_nifti
        info = read(path)
    return {'notes': [], **info, 'files': names}


### MATCHING WITH ATLASES ###

def is_matrix(info):
    return info['kind'] == 'matrix' or bool(info.get('matrix'))


def plots_for(info):
    if is_matrix(info): return ['connectome']
    if info['kind'] == 'nifti': return ['voxelwise', 'vertexwise', 'tracts']
    if info['kind'] == 'gifti': return ['vertexwise']
    return ['cortical', 'subcortical', 'tracts']


def _names(info):
    if is_matrix(info): return info['row_labels'] or info['column_labels']
    return info.get('names', [])


def _score(names, atlas_regions):
    """0 if no name fits, 2 if the file and the atlas have exactly the same names."""
    names = set(names)
    n = len(names.intersection(atlas_regions))
    return n / len(names) + n / len(atlas_regions) if n else 0


def _simplify(name):
    """Ignores how a name is written: 'ctx-lh-bankssts', 'bankssts_left' and 'L_bankssts' become the same."""
    tokens = [t for t in re.split(r'[^a-z0-9]+', name.lower()) if t and t not in ('ctx', 'cortex')]
    return ' '.join(sorted({'left': 'l', 'lh': 'l', 'right': 'r', 'rh': 'r'}.get(t, t) for t in tokens))


def _hints(unknown, atlas_regions):
    simple = {_simplify(r): r for r in atlas_regions}
    hints = {}
    for name in unknown[:200]:
        close = simple.get(_simplify(name)) or next(iter(get_close_matches(name, atlas_regions, 1, 0.8)), None)
        if close: hints[name] = close
    return hints


def atlases_for(plot):
    """Yields (category, atlas, region names) for the atlases that a plot can draw."""
    for category, atlas, atlas_regions in all_atlases(CATEGORIES[plot]):
        # plot_connectome finds the cortical atlas when a subcortical one has the same name (aal3)
        if category_of(plot, atlas) == category: yield category, atlas, atlas_regions


def category_of(plot, atlas):
    if atlas in hidden: raise FileError(f'{atlas} takes minutes to draw on this server. choose a smaller atlas, or use {atlas} in python.')
    for category in CATEGORIES[plot]:
        if atlas in yab.get_available_resources(category): return category
    raise FileError(f'there is no atlas "{atlas}" for this plot.')


def _values(folder, info, column):
    """Values of the chosen column, in the order of info['names']."""
    if info['kind'] == 'npy': return np.load(folder / info['files'][0]).ravel().astype(float)
    table = _read(folder / info['files'][0], info['read'])
    if info['wide']: return table.select_dtypes('number').iloc[column].reindex(info['names']).to_numpy(dtype=float)
    label = next(c['label'] for c in info['value_columns'] if c['index'] == column)
    return _as_numbers(table.iloc[:, column], f'column "{label}"', _first_row(info)).to_numpy()


def match(folder, info, plot, atlas, column=None):
    """
    Compares a file with an atlas: by name if any name fits, otherwise by the number of rows.

    Returns a dictionary with 'how' ('name', 'wide', 'order' or None if it does not fit), the names that
    are left over on both sides, and notes to show.
    """
    out = {'how': None, 'error': None, 'notes': list(info['notes']), 'unknown': [], 'missing': [], 'category': None}
    if info.get('needs'): return {**out, 'error': info['needs']}
    if plot not in plots_for(info): return {**out, 'error': f'this file does not fit a {plot} plot.'}
    if plot not in CATEGORIES: return {**out, 'how': 'file'}

    category = out['category'] = category_of(plot, atlas)
    if info['kind'] == 'nifti': return {**out, 'how': 'file'}
    atlas_regions = regions(category, atlas)
    names, n = _names(info), info['rows']
    known = set(names) & set(atlas_regions)
    if known:
        out['how'] = 'wide' if info.get('wide') else 'name'
        unknown = [u for u in dict.fromkeys(names) if u not in known]
        hints = _hints(unknown, atlas_regions)
        out['unknown'] = [{'name': u, 'hint': hints.get(u)} for u in unknown]
        out['missing'] = [r for r in atlas_regions if r not in known]
        double = [u for u in dict.fromkeys(names) if names.count(u) > 1] if len(set(names)) < len(names) else []
        if double and is_matrix(info):
            return {**out, 'how': None, 'error': f'the label "{double[0]}" is used more than once in the matrix.'}
        if double:
            out['notes'].append(f'{plural(len(double), "name")} appear more than once, e.g. "{double[0]}". only the last value '
                                'of each is used. if the rows are several subjects, average them first.')
    elif n == len(atlas_regions) and not info.get('wide'):
        out['how'] = 'order'
        why = f'none of the names match {atlas}' if names else 'the file has no region names'
        out['notes'].append(f'{why}, so the rows are used in the order of the atlas ({atlas_regions[0]}, {atlas_regions[1]}, '
                            f'{atlas_regions[2]}, ...). check that yours is the same.')
    else:
        out['error'] = (f'none of the {plural(len(set(names)), "name")} in the file match {atlas}. ' if names else
                        f'the file has {plural(n, "row")} and no region names, but {atlas} has {len(atlas_regions)} regions. ')
        hints = _hints(list(dict.fromkeys(names)), atlas_regions)
        if hints:
            mine, theirs = next(iter(hints.items()))
            out['error'] += f'the names are written differently: "{mine}" is "{theirs}" in {atlas}.'
        elif names: out['error'] += f'yours look like "{names[0]}", the ones in the atlas like "{atlas_regions[0]}".'
        return out

    if is_matrix(info):
        if not info['symmetric']:
            out['notes'].append('the matrix is not symmetric, and only the part above the diagonal is drawn. '
                                'turn on "directed" to draw both directions.')
        return out
    try: values = _values(folder, info, info['value_columns'][0]['index'] if column is None and 'value_columns' in info else column)
    except FileError as e: return {**out, 'how': None, 'error': str(e)}
    used = values if out['how'] == 'order' else np.array(list({k: v for k, v in zip(names, values) if k in known}.values()))
    if not np.isfinite(used).any(): return {**out, 'how': None, 'error': 'there are no numbers for the regions of this atlas.'}
    n_empty, n_zero = int(np.isnan(used).sum()), int((used == 0).sum())
    if n_empty: out['notes'].append(f'{plural(n_empty, "region")} with an empty value.')
    # can go when yabplot no longer takes 0 for missing (get_puzzle_pieces in mesh.py)
    if n_zero and plot == 'cortical':
        out['notes'].append(f'{plural(n_zero, "region")} with the value 0. yabplot currently draws them like regions with no data, '
                            'unless "region edges" is set to "as is" or "blur".')
    return out


def suggest(folder, info):
    """The plots that fit the file, the best one first."""
    if info['kind'] == 'nifti':
        lo, hi = info['range']
        surface = {'plot': 'vertexwise', 'atlas': None}
        tracts = {'plot': 'tracts', 'atlas': 'xtract_tiny', 'reason': 'the values sampled along white matter tracts'}
        if info['labels'] == 1:
            return [{'plot': 'voxelwise', 'atlas': None, 'options': {'threshold': hi / 2},
                     'reason': f'a mask: every voxel is 0 or {hi:g}'},
                    {**surface, 'options': {'lut': 'auto'}, 'source': {'interpolation': 'nearest'},
                     'reason': 'the mask on the surface of the brain'}]
        if info['labels']:
            return [{**surface, 'options': {'lut': 'auto'}, 'source': {'interpolation': 'nearest'},
                     'reason': f'a label volume: {info["labels"]} different whole numbers in solid patches'}]
        return [{'plot': 'voxelwise', 'atlas': None, 'reason': f'a continuous map, values from {lo:.3g} to {hi:.3g}'},
                {**surface, 'reason': 'the same map on the surface of the brain'}, tracts]
    if info['kind'] == 'gifti':
        n = info['vertices']['lh']
        reason = f'{n} vertices per hemisphere' + (', the same as the built-in brains' if info['builtin_mesh'] else '')
        labels = {'options': {'lut': 'auto'}, 'reason': f'{reason}, {plural(info["labels"], "label")}'}
        return [{'plot': 'vertexwise', 'atlas': None, 'reason': reason, **(labels if info['labels'] else {})}]

    names, n, found = _names(info), info['rows'], []
    for plot, category, atlas, atlas_regions in [(p, *a) for p in plots_for(info) for a in atlases_for(p)]:
        score, size = _score(names, atlas_regions) if names else 0, len(atlas_regions)
        known = len(set(names) & set(atlas_regions))
        unit = 'tracts' if category == 'tracts' else 'regions'
        shape = f'the matrix is {n} x {n}' if is_matrix(info) else f'{plural(n, "row")}'
        if known:
            total = len(set(names))
            reason = f'{known} of {plural(total, "name")} match {atlas}'
            if known < size: reason += f', which has {size} {unit}'
        elif n == size and not info.get('wide'):
            # below any match by name
            reason = f'{shape}, and {atlas} has {size} {unit}. ' + ('the names do not match' if names else 'there are no names to check')
        else: continue
        order = SIZES.get(atlas.rsplit('_', 1)[-1], 0)
        found.append((-round(score, 6), order, {'plot': plot, 'atlas': atlas, 'reason': reason}))
    found.sort(key=lambda f: f[:2])
    # weak matches only add noise next to a good one
    return [f[2] for f in found if f[0] <= found[0][0] / 2][:6]


def summary(info):
    """One line that says what was read."""
    if info['kind'] == 'nifti': return 'volume, ' + ' x '.join(str(s) for s in info['shape'])
    if info['kind'] == 'gifti': return f'surface values, {info["vertices"]["lh"]} vertices per hemisphere'
    if is_matrix(info): return f'matrix, {info["rows"]} x {info["rows"]}'
    if info['kind'] == 'npy': return f'list of {info["rows"]} values'
    if info['wide']: return f'table, {plural(info["rows"], "row")}, one column per region'
    return f'table, {plural(info["rows"], "row")} and {plural(len(info["columns"]), "column")}'


def no_suggestion(info):
    """Why nothing fits, for a file that could be read."""
    names, n = _names(info), info['rows']
    if is_matrix(info):
        usable = {(c, a) for c, a, _ in atlases_for('connectome')}
        for c, a, r in all_atlases(CATEGORIES['connectome']):
            if (c, a) not in usable and (set(names) & set(r) if names else n == len(r)):
                return f'the matrix fits the {c} {a}, but yabplot cannot draw it as a connectome yet, as there is also a cortical {a}.'
    if not names:
        what = f'the matrix is {n} x {n}' if is_matrix(info) else f'the file has {plural(n, "row")} and no region names'
        sizes = [(abs(len(r) - n), a, len(r)) for p in plots_for(info) for _, a, r in atlases_for(p)]
        _, atlas, size = min(sizes)
        return f'{what}, and no atlas has {n} regions. the closest is {atlas} with {size}.'
    best = max(((c, a, r, _hints(list(dict.fromkeys(names)), r)) for c, a, r in all_atlases()), key=lambda x: len(x[3]) / len(x[2]))
    if best[3]:
        mine, theirs = next(iter(best[3].items()))
        return (f'none of the {plural(len(set(names)), "name")} match an atlas. they look like {best[1]}, but are written '
                f'differently: "{mine}" is "{theirs}" in yabplot.')
    return f'none of the {plural(len(set(names)), "name")} match an atlas (the first one is "{names[0]}"). choose an atlas to see its names.'
