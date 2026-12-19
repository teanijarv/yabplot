# writes docs/resources.md: python scripts/resources/page.py (after render.py)
import os
import re
import warnings

import pooch
import yabplot as yab
from catalogue import FAMILIES, SECTIONS, MESHES, MESH_PAPERS, CB_PAPERS, LABEL_PAPERS, cite
from render import OUT, call

warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, '..', '..', 'docs', 'resources.md')
IMG = 'assets/resources'  # mkdocs rewrites markdown image paths, so relative to docs/


def img(src, alt, attrs=''):
    return f'![{alt}]({src}){{ loading=lazy{" " + attrs if attrs else ""} }}'


def figure(src, alt, caption, attrs='', cls=''):
    tag = f'<figure class="{cls}" markdown="span">' if cls else '<figure markdown="span">'
    return f'{tag}\n{img(src, alt, attrs)}\n<figcaption>{caption}</figcaption>\n</figure>'


def code(*lines):
    return '```python\n' + '\n'.join(lines) + '\n```'


def wrap(text, width=88):
    # breaks a call at its top-level commas
    pad = ' ' * (text.index('(') + 1)
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        depth += ch in '([{'
        depth -= ch in ')]}'
        if ch == ',' and depth == 1:
            parts.append(text[start:i + 1])
            start = i + 2
    parts.append(text[start:])
    lines, line = [], ''
    for part in parts:
        if line and len(line) + 1 + len(part) > width:
            lines.append(line)
            line = pad + part
        else:
            line = (line + ' ' + part) if line else part
    return '\n'.join(lines + [line])


INTRO = '''# resources

these are the atlases, tracts, brain meshes and the surface label that yabplot loads by name. each
one is downloaded the first time you use it ([where downloads go](#where-downloads-go)). to use your
own, see the tutorials on custom [cortical](tutorials/custom_cortical_atlas.ipynb) and
[subcortical](tutorials/custom_subcortical_atlas.ipynb) atlases,
[tracts](tutorials/plotting_tractometry.ipynb) and
[background meshes](tutorials/custom_background_mesh.ipynb).

where an atlas comes in several versions, click a small picture to see that version with its
numbers.
'''

SECTION_TEXT = {
    'cortical': 'pass the name to `atlas=` in `plot_cortical`, or in `plot_connectome` for the node positions.',
    'subcortical': 'pass the name to `atlas=` in `plot_subcortical`, or in `plot_connectome` for the node '
                   'positions. the pictures use `bmesh=None` to leave out the brain around the regions.',
    'cerebellum': 'these go to `atlas=` in `plot_subcortical` too. to draw them inside the brain, use a mesh with '
                  "the cerebellum and brainstem, such as `bmesh='midthickness_cb'` ([brain meshes](#brain-meshes)).",
    'tracts': 'pass the name to `atlas=` in `plot_tracts`, or in `project_vol2tract_atlas` to sample a volume '
              'along each tract. each set comes in sizes: fewer streamlines per tract draw faster.',
}

OTHERS = {'Schaefer': 'the other scales', 'Tian (Melbourne subcortex)': 'the other scales',
          'MuSus-100': 'the two parts on their own', 'AAL3 subcortex': 'without the cerebellum',
          'XTRACT': 'the other sizes', 'HCP1065': 'the other sizes', 'BundleSeg': 'the other sizes'}

MESH_TEXT = '''these are the surfaces yabplot draws on: the cortex in `plot_cortical`, and the see-through
brain around the data in the other plots. pass the name to `bmesh=` (default `'midthickness'`), or
to `project_vol2surf` to sample a volume on that surface. for `plot_vertexwise`, give the files of
`get_surface_paths` to `load_vertexwise_mesh`. they are HCP group averages (fs_LR 32k, 32492
vertices per hemisphere) in MNI152NLin6Asym space ({papers}).

each one also comes with the cerebellum and brainstem, under the same name with `_cb`. they are
only drawn: data still goes on the cortex. the cerebellum and brainstem are from FreeSurfer's aseg
and the Diedrichsen lobules ({cb}). `get_surface_paths` gives the cortex files only, also for a
`_cb` name; `load_bmesh` gives the whole mesh.'''.format(papers=cite(MESH_PAPERS), cb=cite(CB_PAPERS))

MESH_CODE = code("# the left and right GIfTI files of the cortex",
                 "lh, rh = yab.data.get_surface_paths('pial', 'bmesh')",
                 "# the meshes as PyVista objects {'L': ..., 'R': ...}, with the cerebellum and brainstem",
                 "meshes = yab.mesh.load_bmesh('pial_cb')",
                 "# or draw on it",
                 "yab.plot_cortical(atlas='aparc', bmesh='pial')")

LABEL_TEXT = '''`nomedialwall` marks the cortex (1) and the medial wall (0) of the fs_LR 32k surfaces.
`project_vol2surf` uses it to leave the medial wall empty, and `build_cortical_atlas` to keep
regions off it ({papers}).'''.format(papers=cite(LABEL_PAPERS))

LABEL_CODE = code("lh, rh = yab.data.get_surface_paths('nomedialwall', 'label')  # GIfTI label files")

FUNCTIONS = '''## names and files

```python
yab.get_available_resources()                 # every name on this page, by category
yab.get_available_resources('subcortical')    # the names in one category
yab.get_atlas_regions('aseg', 'subcortical')  # the region names of an atlas, in order
yab.data.get_surface_paths('pial', 'bmesh')   # the left and right GIfTI files of a mesh
```

data given as a dict or a pandas Series is matched to the regions by these names; a list or an
array must follow their order ([data mapping](tutorials/data_mapping.ipynb)).
`get_surface_paths` takes `'bmesh'` or `'label'`.
'''

CACHE = '''## where downloads go

each resource is a zip in the [yabplot-data](https://github.com/teanijarv/yabplot-data) releases.
yabplot downloads it the first time you use it, checks it and unpacks it into a cache folder:

| system | folder |
|---|---|
| macOS | `~/Library/Caches/yabplot` |
| Linux | `~/.cache/yabplot` |
| Windows | `%LOCALAPPDATA%\\yabplot\\yabplot\\Cache` |

`pooch.os_cache('yabplot')` gives the folder on your computer. all of it takes about {total} MB,
most of that tracts (`hcp1065_medium` alone {hcp} MB). you can delete the folder, or any resource
in it: yabplot downloads it again when it needs it. when a new yabplot version updates a resource,
the new one replaces it the next time you use it.

to work offline later, for example on a cluster without internet, download everything once:

```python
for category, names in yab.get_available_resources().items():
    for name in names:
        if category in ('bmesh', 'label'):
            yab.data.get_surface_paths(name, category)
        else:
            yab.get_atlas_regions(name, category)
```

the source, licence and papers of each one are in the
[licenses](https://github.com/teanijarv/yabplot-data/tree/main/licenses) folder of yabplot-data,
and in a `LICENSE.md` in most downloads. Brainnetome, MuSus-100 and XTRACT are for non-commercial
use only, and the Glasser atlas, XTRACT, HCP1065 and the brain meshes come under the
[HCP data use terms](https://www.humanconnectome.org/study/hcp-young-adult/document/wu-minn-hcp-consortium-open-access-data-use-terms).
'''


def cache_sizes():
    # MB of all resources and of hcp1065_medium, from your cache
    root = str(pooch.os_cache('yabplot'))

    def size(folder):
        return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(folder) for f in fs)

    total = 0
    for cat, names in yab.get_available_resources().items():
        for n in names:
            folder = os.path.join(root, f'{cat}-{n}')
            if not os.path.isdir(folder):
                raise SystemExit(f'{folder} is not in the cache: run the download loop of the page first')
            total += size(folder)
    return round(total / 1e6, -1), round(size(os.path.join(root, 'tracts-hcp1065_medium')) / 1e6)


def page():
    out = [INTRO]
    for section, (head, cat) in SECTIONS.items():
        out.append(f'## {head}\n\n{SECTION_TEXT[section]}\n')
        for _, title, keys, what, papers, main in (f for f in FAMILIES if f[0] == section):
            count = f' {keys[main]}.' if len(keys) == 1 else ''
            out.append(f'### {title}\n\n{what}.{count} {cite(papers)}\n')
            side = ', left hemisphere' if cat == 'cortical' else ''
            # main picture and its call
            src = f'{IMG}/{cat}-{main}.webp'
            if len(keys) > 1:
                cap = f"<code>atlas='{main}'</code>, {keys[main]}{side}"
            else:
                cap = 'left hemisphere' if cat == 'cortical' else ''
            out.append((figure(src, f'{title}, numbered', cap, cls='yab-one') if cap
                        else img(src, f'{title}, numbered')) + '\n')
            out.append(code(wrap(call(cat, main, True))) + '\n')
            if len(keys) > 1:
                # other versions small, a click opens them numbered
                figs = [figure(f'{IMG}/s/{cat}-{k}.webp', f'{title}, {k}', f"<code>atlas='{k}'</code>, {v}",
                               attrs=f'.yab-zoom data-big="../{cat}-{k}.webp"')
                        for k, v in keys.items() if k != main]
                out.append(f'{OTHERS[title]}:\n')
                out.append('<div class="yab-variants" markdown>\n\n' + '\n\n'.join(figs) + '\n\n</div>\n')
            # region names (the tract sizes share one list)
            for k in (keys if cat != 'tracts' else [main]):
                names = yab.get_atlas_regions(k, cat)
                label = f'the {len(names)} region names of `{k}`' if cat != 'tracts' else \
                    f'the {len(names)} tract names (all sizes)'
                out.append(f'??? note "{label}"\n\n    ' + ', '.join(f'`{x}`' for x in names) + '\n')

    out.append(f'## brain meshes\n\n{MESH_TEXT}\n')
    figs = []
    for name, what in MESHES:
        for n in (name, name + '_cb'):
            cap = f'<code>{n}</code>: {what}' if n == name else f'<code>{n}</code>'
            figs.append(figure(f'{IMG}/s/bmesh-{n}.webp', n, cap))
    out.append('<div class="yab-variants" markdown>\n\n' + '\n\n'.join(figs) + '\n\n</div>\n')
    out.append(MESH_CODE + '\n')
    out.append(f'## surface label\n\n{LABEL_TEXT}\n')
    out.append(f"{img(f'{IMG}/label-nomedialwall.webp', 'the medial wall in dark grey', '.yab-half')}\n\n"
               f"{LABEL_CODE}\n")
    total, hcp = cache_sizes()
    out += [FUNCTIONS, CACHE.format(total=int(total), hcp=hcp)]
    return '\n'.join(out)


if __name__ == '__main__':
    text = page()
    missing = [p for p in re.findall(r'\]\((assets/resources/[^)]+)\)', text) if not os.path.exists(os.path.join(OUT, p[17:]))]
    missing += [m for m in re.findall(r'data-big="\.\./([^"]+)"', text) if not os.path.exists(os.path.join(OUT, m))]
    if missing:
        raise SystemExit(f'pictures missing: {missing}')
    open(PAGE, 'w').write(text)
    print(PAGE, len(text))
