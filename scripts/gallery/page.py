# writes docs/gallery.md: python scripts/gallery/page.py
# a click on a picture shows its code: the lines of DATA it needs plus its call (folded by ruff via uvx)
import ast
import html
import os
import re
import subprocess
import symtable
import tempfile

from PIL import Image

from render import DATA, PANELS

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, '..', '..', 'docs', 'gallery.md')
IMG = '../assets/gallery'  # raw html, so relative to the page url (gallery/)

HERO = ['w02', 'c03', 'k01', 'c01', 'v02', 'c40', 's09']  # first two rows

ENIGMA = ('schizophrenia', 'bipolar', 'epilepsy', 'parkinsons', 'adhd_area', 'anorexia', 'ageing', 'asymmetry',
          'deletion_area', 'psychosis', 'depression_area')
TASKS = ('language', 'working_memory', 'theory_of_mind', 'reasoning', 'homunculus')
# data shown in more than one picture
TOPICS = {'scz': ('schizophrenia', 'scz_volume'), 'tle': ('epilepsy', 'tle_volume'), 'pd': ('parkinsons', 'pd_volume'),
          'sa': ('sa_axis', 'sa_regions'), 'mdd': ('mdd_volume', 'depression_area'), 'gaba': ('flumazenil', 'alpha5'),
          '22q': ('deletion_area', 'deletion_thickness')}


# --- order ---
# hero rows first, then every other picture on the cortex, no two neighbours of the same family
# and no dataset twice within six pictures

def family(p):
    fn = re.search(r'yab\.plot_(\w+)\(', p[2]).group(1)  # animations count as what they show
    return 'cortex' if fn in ('vertexwise', 'cortical') else fn


def kind(p):
    # finer groups inside a family, so similar pictures don't sit together
    code = p[2]
    fn = re.match(r'(?:yab\.plot_|movie|spin)(\w*)', code).group(1)
    if re.search(r'plot_\w+\(atlas=', code):
        return fn + '/atlas'
    if 'labels=' in code:
        return fn + '/labels'
    if any(f'({v},' in code for v in ENIGMA):
        return fn + '/enigma'
    if any(f'(*{v},' in code for v in TASKS):
        return fn + '/task'
    return fn + '/data'


def topic(p):
    for name, variables in TOPICS.items():
        if any(f'({v},' in p[2] or f'(*{v},' in p[2] for v in variables):
            return name
    return p[0]


def spread(items, key):
    # spaces each group evenly: place = rank in group / group size
    groups = {}
    for it in items:
        groups.setdefault(key(it), []).append(it)
    placed = []
    for g, (name, members) in enumerate(sorted(groups.items())):
        for i, it in enumerate(members):
            placed.append(((i + 0.5) / len(members) + g * 1e-3, it))
    return [it for _, it in sorted(placed, key=lambda x: x[0])]


def no_neighbours(items, key):
    items = list(items)
    for i in range(1, len(items)):
        if key(items[i]) == key(items[i - 1]):
            for j in range(i + 1, len(items)):
                if key(items[j]) != key(items[i - 1]):
                    items[i], items[j] = items[j], items[i]
                    break
    return items


def alternate(a, b):
    out = []
    for i in range(max(len(a), len(b))):
        out += a[i:i + 1] + b[i:i + 1]
    return out


def fits(items, i, p, gap=6):
    # p can stand at i: not the family of its neighbours, and no same data within gap
    near = [q for k, q in enumerate(items) if q is not p and abs(k - i) < gap]
    sides = [items[k] for k in (i - 1, i + 1) if 0 <= k < len(items) and items[k] is not p]
    return topic(p) not in map(topic, near) and family(p) not in map(family, sides)


def keep_apart(items, start):
    # swaps a picture too close to the same data with a later one that fits both places
    items = list(items)
    for i in range(start, len(items)):
        if fits(items, i, items[i]):
            continue
        for j in range(i + 1, len(items)):
            trial = items[:]
            trial[i], trial[j] = trial[j], trial[i]
            if fits(trial, i, trial[i]) and fits(trial, j, trial[j]):
                items = trial
                break
    return items


def order():
    hero = [p for h in HERO for p in PANELS if p[0] == h]
    by_family = {}
    for p in PANELS:
        if p[0] not in HERO:
            by_family.setdefault(family(p), []).append(p)
    mixed = {f: spread(ps, kind) for f, ps in by_family.items()}
    cortex = mixed.pop('cortex')  # about half of all pictures
    others = no_neighbours(spread([p for ps in mixed.values() for p in ps], family), family)
    return keep_apart(hero + alternate(cortex, others), len(hero))


# --- snippets ---

SETUP_END = DATA.index('\n# maps on the cortex')  # imports and helpers end here


def bases(target):
    # x, x.attr, x[i], (a, b) -> the variables it binds or changes
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(bases(t) for t in target.elts))
    if isinstance(target, (ast.Attribute, ast.Subscript, ast.Starred)):
        return bases(target.value)
    return set()


def defines(node):
    # a for loop counts as changing what it loops over
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return {(a.asname or a.name).split('.')[0] for a in node.names}
    if isinstance(node, ast.FunctionDef):
        return {node.name}
    if isinstance(node, ast.Assign):
        return set().union(*(bases(t) for t in node.targets))
    if isinstance(node, ast.For):
        return bases(node.target) | bases(node.iter)
    return set()


def uses(source):
    # global names the code reads, also inside lambdas, comprehensions and functions
    names = set()

    def walk(table, top):
        for sym in table.get_symbols():
            if sym.is_referenced() and (top or sym.is_global()):
                names.add(sym.get_name())
        for child in table.get_children():
            walk(child, False)

    walk(symtable.symtable(source, 'gallery', 'exec'), True)
    return names


def units():
    # DATA's statements with the comments above them; a bare call joins the next statement
    lines = DATA.splitlines()
    out, pending = [], None
    for node in ast.parse(DATA).body:
        start = node.lineno - 1
        while start > 0 and lines[start - 1].lstrip().startswith('#'):
            start -= 1
        if pending is not None:  # e.g. nib.save(...) writes the file the next line reads
            start = pending
        if isinstance(node, ast.Expr):
            pending = start
            continue
        pending = None
        text = '\n'.join(lines[start:node.end_lineno])
        out.append({'text': text, 'defines': defines(node), 'uses': uses(text),
                    'kind': 'import' if isinstance(node, (ast.Import, ast.ImportFrom)) else
                            'def' if isinstance(node, ast.FunctionDef) else 'code',
                    'setup': sum(len(l) + 1 for l in lines[:node.lineno - 1]) < SETUP_END,
                    'comment': lines[start].lstrip().startswith('#')})
    return out


UNITS = units()


def snippet(code, anim):
    call = code if anim else f'fig, ax = plt.subplots()\n{code}'
    need, keep = uses(call), []
    for u in reversed(UNITS):  # what a line needs comes before it
        if u['defines'] & need:
            keep.append(u)
            need |= u['uses']
    out, prev = [], None
    for u in reversed(keep):
        if prev is not None:
            if 'def' in (u['kind'], prev['kind']):
                out += ['', '']
            elif u['kind'] != prev['kind'] or u['setup'] != prev['setup'] or u['comment']:
                out.append('')
        out.append(u['text'])
        prev = u
    return '\n'.join(out) + ('\n\n\n' if prev and prev['kind'] == 'def' else '\n\n') + call


RUFF = ['uvx', 'ruff@0.17.8', 'format', '--quiet', '--no-cache', '--line-length', '100',
        '--config', "format.quote-style='preserve'"]


def formatted(codes):
    with tempfile.TemporaryDirectory() as tmp:
        for pid, code in codes.items():
            with open(os.path.join(tmp, f'{pid}.py'), 'w') as f:
                f.write(code + '\n')
        subprocess.run(RUFF + [tmp], check=True)
        return {pid: open(os.path.join(tmp, f'{pid}.py')).read().rstrip('\n') for pid in codes}


# --- page ---

INTRO = '''\
---
hide:
  - toc
---

# gallery

click a picture to see it larger and its code.
'''

SOURCES = '''\
## sources

* [neuromaps](https://github.com/netneurolab/neuromaps) (Markello et al. 2022)
* [hansen_receptors](https://github.com/netneurolab/hansen_receptors) (Hansen et al. 2022)
* [Human Connectome Project](https://neurovault.org/collections/457/) (Barch et al. 2013)
* [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA) (Larivière et al. 2021)
* [JHU-ICBM FA template](https://neurovault.org/images/264/) (Mori et al. 2008)
* [Melbourne Subcortex Atlas](https://github.com/yetianmed/subcortex) (Tian et al. 2020)
* the atlases and tracts: each one's paper is listed in [resources](resources.md)

<p class="yab-fine">pictures of neuromaps and hansen_receptors maps are adapted from them under
<a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>, and those of the HCP-1065 tracts
under <a href="https://creativecommons.org/licenses/by-sa/4.0/">CC BY-SA 4.0</a>. data were provided in part by the
Human Connectome Project, WU-Minn Consortium.</p>
'''


def shown(pid):
    # popup size: half the pixels so it's sharp on dense screens; animations are drawn at half size already
    im = Image.open(os.path.join(HERE, '..', '..', 'docs', 'assets', 'gallery', f'{pid}.webp'))
    k = 1 if getattr(im, 'n_frames', 1) > 1 else 2
    return round(im.width / k), round(im.height / k)


def card(pid, caption, opt):
    src = f'{IMG}/{pid}.webp'
    cap = html.escape(caption)
    cls = ' class="wide"' if opt.get('wide') else ''
    w, h = shown(pid)
    return (f'<figure{cls}><a href="{src}" data-pid="{pid}" data-w="{w}" data-h="{h}">'
            f'<img src="{src}" alt="{cap}" loading="lazy"></a><figcaption>{cap}</figcaption></figure>')


def page(items):
    grid = '<div class="yab-tiles">\n' + '\n'.join(card(p[0], p[1], p[3]) for p in items) + '\n</div>\n'
    code = formatted({p[0]: snippet(p[2], p[3].get('anim')) for p in items})
    codes = ''.join(f'<div id="code-{pid}" markdown>\n\n```python\n{code[pid]}\n```\n\n</div>\n\n' for pid in code)
    # a section, not a div: material's search exclusion ends at the first closing tag of the same name
    hidden = f'<section class="yab-snippets" data-search-exclude="" markdown>\n\n{codes}</section>\n'
    return INTRO + '\n' + grid + '\n' + hidden + '\n' + SOURCES


if __name__ == '__main__':
    items = order()
    with open(PAGE, 'w') as f:
        f.write(page(items))
    fams = [family(p) for p in items]
    same = sum(a == b for a, b in zip(fams, fams[1:]))
    close = sum(topic(p) == topic(q) for i, p in enumerate(items) for q in items[i + 1:i + 6])
    print(f'wrote {os.path.normpath(PAGE)}: {len(items)} pictures, {same} neighbours alike, {close} repeats within 6')
