# pictures for docs/resources.md: python scripts/resources/render.py [--only name,name] [--force]
# <cat>-<name>.webp has the regions numbered, s/ has 800 px plain ones for the small versions
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import nibabel as nib
from matplotlib.colors import ListedColormap
from PIL import Image, ImageOps

import yabplot as yab
from catalogue import FAMILIES, SECTIONS, MESHES

warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'docs', 'assets', 'resources')
STYLE = 'toon'

LR = ['left_lateral', 'left_medial']
SUB = ['superior', 'inferior']  # both sides in one view, so most regions get a number
FULL_W, SMALL_W = 6.5, 4.2  # figure width (in) of the main picture and of a version opened from a small one

# views, bmesh, size and numbers per atlas
SPEC = {}
for n in yab.get_available_resources('cortical'):
    SPEC[('cortical', n)] = dict(views=LR, size=(8, 3.0))
for n in yab.get_available_resources('subcortical'):
    SPEC[('subcortical', n)] = dict(views=SUB, bmesh=None, size=(8, 3.6))
SPEC[('subcortical', 'aan')]['views'] = ['anterior', 'left_lateral']
SPEC[('subcortical', 'diedrichsen2009')]['views'] = ['posterior', 'anterior']  # shows the nuclei
for n in yab.get_available_resources('tracts'):
    SPEC[('tracts', n)] = dict(views=SUB, size=(8, 3.6), numbered=n.endswith('_small'))
for n in ('schaefer400', 'schaefer1000'):
    SPEC[('cortical', n)]['numbered'] = False  # too many to number

FN = {'cortical': 'plot_cortical', 'subcortical': 'plot_subcortical', 'tracts': 'plot_tracts'}


def numbered(cat, name):
    return SPEC[(cat, name)].get('numbered', True)


def call(cat, name, numbers):
    # as shown on the page
    s = SPEC[(cat, name)]
    args = [f"atlas={name!r}", f"views={s['views']!r}"]
    if 'bmesh' in s:
        args.append(f"bmesh={s['bmesh']!r}")
    args.append(f"style={STYLE!r}")
    if numbers:
        args.append("labels=True, label_style='numbers'")
    return f"yab.{FN[cat]}({', '.join(args)})"


def trim(im, pad_frac=0.02):
    box = ImageOps.invert(im.convert('L').point(lambda v: 255 if v > 248 else v)).getbbox()
    if not box:
        return im
    pad = round(pad_frac * max(im.size))
    return im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))


def grab():
    tmp = os.path.join(OUT, '_tmp.png')
    plt.gcf().savefig(tmp, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close('all')
    im = trim(Image.open(tmp).convert('RGB'))
    os.remove(tmp)
    if im.width > 1600:
        im = im.resize((1600, round(im.height * 1600 / im.width)), Image.LANCZOS)
    return im


def save(im, path, width=None):
    if width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(path, quality=86, method=6)
    return im.size


def draw(cat, name, numbers, width):
    code = call(cat, name, numbers)[:-1] + ', cbar=False, ax=ax)'
    fig, ax = plt.subplots(figsize=SPEC[(cat, name)]['size'])
    exec(code, {'yab': yab, 'ax': ax})
    # with numbers, draw again in axes the size of the picture, or a white band opens above the key
    if numbers:
        h, w = ax.images[0].get_array().shape[:2]
        plt.close('all')
        fig = plt.figure(figsize=(width, width * h / w))
        ax = fig.add_axes([0, 0, 1, 1])
        exec(code, {'yab': yab, 'ax': ax})
    return grab()


def mesh(name):
    # data={} leaves every region empty, so the whole mesh is nan_color
    fig, ax = plt.subplots(figsize=(8, 3.0))
    yab.plot_cortical(data={}, bmesh=name, nan_color='#d9d9d9', views=LR, style=STYLE, cbar=False, ax=ax)
    return grab()


def medial_wall():
    # cortex light, medial wall dark
    fig, ax = plt.subplots(figsize=(8, 3.0))
    lh, rh = yab.data.get_surface_paths('nomedialwall', 'label')
    data = [nib.load(p).darrays[0].data.astype(float) for p in (lh, rh)]
    meshes = yab.load_vertexwise_mesh(*yab.data.get_surface_paths('midthickness', 'bmesh'), *data)
    yab.plot_vertexwise(*meshes, cmap=ListedColormap(['#8a8a8a', '#e4e4e4']), vminmax=[0, 1],
                        views=LR, style=STYLE, cbar=False, ax=ax)
    return grab()


def jobs():
    # (name, [(file, width)], draw)
    out = []
    for section, title, keys, what, papers, main in FAMILIES:
        cat = SECTIONS[section][1]
        for k in keys:
            full, small = (f'{cat}-{k}.webp', None), (f's/{cat}-{k}.webp', 800)
            if numbered(cat, k):
                width = FULL_W if k == main else SMALL_W
                out.append((k, [full], lambda c=cat, k=k, w=width: draw(c, k, True, w)))
                if k != main:
                    out.append((k, [small], lambda c=cat, k=k: draw(c, k, False, FULL_W)))
            else:
                out.append((k, [full] if k == main else [full, small], lambda c=cat, k=k: draw(c, k, False, FULL_W)))
    for name, _ in MESHES:
        for n in (name, name + '_cb'):
            out.append((n, [(f's/bmesh-{n}.webp', 800)], lambda n=n: mesh(n)))
    out.append(('nomedialwall', [('label-nomedialwall.webp', None)], medial_wall))
    return out


def render(only=None, force=False):
    os.makedirs(os.path.join(OUT, 's'), exist_ok=True)
    for name, targets, make in jobs():
        if only and name not in only:
            continue
        if not force and all(os.path.exists(os.path.join(OUT, f)) for f, _ in targets):
            continue
        t0 = time.time()
        files = ', '.join(f for f, _ in targets)
        try:
            im = make()
            sizes = [save(im, os.path.join(OUT, f), w) for f, w in targets]
            print(files, round(time.time() - t0, 1), 's', sizes, flush=True)
        except Exception as ex:
            plt.close('all')
            print(files, 'FAILED', type(ex).__name__, str(ex)[:300], flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    only = args[args.index('--only') + 1].split(',') if '--only' in args else None
    render(only, force='--force' in args)
