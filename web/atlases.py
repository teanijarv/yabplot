"""
Region names of every atlas, so that a file can be matched without downloading all atlases.

Run `uv run --project web web/atlases.py` to rebuild atlases.json after a registry change,
and `web/atlases.py download` to download the atlases of the online version (for the Docker image).
"""

import json
import sys
from functools import lru_cache
from pathlib import Path

import yabplot as yab
from yabplot.data import GOODBOY, get_surface_paths

INDEX = Path(__file__).parent / 'atlases.json'
CATEGORIES = ('cortical', 'subcortical', 'tracts')
# the online version leaves out atlases whose figure takes over 2 minutes in the image (2 cores, no graphics card).
# minutes with 8 views on 2026-12-18: bundleseg_large 2.6, xtract_large 3.3, hcp1065_small 3.7, hcp1065_tiny 1.7 (2.05 on
# SciLifeLab Serve), but xtract_medium 1.8 (1.9 on Serve). on 2026-12-20 xtract_medium took 0.9 with the 4 views the
# app starts with, and 2.7 with 8, as yabplot now peels every view
HEAVY = {'xtract_large', 'bundleseg_large', 'hcp1065_tiny', 'hcp1065_small', 'hcp1065_medium'}
hidden = set()  # atlases the app does not offer


def registry_hash(category, atlas):
    return GOODBOY.registry[f'{category}-{atlas}.zip']


def build():
    """Reads the region names of every atlas through yabplot."""
    return {category: {atlas: {'hash': registry_hash(category, atlas),
                               'regions': [str(r) for r in yab.get_atlas_regions(atlas, category)]}
                       for atlas in yab.get_available_resources(category)}
            for category in CATEGORIES}


@lru_cache
def _index():
    return json.loads(INDEX.read_text())


@lru_cache(maxsize=None)
def regions(category, atlas):
    """Region names in the order yabplot uses for arrays."""
    entry = _index()[category].get(atlas)
    if entry and entry['hash'] == registry_hash(category, atlas):
        return entry['regions']
    # the atlas has changed since atlases.json was made
    return [str(r) for r in yab.get_atlas_regions(atlas, category)]


def all_atlases(categories=CATEGORIES):
    """Yields (category, atlas, region names) for every atlas of the installed yabplot that the app offers."""
    for category in categories:
        for atlas in yab.get_available_resources(category):
            if atlas not in hidden: yield category, atlas, regions(category, atlas)


def download():
    """Downloads every atlas the app offers, and the brain surfaces and labels."""
    for category, atlas, _ in all_atlases():
        yab.get_atlas_regions(atlas, category)
    for category in ('bmesh', 'label'):
        for name in yab.get_available_resources(category): get_surface_paths(name, category)


if __name__ == '__main__':
    if sys.argv[1:] == ['download']:
        hidden.update(HEAVY)
        download()
    else:
        INDEX.write_text(json.dumps(build(), indent=0))
        print(f'wrote {INDEX}')
