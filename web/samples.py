"""
The examples of the first page: public data, from the sources on the page "sources" (static/sources.html).

Run `uv run --project web web/samples.py` to draw their pictures again (static/pictures/), and
`web/samples.py download` to only download their data (for the Docker image).
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pooch
import yabplot as yab
from yabplot.data import GOODBOY

from atlases import regions

# at fixed commits, so that a change there does not stop the build of the image
ENIGMA = 'https://raw.githubusercontent.com/MICA-MNI/ENIGMA/4f4ff060aed4ce66e181988116385d5a21b47cd8/enigmatoolbox/datasets/'
NEUROVAULT = 'https://neurovault.org/media/images/'
PET = 'https://github.com/netneurolab/hansen_receptors/raw/f8b41da92a733f99368c1f39d4959731aa1316c1/data/PET_nifti_images/'
NEUROMAPS = 'https://files.osf.io/v1/resources/4mw3a/providers/osfstorage/'
SCHAEFER = 'https://raw.githubusercontent.com/ThomasYeoLab/CBIG/10858c07f8c7de85343be5d8b5ab3fac05efaf61/stable_projects/' \
           'brain_parcellation/Schaefer2018_LocalGlobal/Parcellations/MNI/'

# file: where it comes from, and its md5
FILES = {
    'scz_thickness.csv': (ENIGMA + 'summary_statistics/scz_case-controls_CortThick.csv', 'bbb8c85edbff77450ba5f1b57da8a547'),
    '22q_thickness.csv': (ENIGMA + 'summary_statistics/22q_case-controls_CortThick.csv', 'a4a209bb124470bfbc79b7523c75f10b'),
    'tle_volume.csv': (ENIGMA + 'summary_statistics/tlemtsl_case-controls_SubVol.csv', '8140ba19dbaf381438ebd9802b31ffb8'),
    'pd_volume.csv': (ENIGMA + 'summary_statistics/parkinsons_case-controls_SubVol_HY4PDandHY5PDvsCN.csv', '36d9be70a56b2e0a61ebdc4ab590715a'),
    'connectome.csv': (ENIGMA + 'matrices/hcp_connectivity/strucMatrix_ctx_schaefer_200.csv', '8bc68ec0a1460d566bbde079347cf258'),
    'connectome_names.csv': (ENIGMA + 'matrices/hcp_connectivity/strucLabels_ctx_schaefer_200.csv', '86d39a3323abfae791e9c16f713a5a17'),
    'story-math_zstat.nii.gz': (NEUROVAULT + '457/tfMRI_LANGUAGE_STORY-MATH_zstat1.nii.gz', '755cdc49450898c959c8e495efbfaf45'),
    'fa_template.nii.gz': (NEUROVAULT + '264/JHU-ICBM-FA-2mm.nii.gz', '37a29959c5e3c1db9acc9064b6cad87f'),
    'mu_opioid_pet.nii': (PET + 'MU_carfentanil_hc204_kantonen.nii', 'f5d502ee35afd2c01d7b8db6bdf5088c'),
    'gradient.L.func.gii': (NEUROMAPS + '60c22687f3ce9401fa24dc77', 'f3ef7c4601a4e8f44cafc59afb8aaa30'),
    'gradient.R.func.gii': (NEUROMAPS + '60c2267df3ce94020124c6f6', '463b8be657529800fd41ea3fc418c363'),
    'schaefer200.nii.gz': (SCHAEFER + 'Schaefer2018_200Parcels_7Networks_order_FSLMNI152_2mm.nii.gz', '8417f572d0ca7ab537c49bb675c0e11e'),
}


def get(name):
    """A file of FILES, downloaded the first time, next to yabplot's atlases."""
    url, md5 = FILES[name]
    return Path(pooch.retrieve(url, known_hash=f'md5:{md5}', fname=name, path=Path(GOODBOY.path) / 'web-examples'))


def as_it_is(*names):
    """An example whose files are used as they were published."""
    def make(folder):
        for n in names: (folder / n).write_bytes(get(n).read_bytes())
        return list(names)
    return make


def effects(file, name, rename):
    """Effect sizes of an ENIGMA table, with the region names changed by `rename`. None leaves a row out."""
    def make(folder):
        table = pd.read_csv(get(file))
        table = pd.DataFrame({'region': table['Structure'].map(rename), 'cohens_d': table['d_icv'], 'fdr_p': table['fdr_p']})
        table.dropna(subset='region').to_csv(folder / name, index=False)
        return [name]
    return make


def to_aseg(name):
    names = {'accumb': 'Accumbens-area', 'amyg': 'Amygdala', 'caud': 'Caudate', 'hippo': 'Hippocampus',
             'pal': 'Pallidum', 'put': 'Putamen', 'thal': 'Thalamus'}
    return {'L': 'Left-', 'R': 'Right-'}[name[0]] + names[name[1:]] if name[1:] in names else None


def connectome(folder):
    names = pd.read_csv(get('connectome_names.csv')).columns
    matrix = pd.read_csv(get('connectome.csv'), header=None).to_numpy()
    pd.DataFrame(matrix, names, names).to_csv(folder / 'structural_connectivity_schaefer200.csv')
    return ['structural_connectivity_schaefer200.csv']


def gradient(folder):
    for side in 'LR':
        values = nib.load(get(f'gradient.{side}.func.gii')).darrays[0].data
        # 0 is the medial wall
        yab.utils.array_to_gifti(np.where(values == 0, np.nan, values), folder / f'gradient.{side}.func.gii')
    return ['gradient.L.func.gii', 'gradient.R.func.gii']


def networks(folder):
    """The seven networks that the 200 regions belong to."""
    image = nib.load(get('schaefer200.nii.gz'))
    network = [n.split('_')[2] for n in regions('cortical', 'schaefer200')]
    number = {n: i + 1 for i, n in enumerate(dict.fromkeys(network))}
    labels = np.array([0] + [number[n] for n in network], dtype=np.int16)[np.asarray(image.dataobj).astype(int)]
    nib.save(nib.Nifti1Image(labels, image.affine), folder / 'seven_networks.nii.gz')
    return ['seven_networks.nii.gz']


FOUR_SIDES = ['left_lateral', 'right_lateral', 'superior', 'anterior']

# make: writes the files and returns their names, None for an atlas without data. view: the one of the picture
SAMPLES = {
    'cortical thickness': {
        'text': 'schizophrenia vs controls, a value per region (csv)', 'view': 'left_lateral',
        'make': effects('scz_thickness.csv', 'thickness_schizophrenia.csv', str), 'plot': 'cortical', 'atlas': 'aparc',
        'options': {'cmap': 'YlGnBu_r', 'vminmax': [-0.5, -0.1]}},
    'subcortical volume': {
        'text': 'epilepsy vs controls, a value per structure (csv)', 'view': 'inferior',
        'make': effects('tle_volume.csv', 'volume_epilepsy.csv', to_aseg), 'plot': 'subcortical', 'atlas': 'aseg',
        'options': {'cmap': 'RdBu_r', 'vminmax': [-1.5, 1.5], 'style': 'toon', 'bmesh': None, 'labels': True,
                    'views': ['left_lateral', 'right_lateral', 'superior', 'inferior']}},
    'connectome': {
        'text': 'structural connections of 200 regions, a matrix (csv)', 'view': 'left_lateral',
        'make': connectome, 'plot': 'connectome', 'atlas': 'schaefer200', 'options': {'edge_threshold': '97%'}},
    'white matter': {
        'text': 'FA along the tracts, from a volume (nifti)', 'view': 'left_lateral',
        'make': as_it_is('fa_template.nii.gz'), 'plot': 'tracts', 'atlas': 'xtract_tiny',
        'options': {'cmap': 'plasma', 'vminmax': [0.2, 0.6]}},
    'language network': {
        'text': 'story vs math task, a volume on the cortex (nifti)', 'view': 'left_lateral',
        'make': as_it_is('story-math_zstat.nii.gz'), 'plot': 'vertexwise',
        'options': {'cmap': 'RdBu_r', 'vminmax': [-15, 15], 'style': 'toon'}},
    'opioid receptors': {
        'text': 'PET density, the clusters named by their peak (nifti)', 'view': 'superior',
        'make': as_it_is('mu_opioid_pet.nii'), 'plot': 'voxelwise',
        'options': {'threshold': '99.7%', 'cmap': 'inferno', 'vminmax': [40, None], 'labels': True, 'views': FOUR_SIDES}},
    'principal gradient': {
        'text': 'a value per vertex of the surface (gifti)', 'view': 'left_lateral',
        'make': gradient, 'plot': 'vertexwise', 'options': {'cmap': 'Spectral_r', 'style': 'toon'}},
    'seven networks': {
        'text': 'a volume with numbered regions (nifti)', 'view': 'left_lateral',
        'make': networks, 'plot': 'vertexwise', 'options': {'lut': 'auto', 'style': 'toon'},
        'source': {'interpolation': 'nearest'}},
    'inside the brain': {
        'text': 'late Parkinson\'s vs controls, a value per structure (csv)', 'view': 'left_lateral',
        'make': effects('pd_volume.csv', 'volume_parkinsons.csv', to_aseg), 'plot': 'subcortical', 'atlas': 'aseg',
        'options': {'cmap': 'magma', 'vminmax': [-0.7, -0.1], 'views': FOUR_SIDES}},
    'tract atlas': {
        'text': 'XTRACT, no data', 'view': 'anterior', 'make': None, 'plot': 'tracts', 'atlas': 'xtract_tiny',
        'options': {'views': FOUR_SIDES}},
    'subcortex atlas': {
        'text': 'Tian et al., 32 regions, no data', 'view': 'superior', 'make': None, 'plot': 'subcortical', 'atlas': 'tian2020_s2',
        'options': {'cmap': 'viridis', 'style': 'soft', 'bmesh': None}},
    'FreeSurfer names': {
        'text': 'names written differently, renamed if you agree (csv)', 'view': 'left_medial',
        'make': effects('22q_thickness.csv', 'thickness_22q_freesurfer.csv',
                        lambda n: f"{n[0].lower()}h_{n[2:]}_thickness"), 'plot': 'cortical', 'atlas': 'aparc',
        'options': {'cmap': 'RdBu_r', 'vminmax': [-0.8, 0.8]}},
}


def settings(sample):
    """What the page starts from for an example."""
    return {'plot': sample['plot'], 'atlas': sample.get('atlas'), 'options': sample['options'], 'source': sample.get('source', {})}


def pictures(only=(), folder=Path(__file__).parent / 'static' / 'pictures'):
    """Draws the examples as the app does, for the first page, each from one side."""
    import detect
    import options
    from PIL import Image, ImageChops
    folder.mkdir(exist_ok=True)
    for name, s in SAMPLES.items():
        if only and name not in only: continue
        with tempfile.TemporaryDirectory() as work:
            work = Path(work)
            info = detect.read_files(work, s['make'](work)) if s['make'] else None
            column = info['value_columns'][0]['index'] if info and info.get('value_columns') else None
            fit = detect.match(work, info, s['plot'], s.get('atlas'), rename=True) if info else None
            opts = {**s['options'], 'views': [s['view']], 'labels': None, 'cbar': False}
            (work / 'plot.py').write_text(options.python_code(s['plot'], s.get('atlas'), info, fit, opts, s.get('source'), column))
            subprocess.run([sys.executable, Path(__file__).parent / 'render.py'], cwd=work, check=True, env={**os.environ, 'MPLBACKEND': 'Agg'})
            figure = Image.open(work / 'figure.png').convert('RGBA')
        # small, on white, without the margins, in 256 colors
        picture = Image.new('RGB', figure.size, 'white')
        picture.paste(figure, mask=figure)
        picture = picture.crop(ImageChops.invert(picture).convert('L').point(lambda v: 255 * (v > 8)).getbbox())
        picture.thumbnail((440, 280))
        picture.quantize(256).save(folder / f"{name.replace(' ', '-')}.png", optimize=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['download']:
        for name in FILES: get(name)
    else:
        # after a change of yabplot's look. with names, only the pictures of these examples
        pictures(sys.argv[1:])
