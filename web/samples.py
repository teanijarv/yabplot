"""Example files, made up from the atlases with fixed random numbers. None of it is real data."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import yabplot as yab
from PIL import Image

import detect
import options
from atlases import regions

# MNI152 grid with 2 mm voxels
SHAPE, AFFINE = (91, 109, 91), np.array([[-2., 0, 0, 90], [0, 2, 0, -126], [0, 0, 2, -72], [0, 0, 0, 1]])


def _coordinates():
    i, j, k = np.meshgrid(*(np.arange(n) for n in SHAPE), indexing='ij')
    return nib.affines.apply_affine(AFFINE, np.stack([i, j, k], axis=-1))


def cortical(folder):
    rng = np.random.default_rng(1)
    names = regions('cortical', 'schaefer100')
    level = {'Vis': 2.1, 'SomMot': 2.3, 'DorsAttn': 2.5, 'SalVentAttn': 2.8, 'Limbic': 3.1, 'Cont': 2.7, 'Default': 2.9}
    values = [level[n.split('_')[2]] + rng.normal(0, 0.08) for n in names]
    pd.DataFrame({'region': names, 'thickness': np.round(values, 3)}).to_csv(folder / 'thickness_schaefer100.csv', index=False)
    return ['thickness_schaefer100.csv']


def subcortical(folder):
    values = {'Left-Thalamus': 0.42, 'Right-Thalamus': 0.35, 'Left-Caudate': -0.21, 'Right-Caudate': -0.28,
              'Left-Hippocampus': -0.61, 'Right-Hippocampus': -0.48, 'Left-Amygdala': -0.33, 'Right-Amygdala': -0.3}
    pd.DataFrame(values.items(), columns=['region', 'effect_size']).to_csv(folder / 'effect_sizes_aseg.csv', index=False)
    return ['effect_sizes_aseg.csv']


def tracts(folder):
    names = regions('tracts', 'xtract_tiny')
    values = np.random.default_rng(2).uniform(0.3, 0.7, len(names))
    pd.DataFrame({'tract': names, 'mean_fa': np.round(values, 3)}).to_csv(folder / 'mean_fa_xtract.tsv', index=False, sep='\t')
    return ['mean_fa_xtract.tsv']


def connectome(folder):
    rng = np.random.default_rng(3)
    names = regions('cortical', 'schaefer100')
    network = np.array([n.split('_')[2] for n in names])
    # regions of the same network follow the same signal
    signals = {n: rng.normal(size=300) for n in np.unique(network)}
    series = np.array([signals[n] + rng.normal(0, 1.2, 300) for n in network])
    pd.DataFrame(np.round(np.corrcoef(series), 3), names, names).to_csv(folder / 'connectivity_schaefer100.csv')
    return ['connectivity_schaefer100.csv']


def volume(folder):
    xyz, data = _coordinates(), np.zeros(SHAPE)
    for x, y, z, size, peak in [(38, -22, 56, 11, 6), (-38, -22, 56, 11, 5), (0, 48, 8, 12, -5), (0, -56, 28, 12, -4.5)]:
        data += peak * np.exp(-((xyz - [x, y, z]) ** 2).sum(axis=-1) / (2 * size ** 2))
    data[np.abs(data) < 0.05] = 0
    nib.save(nib.Nifti1Image(data.astype(np.float32), AFFINE), folder / 'activation_map.nii.gz')
    return ['activation_map.nii.gz']


def labels(folder):
    xyz = _coordinates()
    seeds = np.array([[s * x, y, z] for s in (-1, 1) for x, y, z in
                      [(30, 45, 20), (45, 10, 25), (38, -22, 55), (40, -55, 45), (25, -85, 5), (50, -20, -15), (35, 10, -30)]])
    nearest = np.argmin([((xyz - s) ** 2).sum(axis=-1) for s in seeds], axis=0) + 1
    # inside an ellipsoid of about the size of the brain
    inside = (((xyz - [0, -18, 10]) / [76, 94, 76]) ** 2).sum(axis=-1) < 1
    nib.save(nib.Nifti1Image(np.where(inside, nearest, 0).astype(np.int16), AFFINE), folder / 'parcels.nii.gz')
    return ['parcels.nii.gz']


def surface(folder):
    names = []
    for side, mesh in yab.mesh.load_bmesh('midthickness').items():
        x, y, z = mesh.points.T
        values = np.sin(y / 18) + np.cos(z / 15) + np.abs(x) / 60
        names.append(f'gradient.{side}.func.gii')
        yab.utils.array_to_gifti(values, folder / names[-1])
    return names


def mismatched(folder):
    names = ['L_bankssts', 'L_cuneus', 'L_insula', 'L_precuneus', 'L_postcentral', 'R_cuneus', 'R_insula', 'R_precuneus',
             'rh_postcentral', 'L-superiorfrontal', 'L_hippocampus', 'total_volume']
    values = np.round(np.random.default_rng(4).normal(0, 1, len(names)), 2)
    pd.DataFrame({'region': names, 't_value': values}).to_csv(folder / 'some_wrong_names.csv', index=False)
    return ['some_wrong_names.csv']


SAMPLES = {
    'cortical': (cortical, 'thickness per region, csv'),
    'subcortical': (subcortical, 'effect sizes for a few regions, csv'),
    'tracts': (tracts, 'mean FA per tract, tsv'),
    'connectome': (connectome, 'connectivity matrix, csv'),
    'voxelwise': (volume, 'activation map, nifti'),
    'labels': (labels, 'label volume, nifti'),
    'vertexwise': (surface, 'values on the surface, two gifti files'),
    'wrong names': (mismatched, 'a table that only partly fits, csv'),
}


def pictures(folder=Path(__file__).parent / 'static' / 'pictures'):
    """Draws the examples as the app does, for the first page."""
    folder.mkdir(exist_ok=True)
    for name, (make, _) in SAMPLES.items():
        if name == 'wrong names': continue
        work = Path(tempfile.mkdtemp())
        info = detect.read_files(work, make(work))
        first = detect.suggest(work, info)[0]
        column = info['value_columns'][0]['index'] if info.get('value_columns') else None
        fit = detect.match(work, info, first['plot'], first['atlas'], column, category=first.get('category'))
        (work / 'plot.py').write_text(options.python_code(first['plot'], first['atlas'], info, fit, first.get('options', {}),
                                                          first.get('source'), column, category=fit['category']))
        subprocess.run([sys.executable, Path(__file__).parent / 'render.py', 'figure'], cwd=work, check=True,
                       env={**os.environ, 'MPLBACKEND': 'Agg'})
        # small, on white, in 256 colors
        figure = Image.open(work / 'figure.png').convert('RGBA')
        figure.thumbnail((480, 480))
        picture = Image.new('RGB', figure.size, 'white')
        picture.paste(figure, mask=figure)
        picture.quantize(256).save(folder / f'{name}.png', optimize=True)
        shutil.rmtree(work)


if __name__ == '__main__':
    # the pictures of the examples on the first page, after a change of yabplot's look
    pictures()
