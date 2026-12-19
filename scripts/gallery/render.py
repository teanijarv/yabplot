# pictures for docs/gallery.md: python scripts/gallery/render.py [ids]
# only pictures whose code changed are drawn again; after a yabplot change, delete hashes/ to redraw all
import hashlib
import os
import sys
import time
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

warnings.simplefilter('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', '..', 'docs', 'assets', 'gallery')
HASHES = os.path.join(HERE, 'hashes')
WORK = os.path.join(HERE, 'work')  # the lesion file goes here

DATA = '''\
import numpy as np
import pandas as pd
import nibabel as nib
import pooch
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.cluster.vq import kmeans2
from PIL import Image
import yabplot as yab

osf = 'https://files.osf.io/v1/resources/4mw3a/providers/osfstorage/'                      # neuromaps
pet = 'https://github.com/netneurolab/hansen_receptors/raw/main/data/PET_nifti_images/'   # Hansen et al. 2022
hcp = 'https://neurovault.org/media/images/457/tfMRI_'                                     # HCP group task maps
enigma = 'https://raw.githubusercontent.com/MICA-MNI/ENIGMA/master/enigmatoolbox/datasets/'


def get(url, name=None):
    return pooch.retrieve(url, known_hash=None, fname=name)


def mesh(surface='midthickness'):
    return yab.data.get_surface_paths(surface, 'bmesh')


def neuromaps(lh_id, rh_id, name, surface='midthickness'):
    """a neuromaps fs_LR 32k map on a yabplot surface; 0 marks the medial wall."""
    data = [nib.load(get(osf + i, f'{name}_{h}.func.gii')).darrays[0].data for i, h in ((lh_id, 'L'), (rh_id, 'R'))]
    return yab.load_vertexwise_mesh(*mesh(surface), *[np.where(d == 0, np.nan, d) for d in data])


def on_surface(nii, surface='midthickness', z=None):
    """a volume in MNI space, projected to the cortex; with z, only values beyond +-z."""
    data = yab.project_vol2surf(nii)
    if z is not None:
        data = [np.where(np.abs(d) > z, d, np.nan) for d in data]
    return yab.load_vertexwise_mesh(*mesh(surface), *data)


def parcellate(nii, atlas):
    """the mean of a projected volume in each region of the aparc, a Schaefer or the Glasser atlas."""
    name = 'glasser_360' if atlas == 'glasser' else atlas.replace('schaefer', 'schaefer_')
    labels = np.loadtxt(get(enigma + f"parcellations/{name}_conte69.csv"))
    values = np.concatenate(yab.project_vol2surf(nii))
    return {r: np.nanmean(values[labels == i + 1]) for i, r in enumerate(yab.get_atlas_regions(atlas, 'cortical'))}


def regions(maps, atlas):
    """the mean of a surface map in each region of the aparc or a Schaefer atlas."""
    labels = np.loadtxt(get(enigma + f"parcellations/{atlas.replace('schaefer', 'schaefer_')}_conte69.csv"))
    values = np.concatenate([m['Data'] for m in maps])
    return {r: np.nanmean(values[labels == i + 1]) for i, r in enumerate(yab.get_atlas_regions(atlas, 'cortical'))}


def tian(nii, scale):
    """the mean of a volume in each region of the Tian subcortex atlas (scale 1 to 4)."""
    url = f'https://github.com/yetianmed/subcortex/raw/master/Group-Parcellation/3T/Subcortex-Only/Tian_Subcortex_S{scale}_3T'
    atlas = nib.load(get(url + '_1mm.nii.gz', f'tian_s{scale}.nii.gz'))
    names = open(get(url + '_label.txt', f'tian_s{scale}.txt')).read().split()
    image = nib.load(nii)
    values = np.nan_to_num(image.get_fdata())
    labels = np.asarray(atlas.dataobj).astype(int)
    inside = np.argwhere(labels > 0)
    ijk = np.round(nib.affines.apply_affine(np.linalg.inv(image.affine), nib.affines.apply_affine(atlas.affine, inside))).astype(int)
    sampled = values[tuple(ijk.T)]
    return {n: sampled[labels[tuple(inside.T)] == i + 1].mean() for i, n in enumerate(names)}


def effects(name):
    """Cohen's d for each region from an ENIGMA meta-analysis."""
    return pd.read_csv(enigma + f'summary_statistics/{name}.csv').set_index('Structure')['d_icv']


aseg = {'thal': 'Thalamus', 'caud': 'Caudate', 'put': 'Putamen', 'pal': 'Pallidum',
        'hippo': 'Hippocampus', 'amyg': 'Amygdala', 'accumb': 'Accumbens-area'}


def to_aseg(names):
    """ENIGMA's subcortical names (Lthal, Rhippo, ...) as aseg names."""
    return [('Left-' if n[0] == 'L' else 'Right-') + aseg.get(n[1:], n[1:]) for n in names]


def subcortical(name):
    """Cohen's d for the subcortical volumes, with aseg names (ventricles left out)."""
    s = effects(name)
    s = s[[n[1:] in aseg for n in s.index]]
    return s.set_axis(to_aseg(s.index))


def connectivity(kind, suffix):
    """an HCP connectivity matrix from the ENIGMA Toolbox, with region names."""
    m = pd.read_csv(enigma + f'matrices/hcp_connectivity/{kind}Matrix_{suffix}.csv', header=None)
    m.index = m.columns = list(pd.read_csv(enigma + f'matrices/hcp_connectivity/{kind}Labels_{suffix}.csv').columns)
    return m


def camera(x, y, z, side='both'):
    """a view of your own: where the camera looks from, and which hemisphere it shows."""
    return {'view': {'pos': (x, y, z), 'up': (0, 0, 1), 'side': side}}


def spin(plotter, path, frames=36):
    """turn the camera around the brain and save the turn as an animated picture."""
    images = []
    for _ in range(frames):
        plotter.camera.Azimuth(360 / frames)
        plotter.render()
        images.append(Image.fromarray(plotter.screenshot(return_img=True)))
    images[0].save(path, save_all=True, append_images=images[1:], duration=90, loop=0)


def limits(values, lo=2, hi=98):
    """colour limits from percentiles, for maps with long tails."""
    if isinstance(values, tuple):  # the two hemispheres from load_vertexwise_mesh
        values = np.concatenate([m['Data'] for m in values])
    elif isinstance(values, dict):
        values = list(values.values())
    return list(np.nanpercentile(np.asarray(values, float), [lo, hi]))


def above(path, q):
    """the value at the q-th percentile of a volume's non-zero voxels: start the colours there, below the
    threshold, so that the faintest shell is not black."""
    v = np.abs(np.nan_to_num(nib.load(path).get_fdata()))
    return np.percentile(v[v != 0], q)


def movie(draw, steps, path, ms=200, titles=None):
    """draw each step into its own figure and save the steps as an animated picture."""
    images = []
    for i, step in enumerate(steps):
        fig, ax = plt.subplots(figsize=(4, 3.2))
        draw(step, ax)
        if titles:
            ax.set_title(titles[i], fontsize=9)
        fig.canvas.draw()
        images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert('RGB'))
        plt.close(fig)
    images[0].save(path, save_all=True, append_images=images[1:], duration=ms, loop=0)


rng = np.random.default_rng(7)
gray = (0.85, 0.85, 0.85)

# maps on the cortex (neuromaps, Markello et al. 2022)
gradient1 = neuromaps('60c22687f3ce9401fa24dc77', '60c2267df3ce94020124c6f6', 'gradient1')        # Margulies 2016
gradient2 = neuromaps('60c226f918f70b020ba7caac', '60c226ee18f70b020aa7a77e', 'gradient2')
gradient3 = neuromaps('60c226b5da0ff201fd393ea0', '60c226bf18f70b020ba7c982', 'gradient3')
myelin = neuromaps('6130fe1c4e5ee50219291a2a', '6130fe29af610c0216dfdd20', 'myelin')                   # HCP S1200
thickness = neuromaps('6130fe34af610c0217dfe61a', '6130fe40ab8bca0225edc458', 'thickness', 'pial')    # HCP S1200
sa_axis = neuromaps('61e06d4ac99ebd0254018176', '61e06d3c466d150209d58122', 'saaxis')               # Sydnor 2021
sa_regions = regions(sa_axis, 'schaefer200')
expansion = neuromaps('61e7053c53349e06925fa79c', '61e7054a95a0300698ed257c', 'evoexp')            # Xu 2020

# volumes in MNI space, projected to the cortex
synapses = on_surface(get(osf + '61eb3ce41331690140992d82', 'ucbj.nii.gz'))                      # SV2A PET, Finnema 2018
blood_flow = on_surface(get(osf + '6131007a4e5ee50219292291', 'meancbf.nii.gz'))                 # ASL, Satterthwaite 2014
glucose = on_surface(get(osf + '664e17ac65e1de09e2893cdd', 'cmrglc.nii.gz'))                     # FDG PET, Castrillon 2023
cognition = on_surface(get(osf + '60c22953f3ce9401fa24e651', 'cogpc1.nii.gz'))                   # Neurosynth, first component
language = on_surface(get(hcp + 'LANGUAGE_STORY-MATH_zstat1.nii.gz'), z=4)
for m in language:
    m['Data'][m['Data'] < 0] = np.nan  # story > math only
working_memory = on_surface(get(hcp + 'WM_2BK-0BK_zstat1.nii.gz'), z=5)
theory_of_mind = on_surface(get(hcp + 'SOCIAL_TOM-RANDOM_zstat1.nii.gz'), z=5)
reasoning = on_surface(get(hcp + 'RELATIONAL_REL-MATCH.nii_tstat1.nii.gz'), z=4)

# the motor homunculus: which body part moves each vertex most (HCP motor task)
parts = ['T', 'LH', 'RH', 'LF', 'RF']
z = np.array([np.concatenate(yab.project_vol2surf(get(hcp + f'MOTOR_{p}-AVG_zstat1.nii.gz'))) for p in parts])
z = np.nan_to_num(z, nan=-99)
top, second = np.sort(z, 0)[-1], np.sort(z, 0)[-2]
winner = np.where((top > 12) & (top - second > 2), np.argmax(z, 0) + 1, 0)
homunculus = yab.load_vertexwise_mesh(*mesh(), winner[:32492], winner[32492:])
body = ['white', '#e6550d', '#3182bd', '#9ecae1', '#31a354', '#a1d99b']  # tongue, hands, feet

# PET receptor densities (Hansen et al. 2022): volumes, and averages in regions
d2 = get(pet + 'D2_flb457_hc55_sandiego.nii.gz')
mu = get(pet + 'MU_carfentanil_hc204_kantonen.nii')
fdopa = get(pet + 'FDOPA_fluorodopa_hc12_gomez.nii')
ht1a = parcellate(get(pet + '5HT1a_way_hc36_savli.nii'), 'schaefer200')
ht2a = parcellate(get(pet + '5HT2a_cimbi_hc29_beliveau.nii'), 'schaefer400')
mglur5 = parcellate(get(pet + 'mGluR5_abp_hc73_smart.nii'), 'schaefer400')
vacht = parcellate(get(pet + 'VAChT_feobv_hc18_aghourian_sum.nii'), 'schaefer1000')
m1 = parcellate(get(pet + 'M1_lsn_hc24_naganawa.nii.gz'), 'schaefer300')
cb1 = parcellate(get(pet + 'CB1_omar_hc77_normandin.nii.gz'), 'schaefer100')
h3 = parcellate(get(pet + 'H3_cban_hc8_gallezot.nii.gz'), 'aparc')
flumazenil = parcellate(get(pet + 'GABAa-bz_flumazenil_hc16_norgaard.nii'), 'glasser')
kor = parcellate(get(osf + '6566590ea7a4834be871422b', 'ly2795050.nii.gz'), 'schaefer400')       # kappa opioid, Vijay 2018
default_network = np.array(['Default' in r for r in yab.get_atlas_regions('schaefer400', 'cortical')])
tspo = on_surface(get(osf + '66902031b12638024c361fcf', 'pbr28.nii.gz'))                          # TSPO, Lois 2018
hdac = on_surface(get(osf + '6690203a97fcbf0267852295', 'martinostat.nii.gz'))                    # HDAC, Wey 2016
alpha5 = get(osf + '66902824f36f7f028fbf4a88', 'ro154513.nii.gz')                                 # GABA-A a5, Lukow 2022
d1 = tian(get(pet + 'D1_SCH23390_hc13_kaller.nii'), 3)
ht4 = tian(get(osf + '6196cb10bbe37803b559fe58', 'sb207145.nii.gz'), 1)                           # 5-HT4, Beliveau 2017
htt = tian(get(pet + '5HTT_dasb_hc100_beliveau.nii'), 2)

# effect sizes from ENIGMA meta-analyses
schizophrenia = effects('scz_case-controls_CortThick')
bipolar = effects('bd_case-controls_CortThick_adult')
epilepsy = effects('tlemtsl_case-controls_CortThick')
parkinsons = effects('parkinsons_case-controls_CortThick_PDvsCN')
adhd_area = effects('adhdpediatric_case-controls_CortSurf')
anorexia = effects('anorexia_case-controls_CortThick')
ageing = effects('lifespan_CortThick_age_vs_thickness_all60-90years')
asymmetry = effects('Asymm_population-level_asymmetry_CortThick').filter(like='L_', axis=0)  # left regions only
deletion_area = effects('22q_case-controls_CortSurf')
psychosis = effects('eop_case-controls_CortThick')
depression_area = effects('mddadolescent_case-controls_CortSurf_recurrent')
deletion_thickness = effects('22q_case-controls_CortThick')
scz_volume = subcortical('scz_case-controls_SubVol')
mdd_volume = subcortical('mdd_case-controls_SubVol')
tle_volume = subcortical('tlemtsl_case-controls_SubVol')
asd_volume = subcortical('asd_meta-analysis_case-controls_SubVol')
pd_volume = subcortical('parkinsons_case-controls_Subvol_PDvsCN')

# connectivity (HCP, from the ENIGMA Toolbox)
sc400 = connectivity('struc', 'ctx_schaefer_400')
sc300 = connectivity('struc', 'ctx_schaefer_300')
sc200 = connectivity('struc', 'ctx_schaefer_200')
sc_glasser = connectivity('struc', 'ctx_glasser_360')
sc_aparc = connectivity('struc', 'ctx')
fc100 = connectivity('func', 'ctx_schaefer_100')
fc200 = connectivity('func', 'ctx_schaefer_200')
fc_sub = connectivity('func', 'with_sctx').iloc[-14:, -14:]  # the 14 subcortical regions
fc_sub.index = fc_sub.columns = to_aseg(fc_sub.index)
hubs = sc_glasser.sum(1)

# the seven Yeo networks
networks = ['Vis', 'SomMot', 'DorsAttn', 'SalVentAttn', 'Limbic', 'Cont', 'Default']
yeo = ListedColormap(np.array([(120, 18, 134), (70, 130, 180), (0, 118, 14), (196, 58, 250),
                               (220, 248, 164), (230, 148, 34), (205, 62, 78)]) / 255)
network_of = lambda regions: np.array([networks.index(r.split('_')[2]) for r in regions])

# white matter: FA along the tracts (JHU-ICBM template)
fa_map = get('https://neurovault.org/media/images/264/JHU-ICBM-FA-2mm.nii.gz')
fa = yab.project_vol2tract_atlas(fa_map, atlas='xtract_medium')

# a simulated lesion, a 14 mm sphere in the left corona radiata, and the tracts that pass through it
img = nib.load(fa_map)
xyz = nib.affines.apply_affine(img.affine, np.indices(img.shape).reshape(3, -1).T)
inside = np.linalg.norm(xyz - (-26, -14, 20), axis=1) < 14
nib.save(nib.Nifti1Image(inside.reshape(img.shape).astype('float32'), img.affine), 'lesion.nii.gz')
through = {t: np.mean(v > 0.5) for t, v in yab.project_vol2tract_atlas('lesion.nii.gz', atlas='xtract_small').items()}
disconnected = {t: (100 * f if f > 0.01 else np.nan) for t, f in through.items()}

# subcortical volumes in six more disorders, for the animation
disorders = {label: subcortical(name) for name, label in [
    ('bd_case-controls_SubVol_typeI', 'bipolar disorder'), ('adhdallages_case-controls_SubVol', 'ADHD'),
    ('ocdadult_case-controls_SubVol', 'OCD'), ('22q_case-controls_SubVol', '22q11.2 deletion'),
    ('anorexia_case-controls_SubVol', 'anorexia nervosa'), ('gge_case-controls_SubVol', 'generalised epilepsy')]}

# six clusters of the cortex by its place on the first three gradients
position = np.stack([np.concatenate([m['Data'] for m in g]) for g in (gradient1, gradient2, gradient3)], 1)
valid = np.all(np.isfinite(position), 1) & np.any(position != 0, 1)
cluster = np.zeros(len(position), int)
cluster[valid] = kmeans2(position[valid], 6, seed=0, minit='++')[1] + 1
clusters = yab.load_vertexwise_mesh(*mesh(), cluster[:32492], cluster[32492:])

# a simulated wave that travels along the principal gradient, from sensory to association cortex
g1 = np.concatenate([m['Data'] for m in gradient1])
g1 = (g1 - np.nanmin(g1)) / (np.nanmax(g1) - np.nanmin(g1))


def wave(t):
    """the wave at time t (0 to 1 is one period)."""
    w = np.sin(2 * np.pi * (g1 - t))
    return yab.load_vertexwise_mesh(*mesh(), w[:32492], w[32492:])


# simulated results, for atlases without public data
thalamus = {r: (d if abs(d) > 0.9 else np.nan) for r, d in
            zip(yab.get_atlas_regions('musus100_tha', 'subcortical'), rng.normal(0, 1, 64))}
difference = fc200 * rng.normal(0, 1, fc200.shape)  # a group difference in connectivity
difference = (difference + difference.T) / 2
tract_t = {t: (v if abs(v) > 1.6 else np.nan) for t, v in
           zip(yab.get_atlas_regions('bundleseg_small', 'tracts'), rng.normal(0, 2, 60))}
'''

TUBES = "tract_kwargs={'render_lines_as_tubes': True, 'line_width': 2.0}"
WIDE = (6.4, 2.6)   # two grid cells
LABEL = (3.0, 2.4)  # smaller figure, bigger labels

# id, caption, call, options (size, wide, anim)
PANELS = [
    # cortex
    ('c01', 'principal gradient of connectivity, toon style',
     "yab.plot_vertexwise(*gradient1, cmap='Spectral_r', style='toon', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c02', 'T1w/T2w myelin',
     "yab.plot_vertexwise(*myelin, cmap='magma', vminmax=[1.12, 1.6], views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c03', 'the language network (story > math, z above 4), toon style',
     "yab.plot_vertexwise(*language, cmap='YlOrRd', vminmax=[0, 16], style='toon', views=['left_lateral', 'right_lateral'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c04', 'cortical thickness on the pial surface, sculpted style',
     "yab.plot_vertexwise(*thickness, cmap='Spectral_r', vminmax=limits(thickness), style='sculpted', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c05', 'second gradient of connectivity, custom view',
     "yab.plot_vertexwise(*gradient2, cmap='BrBG_r', views=camera(-1, -0.8, 0.5, 'L'), cbar=False, ax=ax)", {}),
    ('c06', 'cortical expansion from macaque to human, matte style',
     "yab.plot_vertexwise(*expansion, cmap='YlOrRd', vminmax=[2, 40], style='matte', views=['superior'], cbar=False, ax=ax)", {}),
    ('c44', 'kappa opioid receptor density (PET), Schaefer 400, default network outlined',
     "yab.plot_cortical(kor, atlas='schaefer400', cmap='BuPu', vminmax=limits(kor), contours=default_network, views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c07', 'third gradient of connectivity, toon style',
     "yab.plot_vertexwise(*gradient3, cmap='PuOr', style='toon', views=['left_medial'], cbar=False, ax=ax)", {}),
    ('c08', 'synaptic density (SV2A PET), inferior and superior views',
     "yab.plot_vertexwise(*synapses, cmap='BuPu', vminmax=limits(synapses), views=['inferior', 'superior'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c41', 'sensorimotor-association axis, toon style, left lateral and medial views',
     "yab.plot_vertexwise(*sa_axis, cmap='RdYlBu_r', style='toon', views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c09', 'cerebral blood flow (ASL), flat style',
     "yab.plot_vertexwise(*blood_flow, cmap='Reds', vminmax=[45, 85], style='flat', views=['posterior'], cbar=False, ax=ax)", {}),
    ('c10', 'glucose metabolism (FDG PET), soft style',
     "yab.plot_vertexwise(*glucose, cmap='inferno', style='soft', views=['right_medial'], cbar=False, ax=ax)", {}),
    ('c45', 'translocator protein TSPO (PBR28 PET), flat style',
     "yab.plot_vertexwise(*tspo, cmap='OrRd', vminmax=limits(tspo), style='flat', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c11', 'Neurosynth cognitive axis (first component), anterior view',
     "yab.plot_vertexwise(*cognition, cmap='RdBu_r', vminmax=[-0.005, 0.005], views=['anterior'], cbar=False, ax=ax)", {}),
    ('c12', 'working memory task (2-back − 0-back, z beyond ±5), toon style',
     "yab.plot_vertexwise(*working_memory, cmap='RdBu_r', vminmax=[-15, 15], style='toon', views=['superior'], cbar=False, ax=ax)", {}),
    ('c13', 'theory of mind task (mental − random, z beyond ±5), soft style',
     "yab.plot_vertexwise(*theory_of_mind, cmap='PiYG_r', vminmax=[-12, 12], style='soft', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c46', 'histone deacetylase density (martinostat PET), sculpted style, superior view',
     "yab.plot_vertexwise(*hdac, cmap='YlGn', vminmax=limits(hdac), style='sculpted', views=['superior'], cbar=False, ax=ax)", {}),
    ('c14', 'motor homunculus from the HCP motor task: tongue, hands, feet',
     "yab.plot_vertexwise(*homunculus, lut=body, style='toon', views=['superior'], cbar=False, ax=ax)", {}),
    ('c16', 'relational reasoning task (relational − match, t beyond ±4), matte style',
     "yab.plot_vertexwise(*reasoning, cmap='PuOr_r', vminmax=[-12, 12], nan_color=gray, style='matte', views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c17', 'a wave along the principal gradient, simulated',
     "movie(lambda t, ax: yab.plot_vertexwise(*wave(t), cmap='RdBu_r', vminmax=[-1, 1], style='toon', views=['left_lateral'], cbar=False, ax=ax), np.linspace(0, 1, 24, endpoint=False), 'wave.webp', ms=90)",
     {'anim': True}),
    ('c47', 'six clusters of the cortex by its first three gradients, one colour each, toon style',
     "yab.plot_vertexwise(*clusters, lut=['white', '#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f'], style='toon', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c20', 'cortical thickness, schizophrenia vs controls (ENIGMA)',
     "yab.plot_cortical(schizophrenia, atlas='aparc', cmap='YlGnBu_r', vminmax=[-0.5, -0.1], views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c21', 'cortical thickness, adults with bipolar disorder vs controls, toon style',
     "yab.plot_cortical(bipolar, atlas='aparc', cmap='RdBu_r', vminmax=[-0.3, 0.3], style='toon', views=['left_medial'], cbar=False, ax=ax)", {}),
    ('c22', 'cortical thickness, left temporal lobe epilepsy vs controls, matte style',
     "yab.plot_cortical(epilepsy, atlas='aparc', cmap='RdYlBu_r', vminmax=[-0.5, 0.5], style='matte', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c48', 'cortical thickness, early-onset psychosis vs controls, toon style, superior view',
     "yab.plot_cortical(psychosis, atlas='aparc', cmap='RdBu_r', vminmax=[-0.35, 0.35], style='toon', views=['superior'], cbar=False, ax=ax)", {}),
    ('c23', "cortical thickness, Parkinson's disease vs controls, soft style",
     "yab.plot_cortical(parkinsons, atlas='aparc', cmap='RdBu_r', vminmax=[-0.2, 0.2], style='soft', views=['superior'], cbar=False, ax=ax)", {}),
    ('c43', 'surface area, 22q11.2 deletion vs controls',
     "yab.plot_cortical(deletion_area, atlas='aparc', cmap='PuOr', vminmax=[-1, 1], views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c24', 'surface area, childhood ADHD vs controls, flat style',
     "yab.plot_cortical(adhd_area, atlas='aparc', cmap='PRGn', vminmax=[-0.2, 0.2], style='flat', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c51', 'cortical thickness, 22q11.2 deletion vs controls, left lateral and medial views',
     "yab.plot_cortical(deletion_thickness, atlas='aparc', cmap='RdBu_r', vminmax=[-0.8, 0.8], views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c25', 'cortical thinning with age, 60–90 years, sculpted style',
     "yab.plot_cortical(ageing, atlas='aparc', cmap='Blues_r', style='sculpted', views=['anterior'], cbar=False, ax=ax)", {}),
    ('c49', 'surface area, adolescents with recurrent depression vs controls, matte style',
     "yab.plot_cortical(depression_area, atlas='aparc', cmap='YlOrRd_r', vminmax=[-0.55, -0.1], style='matte', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c26', 'cortical thickness asymmetry, one value per left–right pair',
     "yab.plot_cortical(asymmetry, atlas='aparc', cmap='PuOr', vminmax=[-0.6, 0.6], nan_color=gray, style='toon', views=['superior'], cbar=False, ax=ax)", {}),
    ('c27', 'cortical thickness, anorexia nervosa vs controls, strongest regions named',
     "yab.plot_cortical(anorexia, atlas='aparc', cmap='YlGnBu_r', vminmax=[-0.9, -0.2], labels={r: r[2:] for r in anorexia.abs().nlargest(12).index if r[0] == 'L'}, label_kwargs={'fontsize': 8}, views=['left_lateral'], cbar=False, ax=ax)",
     {'wide': True, 'size': (4.4, 1.9)}),
    ('c28', 'serotonin 5-HT1A receptor density (PET), Schaefer 200, toon style',
     "yab.plot_cortical(ht1a, atlas='schaefer200', cmap='viridis', vminmax=limits(ht1a), style='toon', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c29', 'mGluR5 receptor density (PET), Schaefer 400',
     "yab.plot_cortical(mglur5, atlas='schaefer400', cmap='YlGnBu', vminmax=limits(mglur5, 5, 99), views=['superior'], cbar=False, ax=ax)", {}),
    ('c30', 'acetylcholine transporter density (PET), Schaefer 1000',
     "yab.plot_cortical(vacht, atlas='schaefer1000', cmap='YlOrBr', vminmax=limits(vacht, 10, 99), views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c42', 'serotonin 5-HT2A receptor density (PET), Schaefer 400, toon style, with cerebellum and brainstem',
     "yab.plot_cortical(ht2a, atlas='schaefer400', cmap='magma', vminmax=limits(ht2a), bmesh='midthickness_cb', style='toon', views=['left_lateral', 'left_medial'], layout=(1, 2), cbar=False, ax=ax)",
     {'wide': True}),
    ('c31', 'muscarinic M1 receptor density (PET), Schaefer 300, soft style',
     "yab.plot_cortical(m1, atlas='schaefer300', cmap='PuBu', vminmax=limits(m1), style='soft', views=['left_medial'], cbar=False, ax=ax)", {}),
    ('c50', 'GABA-A receptor density (flumazenil PET), Glasser 360, toon style',
     "yab.plot_cortical(flumazenil, atlas='glasser', cmap='YlOrRd', vminmax=limits(flumazenil), style='toon', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c32', 'cannabinoid CB1 receptor density (PET), Schaefer 100, flat style',
     "yab.plot_cortical(cb1, atlas='schaefer100', cmap='OrRd', style='flat', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('c33', 'histamine H3 receptor density (PET), aparc, sculpted style',
     "yab.plot_cortical(h3, atlas='aparc', cmap='PuRd', vminmax=limits(h3, 10, 90), style='sculpted', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c34', 'structural hubs (connection strength), Glasser 360, with outlines',
     "yab.plot_cortical(hubs, atlas='glasser', cmap='YlOrRd', vminmax=[hubs.quantile(0.05), hubs.quantile(0.95)], contours={'color': 'black', 'line_width': 0.3}, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('c35', 'Yeo networks, Schaefer 100 to 1000',
     "movie(lambda n, ax: yab.plot_cortical(network_of(yab.get_atlas_regions(f'schaefer{n}', 'cortical')), atlas=f'schaefer{n}', cmap=yeo, vminmax=[0, 6], contours={'color': 'white', 'line_width': 0.3}, views=['left_lateral'], cbar=False, ax=ax), [100, 200, 300, 400, 1000], 'yeo.webp', ms=1000, titles=['Schaefer 100', 'Schaefer 200', 'Schaefer 300', 'Schaefer 400', 'Schaefer 1000'])",
     {'anim': True}),
    ('c40', 'the sensorimotor-association axis in all six styles',
     "movie(lambda style, ax: yab.plot_cortical(sa_regions, atlas='schaefer200', cmap='RdYlBu_r', style=style, views=['left_lateral'], cbar=False, ax=ax), ['default', 'matte', 'sculpted', 'soft', 'flat', 'toon'], 'styles.webp', ms=1000, titles=['default', 'matte', 'sculpted', 'soft', 'flat', 'toon'])",
     {'anim': True}),
    ('c36', 'region names on the regions (aparc)',
     "yab.plot_cortical(atlas='aparc', labels={r: r[2:] for r in yab.get_atlas_regions('aparc', 'cortical') if r[0] == 'L'}, label_style='names', label_kwargs={'fontsize': 6}, views=['left_lateral'], cbar=False, ax=ax)",
     {'wide': True, 'size': (3.6, 2.2)}),
    ('c38', 'Destrieux atlas, inferior view',
     "yab.plot_cortical(atlas='destrieux', views=['inferior'], cbar=False, ax=ax)", {}),
    ('c39', 'Brainnetome atlas, flat style',
     "yab.plot_cortical(atlas='brainnetome', style='flat', views=['left_lateral'], cbar=False, ax=ax)", {}),
    # subcortex
    ('s01', 'subcortical volume, schizophrenia vs controls',
     "yab.plot_subcortical(scz_volume, atlas='aseg', cmap='RdBu_r', vminmax=[-0.5, 0.5], bmesh=None, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('s02', 'subcortical volume, depression vs controls, glass brain',
     "yab.plot_subcortical(mdd_volume, atlas='aseg', cmap='RdBu_r', vminmax=[-0.15, 0.15], bmesh_style='glass', views=['superior'], cbar=False, ax=ax)", {}),
    ('s03', "subcortical volume, Parkinson's disease vs controls, every structure named",
     "yab.plot_subcortical(pd_volume, atlas='aseg', cmap='RdBu_r', vminmax=[-0.3, 0.3], bmesh=None, labels=True, label_kwargs={'fontsize': 8}, views=['left_lateral'], cbar=False, ax=ax)",
     {'wide': True, 'size': (4.4, 1.9)}),
    ('s04', 'subcortical volume, left temporal lobe epilepsy vs controls, toon style',
     "yab.plot_subcortical(tle_volume, atlas='aseg', cmap='RdBu_r', vminmax=[-1.5, 1.5], style='toon', bmesh=None, views=['inferior'], cbar=False, ax=ax)", {}),
    ('s05', 'subcortical volume, autism vs controls, inside the brain, matte style',
     "yab.plot_subcortical(asd_volume, atlas='aseg', cmap='PuOr_r', vminmax=[-0.1, 0.1], style='matte', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('s16', 'dopamine D1 receptor density (PET), mean in each Tian region, toon style, superior view',
     "yab.plot_subcortical(d1, atlas='tian2020_s3', cmap='YlOrRd', vminmax=limits(d1), style='toon', bmesh=None, views=['superior'], cbar=False, ax=ax)", {}),
    ('s06', 'stimulation targets (STN, GPi) among the deep nuclei',
     "yab.plot_subcortical({'L-STN': 1, 'R-STN': 1, 'L-GPi': 0, 'R-GPi': 0}, atlas='musus100_dbn', cmap=ListedColormap(['#2b8cbe', '#e34a33']), nan_alpha=0.15, bmesh=None, zoom=1.3, views=camera(-1, 0.5, 0.3), cbar=False, ax=ax)", {}),
    ('s07', 'thalamic nuclei, simulated effects, toon style',
     "yab.plot_subcortical(thalamus, atlas='musus100_tha', cmap='RdBu_r', vminmax=[-2.5, 2.5], style='toon', bmesh=None, views=['superior'], cbar=False, ax=ax)", {}),
    ('s08', 'Tian subcortex, colours from a colormap, soft style',
     "yab.plot_subcortical(atlas='tian2020_s2', cmap='viridis', style='soft', bmesh=None, views=['superior'], cbar=False, ax=ax)", {}),
    ('s09', 'Brainnetome subcortex, one colour per pair',
     "yab.plot_subcortical(atlas='brainnetome_sc', shared_hemisphere_colors=True, style='toon', zoom=1.4, views=['anterior'], cbar=False, ax=ax)", {}),
    ('s10', 'MuSus subcortex, colours from a colormap, toon style',
     "yab.plot_subcortical(atlas='musus100', cmap='Spectral', style='toon', bmesh=None, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('s18', 'serotonin transporter density (5-HTT PET) per Tian region, anterior view',
     "yab.plot_subcortical(htt, atlas='tian2020_s2', cmap='magma_r', vminmax=limits(htt), views=['anterior'], cbar=False, ax=ax)", {}),
    ('s17', 'serotonin 5-HT4 receptor density (PET) per Tian region, in four context brains',
     "movie(lambda kw, ax: yab.plot_subcortical(ht4, atlas='tian2020_s1', cmap='viridis', vminmax=limits(ht4), views=['left_lateral'], cbar=False, ax=ax, **kw), [{}, {'bmesh_alpha': 0.4}, {'bmesh_style': 'glass'}, {'bmesh': 'midthickness_cb'}], 'context.webp', ms=1200, titles=['default', 'bmesh_alpha=0.4', \"bmesh_style='glass'\", \"bmesh='midthickness_cb'\"])",
     {'anim': True}),
    ('s11', 'cerebellar lobules under the cortex',
     "yab.plot_subcortical(atlas='diedrichsen2009', bmesh='midthickness_cb', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('s12', 'brainstem arousal nuclei, named',
     "yab.plot_subcortical(atlas='aan', bmesh=None, labels=True, label_kwargs={'fontsize': 6}, views=['anterior'], cbar=False, ax=ax)",
     {'size': LABEL}),
    ('s13', 'AAL3 deep regions and cerebellum, flat style, inferior view',
     "yab.plot_subcortical(atlas='aal3', style='flat', bmesh=None, views=['inferior'], cbar=False, ax=ax)", {}),
    ('s14', 'subcortical volume in six more disorders, each vs controls',
     "movie(lambda d, ax: yab.plot_subcortical(disorders[d], atlas='aseg', cmap='RdBu_r', vminmax=[-0.3, 0.3], style='toon', bmesh=None, views=['left_lateral'], cbar=False, ax=ax), list(disorders), 'disorders.webp', ms=1100, titles=[f'{d} vs controls' for d in disorders])",
     {'anim': True}),
    ('s15', 'CIT168 nuclei in all preset views',
     "movie(lambda v, ax: yab.plot_subcortical(atlas='cit168', cmap='cool', style='toon', bmesh=None, views=[v], cbar=False, ax=ax), ['left_lateral', 'anterior', 'right_lateral', 'posterior', 'superior', 'inferior'], 'views.webp', ms=1000, titles=['left_lateral', 'anterior', 'right_lateral', 'posterior', 'superior', 'inferior'])",
     {'anim': True}),
    # volumes
    ('v01', 'dopamine D2 receptor density (PET), straight from NIfTI',
     "yab.plot_voxelwise(d2, threshold='99%', cmap='magma', vminmax=[above(d2, 97), None], min_cluster_size=3000, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('v02', 'mu-opioid receptor density (PET), superior view',
     "yab.plot_voxelwise(mu, threshold='99.7%', cmap='inferno', vminmax=[above(mu, 99.2), None], min_cluster_size=1000, views=['superior'], cbar=False, ax=ax)", {}),
    ('v07', 'GABA-A α5 receptor density (PET), top 1% of voxels',
     "yab.plot_voxelwise(alpha5, threshold='99%', cmap='plasma', vminmax=[above(alpha5, 98.5), None], min_cluster_size=1000, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('v03', 'faces task (faces − shapes, z), clusters named by their peak',
     "yab.plot_voxelwise(get(hcp + 'EMOTION_FACES-SHAPES_zstat1.nii.gz'), threshold=12, cmap='RdBu_r', min_cluster_size=200, labels=True, label_kwargs={'fontsize': 7}, views=['inferior'], cbar=False, ax=ax)",
     {'wide': True, 'size': (4.4, 1.9)}),
    ('v04', 'white matter as a volume: the FA template above 0.45',
     "yab.plot_voxelwise(fa_map, threshold=0.45, cmap='YlGnBu', vminmax=[0.2, 0.75], min_cluster_size=2000, views=['superior'], cbar=False, ax=ax)", {}),
    ('v05', 'nicotinic α4β2 receptor density (PET), custom view',
     "yab.plot_voxelwise(get(osf + '619518edbbe378017159e8d2', 'flubatine.nii.gz'), threshold='99.8%', cmap='viridis', min_cluster_size=2000, zoom=1.5, views=camera(-1, 0.8, 0.6), cbar=False, ax=ax)", {}),
    ('v06', 'dopamine synthesis capacity (FDOPA PET), anterior view',
     "yab.plot_voxelwise(fdopa, threshold='99.5%', cmap='plasma', vminmax=[above(fdopa, 99), None], min_cluster_size=3000, zoom=1.4, views=['anterior'], cbar=False, ax=ax)", {}),
    # white matter
    ('w01', 'XTRACT tracts with custom tubes',
     f"yab.plot_tracts(atlas='xtract_small', {TUBES}, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('w02', 'HCP-1065 tracts, superior view',
     "yab.plot_tracts(atlas='hcp1065_small', views=['superior'], cbar=False, ax=ax)", {}),
    ('w04', 'FA along five tracts (JHU template)',
     f"yab.plot_tracts({{t: fa[t] for t in ('AF_L', 'CST_L', 'IFOF_L', 'ILF_L', 'UF_L')}}, atlas='xtract_medium', cmap='plasma', vminmax=[0.2, 0.6], nan_alpha=0.0, {TUBES}, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('w13', 'association tracts of the left hemisphere (XTRACT), glass brain',
     f"yab.plot_tracts({{t: i for i, t in enumerate(['AF_L', 'SLF1_L', 'SLF2_L', 'SLF3_L', 'IFOF_L', 'ILF_L', 'UF_L', 'MdLF_L'])}}, atlas='xtract_small', cmap='Dark2', nan_alpha=0.0, {TUBES}, bmesh_style='glass', views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('w05', 'cingulum and fornix, flat style',
     f"yab.plot_tracts({{t: i for i, t in enumerate(['Cing_Dorsal_L', 'Cing_PeriGen_L', 'Cing_Temp_L', 'Fornix_L'])}}, atlas='xtract_small', cmap='Set2', nan_alpha=0.0, style='flat', {TUBES}, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('w06', 'how much of each tract runs through a simulated lesion (%)',
     f"yab.plot_tracts(disconnected, atlas='xtract_small', cmap='autumn_r', nan_alpha=0.05, {TUBES}, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('w07', 'a t value per tract, simulated, superior view',
     f"yab.plot_tracts(tract_t, atlas='bundleseg_small', cmap='RdBu_r', vminmax=[-3.5, 3.5], nan_alpha=0.06, {TUBES}, views=['superior'], cbar=False, ax=ax)", {}),
    ('w14', 'the corticospinal tracts, with the other tracts faded',
     "yab.plot_tracts({'CST_L': 1, 'CST_R': 1}, atlas='xtract_medium', cmap=ListedColormap(['#d7301f']), nan_alpha=0.25, views=['anterior'], cbar=False, ax=ax)", {}),
    ('w08', 'XTRACT tracts, toon style',
     "yab.plot_tracts(atlas='xtract_small', style='toon', views=['anterior'], cbar=False, ax=ax)", {}),
    ('w09', 'tracts named in callouts',
     f"yab.plot_tracts({{t: i for i, t in enumerate(['AF_L', 'CST_L', 'IFOF_L', 'UF_L', 'OR_L'])}}, atlas='xtract_small', cmap='Set1', nan_alpha=0.0, labels=True, label_kwargs={{'fontsize': 8}}, {TUBES}, views=['left_lateral'], cbar=False, ax=ax)",
     {'size': (2.6, 2.0)}),
    ('w15', 'thalamic radiations of the right hemisphere: anterior, superior, posterior, toon style',
     f"yab.plot_tracts({{'TR_A_R': 0, 'TR_S_R': 1, 'TR_P_R': 2}}, atlas='hcp1065_small', cmap=ListedColormap(['#e41a1c', '#377eb8', '#4daf4a']), nan_alpha=0.0, style='toon', {TUBES}, views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('w10', 'the left arcuate fasciculus, matte style, custom view',
     "yab.plot_tracts({'AF_L': 1.0}, atlas='xtract_small', cmap=ListedColormap(['#d95f02']), nan_alpha=0.0, style='matte', tract_kwargs={'render_lines_as_tubes': True, 'line_width': 3.0}, views=camera(-1, 0.3, 0.3), cbar=False, ax=ax)", {}),
    ('w11', 'brainstem and cerebellar tracts, with the cerebellum',
     "yab.plot_tracts({t: i for i, t in enumerate(['CST_L', 'CST_R', 'MCP', 'SCP', 'ICP_L', 'ICP_R', 'ML_L', 'ML_R'])}, atlas='hcp1065_small', cmap='tab10', nan_alpha=0.0, bmesh='midthickness_cb', views=['posterior'], cbar=False, ax=ax)", {}),
    ('w12', 'BundleSeg tracts coloured by direction, turning',
     "spin(yab.plot_tracts(atlas='bundleseg_medium', orientation_coloring=True, views=camera(-1, 0, 0.25), display_type='object', cbar=False), 'tracts.webp')",
     {'anim': True, 'width': 380, 'quality': 52}),
    # connectomes
    ('k01', 'structural connectome (streamline counts), Schaefer 400, turning',
     "spin(yab.plot_connectome(sc400, atlas='schaefer400', edge_threshold='98%', edge_cmap='dense', views=camera(-1, 0, 0.3), display_type='object', cbar=False), 'connectome.webp')",
     {'anim': True, 'width': 400, 'quality': 50}),
    ('k02', 'functional connectome (correlation), nodes by network',
     "yab.plot_connectome(fc100, atlas='schaefer100', edge_threshold='96%', edge_color='#999999', edge_alpha=0.6, node_color=network_of(fc100.index), node_cmap=yeo, views=['left_lateral'], cbar=False, ax=ax)", {}),
    ('k03', 'structural connectome, Glasser 360, curved edges',
     "yab.plot_connectome(sc_glasser, atlas='glasser', edge_threshold='99.5%', edge_cmap='magma_r', edge_scaling=2.5, edge_curve=0.35, views=['posterior'], cbar=False, ax=ax)", {}),
    ('k09', 'structural connectome, aparc, nodes in their atlas colours, toon style',
     "yab.plot_connectome(sc_aparc, atlas='aparc', node_color='atlas', edge_threshold='85%', edge_cmap='bone_r', style='toon', views=['anterior'], cbar=False, ax=ax)", {}),
    ('k04', 'subcortical functional connectome, glass brain',
     "yab.plot_connectome(fc_sub, atlas='aseg', edge_threshold='60%', edge_cmap='Reds', node_cmap='Reds', bmesh_style='glass', zoom=1.5, views=['anterior'], cbar=False, ax=ax)", {}),
    ('k05', 'structural connectome, the strongest hubs named',
     "yab.plot_connectome(sc_aparc, atlas='aparc', edge_threshold='93%', edge_cmap='viridis', labels={r: r[2:] for r in sc_aparc.sum(1).nlargest(6).index}, label_kwargs={'fontsize': 8}, views=['superior'], cbar=False, ax=ax)",
     {'wide': True, 'size': (4.4, 1.9)}),
    ('k06', 'a connectivity difference, simulated: both signs, toon style',
     "yab.plot_connectome(difference, atlas='schaefer200', edge_threshold='99.3%', edge_cmap='RdBu_r', edge_vminmax=[-0.8, 0.8], node_size=0.6, style='toon', views=['right_lateral'], cbar=False, ax=ax)", {}),
    ('k07', 'structural connectome: edges appear as the threshold drops',
     "movie(lambda q, ax: yab.plot_connectome(sc300, atlas='schaefer300', edge_threshold=f'{q}%', edge_cmap='dense', edge_vminmax=limits(sc300.values, 97, 99.95), views=['left_lateral'], cbar=False, ax=ax), np.round(np.linspace(99.9, 97, 14), 2), 'threshold.webp', ms=180, titles=[f'strongest {100 - q:.1f}% of edges' for q in np.round(np.linspace(99.9, 97, 14), 2)])",
     {'anim': True}),
    ('k08', 'structural connectome, Schaefer 200, superior view',
     "yab.plot_connectome(sc200, atlas='schaefer200', edge_threshold='97%', edge_cmap='viridis', views=['superior'], cbar=False, ax=ax)", {}),
]


def box(im):
    return ImageOps.invert(im.convert('L').point(lambda v: 255 if v > 248 else v)).getbbox()


def trim(im, pad_frac=0.03):
    b = box(im)
    if not b:
        return im
    pad = round(pad_frac * max(im.size))
    return im.crop((max(b[0] - pad, 0), max(b[1] - pad, 0), min(b[2] + pad, im.width), min(b[3] + pad, im.height)))


def save(path, max_w):
    tmp = path + '.png'
    plt.gcf().savefig(tmp, dpi=400, bbox_inches='tight', facecolor='white')
    im = trim(Image.open(tmp).convert('RGB'))
    if im.width > max_w:
        im = im.resize((max_w, round(im.height * max_w / im.width)), Image.LANCZOS)
    im.save(path, quality=88, method=6)
    os.remove(tmp)
    plt.close('all')
    return im.size


def save_frames(images, out, width, ms, quality, pad):
    # one crop for all frames so the brain doesn't jump
    boxes = [b for b in map(box, images) if b]
    W, H = images[0].size
    crop = (max(min(b[0] for b in boxes) - pad, 0), max(min(b[1] for b in boxes) - pad, 0),
            min(max(b[2] for b in boxes) + pad, W), min(max(b[3] for b in boxes) + pad, H))
    images = [i.crop(crop) for i in images]
    images = [i.resize((width, round(i.height * width / i.width)), Image.LANCZOS) for i in images]
    images[0].save(out, save_all=True, append_images=images[1:], duration=ms, loop=0, quality=quality, method=6)
    return images[0].size


# spin and movie for the page, in place of DATA's: sharper and smaller files

def spin_for(out, width=440, quality=62):
    def spin(plotter, path, frames=30):
        plotter.window_size = [1000, 800]
        images = []
        for _ in range(frames):
            plotter.camera.Azimuth(360 / frames)
            plotter.render()
            images.append(Image.fromarray(plotter.screenshot(return_img=True)).convert('RGB'))
        plotter.close()
        return save_frames(images, out, width, 100, quality, pad=20)
    return spin


def movie_for(out):
    def movie(draw, steps, path, ms=200, titles=None):
        images = []
        for i, step in enumerate(steps):
            fig, ax = plt.subplots(figsize=(4, 3.2), dpi=220)
            draw(step, ax)
            if titles:
                ax.set_title(titles[i], fontsize=9)
            fig.canvas.draw()
            images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert('RGB'))
            plt.close(fig)
        return save_frames(images, out, 480, ms, 72, pad=16)
    return movie


def render(ids):
    for d in (OUT, HASHES, WORK):
        os.makedirs(d, exist_ok=True)
    os.chdir(WORK)
    ns = None
    for pid, cap, call, opt in PANELS:
        if ids and pid not in ids:
            continue
        out = os.path.join(OUT, pid + '.webp')
        size = opt.get('size', WIDE if opt.get('wide') else (4.0, 3.2))
        h = hashlib.sha256((DATA + call + str(size)).encode()).hexdigest()
        stamp = os.path.join(HASHES, pid)
        if os.path.exists(out) and os.path.exists(stamp) and open(stamp).read() == h:
            continue
        # load the data once, only when something needs drawing
        if ns is None:
            t = time.time()
            ns = {}
            exec(DATA, ns)
            print('data', round(time.time() - t, 1), 's', flush=True)
        t = time.time()
        try:
            if opt.get('anim'):
                spin = spin_for(out, opt.get('width', 440), opt.get('quality', 62))
                result = {}
                exec('result["size"] = ' + call, dict(ns, spin=spin, movie=movie_for(out), result=result))
                dims = result['size']
            else:
                fig, ax = plt.subplots(figsize=size)
                exec(call, dict(ns, ax=ax))
                dims = save(out, 1600 if opt.get('wide') else 1100)
            open(stamp, 'w').write(h)
            print(pid, round(time.time() - t, 1), 's', dims, os.path.getsize(out) // 1024, 'KiB', flush=True)
        except Exception as ex:
            plt.close('all')
            print(pid, 'FAILED', type(ex).__name__, str(ex)[:300], flush=True)


if __name__ == '__main__':
    render(sys.argv[1:])
