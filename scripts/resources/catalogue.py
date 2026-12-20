# what docs/resources.md lists
# papers = the "Cite" ones in yabplot-data's licenses/<category>/<name>.md

DESIKAN = ('Desikan et al., 2006', 'https://doi.org/10.1016/j.neuroimage.2006.01.021')
KLEIN = ('Klein & Tourville, 2012', 'https://doi.org/10.3389/fnins.2012.00171')
DESTRIEUX = ('Destrieux et al., 2010', 'https://doi.org/10.1016/j.neuroimage.2010.06.010')
GLASSER = ('Glasser et al., 2016', 'https://doi.org/10.1038/nature18933')
SCHAEFER = ('Schaefer et al., 2018', 'https://doi.org/10.1093/cercor/bhx179')
FAN = ('Fan et al., 2016', 'https://doi.org/10.1093/cercor/bhw157')
ROLLS = ('Rolls et al., 2020', 'https://doi.org/10.1016/j.neuroimage.2019.116189')
TZOURIO = ('Tzourio-Mazoyer et al., 2002', 'https://doi.org/10.1006/nimg.2001.0978')
FISCHL = ('Fischl et al., 2002', 'https://doi.org/10.1016/S0896-6273(02)00569-X')
TIAN = ('Tian et al., 2020', 'https://doi.org/10.1038/s41593-020-00711-6')
HE = ('He et al., 2023', 'https://doi.org/10.1007/s00429-022-02547-1')
PAULI = ('Pauli et al., 2018', 'https://doi.org/10.1038/sdata.2018.63')
DIEDRICHSEN = ('Diedrichsen et al., 2009', 'https://doi.org/10.1016/j.neuroimage.2009.01.045')
DIEDRICHSEN11 = ('Diedrichsen et al., 2011', 'https://doi.org/10.1016/j.neuroimage.2010.10.035')
EDLOW = ('Edlow et al., 2012', 'https://doi.org/10.1097/NEN.0b013e3182588293')
EDLOW23 = ('Edlow & Kinney, 2023', 'https://doi.org/10.5061/dryad.zw3r228d2')  # the v2.0 dataset, not in aan.md yet
WARRINGTON = ('Warrington et al., 2020', 'https://doi.org/10.1016/j.neuroimage.2020.116923')
LV = ('Lv et al., 2022', 'https://doi.org/10.1002/mrm.29496')
TOURNIER = ('Tournier et al., 2019', 'https://doi.org/10.1016/j.neuroimage.2019.116137')
YEH = ('Yeh, 2022', 'https://doi.org/10.1038/s41467-022-32595-4')
STONGE = ('St-Onge et al., 2023', 'https://arxiv.org/abs/2308.10958')
RHEAULT = ('Rheault, 2024', 'https://doi.org/10.5281/zenodo.12806268')
WASSERTHAL = ('Wasserthal et al., 2018', 'https://doi.org/10.1016/j.neuroimage.2018.07.070')
VANESSEN13 = ('Van Essen et al., 2013', 'https://doi.org/10.1016/j.neuroimage.2013.05.041')
GLASSER13 = ('Glasser et al., 2013', 'https://doi.org/10.1016/j.neuroimage.2013.04.127')
VANESSEN12 = ('Van Essen et al., 2012', 'https://doi.org/10.1093/cercor/bhr291')
# toolboxes the files come from
LARIVIERE = ('Larivière et al., 2021', 'https://doi.org/10.1038/s41592-021-01186-4')
VOSDEWAEL = ('Vos de Wael et al., 2020', 'https://doi.org/10.1038/s42003-020-0794-7')
MARKELLO = ('Markello et al., 2022', 'https://doi.org/10.1038/s41592-022-01625-w')

# section, title, {name: size}, description, papers, the name shown large
FAMILIES = [
    ('cortical', 'Desikan-Killiany', {'aparc': '70 regions'},
     "FreeSurfer's default parcellation, by gyri", [DESIKAN, LARIVIERE], 'aparc'),
    ('cortical', 'Desikan-Killiany-Tourville', {'dkt': '62 regions'},
     "FreeSurfer's aparc.DKTatlas: the aparc regions with redrawn borders, without bankssts, "
     "corpuscallosum, frontalpole and temporalpole", [KLEIN], 'dkt'),
    ('cortical', 'Destrieux', {'destrieux': '148 regions'},
     "FreeSurfer's aparc.a2009s, with gyri and sulci as separate regions", [DESTRIEUX], 'destrieux'),
    ('cortical', 'HCP multi-modal (Glasser)', {'glasser': '360 regions'},
     'from cortical architecture, function, connectivity and topography', [GLASSER], 'glasser'),
    ('cortical', 'Schaefer',
     {'schaefer100': '100 regions', 'schaefer200': '200 regions', 'schaefer300': '300 regions',
      'schaefer400': '400 regions', 'schaefer1000': '1000 regions'},
     'from resting-state fMRI; each name has its network of the 7 Yeo networks, as in `7Networks_LH_Vis_1`', [SCHAEFER, VOSDEWAEL],
     'schaefer100'),
    ('cortical', 'Brainnetome', {'brainnetome': '210 regions'},
     'from diffusion MRI connectivity', [FAN], 'brainnetome'),
    ('cortical', 'AAL3', {'aal3': '86 regions'},
     'the cortical regions of AAL3', [ROLLS, TZOURIO], 'aal3'),

    ('subcortical', 'FreeSurfer aseg', {'aseg': '14 regions'},
     'thalamus, caudate, putamen, pallidum, hippocampus, amygdala and accumbens', [FISCHL], 'aseg'),
    ('subcortical', 'Tian (Melbourne subcortex)',
     {'tian2020_s1': '16 regions', 'tian2020_s2': '32 regions', 'tian2020_s3': '50 regions',
      'tian2020_s4': '54 regions'},
     'from resting-state fMRI, in four scales; each scale splits the regions of the one before',
     [TIAN], 'tian2020_s3'),
    ('subcortical', 'MuSus-100',
     {'musus100': '84 regions', 'musus100_dbn': '20 deep brain nuclei', 'musus100_tha': '64 thalamic nuclei'},
     'deep brain nuclei and thalamic nuclei, together or apart', [HE], 'musus100'),
    ('subcortical', 'CIT168', {'cit168': '32 regions'},
     'with small nuclei such as the substantia nigra, red nucleus, subthalamic nucleus and hypothalamus',
     [PAULI], 'cit168'),
    ('subcortical', 'Brainnetome subcortex', {'brainnetome_sc': '36 regions'},
     'subregions of the amygdala, hippocampus, basal ganglia and thalamus', [FAN], 'brainnetome_sc'),
    ('subcortical', 'AAL3 subcortex', {'aal3': '80 regions', 'aal3_nocer': '54 regions'},
     'the hippocampus, amygdala, basal ganglia, thalamic nuclei, brainstem nuclei and cerebellum; '
     'aal3_nocer leaves out the 26 cerebellar regions', [ROLLS, TZOURIO], 'aal3'),

    ('cerebellum', 'Diedrichsen cerebellum', {'diedrichsen2009': '32 regions'},
     'the cerebellar lobules with the vermis, and the dentate and interposed nuclei',
     [DIEDRICHSEN, DIEDRICHSEN11], 'diedrichsen2009'),
    ('cerebellum', 'Harvard ascending arousal network', {'aan': '16 regions'},
     'brainstem nuclei of the ascending arousal network (version 2.0)', [EDLOW, EDLOW23], 'aan'),

    ('tracts', 'XTRACT',
     {'xtract_tiny': '100 streamlines per tract', 'xtract_small': '250 streamlines per tract',
      'xtract_medium': '500 streamlines per tract', 'xtract_large': '1000 streamlines per tract'},
     '42 tracts, tracked with the XTRACT protocols on a population-average template',
     [WARRINGTON, LV, TOURNIER], 'xtract_small'),
    ('tracts', 'HCP1065',
     {'hcp1065_tiny': "5% of each tract's streamlines", 'hcp1065_small': "10% of each tract's streamlines",
      'hcp1065_medium': "25% of each tract's streamlines"},
     '87 tracts from 1065 HCP subjects, with cerebellar tracts and cranial nerves', [YEH], 'hcp1065_small'),
    ('tracts', 'BundleSeg',
     {'bundleseg_tiny': 'up to 100 streamlines per tract', 'bundleseg_small': 'up to 250 streamlines per tract',
      'bundleseg_medium': 'up to 500 streamlines per tract', 'bundleseg_large': 'up to 1000 streamlines per tract'},
     "70 bundles with TractSeg's definitions; names like AF_left and CC_1",
     [STONGE, RHEAULT, WASSERTHAL], 'bundleseg_small'),
]

# section: (heading, category)
SECTIONS = {
    'cortical': ('cortex', 'cortical'),
    'subcortical': ('subcortex', 'subcortical'),
    'cerebellum': ('cerebellum and brainstem', 'subcortical'),
    'tracts': ('white matter tracts', 'tracts'),
}

MESHES = [
    ('midthickness', 'halfway through the cortex (the default)'),
    ('pial', 'the outer surface of the cortex'),
    ('white', 'the inner surface, where white matter starts'),
    ('swm', '1.5 mm under the white surface, in the superficial white matter'),
    ('inflated', 'smoothed, so the sulci show'),
    ('very_inflated', 'smoothed further, almost round'),
]
MESH_PAPERS = [VANESSEN13, GLASSER13]
CB_PAPERS = [FISCHL, DIEDRICHSEN]
LABEL_PAPERS = [VANESSEN12, MARKELLO]


def cite(papers):
    return ', '.join(f'[{t}]({u})' for t, u in papers)
