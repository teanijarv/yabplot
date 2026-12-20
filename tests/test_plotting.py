import pytest
import os
import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import yabplot as yab
import pyvista as pv
from yabplot.plotting import get_base_name

# tell PyVista to run in "off-screen" mode so it doesn't try to open a real window
pv.OFF_SCREEN = True

def test_version():
    """Check that the package has a version string."""
    assert yab.__version__ is not None

def test_none_returns_empty_dict():
    """Verify that passing None disables the background mesh."""
    result = yab.mesh.load_bmesh(None)
    assert result == {}

def test_dict_passthrough():
    """Verify that custom dictionary keys for hemispheres are properly sanitized."""
    mesh_l = pv.Sphere()
    mesh_r = pv.Cube()
    mesh_other = pv.Cone()
    d = {'left': mesh_l, 'RIGHT': mesh_r, 'other': mesh_other}
    result = yab.mesh.load_bmesh(d)
    expected = {'L': mesh_l, 'R': mesh_r, 'other': mesh_other}
    assert result == expected

def test_polydata_wrapped_in_both():
    """Verify that passing a single PyVista mesh safely wraps it."""
    mesh = pv.Sphere()
    result = yab.mesh.load_bmesh(mesh)
    assert 'both' in result
    assert result['both'] is mesh

def test_plotter_instantiation():
    """Smoke test: can we create a Plotter without crashing?"""
    plotter = pv.Plotter(off_screen=True)
    plotter.add_mesh(pv.Sphere())
    plotter.show()
    plotter.close()

def test_views():
    """Verify that a single view name and a dict of cameras work, and unknown names raise."""
    from yabplot.scene import get_view_configs
    assert list(get_view_configs('superior')) == ['superior']
    mine = get_view_configs({'oblique': {'pos': (-1, 1, 0.5), 'up': (0, 0, 1)}})
    assert mine['oblique']['side'] == 'both'
    with pytest.raises(ValueError, match="unknown views"):
        get_view_configs(['left_lateral', 'lateral_left'])

def test_shrink_screenshot():
    """Verify that the shrink averages each channel and keeps the white under transparent pixels."""
    from yabplot.scene import shrink_screenshot
    img = np.full((4, 4, 4), 255, np.uint8)
    img[..., 3] = 0
    img[:2, :2] = [200, 0, 0, 255]
    img[2:, 2:, 3] = [[255, 255], [0, 0]]
    out = shrink_screenshot(img, 2)
    assert out[0, 0].tolist() == [200, 0, 0, 255]
    assert out[0, 1].tolist() == [255, 255, 255, 0]
    assert out[1, 1].tolist() == [255, 255, 255, 128]

def test_plot_cortical():
    """Smoke test: verify that plot_cortical renders with standard atlas and a named nan_color."""
    yab.plot_cortical(atlas='aparc', nan_color='lightgray', display_type='matplotlib')

def test_plot_cortical_pandas():
    """Verify that plot_cortical takes a pandas Series like a dict."""
    import pandas as pd
    yab.plot_cortical(data=pd.Series({'L_precuneus': 1.0}), atlas='aparc', views=['left_lateral'])

def test_clear_cache_contacts():
    """Verify that clear_cache also empties the outline caches."""
    from yabplot.mesh import _CONTACT_CACHE
    from yabplot.scene import _CONTEXT_SHELLS
    yab.plot_subcortical(atlas='aseg', style='toon', views=['left_lateral'])
    assert len(_CONTACT_CACHE) > 0 and len(_CONTEXT_SHELLS) > 0
    yab.clear_cache()
    assert len(_CONTACT_CACHE) == 0 and len(_CONTEXT_SHELLS) == 0

def test_plot_cortical_contours():
    """Verify that contours are drawn for the selected regions and a wrong-sized mask is rejected."""
    regions = yab.get_atlas_regions('aparc', 'cortical')
    kwargs = dict(atlas='aparc', views=['left_lateral'], display_type='object')
    without = yab.plot_cortical(**kwargs)
    with_contours = yab.plot_cortical(contours=regions[:2], **kwargs)
    assert len(with_contours.renderers[0].actors) == len(without.renderers[0].actors) + 1
    without.close()
    with_contours.close()

    with pytest.raises(ValueError, match="mask length"):
        yab.plot_cortical(contours=np.array([True, False]), **kwargs)

@pytest.mark.parametrize("plot, atlas", [(yab.plot_cortical, 'aparc'), (yab.plot_subcortical, 'aseg')])
def test_outline(plot, atlas):
    """Verify that only the 2D-looking styles have an outline unless told otherwise."""
    def count_outlines(**kwargs):
        plotter = plot(atlas=atlas, views=['left_lateral'], display_type='object', **kwargs)
        n_outlines = sum(a.prop.culling == 'front' for a in plotter.renderers[0].actors.values())
        plotter.close()
        return n_outlines
    assert count_outlines(style='flat') > 0
    assert count_outlines(style='default') == 0
    assert count_outlines(style='flat', outline=False) == 0
    assert count_outlines(style='default', outline={'color': 'gray'}) > 0

def test_make_outline_mesh():
    """Verify that the outline is grown by the line width and the mesh itself is left as it was."""
    sphere = pv.Sphere(radius=30)
    outline = yab.mesh.make_outline_mesh(sphere, 2.0)
    assert np.allclose(np.linalg.norm(outline.points, axis=1), 32, atol=0.1)
    assert np.allclose(np.linalg.norm(sphere.points, axis=1), 30, atol=0.1)

@pytest.mark.parametrize("style, bmesh_style", [('flat', 'default'), ('toon', 'glass'), ('soft', 'glass')])
def test_styles_other_plots(synthetic_nifti, style, bmesh_style):
    """Smoke test: verify that the outlined and shader styles work for the other plot types."""
    kwargs = dict(style=style, bmesh_style=bmesh_style, views=['left_lateral', 'superior'])
    n = len(yab.get_atlas_regions('aparc', 'cortical'))
    matrix = np.random.rand(n, n)
    yab.plot_subcortical(atlas='aseg', **kwargs)
    yab.plot_tracts(atlas='xtract_tiny', **kwargs)
    yab.plot_connectome(matrix=matrix, atlas='aparc', edge_threshold=0.9, **kwargs)
    yab.plot_voxelwise(synthetic_nifti, threshold=5.0, blur_sigma=0, **kwargs)
    plt.close('all')

def test_voxelwise_outline_signed(tmp_path):
    """Verify that both the positive and the negative clusters have an outline."""
    data = np.zeros((20, 20, 20))
    data[4:8, 4:8, 4:8], data[12:16, 12:16, 12:16] = 10, -10
    path = str(tmp_path / "signed.nii.gz")
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)
    plotter = yab.plot_voxelwise(path, threshold=5.0, n_levels=1, blur_sigma=0, bmesh=None, style='flat',
                                 views=['superior'], display_type='object')
    # one outline and one shell for each
    assert len(plotter.renderers[0].actors) == 4
    plotter.close()

def test_context_outline():
    """Verify that the toon context outline is behind the data, its depth-only copy is unseen,
    and depth peeling still shows the back of the brain."""
    from yabplot.scene import add_context_to_view, get_shading_preset
    brain = pv.Sphere(radius=20, theta_resolution=80, phi_resolution=80)

    def render(data=False, peel=False, **kwargs):
        plotter = pv.Plotter(off_screen=True, window_size=(400, 400))
        plotter.set_background('white')
        if peel:
            plotter.enable_depth_peeling(10)
        add_context_to_view(plotter, {'both': brain}, 'both', 0.15, 'lightgray', style='toon',
                            **get_shading_preset('toon'), **kwargs)
        if data:
            # above the brain, behind the outline
            plotter.add_mesh(pv.Sphere(radius=4, center=(0, 20, -12)), color='red', lighting=False)
        plotter.camera_position = [(0, 0, 100), (0, 0, 0), (0, 1, 0)]
        plotter.camera.parallel_projection = True
        plotter.camera.parallel_scale = 22
        img = plotter.screenshot(return_img=True).astype(int)
        plotter.close()
        return img

    # 9.1 px per mm: top of the brain on row 18, the outline above it
    img = render()
    assert img[16, 200].max() < 160
    assert img[200, 200].min() > 225
    assert render(outline=False)[16, 200].min() == 255
    assert render(data=True)[16, 200].tolist() == [255, 0, 0]
    # the outline must not thin the fill
    assert abs(render(peel=True)[200, 200] - render(peel=True, outline=False)[200, 200]).max() <= 2

@pytest.mark.parametrize("name", yab.scene.SHADERS)
def test_shaders(name):
    """Verify that a shaded surface is visible (it vanishes if the shader fails) and not in a single color."""
    plotter = pv.Plotter(off_screen=True, window_size=(200, 200))
    yab.scene.add_shader(plotter.add_mesh(pv.Sphere(), color='red', smooth_shading=True), name)
    img = plotter.screenshot(return_img=True)
    plotter.close()
    assert len(np.unique(img.reshape(-1, 3), axis=0)) > 20

def test_plot_subcortical():
    """Smoke test: verify that plot_subcortical renders with standard atlas."""
    yab.plot_subcortical(atlas='aseg', display_type='matplotlib')

def test_plot_tracts():
    """Smoke test: verify that plot_tracts renders with standard atlas."""
    yab.plot_tracts(atlas='xtract_tiny', display_type='matplotlib')

def test_tracts_depth_peeling_all_views():
    """Verify that every view is depth peeled, not only the first."""
    plotter = yab.plot_tracts(atlas='xtract_tiny', views=['left_lateral', 'superior'], display_type='object')
    assert all(ren.GetUseDepthPeeling() for ren in plotter.renderers)
    plotter.close()

def test_plot_vertexwise():
    """Smoke test: verify that plot_vertexwise renders with custom meshes."""
    lh = pv.Sphere()
    rh = pv.Sphere()
    lh['Data'] = np.random.rand(lh.n_points)
    rh['Data'] = np.random.rand(rh.n_points)
    yab.plot_vertexwise(lh, rh, display_type='matplotlib')

def _label_colors(plotter, labels):
    """Return the RGB color each label value is drawn with in the first view."""
    actor = next(a for a in plotter.renderers[0].actors.values() if getattr(a, 'mapper', None) is not None)
    table = actor.mapper.GetLookupTable()
    colors = {}
    for label in labels:
        rgb = [0.0, 0.0, 0.0]
        table.GetColor(float(label), rgb)
        colors[label] = rgb
    plotter.close()
    return colors

@pytest.mark.parametrize("proc_vertices", ['sharp', None])
@pytest.mark.parametrize("dtype", [int, float])
def test_plot_vertexwise_lut(dtype, proc_vertices):
    """Verify that label i is colored with lut[i], also when the lut has unused entries."""
    lut = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (0, 1, 1)]
    lh = pv.Sphere()
    rh = pv.Sphere()
    # only labels 1-3 are present while the lut goes up to 5
    lh['Data'] = np.resize([1, 2, 3], lh.n_points).astype(dtype)
    rh['Data'] = np.resize([1, 2, 3], rh.n_points).astype(dtype)
    plotter = yab.plot_vertexwise(lh, rh, lut=lut, proc_vertices=proc_vertices,
                                  views=['left_lateral'], display_type='object')
    colors = _label_colors(plotter, [1, 2, 3])
    for label in [1, 2, 3]:
        assert np.allclose(colors[label], lut[label])

def test_plot_vertexwise_integer_data_stays_continuous():
    """Verify that integer data without a lut is still drawn with the colormap."""
    lh = pv.Sphere()
    rh = pv.Sphere()
    lh['Data'] = np.resize([0, 1], lh.n_points)
    rh['Data'] = np.resize([0, 1], rh.n_points)
    plotter = yab.plot_vertexwise(lh, rh, cmap='Reds', views=['left_lateral'], display_type='object')
    colors = _label_colors(plotter, [0, 1])
    assert np.allclose(colors[0], plt.get_cmap('Reds')(0.0)[:3], atol=0.01)
    assert np.allclose(colors[1], plt.get_cmap('Reds')(1.0)[:3], atol=0.01)

def test_plot_voxelwise(synthetic_nifti):
    """Smoke test: verify that plot_voxelwise renders with synthetic volume."""
    yab.plot_voxelwise(synthetic_nifti, threshold=5.0, blur_sigma=0, display_type='matplotlib')

def test_plot_connectome():
    """Smoke test: verify that plot_connectome renders both nodes-only and matrix modes."""
    yab.plot_connectome(atlas='aparc', display_type='matplotlib')
    # plotting with a dummy matrix
    regions = yab.get_atlas_regions('aparc', 'cortical')
    n = len(regions)
    matrix = np.random.rand(n, n)
    yab.plot_connectome(matrix=matrix, atlas='aparc', edge_threshold=0.5, display_type='matplotlib')

def test_connectome_subcortical_order():
    """Verify that an array in get_atlas_regions order plots the same as the labelled DataFrame."""
    regions = yab.get_atlas_regions('aseg', 'subcortical')
    matrix = np.random.default_rng(0).random((len(regions), len(regions)))
    images = [yab.plot_connectome(matrix=m, atlas='aseg', views=['superior'], display_type='object').screenshot()
              for m in (matrix, pd.DataFrame(matrix, index=regions, columns=regions))]
    assert np.array_equal(*images)

def test_connectome_category():
    """Verify that category picks the subcortical aal3, which is also a cortical atlas."""
    n = len(yab.get_atlas_regions('aal3', 'subcortical'))
    with pytest.raises(ValueError, match="category='subcortical'"):
        yab.plot_connectome(np.ones((n, n)), atlas='aal3', display_type='object')
    yab.plot_connectome(np.ones((n, n)), atlas='aal3', category='subcortical', views=['superior'],
                        display_type='object').close()

def test_custom_cortical_lut(tmp_path):
    """A FreeSurfer-style LUT ('#' comments, '0 Unknown') in a folder named like 'my_luts' with other .txt files."""
    import shutil
    from yabplot.data import _resolve_resource_path, _find_cortical_files
    csv, lut = _find_cortical_files(_resolve_resource_path('aparc', 'cortical'), strict_name='aparc')
    folder = tmp_path / 'my_luts' / 'atlas'
    folder.mkdir(parents=True)
    shutil.copy(csv, folder)
    (folder / 'aparc_LUT.txt').write_text('# No. Label Name: R G B A\n0 Unknown 0 0 0 0\n' + open(lut).read())
    (folder / 'notes.txt').write_text('my notes\n')
    regions = yab.get_atlas_regions(None, 'cortical', str(folder))
    assert regions == yab.get_atlas_regions('aparc', 'cortical')
    yab.plot_connectome(np.ones((len(regions), len(regions))), custom_atlas_path=str(folder),
                        views=['superior'], display_type='object').close()


def test_matplotlib_ax_compatibility():
    """Verify that plotting on a provided Matplotlib axis works correctly."""
    fig, ax = plt.subplots()
    ret_ax = yab.plot_cortical(atlas='aparc', ax=ax, display_type='matplotlib')
    assert ret_ax is ax
    # verify ax is usable
    ret_ax.set_title("Test Title")
    assert ret_ax.get_title() == "Test Title"
    plt.close(fig)

def test_cbar():
    """Verify that a hidden colorbar keeps its room, also without data, and that False leaves it out."""
    regions = yab.get_atlas_regions('aseg', 'subcortical')
    data = dict(zip(regions, np.linspace(0, 1, len(regions))))
    cases = [(data, True), (data, 'hidden'), (None, 'hidden'), (data, False)]
    fig, axes = plt.subplots(4, 1)
    for ax, (d, cbar) in zip(axes, cases):
        yab.plot_subcortical(data=d, atlas='aseg', views=['left_lateral'], ax=ax, cbar=cbar)
    fig.canvas.draw()
    widths = [ax.get_position().width for ax in axes]
    assert widths[0] == widths[1] == widths[2] < widths[3]
    assert sum(bool(a.child_axes) for a in fig.axes) == 1
    plt.close(fig)
    # pyvista modes: (rows, colorbars), the bottom row holds the colorbar
    for (d, cbar), expected in zip(cases, [(2, 1), (2, 0), (2, 0), (1, 0)]):
        p = yab.plot_subcortical(data=d, atlas='aseg', views=['left_lateral'], display_type='object', cbar=cbar)
        assert (p.shape[0], len(p.scalar_bars)) == expected
        p.close()
    with pytest.raises(ValueError, match='cbar'):
        yab.plot_subcortical(atlas='aseg', cbar='hide')

def test_export_path(tmp_path):
    """Verify that export_path correctly saves a file to disk."""
    out_file = tmp_path / "test_export.png"
    yab.plot_cortical(atlas='aparc', display_type='matplotlib', export_path=str(out_file))
    assert out_file.exists()
    assert out_file.stat().st_size > 0


# --- get_base_name unit tests ---

@pytest.mark.parametrize("name,expected", [
    # suffix patterns
    ("putamen_l", "putamen"),
    ("putamen_L", "putamen"),
    ("Putamen_r", "Putamen"),
    ("hippocampus-lh", "hippocampus"),
    ("hippocampus-rh", "hippocampus"),
    # prefix patterns
    ("l-thalamus", "thalamus"),
    ("r-thalamus", "thalamus"),
    ("L_Thalamus", "Thalamus"),
    ("R_Thalamus", "Thalamus"),
    # word prefix patterns
    ("left_caudate", "caudate"),
    ("right_caudate", "caudate"),
    ("left-amygdala", "amygdala"),
    ("right-amygdala", "amygdala"),
    # no hemisphere tag — returned as-is
    ("brainstem", "brainstem"),
    ("cerebellum", "cerebellum"),
])
def test_get_base_name(name, expected):
    assert get_base_name(name) == expected


# --- shared_hemisphere_colors behavioral tests ---

def _count_unique_region_colors(shared_hemisphere_colors):
    """Helper: run plot_subcortical and return the count of unique region colors."""
    from unittest.mock import patch

    captured = {}
    original_add_mesh = pv.Plotter.add_mesh

    def recording_add_mesh(self, mesh, **kwargs):
        color = kwargs.get('color')
        if color is not None:
            captured[id(mesh)] = color
        return original_add_mesh(self, mesh, **kwargs)

    with patch.object(pv.Plotter, 'add_mesh', recording_add_mesh):
        yab.plot_subcortical(
            atlas='aseg', display_type='matplotlib', shared_hemisphere_colors=shared_hemisphere_colors
        )

    return len(set(
        c if not isinstance(c, list) else tuple(c)
        for c in captured.values()
    ))


def test_subcortical_shared_hemisphere_colors_false_more_unique_than_true():
    """shared_hemisphere_colors=False (default) yields more unique colors than True."""
    unique_false = _count_unique_region_colors(shared_hemisphere_colors=False)
    unique_true = _count_unique_region_colors(shared_hemisphere_colors=True)
    assert unique_false > unique_true


def test_subcortical_shared_hemisphere_colors_smoke():
    """Smoke test: shared_hemisphere_colors=True renders without error."""
    yab.plot_subcortical(atlas='aseg', display_type='matplotlib', shared_hemisphere_colors=True)


def test_subcortical_atlas_color_seed_smoke():
    """Smoke test: a non-default atlas_color_seed renders without error."""
    yab.plot_subcortical(atlas='aseg', display_type='matplotlib', atlas_color_seed=7)


def _capture_region_colors(atlas_color_seed, cmap):
    """Helper: return the per-region colors add_mesh receives, in call order."""
    from unittest.mock import patch

    captured = []
    original_add_mesh = pv.Plotter.add_mesh

    def recording_add_mesh(self, mesh, **kwargs):
        color = kwargs.get('color')
        if color is not None:
            captured.append(tuple(color) if not isinstance(color, str) else color)
        return original_add_mesh(self, mesh, **kwargs)

    with patch.object(pv.Plotter, 'add_mesh', recording_add_mesh):
        yab.plot_subcortical(atlas='aseg', display_type='matplotlib',
                             cmap=cmap, atlas_color_seed=atlas_color_seed)
    return captured


def test_atlas_color_seed_changes_colormap_arrangement():
    """With a colormap, different seeds produce different region color arrangements."""
    a = _capture_region_colors(42, 'viridis')
    b = _capture_region_colors(7, 'viridis')
    assert a and b, "no region colors were captured"
    assert a != b, "different atlas_color_seed values should reshuffle colormap colors"


def test_subcortical_plot_regions_separately(tmp_path):
    """plot_regions_separately=True writes one PNG per region+view combination."""
    yab.plot_subcortical(
        atlas='aseg',
        display_type='matplotlib',
        plot_regions_separately=True,
        export_path=str(tmp_path),
    )
    png_files = list(tmp_path.glob("*.png"))
    assert len(png_files) > 0, "No PNG files were written"
    for f in png_files:
        assert f.stat().st_size > 0, f"{f.name} is empty"


def test_plot_regions_separately_border_width(tmp_path):
    """The documented outline key border_width also works when regions are plotted one by one."""
    yab.plot_subcortical(atlas='aseg', display_type='matplotlib', plot_regions_separately=True,
                         views=['superior'], outline={'border_width': 0.5}, export_path=str(tmp_path))
    assert list(tmp_path.glob("*.png"))


def test_subcortical_cmap_object_atlas_mode():
    """A Colormap object (not just a str) must work in atlas mode (data=None).

    The docstring advertises cmap as 'str or matplotlib.colors.Colormap'; passing
    an object previously left color_map undefined and raised NameError.
    """
    yab.plot_subcortical(atlas='aseg', display_type='matplotlib', cmap=plt.get_cmap('viridis'))


def test_plot_regions_separately_midline_no_collision(tmp_path):
    """Midline regions must not overwrite their own left/right views.

    view_face strips 'left_'/'right_', so for a midline region (rendered in every
    view) left_lateral and right_lateral would collapse to the same filename. The
    fix keeps the full view name for regions without a hemisphere tag.
    """
    atlas_dir = tmp_path / "atlas"
    atlas_dir.mkdir()
    # one midline region (no L/R token) and one lateralized region
    pv.Sphere(center=(0, 0, 0)).save(str(atlas_dir / "brainstem.vtk"))
    pv.Sphere(center=(-20, 0, 0)).save(str(atlas_dir / "Left-Putamen.vtk"))

    out = tmp_path / "out"
    yab.plot_subcortical(
        custom_atlas_path=str(atlas_dir),
        display_type='matplotlib',
        plot_regions_separately=True,
        export_path=str(out),
        views=['left_lateral', 'right_lateral'],
    )

    midline_files = sorted(f.name for f in out.glob("brainstem_*.png"))
    # rendered in both lateral views -> must be two distinct files, not one overwritten
    assert len(midline_files) == 2, f"midline region collided: {midline_files}"


def test_plot_regions_separately_displays_without_export(tmp_path, monkeypatch):
    """Without export_path, per-region mode displays and returns axes, writing no files."""
    import matplotlib.axes
    monkeypatch.chdir(tmp_path) 

    result = yab.plot_subcortical(
        atlas='aseg', display_type='matplotlib',
        plot_regions_separately=True, views=['superior'],
    )

    assert isinstance(result, list) and len(result) > 0
    assert all(isinstance(a, matplotlib.axes.Axes) for a in result)
    assert list(tmp_path.glob("*.png")) == [], "no files should be written without export_path"
    plt.close('all')

def test_mesh_cache_separates_custom_atlases(tmp_path):
    """Two custom atlases with the same region names must not share cached meshes."""
    from yabplot.plotting import _retrieve_static_mesh
    paths = []
    for i, mesh in enumerate([pv.Sphere(), pv.Cube()]):
        os.makedirs(tmp_path / f"a{i}")
        paths.append(str(tmp_path / f"a{i}" / "region.vtk"))
        mesh.save(paths[-1])
    a = _retrieve_static_mesh('subcortical', paths[0])
    b = _retrieve_static_mesh('subcortical', paths[1])
    assert a.n_points != b.n_points


@pytest.mark.parametrize("name, expected", [
    ("Left-Thalamus", (True, False)),
    ("Thal_IL_R", (False, True)),
    ("ctx-lh-bankssts", (True, False)),
    ("R-Pu.l", (False, True)),          # right lateral pulvinar, not both sides
    ("HIP-head-l-rh", (False, True)),
    ("Vermis_IX", (False, False)),
])
def test_get_side_tokens(name, expected):
    """Verify that a side word at the start or end of a name decides its hemisphere."""
    from yabplot.plotting import _get_side_tokens
    assert _get_side_tokens(name) == expected

@pytest.mark.parametrize("style", ['callouts', 'names', 'numbers'])
def test_labels(style):
    """Verify that labels name only the regions seen in the view, and that numbers follow the atlas order."""
    regions = yab.get_atlas_regions('aseg', 'subcortical')
    ax = yab.plot_subcortical(atlas='aseg', views=['left_lateral'], labels=True, label_style=style)
    if style == 'numbers':
        key = [t.get_text() for t in ax.child_axes[0].texts]
        numbers, names = key[0::2], key[1::2]
        assert numbers == [str(regions.index(n) + 1) for n in names]
    else:
        names = [t.get_text() for t in ax.texts]
    assert names and all(n.startswith('Left-') for n in names)
    plt.close('all')

def test_labels_list_and_errors():
    """Verify that a list labels only those regions, a hidden one is reported, and bad options are refused."""
    with pytest.warns(UserWarning, match='Right-Thalamus'):
        ax = yab.plot_subcortical(atlas='aseg', views=['left_lateral'], labels=['Left-Thalamus', 'Right-Thalamus'])
    assert [t.get_text() for t in ax.texts] == ['Left-Thalamus']
    with pytest.raises(ValueError, match='label_style'):
        yab.plot_subcortical(atlas='aseg', labels=True, label_style='bubbles')
    with pytest.raises(ValueError, match='label_kwargs'):
        yab.plot_subcortical(atlas='aseg', labels=True, label_kwargs={'size': 3})
    plt.close('all')

def test_labels_other_plots(synthetic_nifti):
    """Verify that the other plot types write their labels, and that names placed with a colorbar do not overlap."""
    def texts(ax):
        return sorted(t.get_text() for t in ax.texts)
    regions = yab.get_atlas_regions('aparc', 'cortical')
    ax = yab.plot_cortical(np.linspace(0, 1, len(regions)), atlas='aparc', views=['left_lateral'],
                           labels=True, label_style='names')
    assert len(texts(ax)) > 10 and all(n.startswith('L_') for n in texts(ax))
    ax.figure.canvas.draw()
    boxes = [t.get_window_extent() for t in ax.texts]
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    assert texts(yab.plot_tracts(atlas='xtract_tiny', views=['left_lateral'], labels=True))
    matrix = np.random.default_rng(0).random((len(regions), len(regions)))
    nodes = ['L_lateraloccipital', 'L_superiorfrontal', 'R_precentral']
    assert texts(yab.plot_connectome(matrix, atlas='aparc', views=['superior'], edge_threshold=0.99,
                                     node_size=3.0, labels=nodes, label_style='names')) == sorted(nodes)
    lh, rh = pv.Sphere(radius=50), pv.Sphere(radius=50)
    lh['Data'] = rh['Data'] = np.where(lh.points[:, 2] > 0, 1, 2)
    assert texts(yab.plot_vertexwise(lh, rh, lut='auto', views=['left_lateral'],
                                     labels={1: 'top', 2: 'bottom'})) == ['bottom', 'top']
    # the peak of a cluster of equal values is its middle
    assert texts(yab.plot_voxelwise(synthetic_nifti, threshold=5.0, blur_sigma=0, views=['superior'],
                                    labels=True)) == ['(10, 10, 10)']
    plt.close('all')

def test_labels_click():
    """Verify that a click on a region in the interactive window writes its name, and a click beside it clears it."""
    from yabplot.labels import start_labels, add_label_mesh, enable_click_names
    plotter = pv.Plotter(off_screen=True, window_size=(200, 200))
    labels = start_labels(True, ['a', 'b'])
    for name, x in [('a', -1.5), ('b', 1.5)]:
        sphere = pv.Sphere(center=(x, 0, 0))
        plotter.add_mesh(sphere)
        add_label_mesh(labels, plotter.renderer, sphere, region=name)
    plotter.view_xy()
    plotter.show(auto_close=False)
    enable_click_names(plotter, labels)
    plotter.iren.interactor.Enable()  # an off-screen window ignores events otherwise
    def shown():
        props = plotter.renderer.GetViewProps()
        return [props.GetItemAsObject(i).GetInput() for i in range(props.GetNumberOfItems())
                if props.GetItemAsObject(i).IsA('vtkTextActor')]
    plotter.iren._mouse_left_button_click(150, 100)
    assert shown() == ['b']
    plotter.iren._mouse_left_button_click(100, 190)
    assert shown() == []
    plotter.close()
