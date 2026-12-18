# the web app: what it is and why it is built this way

written 2026-12-15, after the first version. how to run it and which files it reads is in [../README.md](../README.md). open topics are in [next.md](next.md).

## the idea

a browser page for people who don't use python. they upload a file, the app says what it probably is and suggests a plot, they change the options and download the figure. the page also shows the python code that drew it, so the app is a way into the package too.

yabplot does all the plotting. the page only uploads files, shows controls and displays the result.

## from file to figure

1. the file is saved in a temporary folder, and `detect.py` works out what it is.
2. its region names (or its number of rows) are compared with every atlas, and the page shows the best suggestion with the reason.
3. `options.py` turns the chosen settings into a short python script.
4. `jobs.py` runs that script in its own process, one at a time, and checks that it went well.
5. the page shows the figure, the script, and any warnings from yabplot.

the script on the page is the script that ran. there is no second version of the plotting code that could drift away from it.

## decisions

| decision | why |
|---|---|
| the yabplot package is never changed for the app | the app stays a thin layer. bugs are fixed in yabplot, not hidden in the app |
| default values are read from the yabplot functions | they cannot become outdated |
| every render is a separate process | it can be cancelled, and a crash does not stop the server. it costs 1-2 s each time |
| you press "plot" to draw | a figure takes seconds, so redrawing after every change would be slow |
| a graphics card reset counts as a failed render | yabplot can save a figure with missing tracts and give no error |
| names are renamed only after the user agrees, and only when they are the same apart from how they are written (`lh_bankssts_thickness` is `L_bankssts`) | a wrong guess would put a value on the wrong region. close spellings stay hints ("R_postcentral?"), as they mix up the hemispheres: `L_cuneus` is closest to `R_cuneus`. the renaming is part of the python code |
| yabplot's warning about names that are not regions of the atlas is not shown (decided 2026-12-18) | the page lists these names, with hints, before the plot. the python code on the page still prints it |
| connectome matrices go in as labelled DataFrames | yabplot 0.5.0 to 0.6.0 put the rows of unlabelled subcortical matrices on the wrong nodes |
| figures are always on white, also in dark mode | yabplot saves transparent images with black text |
| a volume is sampled on a real cortical surface, also when drawn on an inflated one | the inflated surfaces are not where the cortex is |
| fonts and three.js are in the repo | the page makes no requests to other servers |

## the 3D view

the scene comes from yabplot (`display_type='object'`, then `export_gltf`) and is shown with three.js, in the chosen style.

- glTF has no place for yabplot's styles, so `render.py` reads them from the plotter and writes them into the file as `extras`: the lighting of every mesh (ambient, diffuse, specular, on or off), which side is hidden (the front of outlines, the back of the glass brain), the depth offset of tract outlines, the shader code of toon, soft and glass, PyVista's 5 lights, the camera and yabplot's views. no number is copied by hand, so a change of a style in yabplot reaches the view by itself.
- `viewer.js` draws every mesh with one shader that does what VTK does: its lighting, then yabplot's shader code as it is (only `gl_FragData[0]` is renamed). meshes drawn flat by VTK get the normals of their triangles, lines a normal across the line, as in VTK.
- the depth offset that merges the outlines of tubes is done in the shader, as VTK does it in its own shader: units / 65000 of the depth range, the same on every computer. three.js's own polygon offset would give another distance in every browser.
- the scene is not rotated in the export (glTF wants y up), as PyVista leaves the camera out of that rotation. PyVista also renames the normals only when it rotates, so `render.py` does it.
- the view starts from the left.
- there is none for voxelwise plots, as the export loses the order in which the layers are drawn.
- streamlines are 1 pixel wide in the browser, so they look stronger than in the figure, which is drawn 5 times as large and made smaller.
- the color bar and the labels (region names) are only in the figure, as yabplot draws them on the picture and not in the scene. the code of the 3D view leaves them out, which also saves the 1-2 s that labels take.
- scenes over 200 MB are refused. `hcp1065_medium` is 683 MB.

## what was checked

on a Mac (Apple chip) with PyVista 0.49.3 and matplotlib 3.10.9, 2026-12-15 and 16:

- all 8 examples give exactly the same pixels as the same yabplot calls written by hand
- every control of every plot was changed once (262 renders)
- about 35 awkward files: decimal commas, no header, Excel, wrong names, broken images and so on
- a subcortical connectome with one known edge joins the right two regions
- the colors of the 3D view match the colormap
- the 3D view gives the same image as yabplot from the same camera (2026-12-16): subcortical in all 7 styles with and without the glass brain, cortical, tracts and connectome in several styles and views. differences are on average under 1/255 for surfaces and 2/255 for streamlines, apart from the edges, which the two smooth differently. `test_3d_view_looks_like_the_figure` keeps toon, soft with glass, and sculpted the same
- cancelling, a killed render, and deleting old files

times in the app, with all 8 views (2026-12-15): most figures 6-16 s, `xtract_medium` 22 s, `hcp1065_medium` 67 s. memory was up to 1.8 GB per render (measured with PyVista 0.46.4).

checked again on 2026-12-18, after merging yabplot's `main` (0.7.0 before its release, matplotlib 3.11.2): the web tests, with the 3D view against the figure, and the page in Chromium (labels, color bar, the subcortical `aal3` as a connectome, zeros and equal values in cortical plots). the figure of the app and the same call in python now differ by 1/255 in a few pixels, as yabplot's own figures do from one run to the next since `main`'s changes (also without FXAA; before, they were the same to the pixel).

on linux without a graphics card, in the app's image (docker on the Mac, ARM, Mesa in software, PyVista 0.49.3, VTK 9.7.2), with 2 cores and 4 GB as on Serve, 2026-12-18. the image draws on a virtual screen (Xvfb) since then; the EGL column is the image before:

| on 2 cores | the image (Xvfb) | EGL alone | 2026-12-15 |
|---|---|---|---|
| subcortical, connectome, voxelwise, vertexwise | 6-12 s, 1.7-2.1 GB | 11-19 s, 2.5-3.0 GB | 20-34 s, 1.7-1.9 GB |
| cortical, 8 views / 4 views | 12 / 6 s, 2.0 / 1.3 GB | 19 / 9 s, 3.0 / 1.8 GB | 60-67 s, up to 4.8 GB |
| cortical, 8 views with labels | 20 s, 3.3 GB | 28 s, 4.9 GB: **stopped with 4 GB** | |
| tracts: `xtract_tiny` / `small` / `medium` | 31 / 65 / 105 s, 2.0-2.6 GB | the same | 61-70 / 107 / 251 s, 2.8-4.4 GB |
| tracts: `bundleseg_tiny` / `small` / `medium` | 29 / 48 / 85 s, 1.9-2.2 GB | the same | |
| tracts: `hcp1065_tiny` | 102 s, 2.5 GB | the same | 266 s, 4.4 GB |
| left out online (over 2 minutes): `bundleseg_large` / `xtract_large` / `hcp1065_small` | 153 / 195 / 224 s, 2.4-3.4 GB | the same | |
| left out online: `hcp1065_medium` | stopped with 4 GB after 6.6 minutes | | |
| 3D view | 2-3 s, under 0.8 GB | the same | 1-3 s, under 0.7 GB |

the whole container peaked at 3.4 GB (cortical labels), Xvfb itself at 72 MB. tract times were measured with EGL or with other renders running, and tract figures do not use FXAA.

with EGL alone, PyVista cannot do FXAA, so when yabplot asks for it (surfaces, since `main`'s changes) it uses SSAA instead and warns: "VTK compiled with OSMesa/EGL does not properly support FXAA anti-aliasing and SSAA will be used instead." SSAA doubles the time of surface figures and adds 0.5-1 GB. with Xvfb, FXAA works: the figures look the same (0.4 % of the pixels of a cortical figure differ by more than 8/255) in half the time, without the warning. `start-script.sh` starts Xvfb before the app, as `xvfb-run` as the first process of a container waits forever. if Xvfb does not run, VTK falls back to EGL (checked): the figures are drawn, slower, and the warning is shown under them.

the brain behind tracts and voxelwise data is back on linux (yabplot 3cbff4a). on 2026-12-15, before yabplot's changes, every cortical figure was stopped with 4 GB, and `xtract_medium` stopped the server too. labels draw every view again in flat colours to find where the names go, which costs 1.4 GB and 7-9 s for 8 cortical views here (1-2 s on the Mac).

**not checked:** an Intel or AMD server (the image check of `web-image.yml` runs there), a real graphics card reset (only a made-up error message), and the "downloading" message, as all atlases were already there.

## not included

custom atlases, a background brain from a mask (`load_nii_as_mesh`), `.tsf` files, `plot_regions_separately`, border styles for single regions, and other formats than PNG.
