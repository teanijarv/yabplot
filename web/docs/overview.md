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
| names are never corrected automatically | the app only gives hints ("R_postcentral?"), as a wrong guess would put a value on the wrong region |
| connectome matrices go in as labelled DataFrames | yabplot 0.5.0 to 0.6.0 put the rows of unlabelled subcortical matrices on the wrong nodes |
| figures are always on white, also in dark mode | yabplot saves transparent images with black text |
| a volume is sampled on a real cortical surface, also when drawn on an inflated one | the inflated surfaces are not where the cortex is |
| fonts and three.js are in the repo | the page makes no requests to other servers |

## the 3D view

the scene comes from yabplot (`display_type='object'`, then `export_gltf`) and is shown with three.js.

- PyVista gives every data mesh a light-blue base color, which viewers multiply with the data colors. `render.py` sets it to white before the export. without that line the colors are wrong.
- shaders, outlines and sketches cannot be exported, so the view always has the default style.
- there is none for voxelwise plots, as the export loses the order in which the layers are drawn.
- scenes over 200 MB are refused. `hcp1065_medium` is 683 MB.

## what was checked

on a Mac (Apple chip) with PyVista 0.49.3 and matplotlib 3.10.9:

- all 8 examples give exactly the same pixels as the same yabplot calls written by hand
- every control of every plot was changed once (262 renders)
- about 35 awkward files: decimal commas, no header, Excel, wrong names, broken images and so on
- a subcortical connectome with one known edge joins the right two regions
- the colors of the 3D view match the colormap
- cancelling, a killed render, and deleting old files

times in the app, with all 8 views: most figures 6-16 s, `xtract_medium` 22 s, `hcp1065_medium` 67 s. memory was up to 1.8 GB per render (measured with PyVista 0.46.4).

on linux without a graphics card (docker on the Mac, ARM, Mesa in software, PyVista 0.49.3), 2026-12-15:

| on 2 cores | seconds | memory |
|---|---|---|
| subcortical, connectome, voxelwise, vertexwise | 20-34 | 1.7-1.9 GB |
| cortical (also labels on the surface) | 60-67 | up to 4.8 GB |
| tracts: `xtract_tiny` / `xtract_small` | 61-70 / 107 | 2.8 GB |
| tracts: `hcp1065_tiny` / `xtract_medium` / `hcp1065_small` | 266 / 251 / 513 | 4.4 GB |
| 3D view | 1-3 | under 0.7 GB |

4 or 12 cores save at most a third. with 4 GB of memory every cortical figure was stopped for lack of memory, and `xtract_medium` stopped the server too. half of the time is PyVista's multisampling (8x by default), which adds nothing next to yabplot's 5x screenshot: without it a cortical figure took 28 s instead of 64 s and looked the same. that would be a change in yabplot.

**not checked:** an Intel or AMD server, a real graphics card reset (only a made-up error message), and the "downloading" message, as all atlases were already there.

## not included

custom atlases, a background brain from a mask (`load_nii_as_mesh`), `.tsf` files, `plot_regions_separately`, border styles for single regions, and other formats than PNG.
