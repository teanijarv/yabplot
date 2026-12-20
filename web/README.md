# yabplot in the browser

a local web app for [yabplot](https://teanijarv.github.io/yabplot/): upload a file, get a suggested plot, change its options, and download the figure. yabplot draws everything, the browser only shows the result. every figure comes with the python code that made it.

## run

needs [uv](https://docs.astral.sh/uv/). from the root of the repo:

```bash
uv run --project web web/app.py
```

this opens http://127.0.0.1:8000. use `--port` for another port and `--no-browser` to not open a window. atlases and the data of the examples are downloaded the first time they are used.

## files it reads

| file | plots |
|---|---|
| table with one value per region or tract (`.csv`, `.tsv`, `.txt`, `.xlsx`, `.npy`) | cortical, subcortical, tracts |
| square matrix (`.csv`, `.tsv`, `.txt`, `.xlsx`, `.npy`) | connectome |
| volume (`.nii`, `.nii.gz`) | voxelwise, vertexwise (`project_vol2surf`), tracts (`project_vol2tract_atlas`) |
| surface values, left and right together (`.gii`, `.gii.gz`) | vertexwise |

the left and right hemisphere can be two tables, as `aparcstats2table` writes them, or a column of their own (`left`, `lh`, `L`).

names written differently from the atlas (`lh_bankssts_thickness`, `Left Thalamus`) can be renamed after you check the list, and the renaming is part of the python code. other names that do not match are listed and left out. the names of every atlas can be listed on the page, and downloaded as a csv to fill in. of an Excel file, the first sheet with data is read. without names, the rows must be in the order of `yab.get_atlas_regions`. surface values that are not on the built-in brains (32492 vertices per hemisphere) need their `.surf.gii` files too.

"only values" leaves out values below or above a limit before yabplot gets them, e.g. all under 1 in a volume. what is left out is drawn as no data.

not included: custom atlases, a background brain from a mask (`load_nii_as_mesh`), `.tsf` files, `plot_regions_separately`, and styles for single region borders.

## how it works

- `detect.py` reads the file and compares it with every atlas, using the region names in `atlases.json`
- `options.py` lists the controls of each plot and writes the python code. all that is done to the data is in that code, also joining tables, renaming and "only values". defaults are read from the yabplot functions, except for `START`: the lateral and medial views, viridis, and white for no data. four views are drawn in two rows, where yabplot puts them in one
- `jobs.py` runs that code in a separate process (`render.py`), one at a time. the page shows the figure as soon as it is drawn, and gets the 3D view, which the same process makes after it, in the background
- `app.py` is the server, `static/` the page, `samples.py` downloads the data of the examples and draws their pictures on the first page (`static/pictures/`)
- `static/sources.html` gives the licence of every atlas and of the example data, and what to cite. the atlases are from yabplot-data's `licenses/`

a render counts as failed if the graphics card was reset or an atlas file could not be loaded, as parts of the figure can be missing then.

while a figure is drawn, the page shows the outline of every brain where it will be, and fills them. where that is follows from yabplot's layout and camera (`static/brains.js`). yabplot draws all views in one go, so how far they are filled follows the expected time (`SECONDS` in `options.py`, corrected by how long the last figures took in that browser).

the 3D view is yabplot's scene exported with `export_gltf`, made smaller (`pack` in `render.py`) and shown with three.js, lit and shaded as in the figure. the layers of a voxelwise plot are drawn one over the other, in yabplot's order. on its tab, "download png" saves the view as it is turned, with a transparent background and without the color bar.

uploads and figures are kept in a temporary folder. a render deletes its copy of the data when it ends, and the page deletes the upload when another file is used or the tab is closed. what is left is deleted after an hour without use (15 minutes online), and when the server stops.

## development

```bash
uv run --project web pytest web/tests     # tests
uv run --project web playwright install chromium   # once, for the test of the 3D view (skipped without it)
uv run --project web web/atlases.py       # rebuild atlases.json after a change of yabplot's registry
uv run --project web web/samples.py       # draw the pictures of the examples again, after a change of yabplot's look
```

`.github/workflows/web-tests.yml` runs these tests on GitHub for every change of `web/` or `yabplot/`.

### for a yabplot release

the app is changed in the branch `web-app`, which goes into `main` at every release:

1. merge `main` into `web-app`
2. if the atlas registry changed: run `atlases.py` and commit `atlases.json`, so that the image of the release has the right names. a new atlas also needs its line in `static/sources.html` (the tests fail without it)
3. if the look of yabplot's figures changed: run `samples.py` and commit the pictures in `static/pictures/`. if the brains have another size or place in the figure, change `static/brains.js` too
4. push `web-app`. when `web-tests.yml` and `web-image.yml` have passed, merge it into `main` and publish the release
5. `web-image.yml` then publishes `ghcr.io/teanijarv/yabplot-web` with the version as tag. set the app on Serve to it (its settings, "Image", then "Update"), and see that the online page draws an example

for a change of the app between releases: push `web-app` and set Serve to the `sha-` tag of the commit. `main` is not merged into it then, so that the app has the yabplot that is on PyPI.

`static/vendor/` holds three.js 0.180.0 (MIT) and `static/fonts/` Roboto and Roboto Mono (OFL), so the page needs no other servers.

## online

`--online` gives the limits of a public server: no atlases whose figure takes over 2 minutes without a graphics card (`bundleseg_large`, `xtract_large` and all `hcp1065`, see `HEAVY` in `atlases.py`), uploads up to 100 MB, renders stopped after 5 minutes, at most 5 waiting, files deleted after 15 minutes without use, and a note on the page that says so.

next to the plot button, the online page says how busy the server is: "no queue", or how many figures are before a new one and about how long they take (`/api/load`, from the queue and `SECONDS`). it asks again every 10 seconds while the page is visible. "server load" in the menu (`static/server.html`, `/api/server`) has that and the numbers of the last 24 hours, which start from zero when the server does.

with `--counts FOLDER` the app also keeps totals per day (`counts.py`): page opens, figures, failures, waiting times, plot types and atlases, in one table, `counts.csv`. nothing about visitors or their files is kept, and the page says so. the image uses `/home/data`, the default mount path of a project on Serve: choose it under "Storage" in the app's settings. the log says whether the totals are kept, and without the folder the page leaves them out. to start again from zero, delete `counts.csv`.

if Serve gives the app other resources, change the sentence about them in `static/server.html`.

`Dockerfile` runs the app like that, with the atlases and the example data inside the image. from the root of the repo:

```bash
docker build -f web/Dockerfile -t yabplot-web .
docker run -p 8000:8000 yabplot-web     # then open http://localhost:8000
```

it runs as user 1000 on port 8000 and starts with `start-script.sh`, as SciLifeLab Serve asks. the script starts a virtual screen (Xvfb) for VTK before the app: without it, VTK draws through EGL, where PyVista replaces yabplot's FXAA with SSAA, which takes twice as long and shows a warning under every figure. without a graphics card a figure takes 3-15 s on 2 cores, a tract figure 30 s to 1 minute (up to 3 minutes with all 8 views), with up to 2.9 GB of memory. the 3D view is ready 1-4 s later. a render that runs out of memory is stopped, and the server keeps running.

`.github/workflows/web-image.yml` builds the image for Intel/AMD, checks that it draws figures with 2 cores and 4 GB, and publishes it as `ghcr.io/teanijarv/yabplot-web`: tagged with the version and `latest` for a release, `web-app` for a push to that branch, and the commit (`sha-1234abc`) for both. Serve does not fetch an image again under a tag it has run before, so it is given the version or the commit.
