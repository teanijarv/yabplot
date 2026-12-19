# yabplot in the browser

a local web app for [yabplot](https://teanijarv.github.io/yabplot/): upload a file, get a suggested plot, change its options, and download the figure. yabplot draws everything, the browser only shows the result. every figure comes with the python code that made it.

## run

needs [uv](https://docs.astral.sh/uv/). from the root of the repo:

```bash
uv run --project web web/app.py
```

this opens http://127.0.0.1:8000. use `--port` for another port and `--no-browser` to not open a window. atlases are downloaded by yabplot the first time they are used.

## files it reads

| file | plots |
|---|---|
| table with one value per region or tract (`.csv`, `.tsv`, `.txt`, `.xlsx`, `.npy`) | cortical, subcortical, tracts |
| square matrix (`.csv`, `.tsv`, `.txt`, `.xlsx`, `.npy`) | connectome |
| volume (`.nii`, `.nii.gz`) | voxelwise, vertexwise (`project_vol2surf`), tracts (`project_vol2tract_atlas`) |
| surface values, left and right together (`.gii`, `.gii.gz`) | vertexwise |

names written differently from the atlas (`lh_bankssts_thickness`, `Left Thalamus`) can be renamed after you check the list, and the renaming is part of the python code. other names that do not match are listed and left out. the names of every atlas can be listed on the page, and downloaded as a csv to fill in. of an Excel file, the first sheet with data is read. without names, the rows must be in the order of `yab.get_atlas_regions`. surface values that are not on the built-in brains (32492 vertices per hemisphere) need their `.surf.gii` files too.

not included: custom atlases, a background brain from a mask (`load_nii_as_mesh`), `.tsf` files, `plot_regions_separately`, and styles for single region borders.

## how it works

- `detect.py` reads the file and compares it with every atlas, using the region names in `atlases.json`
- `options.py` lists the controls of each plot and writes the python code. defaults are read from the yabplot functions
- `jobs.py` runs that code in a separate process (`render.py`), one at a time
- `app.py` is the server, `static/` the page, `samples.py` makes the example files and the pictures of them on the first page (`static/pictures/`)
- `static/licences.html` gives the licence of every atlas and what to cite, from yabplot-data's `licenses/`

a render counts as failed if the graphics card was reset or an atlas file could not be loaded, as parts of the figure can be missing then.

the 3D view is yabplot's scene exported with `export_gltf` and shown with three.js, lit and shaded as in the figure. there is no 3D view for voxelwise plots, as the export loses the order in which their layers are drawn.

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

1. if the atlas registry changed: run `atlases.py` and commit `atlases.json` before the release, so that the image of the release has the right names. a new atlas also needs its line in `static/licences.html` (the tests fail without it)
2. if the look of yabplot's figures changed: run `samples.py` and commit the pictures in `static/pictures/`
3. the web tests pass on the release commit
4. after the release: `web-image.yml` built and published `ghcr.io/teanijarv/yabplot-web` with the version, the app on Serve is set to that tag (its settings, "Image", then "Update"), and the online page draws an example

`static/vendor/` holds three.js 0.180.0 (MIT) and `static/fonts/` Roboto and Roboto Mono (OFL), so the page needs no other servers.

## online

`--online` gives the limits of a public server: no atlases whose figure takes over 2 minutes without a graphics card (`bundleseg_large`, `xtract_large` and all `hcp1065`, see `HEAVY` in `atlases.py`), uploads up to 100 MB, renders stopped after 5 minutes, at most 5 waiting, files deleted after 15 minutes without use, and a note on the page that says so.

`Dockerfile` runs the app like that, with the atlases inside the image. from the root of the repo:

```bash
docker build -f web/Dockerfile -t yabplot-web .
docker run -p 8000:8000 yabplot-web     # then open http://localhost:8000
```

it runs as user 1000 on port 8000 and starts with `start-script.sh`, as SciLifeLab Serve asks. the script starts a virtual screen (Xvfb) for VTK before the app: without it, VTK draws through EGL, where PyVista replaces yabplot's FXAA with SSAA, which takes twice as long and shows a warning under every figure. without a graphics card a figure takes 6-20 s on 2 cores and up to 3.4 GB of memory, tract figures 30 s to 2 minutes. a render that runs out of memory is stopped, and the server keeps running.

`.github/workflows/web-image.yml` builds the image for Intel/AMD, checks that it draws figures with 2 cores and 4 GB, and publishes it as `ghcr.io/teanijarv/yabplot-web`: tagged with the version and `latest` for a release, `web-app` for a push to that branch, and the commit (`sha-1234abc`) for both. Serve does not fetch an image again under a tag it has run before, so it is given the version or the commit.
