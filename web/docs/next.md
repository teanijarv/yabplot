# what is next

the plan, as agreed on 2026-12-15 and 16, then what we know about each topic. how the app works now is in [overview.md](overview.md).

## the plan

### 1. running privately on SciLifeLab Serve

- [x] a render that runs out of memory is stopped, and the server keeps running
- [x] GitHub Actions builds the image for Intel/AMD and publishes it to ghcr.io (this is also the first check of the x86 image)
- [ ] commit and push `web/` and `.github/workflows/web-image.yml` (the workflow then builds the image), and make the image on ghcr.io public, as Serve needs public code and images
- [ ] create the project on Serve and add the app: the image, port 8000, private
- [ ] test it on the default 2 vCPU and 4 GB. everything should work, but cortical figures only with 4 views or fewer (8 views stop for lack of memory, with a message)
- [ ] ask serve@scilifelab.se for 4 vCPU and 8 GB, with the measurements in [overview.md](overview.md)
- [ ] Serve's answer on visitors uploading their own files (asked with the registration)

### 2. easier to use, before the link is public

- [ ] **A, small fixes**
  - [ ] the figure of the previous file disappears when a new file is loaded
  - [ ] the type follows the atlas the names look like (now "they look like aseg" while the type stays cortical)
  - [ ] rows of a table with one column per region are called by the first column (`sub-01`), not "row 2"
  - [ ] an example is drawn right away
- [ ] **B, names and files**
  - [ ] names written differently are renamed after the user confirms the full list. the renaming is part of the python code on the page
  - [ ] FreeSurfer's names work: `lh_`/`rh_` and `_thickness`, `_area`, `_volume` (the tables of `aparcstats2table` and `asegstats2table`)
  - [ ] the region names of the chosen atlas can be listed, and a csv with all names and an empty value column can be downloaded
  - [ ] Excel files (`.xlsx`)
- [ ] 2-3 people try it with their own files while we watch, on the private Serve link
- [ ] **C, layout**, changed by what we see then:
  - [ ] a first page that says what the app does, with a gallery of example figures
  - [ ] the suggestions inside the type and atlas menus, with how many names match
  - [ ] presets for the views (all, lateral and medial, one side) instead of 8 checkboxes first
  - [ ] no python parameter names under the labels, as the code below the figure shows them
  - [ ] a rough time before plotting
- [ ] **the 3D view in the chosen style**, as close to yabplot's figure as possible
  - [ ] yabplot's light settings of each style (default, matte, sculpted, glossy) and flat, passed to the viewer
  - [ ] the outlines: the export loses that only their far side is drawn, so `render.py` flips them first and the viewer draws them one-sided
  - [ ] toon, soft and glass written again for three.js, and compared with yabplot's figures from the same camera until they look the same. a test keeps them the same
  - [ ] sketch last, if at all: its drawing only fits one direction, and the style may be dropped
- [ ] check that the licences of all atlases allow a public service. some are for non-commercial use only (see the licences in yabplot-data)

### 3. public

- [ ] yabplot's registry points at yabplot-data v2, as v1's subcortical meshes look blocky. a data release is enough, yabplot does not need a release for it. then run `atlases.py` (aal3 and Tian S1 names change) and the tests
- [ ] make the app public on Serve, and link it from the docs and the README. an own domain is optional (a .org is about $11 a year)
- [ ] the image is built again for every yabplot release, from the same commit, so code and atlases match. between releases it can be built from the branch for testing (see 5)

### 4. yabplot

- [ ] PyVista's multisampling off for yabplot's screenshots. it halves every render without a graphics card. check tracts and the drawn styles first, and add it to `dev/known_issues.md`
- [ ] less memory for cortical figures (4.5 GB, probably the 5x screenshot going through matplotlib). then the app would run on Serve's default 4 GB
- [ ] when yabplot fixes them, remove the workarounds listed under "keeping up with yabplot"

### 5. keeping up with yabplot

- [ ] decide if the app stays in the yabplot repo (and when it goes into main) or gets its own repo. this decides where the image is built
- [ ] run `web/tests` in GitHub Actions. now only `tests/` is run there
- [ ] a test that fails when a yabplot function has a parameter that the app neither shows nor leaves out on purpose
- [ ] a line for the app in the release checklist: `atlases.py`, the image, a look at the online page

### later

- keep the settings when the page is reloaded, and a list of earlier figures
- a layout for phones. they work, but the page is made for a computer
- a background brain from a mask (`load_nii_as_mesh`). data in fMRIPrep's default space (MNI152NLin2009cAsym) sits a few mm off the built-in brain, and this would solve it. the first feature to add
- custom atlases, `.tsf` files

## easier to use

tried on 2026-12-15 as someone who does not use python, with the examples and with files such a person would have:

- the examples work well: a figure in about 10 s, and the 3D view is fast
- a results table with FreeSurfer's names (`lh_bankssts`) cannot be drawn: the plot button stays off, and the file has to be changed in another program. names like "Left Hippocampus" are the same
- the tables of `aparcstats2table` are not recognised, as their columns are called `lh_bankssts_thickness`
- Excel files are refused
- after "use another file", the figure and code of the old file stay on the page
- the first page is mostly empty. it does not say what the app is for or what a good file looks like
- the suggestions and the type and atlas menus set the same thing, which is confusing
- the options start with 8 view checkboxes, and every label has a python name under it
- nothing says how long a figure will take, and reloading the page loses everything

## online, without installing

decided 2026-12-15: SciLifeLab Serve (serve.scilifelab.se), free for life science researchers at Swedish institutions. it runs public Docker images as user 1000, by default with 2 vCPU and 4 GB, up to 12 vCPU and 48 GB on request with a reason (serve@scilifelab.se). apps may not hold sensitive data or keep user data, and their code has to be public. uploads up to 100 MB.

done: `Dockerfile` and `--online` (see the README). how long renders take there: [overview.md](overview.md).

other options, looked up on 2026-12-15: Hugging Face Spaces needs PRO ($9 a month) for Docker spaces and gives 2 vCPU and 16 GB. an OVH VPS with 4 cores and 8 GB is about €7 a month plus VAT. Google Cloud Run throttles the CPU between requests and would need changes. python in the browser is not possible: Pyodide has no VTK.

## keeping up with yabplot

what follows by itself: the app uses the yabplot of the same checkout. default values, the list of atlases, and the background brains are read from it.

what has to be done by hand:

| when yabplot changes | do this in `web/` |
|---|---|
| the atlas registry (e.g. data v2) | run `atlases.py`. without it the app still works, but downloads every changed atlas to read its names |
| a new parameter | add it to `CONTROLS` in `options.py`, otherwise nobody sees it |
| a renamed or removed parameter | `options.py`. the tests fail until it is done |
| a new style or other choice | the lists in `options.py`, such as `STYLES`. the tests do not notice this |
| a new plot function | `options.py`, `detect.py`, and an example in `samples.py` |
| a new atlas that takes minutes to draw | add it to `HEAVY` in `atlases.py`, so the online version leaves it out |

the app also uses parts of yabplot that are not in the main namespace and could change without notice: `yabplot.data.GOODBOY`, `yabplot.data.get_surface_paths`, `yabplot.scene.get_view_configs`, `yabplot.mesh.load_bmesh` and `yabplot.utils.array_to_gifti`.

can be removed once yabplot is fixed:

- the note about zeros in cortical plots (`match` in `detect.py`)
- the rule that hides the subcortical `aal3` for connectomes (`atlases_for` in `detect.py`)
- matplotlib below 3.11 (`pyproject.toml`). 3.11 is much slower with yabplot's large images
