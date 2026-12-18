# what is next

the plan, as agreed on 2026-12-15 and 16, then what we know about each topic. how the app works now is in [overview.md](overview.md).

## the plan

### 1. running privately on SciLifeLab Serve

- [x] a render that runs out of memory is stopped, and the server keeps running
- [x] GitHub Actions builds the image for Intel/AMD and publishes it to ghcr.io (this is also the first check of the x86 image)
- [x] the image draws on a virtual screen (Xvfb, started by `start-script.sh`), decided 2026-12-18. with EGL alone, PyVista turned yabplot's FXAA into SSAA: twice the time of surface figures, 0.5-1 GB more, and a warning from PyVista under every figure. if Xvfb does not run, VTK falls back to EGL, and that warning shows again. the image check of `web-image.yml` fails then
- [x] the atlases left out online (`HEAVY` in `atlases.py`): those whose figure takes over 2 minutes on 2 cores, decided 2026-12-18. `xtract_medium` and `hcp1065_tiny` are offered again, `bundleseg_large` is left out (times in [overview.md](overview.md))
- [x] every figure fits in 4 GB in the image, also cortical labels in 8 views (3.4 GB with Xvfb)
- [x] Serve asks for a start script in the working folder of the image, and does not fetch an image again under a tag it has run before: the image starts with `start-script.sh`, and `web-image.yml` tags every image with its commit as well (`sha-1234abc`)
- [ ] commit and push `web/` and `.github/workflows/web-image.yml` (the workflow then builds the image), and make the image on ghcr.io public, as Serve needs public code and images
- [ ] create the project on Serve and add the app: the image with its `sha-` tag, port 8000. "Private" is only for the one who made it; for the 2-3 people of section 2, "Link" (anyone with the link, not listed)
- [ ] on Serve: draw the examples, and check that no figure shows the warning about FXAA (it would mean that Xvfb did not start). the log is in the menu of the app, "Logs"
- [ ] more than 2 vCPU and 4 GB is probably not needed now: renders run one at a time, and the largest takes 3.4 GB. ask serve@scilifelab.se only if people wait for each other
- [ ] Serve's answer on visitors uploading their own files (asked with the registration)

### 2. easier to use, before the link is public

- [x] **A, small fixes**
  - [x] the figure of the previous file disappears when a new file is loaded
  - [x] the type follows the atlas the names look like (now "they look like aseg" while the type stays cortical)
  - [x] rows of a table with one column per region are called by the first column (`sub-01`), not "row 2"
  - [x] an example is drawn right away
- [x] **B, names and files**
  - [x] names written differently are renamed after the user confirms the full list. the renaming is part of the python code on the page
  - [x] FreeSurfer's names work: `lh_`/`rh_` and `_thickness`, `_area`, `_volume` (the tables of `aparcstats2table` and `asegstats2table`)
  - [x] the region names of the chosen atlas can be listed, and a csv with all names and an empty value column can be downloaded
  - [x] Excel files (`.xlsx`)
  - [ ] open: `aparcstats2table` writes one table per hemisphere, so one upload fills one side. reading the lh and rh tables together would be new
- [ ] 2-3 people try it with their own files while we watch, on the private Serve link
- [ ] **C, layout**, changed by what we see then:
  - [ ] a first page that says what the app does, with a gallery of example figures
  - [ ] the suggestions inside the type and atlas menus, with how many names match
  - [ ] presets for the views (all, lateral and medial, one side) instead of 8 checkboxes first
  - [ ] no python parameter names under the labels, as the code below the figure shows them
  - [ ] a rough time before plotting
- [x] **the 3D view in the chosen style**, as close to yabplot's figure as possible (how: [overview.md](overview.md))
  - [x] yabplot's light settings of each style (default, matte, sculpted) and flat, passed to the viewer, read from the plotter
  - [x] the outlines: the viewer hides the side that yabplot hides, so nothing has to be flipped
  - [x] toon, soft and glass: yabplot's shader code is used as it is, and the images are the same from the same camera. a test keeps them the same
  - [x] sketch: dropped from yabplot, together with glossy
  - [x] checked on Linux (Docker, ARM and emulated Intel): the outlines of tubes merge as on the Mac, as VTK does the offset in its own shader, and the 3D view matches the figure there too. the brain that tract and voxelwise figures lost on Linux is back since yabplot 3cbff4a (see 4)
- [x] check that the licences of all atlases allow a public service (2026-12-16, see "atlas licences" below)
- [ ] decide on the atlases for non-commercial or research use only (Brainnetome, MuSus-100, and XTRACT from data v2): proposed is to keep them, mark them in the atlas menu, and ask Brainnetome and MuSus-100 for a written yes
- [ ] a short "atlases and licences" note on the page: what to cite for the chosen atlas, and the HCP acknowledgment, as the 3D view sends meshes made from HCP data

### 3. public

- [x] yabplot's registry points at yabplot-data v2, as v1's subcortical meshes look blocky (in `main`, merged into `web-app` on 2026-12-18; `atlases.py` run again: aal3, Tian S1 and XTRACT names changed, and 18 atlases are new)
- [ ] make the app public on Serve, and link it from the docs and the README. an own domain is optional (a .org is about $11 a year)
- [ ] the image is built again for every yabplot release, from the same commit, so code and atlases match. between releases it can be built from the branch for testing (see 5)

### 4. yabplot

- [x] PyVista's multisampling off for yabplot's screenshots (3cbff4a): tract and voxelwise figures have their brain again on Linux without a graphics card. 'interactive' still uses it
- [x] less memory for cortical figures (f746e2d): one picture with FXAA instead of 25 tiles, and sparse region masks. times and memory in [overview.md](overview.md)
- [x] the app's workarounds removed on 2026-12-18 (the note about zeros in cortical plots, the subcortical `aal3` hidden for connectomes, matplotlib below 3.11)

### 5. keeping up with yabplot

- [ ] decide if the app stays in the yabplot repo (and when it goes into main) or gets its own repo. this decides where the image is built
- [x] run `web/tests` in GitHub Actions: `.github/workflows/web-tests.yml`, on pushes to `main` and `web-app` and pull requests that change `web/` or `yabplot/`
- [x] a test that fails when a yabplot function has a parameter that the app neither shows nor leaves out on purpose (`LEFT_OUT` in `options.py`)
- [x] a line for the app in the release checklist: in the README ("for a yabplot release"), as the repo has no checklist of its own. while the app is not in `main`, a release builds no image, as the release commit has no `web/`

### later

- keep the settings when the page is reloaded, and a list of earlier figures
- a layout for phones. they work, but the page is made for a computer
- a background brain from a mask (`load_nii_as_mesh`). data in fMRIPrep's default space (MNI152NLin2009cAsym) sits a few mm off the built-in brain, and this would solve it. the first feature to add
- custom atlases, `.tsf` files

## easier to use

tried on 2026-12-15 as someone who does not use python, with the examples and with files such a person would have:

- the examples work well: a figure in about 10 s, and the 3D view is fast
- the first page is mostly empty. it does not say what the app is for or what a good file looks like
- the suggestions and the type and atlas menus set the same thing, which is confusing
- the options start with 8 view checkboxes, and every label has a python name under it
- nothing says how long a figure will take, and reloading the page loses everything

## atlas licences

checked on 2026-12-16 against the licences in yabplot-data (`licenses/`), for the atlases of data v1 and v2. not legal advice.

| atlases | licence | a free public service |
|---|---|---|
| `aal3`, `aal3_nocer` | GPL | yes |
| `aparc`, `aseg`, `destrieux`, `dkt` | FreeSurfer (and BSD for `aparc`) | yes, with FreeSurfer's terms passed on |
| `schaefer*` | BSD and MIT | yes |
| `tian2020_s1`-`s4` | Melbourne Subcortex Atlas License | yes, publications must cite it |
| `aan`, `cit168`, `diedrichsen2009`, `nettekoven2024_32`, `bundleseg` (v2) | CC0 or CC BY 4.0 | yes, with attribution |
| `hcp1065_*`, and `xtract_*` of v1 (cut from HCP1065) | CC BY-SA 4.0 and HCP terms | yes, with attribution (`hcp1065` is not offered online anyway) |
| brain surfaces, `nomedialwall`, `glasser` (v2) | HCP Open Access Data Use Terms (`nomedialwall`: HCP Pipelines, BSD-like) | yes: data may be passed on "under these same Data Use Terms", with HCP's acknowledgment |
| `brainnetome`, `brainnetome_sc` | Brainnetome Center: free "for use for non-commercial purposes", with attribution and "share alike". written for researchers at universities and similar | probably, as the service is free and academic. but "share alike" is not defined and the terms say nothing about the public |
| `musus100`, `musus100_dbn`, `musus100_tha` | no licence. the README: "authorized for research use only. No resources in this repo shall be used for commercial or business activity" | probably for research, but the service does not know what visitors use it for |
| `xtract_*` of v2 | FSL licence (non-commercial) for the protocols, CC0 template | yes: FSL's commercial use is use "for which any financial return is received", and a free service gets none |

so none of them rules out the service as it is planned (free, academic, run from a university). three are for non-commercial or research use only, and `xtract` joins them with data v2, before the app goes public.

proposed:

1. keep all three, and mark them in the atlas menu, e.g. "brainnetome (non-commercial use only)", with the licence one click away. visitors then know before they put a figure in something commercial.
2. a short note under the figure with what to cite for the chosen atlas, from yabplot-data's `LICENSE.md`. the HCP acknowledgment goes there too, as the 3D view sends meshes made from HCP data to the browser (the figure alone would not need it).
3. ask the Brainnetome Center (Lingzhong Fan) and the MuSus-100 authors for a written yes to a free public service. if one says no, leave that atlas out of `--online`, as is done for the heavy ones in `atlases.py`.
4. nothing to ask for XTRACT: FSL ties commercial use to a financial return. that changes if the service ever charges, or is paid for by a company.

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
| a new parameter | add it to `CONTROLS` in `options.py`, or to `LEFT_OUT` with the reason. the tests fail until it is in one of them |
| a renamed or removed parameter | `options.py`. the tests fail until it is done |
| a new style or other choice | the lists in `options.py`, such as `STYLES`. the tests do not notice this |
| a new plot function | `options.py`, `detect.py`, and an example in `samples.py` |
| a new atlas whose figure takes over 2 minutes in the image (2 cores, 4 GB) | add it to `HEAVY` in `atlases.py`, so the online version leaves it out |

the app also uses parts of yabplot that are not in the main namespace and could change without notice: `yabplot.data.GOODBOY`, `yabplot.data.get_surface_paths`, `yabplot.scene.get_view_configs`, `yabplot.mesh.load_bmesh` and `yabplot.utils.array_to_gifti`.

the app has no workarounds for yabplot bugs left. the last three (a note about zeros in cortical plots, the subcortical `aal3` hidden for connectomes, matplotlib below 3.11) went on 2026-12-18, when yabplot had fixed them. a new one goes here, with what to remove once yabplot is fixed.
