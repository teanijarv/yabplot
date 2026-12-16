// Uploads files, shows the options and displays what the server draws. All plotting happens in python.

const $ = id => document.getElementById(id)
let opts                 // what the server offers: plots, controls, atlases, colormaps
let file = null          // description of the uploaded file
let chosen = {}          // plot, atlas, column
let values = {}          // changed options, per plot
let source = {}          // changed settings of the steps before the plot
let start = {}           // what "back to defaults" goes back to
let drawn = null         // the figure on the page: {settings, key}
let sceneKey = null      // settings the 3D view was made for
let job = null

// creates an element: el('p', {class: 'quiet'}, 'text', child)
function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag)
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith('on')) node.addEventListener(k.slice(2), v)
    else if (typeof v === 'boolean') node[k] = v
    else if (v != null) node.setAttribute(k, v)
  }
  node.append(...children.filter(c => c != null))
  return node
}

async function api(path, options = {}) {
  let response
  try { response = await fetch('api/' + path, options) }
  catch { throw new Error(opts?.online ? 'the server does not answer. try again in a minute.' : 'the server does not answer. is yabplot still running in the terminal?') }
  const body = await response.json().catch(() => null)
  if (!response.ok) throw new Error(typeof body?.detail === 'string' ? body.detail : `the server had an error (${response.status}).`)
  return body
}
const post = (path, data) => api(path, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(data)})

// ---------- data ----------

async function load(request, text) {
  $('upload-message').className = 'quiet'
  $('upload-message').textContent = text
  try {
    file = await request
    $('upload-message').textContent = ''
    showFile()
  } catch (e) {
    $('upload-message').className = 'bad'
    $('upload-message').textContent = e.message
  }
  for (const id of ['file', 'add']) $(id).value = ''
}

function upload(files, addTo) {
  if (!files.length) return
  const form = new FormData()
  for (const f of files) form.append('files', f)
  load(api('upload' + (addTo ? `?add_to=${addTo}` : ''), {method: 'POST', body: form}), 'reading the file ...')
}

function showFile() {
  $('start').hidden = true
  $('loaded').hidden = false
  $('file-names').replaceChildren(...(file?.files ?? []).flatMap((name, i) =>
    [i ? el('br') : null, el('a', {href: `api/upload/${file.upload}/${encodeURIComponent(name)}`, download: name}, name)].filter(Boolean)))
  $('file-summary').textContent = file ? file.summary : 'no data, only the atlas'
  $('reset').textContent = file ? 'use another file' : 'use a file'
  $('add-field').hidden = !file?.needs

  const columns = file?.columns ?? []
  $('column-field').hidden = columns.length < 2
  $('column').replaceChildren(...columns.map(c => el('option', {value: c.index}, c.label)))
  chosen = {column: columns[0]?.index ?? null}
  values = {}
  source = {}

  const plots = file ? file.plots : ['cortical', 'subcortical', 'tracts', 'connectome']
  $('plot').replaceChildren(...plots.map(p => el('option', {value: p}, p)))
  $('plot-section').hidden = $('options-section').hidden = $('actions').hidden = false
  showSuggestions()
  if (file?.suggestions.length) choose(file.suggestions[0])
  else choose({plot: plots[0]})
}

function showSuggestions() {
  const list = file?.suggestions ?? []
  const row = (s, i) => el('label', {class: 'choice'},
    el('input', {type: 'radio', name: 'suggestion', value: i, checked: i === 0, onchange: () => choose(s)}),
    el('span', {}, s.plot + (s.atlas ? `, ${s.atlas}` : ''), el('small', {}, s.reason)))
  $('suggestions').replaceChildren()
  if (file?.problem) $('suggestions').append(el('p', {class: 'bad'}, file.problem))
  if (list.length) $('suggestions').append(el('p', {class: 'quiet'}, 'suggested'), row(list[0], 0))
  if (list.length > 1) $('suggestions').append(el('details', {},
    el('summary', {}, `${list.length - 1} other suggestion${list.length > 2 ? 's' : ''}`), ...list.slice(1).map((s, i) => row(s, i + 1))))
}

function choose(suggestion) {
  chosen.plot = suggestion.plot
  chosen.atlas = suggestion.atlas ?? null
  start = suggestion
  values[chosen.plot] = {...start.options}
  source = {...start.source}
  $('plot').value = chosen.plot
  showAtlases()
  showControls()
  changed()
}

function showAtlases() {
  const drawable = opts.drawable[chosen.plot]
  $('atlas-field').hidden = !drawable
  if (!drawable) return
  const categories = Object.keys(drawable)
  $('atlas').replaceChildren(...categories.map(c => {
    const items = opts.atlases[c].filter(a => drawable[c].includes(a.name)).map(a => el('option', {value: a.name}, `${a.name} (${a.regions})`))
    return categories.length > 1 ? el('optgroup', {label: c}, ...items) : items
  }).flat())
  chosen.atlas ??= opts.default_atlas[chosen.plot]
  $('atlas').value = chosen.atlas
}

// how the names or rows of the file fit the atlas
let matchRequest = 0
async function showMatch() {
  const request = ++matchRequest
  const box = $('match')
  if (!file) { box.replaceChildren(); $('render').disabled = !!job; return }
  let m
  try { m = await post('match', settings()) } catch (e) { m = {error: e.message, notes: [], unknown: [], missing: []} }
  if (request !== matchRequest) return  // a newer one is on its way
  box.replaceChildren()
  if (m.error) box.append(el('p', {class: 'bad'}, m.error))
  for (const note of m.notes) box.append(el('p', {class: 'warn'}, note))
  const unit = chosen.plot === 'tracts' ? 'tract' : 'region'
  const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`
  if (m.unknown.length) box.append(el('details', {open: true},
    el('summary', {}, `${count(m.unknown.length, 'name')} not in ${chosen.atlas}, left out`),
    el('ul', {}, ...m.unknown.map(u => el('li', {}, u.name + (u.hint ? ` (${u.hint}?)` : ''))))))
  if (m.missing.length) box.append(el('details', {},
    el('summary', {}, `${count(m.missing.length, unit)} of ${chosen.atlas} without data`),
    el('ul', {}, ...m.missing.map(r => el('li', {}, r)))))
  $('render').dataset.blocked = m.error ? 'yes' : ''
  $('render').disabled = !!m.error || !!job
}

// ---------- options ----------

const sourceKind = () => !file ? null
  : chosen.plot === 'vertexwise' && (file.kind === 'nifti' || file.builtin_mesh) ? 'surface'
  : chosen.plot === 'tracts' && file.kind === 'nifti' ? 'tracts' : null

function visibleControls() {
  const when = file ? 'data' : 'nodata'
  let before = opts.sources[sourceKind()] ?? []
  // values that are on the surface already are not sampled
  if (file?.kind === 'gifti') before = before.filter(c => c.param === 'surface')
  const labels = values[chosen.plot]?.lut === 'auto'
  const own = opts.plots[chosen.plot].controls.filter(c => (!c.when || c.when === when)
    && !(labels && ['cmap', 'vminmax'].includes(c.param)))
  return [...before.map(c => ({...c, store: source})), ...own.map(c => ({...c, store: values[chosen.plot]}))]
}

function showControls() {
  values[chosen.plot] ??= {}
  const controls = visibleControls()
  const field = c => {
    const set = v => {
      c.store[c.param] = v
      if (c.param === 'lut') showControls()
      changed()
    }
    const value = c.param in c.store ? c.store[c.param] : c.default
    const group = ['views', 'contours', 'limits', 'pair', 'cmap', 'word_or_number', 'node_color', 'color'].includes(c.kind)
    const name = el('span', {}, c.label, el('code', {}, c.arg ?? c.param))
    // a label can only belong to one input
    return el(group ? 'div' : 'label', {class: 'field', ...(group ? {role: 'group', 'aria-label': c.label} : {})}, name, widgets[c.kind](c, value, set))
  }
  $('controls').replaceChildren(...controls.filter(c => !c.more).map(field))
  $('more-controls').replaceChildren(...controls.filter(c => c.more).map(field))
}

const show = v => v === null ? 'none' : v === true ? 'on' : v === false ? 'off' : String(v)
const numberInput = (value, set, attrs = {}) => el('input', {
  type: 'number', step: 'any', ...attrs, value: value ?? null,
  oninput: e => set(e.target.value === '' ? null : Number(e.target.value))
})
const checkbox = (text, checked, set) => el('label', {}, el('input', {type: 'checkbox', checked, onchange: e => set(e.target.checked)}), text)

const widgets = {
  choice: (c, value, set) => {
    const select = el('select', {onchange: e => set(c.choices[e.target.value])},
      ...c.choices.map((v, i) => el('option', {value: i}, c.names?.[i] ?? show(v))))
    select.value = c.choices.indexOf(value)
    return select
  },
  bool: (c, value, set) => el('input', {type: 'checkbox', checked: value, onchange: e => set(e.target.checked)}),
  number: (c, value, set) => numberInput(value, set, {min: c.min, max: c.max, step: c.step}),
  line_width: (c, value, set) => numberInput(value, set, {min: c.min, max: c.max, step: c.step}),
  threshold: (c, value, set) => el('input', {type: 'text', value, oninput: e => set(e.target.value)}),
  color: (c, value, set) => {
    const picker = el('input', {type: 'color', value: value ?? '#000000', 'aria-label': c.label, onchange: e => { if (box) box.checked = true; set(e.target.value) }})
    if (!c.optional) return picker
    const label = checkbox('use', value !== null, on => set(on ? picker.value : null))
    const box = label.firstChild
    return el('div', {class: 'row'}, label, picker)
  },
  limits: (c, value, set) => {
    const now = [...value]
    const part = (i, text) => numberInput(now[i], v => { now[i] = v; set([...now]) }, {placeholder: text, 'aria-label': `${c.label}, ${text}`})
    return el('div', {class: 'row'}, part(0, 'min'), part(1, 'max'))
  },
  pair: (c, value, set) => {
    const now = [...value]
    const part = i => numberInput(now[i], v => { now[i] = v; set([...now]) },
      {placeholder: c.names[i], min: c.min, max: c.max, 'aria-label': `${c.label}, ${c.names[i]}`})
    return el('div', {class: 'row'}, part(0), part(1))
  },
  views: (c, value, set) => {
    const now = new Set(value)
    return el('div', {class: 'views'}, ...opts.views.map(v => checkbox(v.replace('_', ' '), now.has(v), on => {
      on ? now.add(v) : now.delete(v)
      set([...now])
    })))
  },
  cmap: (c, value, set) => {
    // without data the colors of the atlas are the default
    const none = c.default === null ? (file ? 'default' : 'distinct colors') : null
    let name = value?.replace(/_r$/, '') ?? '', reversed = !!value?.endsWith('_r')
    const strip = el('div', {class: 'strip', 'aria-hidden': 'true'})
    const paint = () => {
      const colors = [...(opts.cmap_colors[name || (file ? 'coolwarm' : '')] ?? [])]
      if (reversed && name) colors.reverse()
      strip.replaceChildren(...colors.map(color => { const i = el('i'); i.style.background = color; return i }))
    }
    const update = () => { paint(); set(name ? name + (reversed ? '_r' : '') : null) }
    const groups = Object.entries(opts.cmaps).filter(([g]) => file || g !== 'cmocean')
    const select = el('select', {'aria-label': c.label, onchange: e => { name = e.target.value; update() }},
      none ? el('option', {value: ''}, none) : null,
      ...groups.map(([g, names]) => el('optgroup', {label: g}, ...names.map(n => el('option', {value: n}, n)))))
    select.value = name
    paint()
    return el('div', {}, el('div', {class: 'row'}, select, checkbox('reverse', reversed, on => { reversed = on; update() })), strip)
  },
  word_or_number: (c, value, set) => {
    const number = numberInput(value === c.word ? null : value, v => { word.firstChild.checked = v === null; set(v ?? c.word) },
      {min: c.min, max: c.max, 'aria-label': c.label})
    const word = checkbox(c.word, value === c.word, on => { if (on) number.value = ''; set(on ? c.word : Number(number.value || 1)); if (!on) number.value ||= 1 })
    return el('div', {class: 'row'}, word, number)
  },
  node_color: (c, value, set) => {
    const fixed = !['strength', 'atlas'].includes(value)
    const picker = el('input', {type: 'color', value: fixed ? value : '#444444', 'aria-label': 'node color', hidden: !fixed, onchange: e => set(e.target.value)})
    const select = el('select', {'aria-label': c.label, onchange: e => { picker.hidden = e.target.value !== 'color'; set(picker.hidden ? e.target.value : picker.value) }},
      ...['strength', 'atlas', 'color'].map(v => el('option', {value: v}, v === 'color' ? 'one color' : v)))
    select.value = fixed ? 'color' : value
    return el('div', {class: 'row'}, select, picker)
  },
  contours: (c, value, set) => {
    const now = {...value}
    const update = part => { Object.assign(now, part); details.hidden = !now.on; set({...now}) }
    const details = el('div', {class: 'stack', hidden: !now.on},
      el('div', {class: 'row'},
        el('input', {type: 'color', value: now.color, 'aria-label': 'border color', onchange: e => update({color: e.target.value})}),
        numberInput(now.line_width, v => update({line_width: v}), {min: 0.1, max: 10, step: 0.1, 'aria-label': 'border width in mm'}), 'mm'),
      el('div', {class: 'row'}, checkbox('between empty regions', now.include_nan, on => update({include_nan: on}))))
    return el('div', {class: 'stack'}, el('div', {class: 'row'}, checkbox('draw', now.on, on => update({on}))), details)
  },
}

// ---------- rendering ----------

const settings = () => ({upload: file?.upload ?? null, plot: chosen.plot, atlas: chosen.atlas, column: chosen.column,
  options: values[chosen.plot] ?? {}, source})

let matchTimer
let matchKey
function changed() {
  const s = settings()
  $('stale').hidden = !drawn || drawn.key === JSON.stringify(s)
  // only these decide how the file fits
  const key = JSON.stringify([s.upload, s.plot, s.atlas, s.column])
  if (key === matchKey) return
  matchKey = key
  clearTimeout(matchTimer)
  matchTimer = setTimeout(showMatch, 50)
}

function setError(message, again) {
  $('error').hidden = !message
  $('error').replaceChildren(message ?? '', ...(again ? [' ', el('button', {type: 'button', class: 'link', onclick: again}, 'render again')] : []))
}

// renders on the server and reports the progress until it is done
async function run(request, kind) {
  $('render').disabled = true
  $('cancel').hidden = false
  $('progress').textContent = 'starting'
  setError(null)
  try {
    job = await post('render', {...request, scene: kind === 'scene'})
    const code = job.code
    while (['queued', 'running'].includes(job.state)) {
      $('progress').textContent = job.state === 'queued' ? `waiting, ${job.ahead > 1 ? `${job.ahead} figures` : 'one figure'} before yours`
        : `${job.downloading ? `downloading ${job.downloading.replace('-', ' ')}` : 'rendering'}, ${Math.round(job.seconds)} s`
      await new Promise(resolve => setTimeout(resolve, 400))
      job = await api(`jobs/${job.id}`)
    }
    return {...job, code}
  } finally {
    job = null
    $('progress').textContent = ''
    $('cancel').hidden = true
    $('render').disabled = $('render').dataset.blocked === 'yes'
  }
}

async function render() {
  if (job) return
  const request = settings(), key = JSON.stringify(request)
  try {
    const result = await run(request, 'figure')
    if (result.state === 'cancelled') { $('progress').textContent = 'cancelled'; return }
    if (result.state === 'failed') return setError(result.error, render)
    const url = `api/jobs/${result.id}/output`
    $('figure').className = 'drawn'
    $('figure').replaceChildren(el('img', {src: url, alt: `${request.plot} plot${request.atlas ? ` of ${request.atlas}` : ''}`}))
    $('download').href = url
    $('download').download = (file ? file.files[0].replace(/\.(csv|tsv|txt|npy|nii|gii)(\.gz)?$/i, '') : request.atlas) + `_${request.plot}.png`
    $('warnings').replaceChildren(...result.warnings.map(w => el('li', {}, w)))
    $('code').textContent = result.code
    $('code-section').hidden = $('tabs').hidden = false
    $('tab-scene').hidden = request.plot === 'voxelwise'
    drawn = {settings: structuredClone(request), key}
    changed()
    openTab('figure')
  } catch (e) { setError(e.message) }
}

function openTab(name) {
  for (const t of ['figure', 'scene']) {
    $('tab-' + t).setAttribute('aria-selected', t === name)
    $(t).hidden = t !== name
  }
  if (name === 'scene' && sceneKey !== drawn.key) renderScene()
}

async function renderScene() {
  if (job) return openTab('figure')
  const key = drawn.key
  $('scene').replaceChildren(el('p', {}, 'making the 3d view ...'))
  try {
    const result = await run(drawn.settings, 'scene')
    if (result.state !== 'done') {
      openTab('figure')
      return result.state === 'failed' ? setError(result.error) : null
    }
    const {showScene} = await import('./viewer.js')
    await showScene($('scene'), `api/jobs/${result.id}/output`)
    sceneKey = key
  } catch (e) { openTab('figure'); setError(e.message) }
}

// ---------- page ----------

function showTheme() { $('theme').textContent = document.documentElement.dataset.theme === 'dark' ? 'light mode' : 'dark mode' }
$('theme').onclick = () => {
  const theme = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'
  document.documentElement.dataset.theme = theme
  localStorage.setItem('theme', theme)
  showTheme()
}
showTheme()

$('file').onchange = e => upload(e.target.files)
$('add').onchange = e => upload(e.target.files, file.upload)
$('no-data').onclick = () => { file = null; $('upload-message').textContent = ''; showFile() }
$('reset').onclick = () => {
  file = null
  matchKey = null
  $('start').hidden = false
  $('loaded').hidden = $('plot-section').hidden = $('options-section').hidden = $('actions').hidden = true
}
$('column').onchange = e => { chosen.column = Number(e.target.value); changed() }
$('plot').onchange = e => {
  const fitting = file?.suggestions.find(s => s.plot === e.target.value)
  choose(fitting ?? {plot: e.target.value})
  for (const r of document.getElementsByName('suggestion')) r.checked = !!fitting && file.suggestions[r.value] === fitting
}
$('atlas').onchange = e => {
  chosen.atlas = e.target.value
  for (const r of document.getElementsByName('suggestion')) {
    const s = file.suggestions[r.value]
    r.checked = s.plot === chosen.plot && s.atlas === chosen.atlas
  }
  changed()
}
$('defaults').onclick = () => { values[chosen.plot] = {...start.options}; source = {...start.source}; showControls(); changed() }
$('side').onsubmit = e => { e.preventDefault(); if (!$('render').disabled) render() }
$('cancel').onclick = () => { if (job) api(`jobs/${job.id}`, {method: 'DELETE'}) }
$('tab-figure').onclick = () => openTab('figure')
$('tab-scene').onclick = () => openTab('scene')
$('copy').onclick = async () => {
  await navigator.clipboard.writeText($('code').textContent)
  $('copy').textContent = 'copied'
  setTimeout(() => { $('copy').textContent = 'copy' }, 1500)
}

// a file can be dropped anywhere on the page
addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over') })
addEventListener('dragleave', e => { if (!e.relatedTarget) $('drop').classList.remove('over') })
addEventListener('drop', e => { e.preventDefault(); $('drop').classList.remove('over'); upload(e.dataTransfer.files, file?.needs ? file.upload : null) })

try {
  opts = await api('options')
  $('file').accept = opts.types.join(',') + ',.gz'
  $('privacy').hidden = !opts.online
  $('privacy').textContent = `files up to ${opts.max_upload / 1e6} MB. they are kept on this server while you work, and deleted `
    + 'after an hour. do not upload anything that could identify a person.'
  $('samples').replaceChildren(...opts.samples.map(s => el('li', {},
    el('button', {type: 'button', class: 'link', onclick: () => load(api(`sample/${encodeURIComponent(s.name)}`, {method: 'POST'}), 'making the example ...')}, s.name),
    el('small', {}, s.text))))
} catch (e) { setError(e.message) }
