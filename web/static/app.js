// Uploads files, shows the options and displays what the server draws. All plotting happens in python.

const $ = id => document.getElementById(id)
let opts                 // what the server offers: plots, controls, atlases, colormaps
let file = null          // description of the uploaded file
let chosen = {}          // plot, atlas and its category, column, and whether names are renamed
let fit = null           // how the file fits the chosen plot and atlas
let values = {}          // changed options, per plot
let source = {}          // changed settings of the steps before the plot
let start = {}           // what "back to defaults" goes back to
let drawn = null         // the figure on the page: {settings, key}
let sceneKey = null      // settings the 3D view was made for
let job = null
let drawNext = false     // draw as soon as the file fits, for the examples
let shown = 0            // counts the files shown, so that a figure of an earlier one is not put on the page
// how much faster or slower this server draws than opts.seconds says, learned from its figures
let speed = Number(localStorage.getItem('speed')) || 1

// the columns of step 3. a control that is not named here is under 'look'
const GROUPS = {
  views: ['views'],
  colors: ['cmap', 'vminmax', 'lut', 'threshold', 'cbar', 'nan_color', 'nan_alpha', 'orientation_coloring',
           'shared_hemisphere_colors', 'atlas_color_seed', 'edge_cmap', 'edge_vminmax', 'edge_color', 'node_color',
           'node_cmap', 'node_vminmax'],
  look: [],
  'edges and nodes': ['edge_threshold', 'directed', 'edge_alpha', 'edge_thickness', 'edge_scaling', 'edge_curve', 'node_size'],
  'names and size': ['labels', 'label_style', 'layout', 'figsize', 'zoom'],
}
const groupOf = c => Object.keys(GROUPS).find(g => GROUPS[g].includes(c.param)) ?? 'look'
const PRESETS = {'all 8': null, 'lateral and medial': ['left_lateral', 'right_lateral', 'left_medial', 'right_medial'],
                 'left only': ['left_lateral', 'left_medial'], 'right only': ['right_lateral', 'right_medial']}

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
// keepalive: the request still goes out when the tab is closing
const quietly = (path, method) => api(path, {method, keepalive: true}).catch(() => {})

// ---------- step 1: the file ----------

// a message about the file, on the first page or in step 1
function say(text, kind = 'quiet') {
  const box = $('work').hidden ? $('upload-message') : $('file-message')
  box.className = kind
  box.textContent = text
}

async function load(request, text, draw = false) {
  say(text)
  try {
    const old = file
    file = await request
    if (old) quietly(`upload/${old.upload}`, 'DELETE')
    drawNext = draw
    showFile()
  } catch (e) { say(e.message, 'bad') }
  for (const id of ['file', 'add']) $(id).value = ''
}

function upload(files, addTo) {
  if (!files.length) return
  const form = new FormData()
  for (const f of files) form.append('files', f)
  load(api('upload' + (addTo ? `?add_to=${addTo}` : ''), {method: 'POST', body: form}), 'reading the file ...')
}

function showFile() {
  clearResult()
  for (const id of ['upload-message', 'file-message']) $(id).textContent = ''
  $('start').hidden = true
  $('work').hidden = false
  document.querySelector('main').classList.add('working')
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
  $('plot').replaceChildren(...plots.map(p => el('option', {value: p}, typeName(p))))
  $('problem').hidden = !file?.problem
  $('problem').textContent = file?.problem ?? ''
  // step 2 is open when there is no suggestion to take
  openStep2(!file?.suggestions.length)
  choose(file?.suggestions[0] ?? file?.closest ?? {plot: plots[0]})
  scrollTo(0, 0)
}

// ---------- step 2: what to draw ----------

function openStep2(open) {
  $('plot-editor').hidden = !open
  $('plot-toggle').setAttribute('aria-expanded', open)
  $('plot-toggle').textContent = open ? 'close' : 'change'
}

// the type menu says which atlas fits the file best for each type
function typeName(p) {
  if (!file) return p
  const best = file.fits.find(f => f.plot === p)
  if (best) return `${p} · ${best.atlas}, ${best.fit}`
  if (file.fits.length) return `${p} · no names match`
  return file.suggestions[0]?.plot === p ? `${p} (suggested)` : p
}

function choose(suggestion) {
  chosen.plot = suggestion.plot
  chosen.atlas = suggestion.atlas ?? null
  chosen.category = suggestion.category ?? null
  chosen.rename = false
  start = suggestion
  values[chosen.plot] = {...start.options}
  source = {...start.source}
  $('plot').value = chosen.plot
  showAtlases()
  showReason()
  showControls()
  changed()
}

function showAtlases() {
  const categories = opts.categories[chosen.plot]
  $('atlas-field').hidden = $('atlas-names').hidden = !categories
  if (!categories) return
  // the category is part of the value, as aal3 is cortical and subcortical
  const option = (c, name, text) => el('option', {value: `${c}/${name}`}, text)
  const both = categories.length > 1
  const fits = (file?.fits ?? []).filter(f => f.plot === chosen.plot)
  const fitting = new Set(fits.map(f => `${f.category}/${f.atlas}`))
  const groups = fits.length ? [el('optgroup', {label: 'fit your file'},
    ...fits.map(f => option(f.category, f.atlas, `${f.atlas}${both ? ` (${f.category})` : ''} · ${f.fit}`)))] : []
  for (const c of categories) {
    const items = opts.atlases[c].filter(a => !fitting.has(`${c}/${a.name}`)).map(a => option(c, a.name, `${a.name} (${a.regions})`))
    if (items.length) groups.push(fits.length || both ? el('optgroup', {label: fits.length ? `other ${c} atlases` : c}, ...items) : items)
  }
  $('atlas').replaceChildren(...groups.flat())
  chosen.atlas ??= opts.default_atlas[chosen.plot]
  chosen.category ??= categories.find(c => opts.atlases[c].some(a => a.name === chosen.atlas))
  $('atlas').value = `${chosen.category}/${chosen.atlas}`
  showAtlasNames()
}

// why the chosen plot and atlas fit, as the suggestion said it
function showReason() {
  const same = s => s.plot === chosen.plot && (s.atlas ?? null) === chosen.atlas && (!s.category || s.category === chosen.category)
  $('reason').textContent = (file?.fits.find(same) ?? file?.suggestions.find(same))?.reason ?? ''
}

// the names of the atlas, read when the list is opened
function showAtlasNames() {
  const box = $('atlas-names'), path = `atlas/${chosen.plot}/${encodeURIComponent(chosen.atlas)}`, query = `?category=${chosen.category}`
  const unit = chosen.plot === 'tracts' ? 'tract' : 'region'
  box.open = false
  box.querySelector('summary').textContent = `${unit} names of ${chosen.atlas}`
  box.querySelector('ul').replaceChildren()
  $('template').href = `api/${path}/template.csv${query}`
  box.ontoggle = async () => {
    const list = box.querySelector('ul')
    if (!box.open || list.childElementCount) return
    try { list.replaceChildren(...(await api(path + query)).map(n => el('li', {}, n))) }
    catch (e) { list.replaceChildren(el('li', {class: 'bad'}, e.message)) }
  }
}

// the folded step 2 in one line
function showSummary() {
  const m = fit
  const how = !file || !m ? ''
    : m.error ? 'does not fit, see below'
    : m.how === 'order' ? 'the rows in the order of the atlas'
    : m.known == null ? ''
    : m.known === m.names ? `all ${m.names} names match` : `${m.known} of ${m.names} names match`
  $('plot-summary').replaceChildren(chosen.plot + (chosen.atlas ? `, on ${chosen.atlas}` : ''),
    how ? el('span', {class: m.error ? 'bad' : 'quiet'}, ` · ${how}`) : '')
}

// how the names or rows of the file fit the atlas
let matchRequest = 0
async function showMatch() {
  const request = ++matchRequest
  const box = $('match')
  if (!file) { box.replaceChildren(); $('render').disabled = !!job; return }
  let m
  try { m = await post('match', settings()) } catch (e) { m = {error: e.message, notes: [], unknown: [], missing: [], renames: []} }
  if (request !== matchRequest) return  // a newer one is on its way
  fit = m
  showSummary()
  box.replaceChildren()
  if (m.error) box.append(el('p', {class: 'bad'}, m.error))
  for (const note of m.notes) box.append(el('p', {class: 'warn'}, note))
  const unit = chosen.plot === 'tracts' ? 'tract' : 'region'
  const count = (n, word) => `${n} ${word}${n === 1 ? '' : 's'}`
  const rename = on => () => { chosen.rename = on; changed() }
  const pairs = () => el('ul', {}, ...m.renames.map(r => el('li', {}, `${r.name} → ${r.to}`)))
  if (m.renamed) box.append(el('details', {},
    el('summary', {}, `${count(m.renames.length, 'name')} renamed as in ${chosen.atlas}`), pairs(),
    el('button', {type: 'button', class: 'link', onclick: rename(false)}, 'undo')))
  else if (m.renames.length) box.append(el('div', {class: 'rename'},
    el('p', {}, `${count(m.renames.length, 'name')} ${m.renames.length === 1 ? 'is' : 'are'} written differently in ${chosen.atlas}, and left out unless renamed:`),
    pairs(), el('button', {type: 'button', onclick: rename(true)}, 'rename')))
  if (m.unknown.length) box.append(el('details', {open: true},
    el('summary', {}, `${count(m.unknown.length, 'name')} not in ${chosen.atlas}, left out`),
    el('ul', {}, ...m.unknown.map(u => el('li', {}, u.name + (u.hint ? ` (${u.hint}?)` : ''))))))
  if (m.missing.length) box.append(el('details', {},
    el('summary', {}, `${count(m.missing.length, unit)} of ${chosen.atlas} without data`),
    el('ul', {}, ...m.missing.map(r => el('li', {}, r)))))
  // what needs a look opens step 2
  if (m.error || m.notes.length || m.unknown.length || (m.renames.length && !m.renamed)) openStep2(true)
  $('render').dataset.blocked = m.error ? 'yes' : ''
  $('render').disabled = !!m.error || !!job
  if (drawNext && !m.error && !job) render()
  drawNext = false
}

// ---------- step 3: how it looks ----------

const sourceKind = () => !file ? null
  : chosen.plot === 'vertexwise' && (file.kind === 'nifti' || file.builtin_mesh) ? 'surface'
  : chosen.plot === 'tracts' && file.kind === 'nifti' ? 'tracts' : null

function visibleControls() {
  const when = file ? 'data' : 'nodata'
  let before = opts.sources[sourceKind()] ?? []
  // values that are on the surface already are not sampled
  if (file?.kind === 'gifti') before = before.filter(c => c.param === 'surface')
  const now = values[chosen.plot] ?? {}
  const own = opts.plots[chosen.plot].controls.filter(c => (!c.when || c.when === when) && (!c.needs || now[c.needs])
    && !(now.lut === 'auto' && ['cmap', 'vminmax'].includes(c.param)))
  return [...before.map(c => ({...c, store: source})), ...own.map(c => ({...c, store: values[chosen.plot]}))]
}

function showControls() {
  values[chosen.plot] ??= {}
  const field = c => {
    const set = v => {
      c.store[c.param] = v
      if (c.param === 'lut' || opts.plots[chosen.plot].controls.some(o => o.needs === c.param)) showControls()
      changed()
    }
    const value = c.param in c.store ? c.store[c.param] : c.default
    const widget = widgets[c.kind](c, value, set)
    // these say what they are themselves
    if (['bool', 'views', 'contours'].includes(c.kind)) return widget
    // a label can only belong to one input
    const group = ['contours', 'limits', 'pair', 'cmap', 'word_or_number', 'node_color', 'color'].includes(c.kind) || widget.getAttribute('role') === 'group'
    return el(group ? 'div' : 'label', {class: 'field', ...(group ? {role: 'group', 'aria-label': c.label} : {})}, el('span', {}, c.label), widget)
  }
  const controls = visibleControls()
  // in the order of GROUPS, the others in the order of the plot's controls
  const place = (g, c) => GROUPS[g].indexOf(c.param)
  $('controls').replaceChildren(...Object.keys(GROUPS).map(g => [g, controls.filter(c => groupOf(c) === g).sort((a, b) => place(g, a) - place(g, b))])
    .filter(([, list]) => list.length).map(([g, list]) => el('fieldset', {}, el('legend', {}, g), ...list.map(field))))
}

const show = v => v === null ? 'none' : v === true ? 'on' : v === false ? 'off' : String(v)
const numberInput = (value, set, attrs = {}) => el('input', {
  type: 'number', step: 'any', ...attrs, value: value ?? null,
  oninput: e => set(e.target.value === '' ? null : Number(e.target.value))
})
const checkbox = (text, checked, set) => el('label', {class: 'tick'}, el('input', {type: 'checkbox', checked, onchange: e => set(e.target.checked)}), text)
// buttons of which one is pressed
const pressed = (buttons, i) => buttons.forEach((b, j) => b.setAttribute('aria-pressed', i === j))

const widgets = {
  choice: (c, value, set) => {
    const names = c.choices.map((v, i) => c.names?.[i] ?? show(v))
    // a few short choices are buttons, so that all are seen at once
    if (c.choices.length <= 3 && names.join('').length <= 20) {
      const buttons = names.map((name, i) => el('button', {type: 'button', onclick: () => { pressed(buttons, i); set(c.choices[i]) }}, name))
      pressed(buttons, c.choices.indexOf(value))
      return el('div', {class: 'seg', role: 'group'}, ...buttons)
    }
    const select = el('select', {onchange: e => set(c.choices[e.target.value])}, ...names.map((name, i) => el('option', {value: i}, name)))
    select.value = c.choices.indexOf(value)
    return select
  },
  bool: (c, value, set) => checkbox(c.label, value, set),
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
    return el('div', {class: 'row'}, part(0, 'min'), 'to', part(1, 'max'))
  },
  pair: (c, value, set) => {
    const now = [...value]
    const part = i => numberInput(now[i], v => { now[i] = v; set([...now]) },
      {placeholder: c.names[i], min: c.min, max: c.max, 'aria-label': `${c.label}, ${c.names[i]}`})
    return el('div', {class: 'row'}, part(0), '×', part(1))
  },
  views: (c, value, set) => {
    let now = new Set(value)
    const presets = Object.values(PRESETS).map(v => v ?? opts.views)
    const mark = () => {
      boxes.forEach((b, i) => { b.checked = now.has(opts.views[i]) })
      pressed(buttons, presets.findIndex(p => p.length === now.size && p.every(v => now.has(v))))
    }
    const update = () => { mark(); set(opts.views.filter(v => now.has(v))) }
    const buttons = Object.keys(PRESETS).map((name, i) => el('button', {type: 'button', onclick: () => { now = new Set(presets[i]); update() }}, name))
    const boxes = opts.views.map(v => el('input', {type: 'checkbox', onchange: e => { e.target.checked ? now.add(v) : now.delete(v); update() }}))
    mark()
    return el('div', {class: 'views', role: 'group', 'aria-label': c.label},
      el('div', {class: 'presets'}, ...buttons),
      el('div', {class: 'boxes'}, ...boxes.map((b, i) => el('label', {}, b, opts.views[i].replace('_', ' ')))))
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
    const details = el('div', {class: 'stack indent', hidden: !now.on},
      el('div', {class: 'row'},
        el('input', {type: 'color', value: now.color, 'aria-label': 'border color', onchange: e => update({color: e.target.value})}),
        numberInput(now.line_width, v => update({line_width: v}), {min: 0.1, max: 10, step: 0.1, 'aria-label': 'border width in mm'}), 'mm'),
      checkbox('also between empty regions', now.include_nan, on => update({include_nan: on})))
    return el('div', {class: 'stack', role: 'group', 'aria-label': c.label}, checkbox(c.label, now.on, on => update({on})), details)
  },
}

// rough seconds of the next figure, before this server's speed
function estimate() {
  const t = opts.seconds, now = values[chosen.plot] ?? {}
  const views = (now.views ?? opts.views).length
  const each = chosen.plot === 'tracts' ? t.tracts[chosen.atlas?.split('_').pop()] ?? t.tracts.medium : t.view[chosen.plot]
  return t.start[chosen.plot] + views * (each + (now.labels ? t.labels : 0))
}
const roughly = s => s < 50 ? `about ${Math.max(5, Math.round(s / 5) * 5)} s` : `about ${Math.round(s / 60) || 1} minute${s >= 90 ? 's' : ''}`
function showEstimate() { if (!job) $('progress').textContent = roughly(estimate() * speed) }

// ---------- rendering ----------

const settings = () => ({upload: file?.upload ?? null, plot: chosen.plot, atlas: chosen.atlas, category: chosen.category,
  column: chosen.column, rename: chosen.rename, options: values[chosen.plot] ?? {}, source})

let matchTimer
let matchKey
function changed() {
  const s = settings()
  $('stale').hidden = !drawn || drawn.key === JSON.stringify(s)
  showEstimate()
  // only these decide how the file fits
  const key = JSON.stringify([s.upload, s.plot, s.atlas, s.category, s.column, s.rename])
  if (key === matchKey) return
  matchKey = key
  fit = null
  showSummary()
  clearTimeout(matchTimer)
  matchTimer = setTimeout(showMatch, 50)
}

function setError(message, again) {
  $('error').hidden = !message
  $('error').replaceChildren(message ?? '', ...(again ? [' ', el('button', {type: 'button', class: 'link', onclick: again}, 'render again')] : []))
}

// renders on the server and reports the progress until it is done. a new file stops it (see clearResult)
async function run(request, kind) {
  $('render').disabled = true
  $('cancel').hidden = false
  $('progress').textContent = 'starting'
  setError(null)
  const now = shown
  let status = null, downloaded = false
  try {
    const first = await post('render', {...request, scene: kind === 'scene'})
    if (now !== shown) { api(`jobs/${first.id}`, {method: 'DELETE'}); return {state: 'cancelled'} }
    status = job = first
    while (['queued', 'running'].includes(status.state)) {
      downloaded ||= !!status.downloading
      $('progress').textContent = status.state === 'queued' ? `waiting, ${status.ahead > 1 ? `${status.ahead} figures` : 'one figure'} before yours`
        : `${status.downloading ? `downloading ${status.downloading.replace('-', ' ')}` : 'rendering'}, ${Math.round(status.seconds)} s`
      await new Promise(resolve => setTimeout(resolve, 400))
      const next = await api(`jobs/${status.id}`)
      if (job !== status) return {state: 'cancelled'}
      status = job = next
    }
    return {...status, code: first.code, downloaded}
  } finally {
    // the page is left as it is if a render of a new file has started since
    if (!job || job === status) {
      job = null
      $('cancel').hidden = true
      $('render').disabled = $('render').dataset.blocked === 'yes'
      showEstimate()
    }
  }
}

async function render() {
  if (job) return
  const request = settings(), key = JSON.stringify(request), now = shown, expected = estimate()
  try {
    const result = await run(request, 'figure')
    if (now !== shown) return
    if (result.state === 'cancelled') { $('progress').textContent = 'cancelled'; return }
    if (result.state === 'failed') return setError(result.error, render)
    // a download of the atlas says nothing about the speed
    if (!result.downloaded) {
      const ratio = result.seconds / expected
      speed = Math.min(10, Math.max(0.05, localStorage.getItem('speed') ? (speed + ratio) / 2 : ratio))
      localStorage.setItem('speed', speed)
      showEstimate()
    }
    // kept in the page, as the server deletes it after a while
    const response = await fetch(`api/jobs/${result.id}/output`)
    if (!response.ok) throw new Error('the figure could not be loaded. render it again.')
    const figure = await response.blob()
    if (now !== shown) return
    URL.revokeObjectURL($('download').href)
    const url = URL.createObjectURL(figure)
    $('figure').className = 'drawn'
    $('figure').replaceChildren(el('img', {src: url, alt: `${request.plot} plot${request.atlas ? ` of ${request.atlas}` : ''}`}))
    $('download').href = url
    $('download').download = (file ? file.files[0].replace(/\.(csv|tsv|txt|npy|nii|gii)(\.gz)?$/i, '') : request.atlas) + `_${request.plot}.png`
    $('warnings').replaceChildren(...result.warnings.map(w => el('li', {}, w)))
    $('code').textContent = result.code
    $('tabs').hidden = false
    $('tab-scene').hidden = request.plot === 'voxelwise'
    drawn = {settings: structuredClone(request), key}
    changed()
    openTab('figure')
  } catch (e) { setError(e.message) }
}

// the figure, 3D view and code of an earlier file
function clearResult() {
  shown++
  if (job) api(`jobs/${job.id}`, {method: 'DELETE'})
  job = null
  $('cancel').hidden = true
  drawn = sceneKey = fit = null
  setError(null)
  $('figure').className = ''
  $('figure').replaceChildren(el('p', {class: 'quiet'}, 'the figure will be shown here. choose how it looks below, then press plot.'))
  $('scene').replaceChildren()
  $('warnings').replaceChildren()
  $('tabs').hidden = $('stale').hidden = true
  openTab('figure')
}

const PANELS = {figure: 'figure', scene: 'scene', code: 'code-panel'}
function openTab(name) {
  for (const [t, panel] of Object.entries(PANELS)) {
    $('tab-' + t).setAttribute('aria-selected', t === name)
    $(panel).hidden = t !== name
  }
  if (name === 'scene' && drawn && sceneKey !== drawn.key) renderScene()
}

async function renderScene() {
  if (job) return openTab('figure')
  const key = drawn.key
  $('scene').replaceChildren(el('p', {}, `making the 3d view, ${roughly(opts.seconds.scene * speed)} ...`))
  try {
    const result = await run(drawn.settings, 'scene')
    if (result.state !== 'done') {
      openTab('figure')
      return result.state === 'failed' ? setError(result.error) : null
    }
    const {showScene} = await import('./viewer.js')
    await showScene($('scene'), `api/jobs/${result.id}/output`, {note: 'drag to rotate, scroll to zoom. the color bar is in the figure.'})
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
$('no-data').onclick = () => { file = null; showFile() }
function startOver() {
  clearResult()
  if (file) quietly(`upload/${file.upload}`, 'DELETE')
  file = null
  matchKey = null
  $('start').hidden = false
  $('work').hidden = true
  document.querySelector('main').classList.remove('working')
}
$('reset').onclick = startOver
$('column').onchange = e => { chosen.column = Number(e.target.value); changed() }
$('plot-toggle').onclick = () => openStep2($('plot-editor').hidden)
$('plot').onchange = e => {
  const p = e.target.value
  choose(file?.suggestions.find(s => s.plot === p) ?? file?.fits.find(f => f.plot === p) ?? {plot: p})
}
$('atlas').onchange = e => {
  [chosen.category, chosen.atlas] = e.target.value.split('/')
  chosen.rename = false
  showAtlasNames()
  showReason()
  changed()
}
$('defaults').onclick = () => { values[chosen.plot] = {...start.options}; source = {...start.source}; showControls(); changed() }
$('work').onsubmit = e => { e.preventDefault(); if (!$('render').disabled) render() }
$('cancel').onclick = () => { if (job) api(`jobs/${job.id}`, {method: 'DELETE'}) }
for (const t of Object.keys(PANELS)) $('tab-' + t).onclick = () => openTab(t)
$('copy').onclick = async () => {
  await navigator.clipboard.writeText($('code').textContent)
  $('copy').textContent = 'copied'
  setTimeout(() => { $('copy').textContent = 'copy' }, 1500)
}

// a closed tab leaves nothing behind: its render is stopped and its file deleted
addEventListener('pagehide', () => {
  if (job) quietly(`jobs/${job.id}`, 'DELETE')
  if (file) quietly(`upload/${file.upload}`, 'DELETE')
})
// back to the page from another one, but its file was deleted on the way out
addEventListener('pageshow', e => {
  if (!e.persisted || !file) return
  startOver()
  say('the file was deleted when you left the page. choose it again.')
})

// a file can be dropped anywhere on the page
addEventListener('dragover', e => { e.preventDefault(); $('drop').classList.add('over') })
addEventListener('dragleave', e => { if (!e.relatedTarget) $('drop').classList.remove('over') })
addEventListener('drop', e => { e.preventDefault(); $('drop').classList.remove('over'); upload(e.dataTransfer.files, file?.needs ? file.upload : null) })

try {
  opts = await api('options')
  $('file').accept = opts.types.join(',') + ',.gz'
  $('privacy').hidden = !opts.online
  $('privacy').textContent = `files up to ${opts.max_upload / 1e6} MB. they are deleted when you close the page, or after `
    + `${opts.keep / 60} minutes without use. do not upload anything that could identify a person.`
  $('samples').replaceChildren(...opts.samples.map(s => el('li', {},
    el('button', {type: 'button', onclick: () => load(api(`sample/${encodeURIComponent(s.name)}`, {method: 'POST'}), 'making the example ...', true)},
      s.picture ? el('img', {src: `pictures/${encodeURIComponent(s.name)}.png`, alt: ''}) : null, el('b', {}, s.name), el('small', {}, s.text)))))
} catch (e) { say(e.message, 'bad') }
