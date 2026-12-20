// the page about the server: how busy it is now, the last 24 hours, and the totals if the server keeps them

const $ = id => document.getElementById(id)
const figures = n => `${n} figure${n === 1 ? '' : 's'}`
const time = s => s === null ? '-' : s < 60 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : `${Math.round(s / 3600)} h`
// this server's speed, as the main page learned it from its figures
const speed = Number(localStorage.getItem('speed')) || 1

function el(tag, text = '', ...children) {
  const node = document.createElement(tag)
  node.append(text, ...children)
  return node
}

function numbers(id, values) {
  $(id).replaceChildren(...Object.entries(values).map(([name, value]) => el('div', '', el('dt', name), el('dd', value.toLocaleString()))))
}

const table = (id, rows) => $(id).replaceChildren(...rows.map(([name, n]) => el('tr', '', el('td', name), el('td', n.toLocaleString()))))

// a column for each [name, number]. labels: what to write under some of them
function chart(id, rows, labels = []) {
  const box = $(id), most = Math.max(...rows.map(r => r[1]), 1)
  if (!box.childElementCount) {
    box.append(el('div'), el('div'), el('p'))
    box.children[0].className = 'lines'
    box.children[1].className = 'bars'
    box.children[2].className = 'tip'
    box.children[2].hidden = true
    box.children[1].onpointerleave = () => { box.children[2].hidden = true }
  }
  const [lines, bars, tip] = box.children
  // lines at whole numbers, four at most
  let step = 1
  for (let i = 0; most / step > 4; i++) step = [1, 2, 5][i % 3] * 10 ** Math.floor(i / 3)
  const top = Math.ceil(most / step) * step
  lines.replaceChildren(...Array.from({length: top / step + 1}, (_, i) => {
    const line = el('span', (i * step).toLocaleString())
    line.style.bottom = `${i * step / top * 100}%`
    return line
  }))
  bars.style.setProperty('--columns', rows.length)
  while (bars.childElementCount < rows.length) bars.append(el('i'))
  rows.forEach(([name, n], i) => {
    const bar = bars.children[i]
    bar.style.setProperty('--height', `${n / top * 100}%`)
    bar.replaceChildren(...(labels[i] ? [el('small', labels[i])] : []))
    bar.onpointerenter = bar.onpointerdown = () => {
      tip.textContent = `${name}: ${figures(n)}`
      tip.style.left = `clamp(80px, ${bar.offsetLeft + bar.offsetWidth / 2}px, 100% - 80px)`
      tip.hidden = false
    }
  })
}

// a table with a bar in each row
function list(id, rows) {
  const most = Math.max(...rows.map(r => r[1]), 1)
  $(id).replaceChildren(...rows.map(([name, n]) => {
    const bar = el('i')
    bar.style.width = `${n / most * 100}%`
    return el('tr', '', el('td', name, bar), el('td', n.toLocaleString()))
  }))
}

function showNow(s) {
  const [title, text] = !s ? ['the server does not answer', 'it may be starting again. this page asks every 10 seconds.']
    : s.full ? ['full now', `${figures(s.ahead)} in the queue. try again in a minute.`]
    : s.ahead ? [`${figures(s.ahead)} in the queue`, `a new one would start in about ${time(Math.max(5, Math.round(s.wait * speed / 5) * 5))}.`]
    : ['free now', 'a new figure starts at once.']
  $('now').firstChild.textContent = title
  $('now').lastChild.textContent = text
}

function showDay(s) {
  numbers('day', {'figures drawn': s.done, 'usual time to draw': time(s.took), 'usual wait': time(s.waited), 'longest wait': time(s.longest),
                  'failed': s.failed, 'turned away, queue full': s.refused})
  const clock = hoursAgo => new Date(Date.now() - hoursAgo * 3600e3).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})
  const rows = s.hours.map((n, i) => [`${clock(24 - i)} to ${clock(23 - i)}`, n])
  chart('hours', rows)
  table('hours-table', rows)
  $('started').textContent = new Date(s.since * 1000).toLocaleString([], {day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit'})
}

function showTotals(t) {
  $('totals').hidden = false
  $('since').textContent = new Date(t.since).toLocaleDateString([], {day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC'})
  numbers('all', {'figures drawn': t.done, 'page opened': t.opened, 'time spent drawing': time(t.drawing), 'average wait': time(t.waited), 'longest wait': time(t.longest),
                  'failed': t.failed, 'turned away, queue full': t.refused})
  const month = (m, style) => new Date(m).toLocaleDateString([], {month: style, year: 'numeric', timeZone: 'UTC'})
  const rows = t.months.map(([m, n]) => [month(m, 'long'), n]), every = Math.ceil(rows.length / 6)
  chart('months', rows, t.months.map(([m], i) => i % every ? '' : month(m, 'short')))
  table('months-table', rows)
  list('plots', t.plots)
  list('atlases', t.atlases)
}

const get = path => fetch('api/' + path).then(r => r.ok ? r.json() : null).catch(() => null)
async function update() {
  if (document.hidden) return
  const s = await get('server')
  showNow(s)
  if (!s) return
  $('serve').hidden = !s.online
  showDay(s)
}
update()
setInterval(update, 10000)
addEventListener('visibilitychange', update)

const totals = await get('totals')
if (totals) showTotals(totals)
