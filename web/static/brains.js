// the outline of yabplot's brain (midthickness) in each view, for the picture shown while a figure is drawn

const SHAPES = {
  side: [195.1, 139.0, 'M117.9 0L121.9 0.4L134.4 6.1L138.2 9L141.6 14.3L148.3 16.3L150.9 17.7L153 19.6L162.1 30.7L170.2 36.4L175.5 41.7L176.8 44L177.9 48.4L185.1 59.4L194.7 80.7L195.1 83.3L194.7 87.3L192 95L190.7 100.6L189.6 102.4L188.2 103.3L186.9 103.3L182.9 102.1L176.2 104.2L170.2 103.3L167.6 103.3L160.6 105.2L148.6 107.1L134 110.3L126.6 113.3L112.6 117.7L104.9 121.1L98.4 125.6L86.2 137.1L84 138.5L81.9 139L79.4 138.9L76.6 138.3L74.3 137.3L68 133.5L65.4 132.9L60.3 132.6L57 130.5L55.3 128.2L54.3 124.2L54.3 121.4L55.5 116.9L55.1 115.9L53.9 115.8L42.9 117.9L37.7 118.2L33.6 117.9L13.7 113.5L11.4 112.6L9.2 110.7L6.3 106.8L1.8 98L0.6 94.4L0 90.2L0.6 82L1.8 73.9L5.3 62L8.1 55.4L10.3 51.4L17.8 40.7L20.9 37.4L28 31.3L37.2 24.9L55.2 15.4L73.4 7.5L77.2 6.7L82.6 7.1L90.2 5.6L94.2 4.1L99.3 1.4L101.9 0.6L104 0.6L106.3 1L111.7 3.2L114.6 0.7z'],
  above: [153.5, 195.2, 'M85.6 0L88.9 0.1L97.3 2.3L100.9 4.1L104 7.2L113 8.9L116 10.4L119.2 13.2L124.4 20L126.6 23.9L130 31.5L133.5 34.3L135.3 36.4L138.4 43.6L139.1 47.6L138.8 55.6L137.5 61.4L141.2 66.7L144 68.3L145.1 69.6L145.9 71.9L146.2 75.7L149 82.9L151 85.2L151.7 86.4L151.8 90.7L153.1 97.9L153.5 108L152.8 113.7L149.8 126.3L147 133L144.2 137.4L140.8 140.9L138.5 144.2L134.8 146.8L131.7 150.4L130.2 153.3L130.1 154.4L131.4 157.4L131.8 160L131.3 162.7L129.8 166.2L126.8 170.3L124.8 172.3L115.3 179.2L111 184.7L108.5 187.3L101.6 191.3L96.6 193.2L94.3 193.3L92 192.8L88.3 190.6L86.2 188.8L83.9 186.2L82.6 184L80.2 176.9L79.3 172.2L79.1 166.6L80.1 155.2L79.3 147.6L79.6 143.7L81 135.7L79.5 132.6L79.1 126.7L76.9 123.8L76 123.7L73 127.6L72.7 133.4L70.8 137.2L72.9 147.4L73.2 152.3L72.7 158.2L73.9 164L74 172.3L74.4 181.4L74 184.2L73.1 186.7L71.4 189.7L68.1 193.4L66 194.8L63.6 195.2L57.6 194.5L46.8 190.6L44.7 189L41.9 185.3L39.8 183.3L27 174.4L24.3 171.3L22.5 167.4L22.4 164.7L23.6 160.7L22.8 157.4L22.8 153.2L21.6 152.4L15.8 150.6L12 148.2L8.1 143.7L5 138.3L4.1 135.3L3.3 129L0.8 118.3L0.1 112L0 105.4L1 99.3L2.2 95.2L1.1 91.9L1.2 89.2L2.2 87.1L5.8 83.9L6.6 82.6L7.8 78L7 74L7.3 72L8.6 70.3L11.7 68.7L15.6 63L14 58.3L14.1 49.4L14.3 46.9L16.5 39.4L19.3 34.3L23.6 30.6L27 22.6L30.8 16.5L33.4 14L39.4 10.2L42.8 8.7L50.2 6.9L53.3 4.3L57 2.3L64.2 0.3L66.6 0.2L68.3 0.8L70.2 2.8L71.3 6.2L71.4 13.2L72.9 22.7L73 39.7L74.2 43.3L75 43.9L77.7 41.2L78.1 40.2L78 26.4L78.9 21L81 12.9L80.2 7.7L80.3 5.4L81.1 3.4L82.5 1.6L84 0.4z'],
  front: [153.4, 140.7, 'M63.4 0L66.3 0.2L69 1.5L72.4 4.6L74.8 8.6L74.8 11.6L73.4 16.9L73.1 25.7L72.3 29.9L72.6 38.3L74 41.9L75.2 47.3L75.3 49.3L74.8 54.7L77.6 57.5L78.6 57.3L80 55.3L79.4 50.2L79.5 46.9L80.2 42.7L81.8 38.9L81.3 18.7L80.2 12.3L80.3 9.6L81.5 6.6L83.6 3.8L86.6 1.8L89.1 1L91.7 1L95.9 1.9L110 7.1L124.3 14.2L129.2 17.3L133 21L139.6 29.7L140.8 32.3L142.3 37L144.8 41L149.1 50.9L152.1 63.4L152.5 68.3L152 72.7L153.1 76.4L153.4 79.3L153.3 82L152.6 85L150 90.3L150.2 94.3L151.6 100.6L151.7 102.7L149.7 109.2L144.3 117.7L142.9 121.9L141.3 125.2L137.4 131.1L134.1 134.4L128.6 137.8L124.1 139L116.1 140L112.3 139.5L105 134.6L103.1 132L102.2 129L99.3 126.3L97.1 122L96.8 118.9L98.3 116.2L98.3 115.1L97.3 115.1L93.7 117.6L91.9 118.2L90.3 117.8L88 115.6L86.7 115.2L83.4 118.6L82.6 118.9L81.7 118.8L80.9 117.9L80.4 116.3L80.7 110L77.4 105L76.3 106.2L74.5 109.7L75.6 117.6L75.3 119.4L74.6 120.5L73.4 120.7L72.1 120L69 115.6L68.1 114.9L66.9 115.1L64.3 117L62.7 117.3L60.4 116.6L57 114.4L55.6 114.3L55.2 115.3L57.2 118.2L57.8 120.3L57.7 121.6L56.6 124.9L53.2 129.4L51.9 133.3L50.3 135.3L44.7 139.6L42.4 140.5L39 140.7L27.9 139.1L25.7 138.4L22.3 136.3L17.8 132.4L14 126.4L11.3 120.7L6 113.3L2 105.2L1.2 101.4L1 97.7L2.6 90L0.6 84.7L0 81.6L0 79.4L1.7 71.4L1.5 66.3L2.1 61.7L5.1 51.3L5.8 44.4L8.6 37.9L10.3 35.7L13.2 33.2L15.7 28.6L20.2 22.2L22.8 19.3L26.1 16.6L36.1 11.1L54.4 2.7L59 1z'],
}
// the shape of each view, and whether it is seen from the other side
const VIEWS = {
  left_lateral: ['side'], right_lateral: ['side', true], left_medial: ['side', true], right_medial: ['side'],
  superior: ['above'], inferior: ['above', true], anterior: ['front'], posterior: ['front', true],
}

// how far down the atlases reach that go further than the brain, in mm. the brain ends at 46, and its _cb surfaces at 70
const BELOW = {aal3: 62, diedrichsen2009: 66, xtract: 72, bundleseg: 69, hcp1065: 53}

// where yabplot's camera puts the brain in a part of the figure (x, y, w, h): the middle and the size of its outline.
// the camera looks at the middle of everything drawn, and the height it shows is the diagonal of the box around that
function place(view, x, y, w, h, {plot, category, atlas, bmesh, zoom, both}) {
  const below = (category !== 'cortical' && BELOW[atlas?.split('_')[0]]) || (bmesh?.endsWith('_cb') ? 70 : 46)
  // from the side only half of the brain is drawn, but all nodes and the tracts that cross the middle
  const across = both || !/lateral|medial/.test(view) ? 134 : ['tracts', 'connectome'].includes(plot) ? 120 : 67
  const scale = Math.min(w, h) * zoom / Math.hypot(across, 170, 76 + below)
  const up = VIEWS[view][0] === 'above' ? 0 : (below - 46) / 2
  return {view, x: x + w / 2, y: y + h / 2 - up * scale, size: 175 * scale}
}

// where the brains will be in the figure, in inches: matplotlib's margins, yabplot's grid, then the color bars
export function inFigure(views, {layout, figsize, viewWidth, bars, ...camera}) {
  const n = views.length
  const [rows, columns] = layout?.every(Boolean) ? layout : n < 4 ? [1, n] : n === 4 ? [2, 2] : n <= 6 ? [2, 3] : [Math.ceil(n / 4), 4]
  const [w, h] = figsize?.every(Boolean) ? figsize : [columns * viewWidth, rows * 3]
  const room = bars && 0.8 * bars - 0.5
  const part = Math.min(0.77, (0.775 - room / w) / (1 + 0.01 * bars)), margin = 0.1
  const [cw, ch] = [part * w / columns, part * h / rows]
  return {width: part * w * (1 + 0.01 * bars) + room + (bars && 0.33) + 2 * margin, height: part * h + 2 * margin,
          brains: views.map((v, i) => place(v, margin + i % columns * cw, margin + Math.floor(i / columns) * ch, cw, ch, camera))}
}

// where the brain will be in the 3D view, in pixels, with room for the buttons above it and the text under it
export function inScene(width, height, camera) {
  return {width, height, brains: [place('left_lateral', 0, 29, width, height - 47, {...camera, both: true})]}
}

// the outline of a view at its place, and the same shape filled up to --done (0 to 1)
export function brain({view, x, y, size}, width, height) {
  const [shape, mirrored] = VIEWS[view], [w, h, path] = SHAPES[shape]
  const box = document.createElement('div')
  box.className = 'brain'
  box.style.cssText = `left: ${100 * (x - size / 2) / width}%; top: ${100 * (y - size / 2) / height}%; width: ${100 * size / width}%`
  const flip = mirrored ? `transform="translate(${w} 0) scale(-1 1)"` : ''
  box.innerHTML = `<svg viewBox="${(w - 200) / 2} ${(h - 200) / 2} 200 200" aria-hidden="true"><path ${flip} d="${path}"/></svg>`
  box.append(box.firstChild.cloneNode(true))
  return box
}
