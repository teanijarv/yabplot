// Shows the 3D scene that yabplot exported. It only displays the file: shapes and colors are not changed.

import * as THREE from 'three'
import {GLTFLoader} from './vendor/three/loaders/GLTFLoader.js'
import {OrbitControls} from './vendor/three/controls/OrbitControls.js'

// the exported colors are the final screen colors, so they are passed on without a conversion
THREE.ColorManagement.enabled = false

let stop = () => {}

export async function showScene(box, url) {
  stop()
  const {scene: model} = await new GLTFLoader().loadAsync(url)
  model.traverse(o => { if (o.material) o.material = plain(o.material, o.isMesh); if (o.isMesh && !o.geometry.attributes.normal) o.geometry.computeVertexNormals() })

  const renderer = new THREE.WebGLRenderer({antialias: true})
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace
  renderer.setPixelRatio(devicePixelRatio)
  renderer.setClearColor('white')

  const scene = new THREE.Scene()
  const camera = new THREE.PerspectiveCamera(25, 1, 1, 5000)
  // the light of yabplot's default style. three.js divides it by pi
  const lamp = new THREE.DirectionalLight('white', 0.4 * Math.PI)
  camera.add(lamp)
  scene.add(model, camera, new THREE.AmbientLight('white', 0.65 * Math.PI))

  const sphere = new THREE.Box3().setFromObject(model).getBoundingSphere(new THREE.Sphere())
  const controls = new OrbitControls(camera, renderer.domElement)
  controls.target.copy(sphere.center)
  const draw = () => renderer.render(scene, camera)
  const look = (x, y, z) => {
    camera.position.copy(sphere.center).add(new THREE.Vector3(x, y, z).setLength(sphere.radius * 4.2))
    controls.update()
    draw()
  }
  controls.addEventListener('change', draw)

  const bar = document.createElement('div')
  bar.className = 'row'
  for (const [name, direction] of Object.entries(VIEWS)) {
    const button = document.createElement('button')
    Object.assign(button, {type: 'button', className: 'link', textContent: name, onclick: () => look(...direction)})
    bar.append(button)
  }
  const note = document.createElement('p')
  note.textContent = 'drag to rotate, scroll to zoom. always in the default style without outlines. the color bar is in the figure.'
  box.replaceChildren(bar, renderer.domElement, note)

  const resize = () => {
    const {clientWidth: w, clientHeight: h} = renderer.domElement
    if (!w || !h) return
    renderer.setSize(w, h, false)
    camera.aspect = w / h
    camera.updateProjectionMatrix()
    draw()
  }
  const observer = new ResizeObserver(resize)
  observer.observe(renderer.domElement)
  resize()
  look(...VIEWS.left)

  stop = () => {
    observer.disconnect()
    controls.dispose()
    model.traverse(o => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose() })
    renderer.dispose()
    renderer.forceContextLoss()
  }
}

// where the camera is. in the exported scene x points to the front, y up and z to the right
const VIEWS = {left: [0, 0, -1], right: [0, 0, 1], superior: [-0.001, 1, 0], anterior: [1, 0, 0], posterior: [-1, 0, 0]}

// the same color, without the shine of three.js's standard material
function plain(old, isMesh) {
  const settings = {color: old.color, map: old.map, vertexColors: old.vertexColors, opacity: old.opacity,
    transparent: old.opacity < 1, depthWrite: old.opacity === 1}
  if (old.map) {
    // a table of colors, which must not be blended with each other
    old.map.colorSpace = THREE.NoColorSpace
    old.map.minFilter = old.map.magFilter = THREE.NearestFilter
    old.map.generateMipmaps = false
  }
  return isMesh ? new THREE.MeshLambertMaterial({...settings, side: THREE.DoubleSide}) : new THREE.LineBasicMaterial(settings)
}
