// Shows the 3D scene that yabplot exported, lit and shaded as in yabplot's figure. render.py adds what glTF has
// no place for: the lighting of every mesh in the chosen style, the lights, the camera and yabplot's views.

import * as THREE from 'three'
import {GLTFLoader} from './vendor/three/loaders/GLTFLoader.js'
import {OrbitControls} from './vendor/three/controls/OrbitControls.js'

// VTK uses the colors as they are, so three.js must not convert them
THREE.ColorManagement.enabled = false

let stop = () => {}
const PICTURE = 3000  // pixels of the longer side of a saved view

// data: the bytes of the scene (.glb). start: the name of one of yabplot's views, or nothing for the camera of the exported scene. without a note,
// only the scene is shown. returns a function that makes a png of the view as it is turned at that moment
export async function showScene(box, data, {start = 'left_lateral', note = ''} = {}) {
  stop()
  const {scene: model} = await new GLTFLoader().parseAsync(data, '')
  const extras = model.userData
  let layers = 0
  model.traverse(o => {
    if (!('lighting' in o.userData)) return
    const order = layer(o.userData) && ++layers
    o.traverse(part => {
      if (!part.material) return
      part.material = vtkMaterial(part, o.userData, extras)
      // three.js does not sort by the depth of a shader, so what is behind everything goes first
      part.renderOrder = o.userData.depth_shader ? -1 : order && (layer(o.userData) < 0 ? order : order - 1e6)
    })
  })

  const renderer = new THREE.WebGLRenderer({antialias: true})
  renderer.outputColorSpace = THREE.LinearSRGBColorSpace
  renderer.setPixelRatio(devicePixelRatio)
  renderer.setClearColor('white')

  // yabplot uses a parallel projection, and the lights move with the camera
  const cam = extras.camera
  const camera = new THREE.OrthographicCamera()
  const scene = new THREE.Scene()
  scene.add(model)
  const bounds = new THREE.Box3().setFromObject(model)
  const target = new THREE.Vector3(...cam.focal_point)
  const distance = target.distanceTo(new THREE.Vector3(...cam.position))
  // OrbitControls keeps this direction up, and views from above or below are tilted a little towards their own up
  camera.up.set(0, 0, 1)
  const place = (pos, up) => {
    const along = new THREE.Vector3(...pos).normalize()
    if (Math.abs(along.z) > 0.999) along.addScaledVector(new THREE.Vector3(...up), -1e-3 * Math.sign(along.z))
    camera.position.copy(target).addScaledVector(along.normalize(), distance)
  }
  const direction = new THREE.Vector3(...cam.position).sub(target)
  place(direction.toArray(), cam.up)

  const controls = new OrbitControls(camera, renderer.domElement)
  controls.target.copy(target)
  const draw = () => {
    clip(camera, bounds, extras.clipping_expansion)
    renderer.render(scene, camera)
  }
  const look = name => {
    place(extras.views[name].pos, extras.views[name].up)
    controls.update()
    draw()
  }
  controls.addEventListener('change', draw)

  const bar = document.createElement('div')
  bar.className = 'row'
  for (const name of Object.keys(extras.views)) {
    if (name.endsWith('medial')) continue  // the same as the lateral view of the other side
    const button = document.createElement('button')
    Object.assign(button, {type: 'button', className: 'link', textContent: name.replace('_', ' '), onclick: () => look(name)})
    bar.append(button)
  }
  const text = document.createElement('p')
  text.textContent = note
  box.replaceChildren(...(note ? [bar, renderer.domElement, text] : [renderer.domElement]))

  const resize = () => {
    const {clientWidth: w, clientHeight: h} = renderer.domElement
    if (!w || !h) return
    renderer.setSize(w, h, false)
    // the height of the view is the same as in yabplot's figure
    Object.assign(camera, {top: cam.parallel_scale, bottom: -cam.parallel_scale,
                           left: -cam.parallel_scale * w / h, right: cam.parallel_scale * w / h})
    camera.updateProjectionMatrix()
    draw()
  }
  const observer = new ResizeObserver(resize)
  observer.observe(renderer.domElement)
  resize()
  if (start) look(start)
  else { controls.update(); draw() }

  stop = () => {
    observer.disconnect()
    controls.dispose()
    model.traverse(o => { o.geometry?.dispose(); o.material?.uniforms?.colors.value?.dispose(); o.material?.dispose() })
    renderer.dispose()
    renderer.forceContextLoss()
  }
  return () => {
    const {clientWidth: w, clientHeight: h} = renderer.domElement
    renderer.setPixelRatio(Math.min(PICTURE, renderer.capabilities.maxTextureSize) / Math.max(w, h))
    const {width, height} = renderer.domElement
    const canvas = Object.assign(document.createElement('canvas'), {width, height})
    const context = canvas.getContext('2d', {willReadFrequently: true})
    const on = color => {
      renderer.setClearColor(color)
      draw()
      context.drawImage(renderer.domElement, 0, 0)
      return context.getImageData(0, 0, width, height)
    }
    // transparent as yabplot's figures: the more a pixel changes with the background, the more it lets through
    const black = on('black').data, picture = on('white'), data = picture.data
    renderer.setPixelRatio(devicePixelRatio)
    draw()
    for (let i = 0; i < data.length; i += 4) {
      const alpha = 255 - Math.max(0, data[i + 1] - black[i + 1])
      for (let c = i; c < i + 3; c++) data[c] = alpha ? black[c] * 255 / alpha : 255
      data[i + 3] = alpha
    }
    context.putImageData(picture, 0, 0)
    return new Promise(done => canvas.toBlob(done))
  }
}

// the near and far planes around the scene as VTK sets them (vtkRenderer::ResetCameraClippingRange), as the
// polygon offset of the outlines depends on them
function clip(camera, box, expansion) {
  camera.updateMatrixWorld()
  const forward = camera.getWorldDirection(new THREE.Vector3())
  let near = Infinity, far = -Infinity
  for (const x of [box.min.x, box.max.x]) for (const y of [box.min.y, box.max.y]) for (const z of [box.min.z, box.max.z]) {
    const d = new THREE.Vector3(x, y, z).sub(camera.position).dot(forward)
    near = Math.min(near, d)
    far = Math.max(far, d)
  }
  near = Math.max(near, 0)
  const range = far - near
  camera.near = 0.99 * near - range * expansion
  camera.far = 1.01 * far + range * expansion
  camera.updateProjectionMatrix()
}

// the surfaces of a voxelwise plot are layers: yabplot moves their depth so far (to the front if this is negative, to the
// back if positive) that each one is drawn over those before it, with the highest values last
const layer = settings => settings.polygon_offset?.[0] ?? 0

// a material that draws like VTK: its lighting, then the shader code of yabplot's style, unchanged
function vtkMaterial(mesh, s, extras) {
  const old = mesh.material
  const lit = s.lighting && extras.lights.length > 0
  const colors = old.map ?? null
  if (colors) {
    // a table of data colors, which must not be blended with each other
    colors.colorSpace = THREE.NoColorSpace
    colors.minFilter = colors.magFilter = THREE.NearestFilter
    colors.generateMipmaps = false
  }
  const defines = {}
  if (lit) defines.LIGHTS = extras.lights.length
  if (colors) defines.COLOR_TABLE = 1
  if (extras.two_sided) defines.TWO_SIDED = 1
  // without normals VTK uses those of the triangles, or a direction across the line
  if (s.flat || !mesh.geometry.attributes.normal) defines[mesh.isMesh ? 'TRIANGLE_NORMALS' : 'LINE_NORMALS'] = 1
  const rgb = (c, f) => new THREE.Vector3(...c).multiplyScalar(f)
  return new THREE.ShaderMaterial({
    defines,
    vertexColors: !!old.vertexColors,
    uniforms: {
      ambient: {value: s.ambient}, diffuse: {value: s.diffuse},
      ambientColorUniform: {value: rgb(s.ambient_color, s.ambient)},
      diffuseColorUniform: {value: rgb(s.diffuse_color, s.diffuse)},
      specularColor: {value: rgb(s.specular_color, s.specular)},
      specularPower: {value: s.specular_power}, opacityUniform: {value: s.opacity}, colors: {value: colors},
      lightDirectionVC: {value: extras.lights.map(l => new THREE.Vector3(...l.direction))},
      lightColor: {value: extras.lights.map(l => new THREE.Vector3(...l.color))},
      // VTK's polygon offset (yabplot uses only its units): VTK's shader adds units / 65000 to the depth, the same on
      // every computer. glPolygonOffset would give another distance in every browser, as its units depend on the depth buffer
      depthOffset: {value: layer(s) ? 0 : (s.polygon_offset?.[1] ?? 0) / 65000},
    },
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT.replace('#include <style>', (s.shader ?? '').replaceAll('gl_FragData[0]', 'fragColor') + (s.depth_shader ?? '')),
    side: {front: THREE.BackSide, back: THREE.FrontSide}[s.culling] ?? THREE.DoubleSide,
    // as VTK, also for opaque meshes: the copy of the brain that only writes its depth has nearly no color
    blending: THREE.CustomBlending, blendSrcAlpha: THREE.OneFactor, blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    // three.js draws what is transparent last, so this also puts layers in front of the brain
    transparent: s.opacity < 1 || s.translucent || layer(s) < 0,
    depthTest: !layer(s),
    depthWrite: !(s.opacity < 1 || s.translucent || layer(s)),
  })
}

const VERTEX = `
uniform float depthOffset;
varying vec3 normalVC;
varying vec3 vertexVC;
varying vec2 tcoord;
varying vec4 vertexColor;
void main() {
  normalVC = normalMatrix * normal;
  tcoord = uv;
  #if defined(USE_COLOR_ALPHA)
    vertexColor = color;
  #elif defined(USE_COLOR)
    vertexColor = vec4(color, 1.0);
  #endif
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  vertexVC = mv.xyz;
  gl_Position = projectionMatrix * mv;
  gl_Position.z += 2.0 * depthOffset * gl_Position.w;
}`

// the names are VTK's (vtkOpenGLPolyDataMapper), which the code of yabplot's styles uses
const FRAGMENT = `
uniform float ambient, diffuse, specularPower, opacityUniform;
uniform vec3 ambientColorUniform, diffuseColorUniform, specularColor;
uniform sampler2D colors;
#ifdef LIGHTS
uniform vec3 lightDirectionVC[LIGHTS];
uniform vec3 lightColor[LIGHTS];
#endif
varying vec3 normalVC;
varying vec3 vertexVC;
varying vec2 tcoord;
varying vec4 vertexColor;
void main() {
  vec3 ambientColor = ambientColorUniform;
  vec3 diffuseColor = diffuseColorUniform;
  float opacity = opacityUniform;
  // data colors take the place of the color of the mesh
  #if defined(COLOR_TABLE) || defined(USE_COLOR)
    #ifdef COLOR_TABLE
      vec4 data = texture2D(colors, tcoord);
    #else
      vec4 data = vertexColor;
    #endif
    ambientColor = ambient * data.rgb;
    diffuseColor = diffuse * data.rgb;
    opacity *= data.a;
  #endif
  #if defined(TRIANGLE_NORMALS)
    // facing the camera, as the projection is parallel
    vec3 normalVCVSOutput = normalize(cross(dFdx(vertexVC), dFdy(vertexVC)));
    if (normalVCVSOutput.z < 0.0) normalVCVSOutput = -normalVCVSOutput;
  #elif defined(LINE_NORMALS)
    // across the line, in the plane of the screen
    vec3 fdx = dFdx(vertexVC);
    vec3 fdy = dFdy(vertexVC);
    vec3 lineVec = (dot(fdx, fdy) >= 0.0 ? 1.0 : -1.0) * fdy + fdx;
    vec3 normalVCVSOutput = normalize(cross(vec3(lineVec.y, -lineVec.x, 0.0), lineVec));
  #else
    vec3 normalVCVSOutput = normalize(normalVC);
    #ifdef TWO_SIDED
      if (!gl_FrontFacing) normalVCVSOutput = -normalVCVSOutput;
    #endif
  #endif
  vec4 fragColor;
  #ifdef LIGHTS
    vec3 diffuseLight = vec3(0.0);
    vec3 specularLight = vec3(0.0);
    for (int i = 0; i < LIGHTS; i++) {
      float df = max(0.0, dot(normalVCVSOutput, -lightDirectionVC[i]));
      diffuseLight += df * lightColor[i];
      float sf = sign(df) * pow(max(0.0, dot(reflect(lightDirectionVC[i], normalVCVSOutput), normalize(-vertexVC))), specularPower);
      specularLight += sf * lightColor[i];
    }
    fragColor = vec4(ambientColor + diffuseLight * diffuseColor + specularLight * specularColor, opacity);
  #else
    fragColor = vec4(ambientColor + diffuseColor, opacity);
  #endif
  #include <style>
  gl_FragColor = fragColor;
}`
