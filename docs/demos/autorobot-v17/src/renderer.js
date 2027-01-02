// Three.js scene renderer, separate from MuJoCo physics (Z-up world retained;
// no coordinate reflection). Camera matches navtive causal 50-tick R1.5 camera.
import * as THREE from '../vendor/three/package/build/three.module.js';

export class CameraTracker {
  constructor(cfg) {
    this.cfg = cfg;
    this.window = [];
    this.maxLen = cfg.window_control_steps ?? 50;
    this.mins = cfg.min_forward_projection_norm ?? 0.20;
    this.minres = cfg.min_resultant_magnitude ?? 0.20;
    this.lastYaw = 0.0; this.lastReliable = false;
    this.samplesAdded = 0; this.invalidTicks = 0; this.snapshot = {};
  }
  update(quatXyzw, rootPos) {
    const x = quatXyzw[0], y = quatXyzw[1], z = quatXyzw[2], w = quatXyzw[3];
    const fx = 1.0 - 2.0 * (y*y + z*z);
    const fy = 2.0 * (x*y + z*w);
    const n = Math.hypot(fx, fy);
    if (Number.isFinite(n) && n >= this.mins) {
      this.window.push([fx / n, fy / n]);
      if (this.window.length > this.maxLen) this.window.shift();
      this.samplesAdded++;
    } else this.invalidTicks++;
    let ms = 0, mn = 0, res = 0;
    if (this.window.length > 0) {
      for (const [c, s] of this.window) { ms += c; mn += s; }
      ms /= this.window.length; mn /= this.window.length;
      res = Math.hypot(ms, mn);
    }
    let yaw = this.lastYaw;
    if (res >= this.minres && Number.isFinite(ms) && Number.isFinite(mn)) {
      yaw = Math.atan2(mn, ms); this.lastYaw = yaw; this.lastReliable = true;
    }
    this.snapshot = { heading_yaw: yaw, window_len: this.window.length,
      resultant: res, used_last_reliable: res < this.minres,
      last_reliable: this.lastReliable, samples_added: this.samplesAdded,
      invalid_ticks: this.invalidTicks };
    return yaw;
  }
  cameraPose(rootPos, yaw) {
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const h = [c, s, 0.0], left = [-s, c, 0.0], up = [0.0, 0.0, 1.0];
    const rp = [rootPos[0], rootPos[1], rootPos[2]];
    const behind = this.cfg.behind_m ?? 2.5, side = this.cfg.side_m ?? 1.4;
    const upOff = this.cfg.up_m ?? 1.2;
    const foff = this.cfg.look_forward_offset_m ?? 0.10;
    const uoff = this.cfg.look_up_offset_m ?? 0.15;
    const eye = [rp[0]-behind*h[0]+side*left[0]+upOff*up[0],
                 rp[1]-behind*h[1]+side*left[1]+upOff*up[1],
                 rp[2]-behind*h[2]+side*left[2]+upOff*up[2]];
    const target = [rp[0]+foff*h[0]+uoff*up[0],
                    rp[1]+foff*h[1]+uoff*up[1],
                    rp[2]+foff*h[2]+uoff*up[2]];
    return { eye, target };
  }
}

function parseObj(text) {
  const pos = [];
  const idx = [];
  // Simple fast line parser
  let i = 0, n = text.length;
  function nextToken(line, start) {
    // return [token, next]
  }
  while (i < n) {
    let e = text.indexOf('\n', i);
    if (e < 0) e = n;
    if (text.charCodeAt(i) === 118 && text.charCodeAt(i+1) === 32) { // "v "
      const line = text.slice(i + 2, e).trim();
      const p = line.split(/\s+/);
      pos.push(Number(p[0]), Number(p[1]), Number(p[2]));
    } else if (text.charCodeAt(i) === 102 && text.charCodeAt(i+1) === 32) { // "f "
      const line = text.slice(i + 2, e).trim();
      const toks = line.split(/\s+/);
      const verts = [];
      for (const tk of toks) {
        const slash = tk.indexOf('/');
        const v = parseInt(slash >= 0 ? tk.slice(0, slash) : tk, 10);
        verts.push(v - 1);
      }
      for (let k = 1; k + 1 < verts.length; k++) idx.push(verts[0], verts[k], verts[k+1]);
    }
    i = e + 1;
  }
  return { positions: new Float32Array(pos), indices: new Uint32Array(idx) };
}

function quatXyzwToThree(q) {
  return new THREE.Quaternion(q[0], q[1], q[2], q[3]);
}

export class SceneRenderer {
  constructor(canvas, visualMap, baseUrl) {
    this.canvas = canvas;
    this.visualMap = visualMap;
    this.baseUrl = baseUrl; // app root URL ending with '/'
    this.W = 1280; this.H = 720;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false, powerPreference: 'high-performance' });
    this.renderer.setPixelRatio(1);
    this.renderer.setSize(this.W, this.H, false);
    this.renderer.setClearColor(0x9fb4c8, 1.0);
    this.renderer.shadowMap.enabled = false;
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0xa9bdd0);
    this.camera = new THREE.PerspectiveCamera(visualMap.fovy_deg || 36.259, this.W / this.H, 0.02, 120.0);
    this.camera.up.set(0, 0, 1);
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x59606a, 1.35));
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(5, -4, 9); this.scene.add(sun);
    const fill = new THREE.DirectionalLight(0xbfd2ff, 0.6);
    fill.position.set(-5, 5, 4); this.scene.add(fill);
    this._buildWorld();
    this.geomEntries = [];
    this._buildRobot();
    this.tracker = new CameraTracker({ window_control_steps: 50, min_forward_projection_norm: 0.20,
      min_resultant_magnitude: 0.20, behind_m: 2.5, side_m: 1.4, up_m: 1.2,
      look_forward_offset_m: 0.10, look_up_offset_m: 0.15 });
    this._bodyCache = new Map();
    this._matWorld = new THREE.Matrix4();
    this._matLocal = new THREE.Matrix4();
    this._vec = new THREE.Vector3();
    this._quat = new THREE.Quaternion();
    this._one = new THREE.Vector3(1, 1, 1);
    this._camEye = new THREE.Vector3();
    this._camTarget = new THREE.Vector3();
    this.currentRootPos = [0, 0, 0.3];
    this.loaded = false;
  }

  _buildWorld() {
    const vm = this.visualMap;
    // Large under-floor for horizon depth
    const underMat = new THREE.MeshStandardMaterial({ color: 0x6f7c86, roughness: 1.0, metalness: 0.0 });
    const under = new THREE.Mesh(new THREE.PlaneGeometry(90, 90), underMat);
    under.position.z = -0.015; this.scene.add(under);
    // Textured tiled flat floor (30 x 30 m, matches physical floor plane)
    const c = document.createElement('canvas'); c.width = 128; c.height = 128;
    const ctx = c.getContext('2d');
    const base = vm.floor?.rgba || [0.65, 0.64, 0.60, 1];
    const colA = `rgb(${Math.round(base[0]*255)},${Math.round(base[1]*255)},${Math.round(base[2]*255)})`;
    const colB = `rgb(${Math.round((base[0]-0.055)*255)},${Math.round((base[1]-0.055)*255)},${Math.round((base[2]-0.05)*255)})`;
    ctx.fillStyle = colA; ctx.fillRect(0, 0, 128, 128);
    ctx.fillStyle = colB; ctx.fillRect(0, 0, 64, 64); ctx.fillRect(64, 64, 64, 64);
    ctx.strokeStyle = 'rgba(60,60,60,0.28)'; ctx.lineWidth = 2;
    ctx.strokeRect(1, 1, 126, 126);
    const tex = new THREE.CanvasTexture(c);
    tex.wrapS = THREE.RepeatWrapping; tex.wrapT = THREE.RepeatWrapping;
    tex.repeat.set(30, 30); tex.colorSpace = THREE.SRGBColorSpace;
    tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    const floorMat = new THREE.MeshStandardMaterial({ map: tex, roughness: 0.92, metalness: 0.0 });
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(30, 30), floorMat);
    floor.position.z = 0.0; this.scene.add(floor);
    // Perimeter fence (0.5 m high, 0.25 m thick, outer edge 30.5 m)
    const fenceRgba = vm.fence?.rgba || [0.55, 0.55, 0.60, 1];
    const fenceMat = new THREE.MeshStandardMaterial({ color: new THREE.Color(fenceRgba[0], fenceRgba[1], fenceRgba[2]),
      roughness: 0.65, metalness: 0.05 });
    const he = vm.fence?.half_extents || [15.25, 0.125, 0.25];
    const centers = vm.fence?.centers || [[0,15.125,0.25],[0,-15.125,0.25],[15.125,0,0.25],[-15.125,0,0.25]];
    for (let i = 0; i < 4; i++) {
      const verticalWall = i >= 2;
      const sx = verticalWall ? he[1]*2 : he[0]*2;
      const sy = verticalWall ? he[0]*2 : he[1]*2;
      const sz = he[2]*2;
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(sx, sy, sz), fenceMat);
      mesh.position.set(centers[i][0], centers[i][1], centers[i][2]);
      this.scene.add(mesh);
    }
  }

  _buildRobot() {
    const vm = this.visualMap;
    // Create placeholder entries now; meshes loaded asynchronously in loadMeshes().
    const matCache = new Map();
    for (const g of vm.bodies) {
      const rgba = g.rgba || [0.7, 0.7, 0.7, 1];
      const key = rgba.join(',');
      let mat = matCache.get(key);
      if (!mat) {
        mat = new THREE.MeshStandardMaterial({ color: new THREE.Color(rgba[0], rgba[1], rgba[2]),
          roughness: 0.62, metalness: 0.12, opacity: rgba[3] ?? 1.0, transparent: (rgba[3] ?? 1.0) < 0.999 });
        matCache.set(key, mat);
      }
      const local = new THREE.Matrix4();
      const pq = g.quat_wxyz;
      const q = new THREE.Quaternion(pq[1], pq[2], pq[3], pq[0]);
      local.compose(new THREE.Vector3(g.pos[0], g.pos[1], g.pos[2]), q, new THREE.Vector3(g.scale ?? 1, g.scale ?? 1, g.scale ?? 1));
      this.geomEntries.push({ body: g.body, meshName: g.mesh, local, material: mat, mesh: null });
    }
  }

  async loadMeshes() {
    const unique = [...new Set(this.geomEntries.map(e => e.meshName))];
    const base = new URL('assets/model/meshes/', this.baseUrl).href;
    const entries = await Promise.all(unique.map(async name => {
      const resp = await fetch(`${base}${name}.obj`);
      if (!resp.ok) throw new Error(`mesh ${name}.obj HTTP ${resp.status}`);
      const text = await resp.text();
      const { positions, indices } = parseObj(text);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geom.setIndex(new THREE.BufferAttribute(indices, 1));
      geom.computeVertexNormals();
      geom.computeBoundingSphere();
      return [name, geom];
    }));
    this.meshes = new Map(entries);
    for (const e of this.geomEntries) {
      const geo = this.meshes.get(e.meshName);
      const mesh = new THREE.Mesh(geo, e.material);
      mesh.matrixAutoUpdate = false;
      mesh.frustumCulled = false;
      this.scene.add(mesh);
      e.mesh = mesh;
    }
    this.loaded = true;
  }

  resetCamera() {
    this.tracker = new CameraTracker({ window_control_steps: 50, min_forward_projection_norm: 0.20,
      min_resultant_magnitude: 0.20, behind_m: 2.5, side_m: 1.4, up_m: 1.2,
      look_forward_offset_m: 0.10, look_up_offset_m: 0.15 });
  }

  updateCameraFromState(st) {
    if (!st) return;
    this.currentRootPos = [st.root_pos_w[0], st.root_pos_w[1], st.root_pos_w[2]];
    this.tracker.update(st.root_quat_w, this.currentRootPos);
  }

  updateRobot(session) {
    if (!this.loaded || !session) return;
    const data = session.data, model = session.model;
    const bodyCache = this._bodyCache;
    bodyCache.clear();
    for (const e of this.geomEntries) {
      let M = bodyCache.get(e.body);
      if (!M) {
        const bid = session.mjBody[e.body];
        const px = data.xpos[3*bid], py = data.xpos[3*bid+1], pz = data.xpos[3*bid+2];
        const qx = data.xquat[4*bid+1], qy = data.xquat[4*bid+2], qz = data.xquat[4*bid+3], qw = data.xquat[4*bid];
        M = new THREE.Matrix4();
        M.compose(new THREE.Vector3(px, py, pz), new THREE.Quaternion(qx, qy, qz, qw), this._one);
        bodyCache.set(e.body, M);
      }
      e.mesh.matrix.multiplyMatrices(M, e.local);
      e.mesh.matrixWorldNeedsUpdate = true;
    }
  }

  render(session) {
    if (!this.loaded || !session) return;
    const t0 = performance.now();
    this.updateRobot(session);
    const pose = this.tracker.cameraPose(this.currentRootPos, this.tracker.lastYaw);
    this.camera.position.set(pose.eye[0], pose.eye[1], pose.eye[2]);
    this.camera.up.set(0, 0, 1);
    this.camera.lookAt(pose.target[0], pose.target[1], pose.target[2]);
    this.camera.updateMatrixWorld();
    this.renderer.render(this.scene, this.camera);
    this.lastRenderMs = performance.now() - t0;
  }

  getGpuInfo() {
    const gl = this.renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    return {
      vendor: ext ? gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) : gl.getParameter(gl.VENDOR),
      renderer: ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      version: gl.getParameter(gl.VERSION),
      shading_language_version: gl.getParameter(gl.SHADING_LANGUAGE_VERSION),
      drawing_buffer: [this.canvas.width, this.canvas.height],
      pixel_ratio: this.renderer.getPixelRatio(),
      css_size: [this.canvas.clientWidth, this.canvas.clientHeight],
      display_refresh_hz_estimate: null,
      three_revision: THREE.REVISION,
    };
  }
  dispose() { try { this.renderer.dispose(); } catch (e) {} }
}
