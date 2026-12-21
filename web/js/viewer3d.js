/**
 * Interactive Three.js 3D Model & Mode Shape Visualizer
 * =====================================================
 * Renders the 3D CBAR beam (with exact Euler-Bernoulli cubic Hermite bending
 * interpolation + axial stretch + torsional twist), CONM2 concentrated end
 * masses (with CG offset arms), and visual markers for SPC, SUPORT, OMIT, MPC.
 */

import * as THREE from "three";
import { OrbitControls } from "three/addons/OrbitControls.js";

const SAMPLES_PER_ELEM = 20;

export class Sol103Viewer3D {
  constructor(containerEl, hudEl) {
    this.container = containerEl;
    this.hudEl = hudEl;

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0a0f18);

    const w = Math.max(containerEl.clientWidth, 300);
    const h = Math.max(containerEl.clientHeight, 220);
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.01, 100);
    this.camera.up.set(0, 1, 0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setSize(w, h);
    containerEl.appendChild(this.renderer.domElement);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;

    // Lights
    this.scene.add(new THREE.AmbientLight(0xdbeafe, 0.75));
    const keyLight = new THREE.DirectionalLight(0xffffff, 1.15);
    keyLight.position.set(2.5, 3.5, 3.0);
    this.scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x38bdf8, 0.45);
    fillLight.position.set(-2.0, -1.5, -2.5);
    this.scene.add(fillLight);

    // Reference Grid & Axes
    this.gridHelper = new THREE.GridHelper(3.0, 24, 0x26344d, 0x162033);
    this.gridHelper.position.y = -0.25;
    this.scene.add(this.gridHelper);

    this.axesHelper = new THREE.AxesHelper(0.32);
    this.axesHelper.position.set(-0.22, -0.22, 0.0);
    this.scene.add(this.axesHelper);

    // Scene groups
    this.undeformedGroup = new THREE.Group();
    this.deformedGroup = new THREE.Group();
    this.constraintsGroup = new THREE.Group();
    this.scene.add(this.undeformedGroup);
    this.scene.add(this.deformedGroup);
    this.scene.add(this.constraintsGroup);

    // State
    this.model3d = null;
    this.modes = [];
    this.currentModeIdx = 0;
    this.showUndeformed = true;
    this.showDeformed = true;
    this.playing = true;
    this.amplitude = 0.18;
    this.speed = 1.2;
    this.phase = 0.0;
    this.lastTime = performance.now();

    // Dynamic mesh references for fast per-frame updates
    this.defBeamMeshes = [];
    this.defMassObjects = [];
    this.defNodeSpheres = [];
    this.maxModeDisp = 1.0;

    // Resize observer
    this.resizeObserver = new ResizeObserver(() => this._onResize());
    this.resizeObserver.observe(containerEl);

    this._setCameraView("iso", 1.0);
    this._animate();
  }

  _onResize() {
    const w = Math.max(this.container.clientWidth, 100);
    const h = Math.max(this.container.clientHeight, 100);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setCameraView(view) {
    const L = this.model3d ? this.model3d.length : 1.0;
    this._setCameraView(view, L);
  }

  _barFrame(p1, p2, vArr) {
    const ex = new THREE.Vector3().subVectors(p2, p1);
    if (ex.lengthSq() > 0) ex.normalize();
    else ex.set(1, 0, 0);
    const v = new THREE.Vector3(...(vArr && vArr.length === 3 ? vArr : [0, 1, 0]));
    const ey = v.clone().addScaledVector(ex, -v.dot(ex));
    if (ey.lengthSq() < 1e-20) {
      // Fallback orthogonal axis if v is degenerate
      const fallback = Math.abs(ex.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(0, 0, 1);
      ey.copy(fallback).addScaledVector(ex, -fallback.dot(ex));
    }
    ey.normalize();
    const ez = new THREE.Vector3().crossVectors(ex, ey).normalize();
    return { ex, ey, ez };
  }

  _setCameraView(view, L) {
    const L_safe = Math.max(L || 1.0, 1e-6);
    const cx = 0.5 * L_safe;
    const d = L_safe * 1.45;
    this.camera.near = Math.max(L_safe * 1e-3, 1e-9);
    this.camera.far = Math.max(L_safe * 100, 100);
    this.camera.updateProjectionMatrix();
    this.controls.target.set(cx, 0, 0);
    if (view === "xy") {
      this.camera.position.set(cx, 0, d);
    } else if (view === "xz") {
      this.camera.position.set(cx, d, L_safe * 0.001);
    } else if (view === "yz") {
      this.camera.position.set(cx + d, 0, 0);
    } else {
      this.camera.position.set(cx + d * 0.55, d * 0.55, d * 0.95);
    }
    this.controls.update();
  }

  setModelAndModes(model3d, modes, keepCamera = false) {
    this.model3d = model3d;
    this.modes = modes || [];
    this.currentModeIdx = Math.min(this.currentModeIdx, Math.max(0, this.modes.length - 1));
    this._rebuildStaticScene();
    this._rebuildDeformedMeshes();
    this.setMode(this.currentModeIdx);

    const L = Math.max(model3d.length, 1e-6);
    this.camera.near = Math.max(L * 1e-3, 1e-9);
    this.camera.far = Math.max(L * 100, 100);
    this.camera.updateProjectionMatrix();
    this.gridHelper.scale.set(L, 1, L);
    this.gridHelper.position.set(0.5 * L, -0.22 * L, 0);
    this.axesHelper.scale.setScalar(L);
    this.axesHelper.position.set(-0.18 * L, -0.2 * L, 0);
    if (!keepCamera) {
      this._setCameraView("iso", L);
    }
  }

  setMode(idx) {
    if (!this.modes.length) {
      this.currentModeIdx = 0;
      this.hudEl.innerHTML = "<strong>No modes extracted</strong>";
      return;
    }
    this.currentModeIdx = Math.max(0, Math.min(idx, this.modes.length - 1));
    this.phase = Math.PI * 0.35; // Start near peak deflection if paused

    // Compute normalization scale across translations + rotational contributions
    const mode = this.modes[this.currentModeIdx];
    const L = this.model3d.length;
    let maxMag = 1e-12;
    for (const d of mode.nodal_displacements) {
      const tMag = Math.hypot(d[0], d[1], d[2]);
      const rMag = Math.hypot(d[3], d[4], d[5]) * (0.28 * L);
      maxMag = Math.max(maxMag, tMag, rMag);
    }
    this.maxModeDisp = maxMag;

    this._updateDeformation(Math.sin(this.phase));
    this._updateHud();
  }

  setVisibility({ showUndeformed, showDeformed }) {
    if (showUndeformed !== undefined) {
      this.showUndeformed = showUndeformed;
      this.undeformedGroup.visible = showUndeformed;
    }
    if (showDeformed !== undefined) {
      this.showDeformed = showDeformed;
      this.deformedGroup.visible = showDeformed;
    }
  }

  setAnimation({ playing, amplitude, speed }) {
    if (playing !== undefined) this.playing = playing;
    if (amplitude !== undefined) {
      this.amplitude = amplitude;
      if (!this.playing) this._updateDeformation(Math.sin(this.phase) || 1.0);
    }
    if (speed !== undefined) this.speed = speed;
  }

  _clearGroup(group) {
    while (group.children.length > 0) {
      const obj = group.children[0];
      group.remove(obj);
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    }
  }

  _gridMap() {
    const map = new Map();
    this.model3d.grids.forEach((g, idx) => map.set(g.gid, { ...g, idx }));
    return map;
  }

  _visualBeamDims() {
    const L = this.model3d.length;
    const rawB = this.model3d.width_b;
    const rawH = this.model3d.height_h;
    const maxDim = Math.max(rawB, rawH, 1e-4);
    const targetMax = Math.max(0.032 * L, Math.min(0.08 * L, maxDim));
    const s = targetMax / maxDim;
    return { b: Math.max(rawB * s, 0.012 * L), h: Math.max(rawH * s, 0.012 * L) };
  }

  _massVisualRadius(cm) {
    const L = this.model3d.length;
    const base = 0.055 * L;
    const scale = Math.cbrt(Math.max(cm.m, 0.2) / 5.0);
    return Math.max(0.03 * L, Math.min(0.11 * L, base * scale));
  }

  _rebuildStaticScene() {
    this._clearGroup(this.undeformedGroup);
    this._clearGroup(this.constraintsGroup);

    const gMap = this._gridMap();
    const { b, h } = this._visualBeamDims();
    const L = this.model3d.length;

    // Undeformed ghost beam segments
    const ghostMat = new THREE.MeshBasicMaterial({
      color: 0x64748b,
      wireframe: true,
      transparent: true,
      opacity: 0.42,
    });
    for (const bar of this.model3d.cbars) {
      const ga = gMap.get(bar.ga);
      const gb = gMap.get(bar.gb);
      const p1 = new THREE.Vector3(...ga.xyz);
      const p2 = new THREE.Vector3(...gb.xyz);
      const segLen = p1.distanceTo(p2);
      const { ex, ey, ez } = this._barFrame(p1, p2, bar.v);
      const rotMat = new THREE.Matrix4().makeBasis(ex, ey, ez);
      const geom = new THREE.BoxGeometry(segLen, b, h, 4, 1, 1);
      const mesh = new THREE.Mesh(geom, ghostMat.clone());
      mesh.position.copy(p1).add(p2).multiplyScalar(0.5);
      mesh.quaternion.setFromRotationMatrix(rotMat);
      this.undeformedGroup.add(mesh);
    }

    // Undeformed CONM2 ghosts
    const massGhostMat = new THREE.MeshBasicMaterial({
      color: 0x94a3b8,
      wireframe: true,
      transparent: true,
      opacity: 0.28,
    });
    for (const cm of this.model3d.conm2s) {
      const g = gMap.get(cm.gid);
      const r = this._massVisualRadius(cm);
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(r * 1.6, r * 1.4, r * 1.4), massGhostMat.clone());
      mesh.position.set(g.xyz[0] + cm.offset[0], g.xyz[1] + cm.offset[1], g.xyz[2] + cm.offset[2]);
      this.undeformedGroup.add(mesh);
    }

    // Visual constraint markers (SPC, SUPORT, OMIT, MPC)
    for (const g of this.model3d.grids) {
      const pos = new THREE.Vector3(...g.xyz);

      if (g.spc && g.spc.length > 0) {
        const coneGeom = new THREE.ConeGeometry(0.036 * L, 0.08 * L, 6);
        const coneMat = new THREE.MeshStandardMaterial({ color: 0xef4444, roughness: 0.4 });
        const cone = new THREE.Mesh(coneGeom, coneMat);
        cone.position.set(pos.x, pos.y - 0.085 * L, pos.z);
        this.constraintsGroup.add(cone);
      }

      if (g.suport && g.suport.length > 0) {
        const pyrGeom = new THREE.OctahedronGeometry(0.042 * L, 0);
        const pyrMat = new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true });
        const pyr = new THREE.Mesh(pyrGeom, pyrMat);
        pyr.position.set(pos.x, pos.y - 0.09 * L, pos.z);
        this.constraintsGroup.add(pyr);
      }

      if (g.omit && g.omit.length > 0) {
        const ringGeom = new THREE.TorusGeometry(0.052 * L, 0.006 * L, 8, 20);
        const ringMat = new THREE.MeshBasicMaterial({ color: 0xfbbf24 });
        const ring = new THREE.Mesh(ringGeom, ringMat);
        ring.rotation.y = Math.PI / 2;
        ring.position.copy(pos);
        this.constraintsGroup.add(ring);
      }
    }

    // MPC dashed links between coupled grids
    for (const eq of this.model3d.mpcs || []) {
      const gids = [...new Set(eq.terms.map((t) => t.gid))];
      if (gids.length >= 2) {
        const pts = gids.map((gid) => new THREE.Vector3(...gMap.get(gid).xyz));
        const arcMid = pts[0].clone().add(pts[1]).multiplyScalar(0.5);
        arcMid.y += 0.16 * L;
        const curve = new THREE.QuadraticBezierCurve3(pts[0], arcMid, pts[1]);
        const lineGeom = new THREE.BufferGeometry().setFromPoints(curve.getPoints(24));
        const lineMat = new THREE.LineDashedMaterial({ color: 0xc084fc, dashSize: 0.04 * L, gapSize: 0.025 * L });
        const line = new THREE.Line(lineGeom, lineMat);
        line.computeLineDistances();
        this.constraintsGroup.add(line);
      }
    }

    this.undeformedGroup.visible = this.showUndeformed;
  }

  _rebuildDeformedMeshes() {
    this._clearGroup(this.deformedGroup);
    this.defBeamMeshes = [];
    this.defMassObjects = [];
    this.defNodeSpheres = [];

    const gMap = this._gridMap();
    const L = this.model3d.length;

    // Create a custom extruded 4-corner beam tube BufferGeometry per CBAR element
    const beamMat = new THREE.MeshStandardMaterial({
      vertexColors: true,
      roughness: 0.35,
      metalness: 0.25,
      side: THREE.DoubleSide,
    });

    for (const bar of this.model3d.cbars) {
      const ga = gMap.get(bar.ga);
      const gb = gMap.get(bar.gb);
      const nStations = SAMPLES_PER_ELEM + 1;
      const vertsPerStation = 4;
      const totalVerts = nStations * vertsPerStation;
      const positions = new Float32Array(totalVerts * 3);
      const colors = new Float32Array(totalVerts * 3);
      const indices = [];

      for (let s = 0; s < SAMPLES_PER_ELEM; s++) {
        const a = s * 4;
        const bIdx = (s + 1) * 4;
        for (let f = 0; f < 4; f++) {
          const fn = (f + 1) % 4;
          indices.push(a + f, bIdx + f, bIdx + fn);
          indices.push(a + f, bIdx + fn, a + fn);
        }
      }
      // End caps
      indices.push(0, 2, 1, 0, 3, 2);
      const last = SAMPLES_PER_ELEM * 4;
      indices.push(last, last + 1, last + 2, last, last + 2, last + 3);

      const geom = new THREE.BufferGeometry();
      geom.setAttribute("position", new THREE.BufferAttribute(positions, 3));
      geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
      geom.setIndex(indices);
      const mesh = new THREE.Mesh(geom, beamMat);
      this.deformedGroup.add(mesh);
      const p1 = new THREE.Vector3(...ga.xyz);
      const p2 = new THREE.Vector3(...gb.xyz);
      const { ex, ey, ez } = this._barFrame(p1, p2, bar.v);
      this.defBeamMeshes.push({ mesh, ga, gb, ex, ey, ez });
    }

    // Nodal grid spheres
    const nodeGeom = new THREE.SphereGeometry(0.015 * L, 12, 12);
    const nodeMat = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.3 });
    this.model3d.grids.forEach((rawG, idx) => {
      const g = { ...rawG, idx };
      const sp = new THREE.Mesh(nodeGeom.clone(), nodeMat.clone());
      sp.position.set(...g.xyz);
      this.deformedGroup.add(sp);
      this.defNodeSpheres.push({ mesh: sp, g });
    });

    // Deformed CONM2 rigid mass bodies (with optional CG offset arm)
    for (const cm of this.model3d.conm2s) {
      const g = gMap.get(cm.gid);
      const r = this._massVisualRadius(cm);
      const group = new THREE.Group();

      const bodyGeom = new THREE.BoxGeometry(r * 1.7, r * 1.45, r * 1.45);
      const bodyMat = new THREE.MeshStandardMaterial({
        color: 0xf59e0b,
        roughness: 0.28,
        metalness: 0.45,
      });
      const body = new THREE.Mesh(bodyGeom, bodyMat);
      body.position.set(...cm.offset);
      group.add(body);

      // Add subtle edge wireframe so torsional/bending rotations are visually unmistakable!
      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(bodyGeom),
        new THREE.LineBasicMaterial({ color: 0xfef3c7 })
      );
      edges.position.copy(body.position);
      group.add(edges);

      // Rigid offset arm if offset != (0,0,0)
      const offVec = new THREE.Vector3(...cm.offset);
      if (offVec.length() > 1e-6) {
        const armGeom = new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(0, 0, 0), offVec]);
        const arm = new THREE.Line(armGeom, new THREE.LineBasicMaterial({ color: 0xfbbf24 }));
        group.add(arm);
      }

      group.position.set(...g.xyz);
      this.deformedGroup.add(group);
      this.defMassObjects.push({ group, g, cm });
    }

    this.deformedGroup.visible = this.showDeformed;
  }

  _dispColor(normVal, outColor) {
    // Smooth engineering colormap: cyan (0) -> emerald (0.35) -> amber (0.7) -> red (1.0)
    const t = Math.max(0, Math.min(1, normVal));
    if (t < 0.35) {
      outColor.setRGB(0.22 - 0.02 * (t / 0.35), 0.74 + 0.08 * (t / 0.35), 0.97 - 0.37 * (t / 0.35));
    } else if (t < 0.7) {
      const u = (t - 0.35) / 0.35;
      outColor.setRGB(0.20 + 0.78 * u, 0.82 - 0.07 * u, 0.60 - 0.45 * u);
    } else {
      const u = (t - 0.7) / 0.3;
      outColor.setRGB(0.98 - 0.03 * u, 0.75 - 0.45 * u, 0.15 + 0.12 * u);
    }
  }

  _updateDeformation(sinPhase) {
    if (!this.model3d || !this.modes.length) return;
    const mode = this.modes[this.currentModeIdx];
    const L_tot = this.model3d.length;
    const scale = (this.amplitude * L_tot * sinPhase) / this.maxModeDisp;
    const { b, h } = this._visualBeamDims();
    const hb = 0.5 * b;
    const hh = 0.5 * h;
    const tmpCol = new THREE.Color();

    // Update each CBAR segment via exact cubic Hermite interpolation
    for (const item of this.defBeamMeshes) {
      const { mesh, ga, gb, ey, ez } = item;
      const d1 = mode.nodal_displacements[ga.idx];
      const d2 = mode.nodal_displacements[gb.idx];
      const x1 = ga.xyz[0], x2 = gb.xyz[0];
      const Le = x2 - x1;

      // Scaled nodal DOFs
      const ux1 = d1[0] * scale, uy1 = d1[1] * scale, uz1 = d1[2] * scale;
      const rx1 = d1[3] * scale, ry1 = d1[4] * scale, rz1 = d1[5] * scale;
      const ux2 = d2[0] * scale, uy2 = d2[1] * scale, uz2 = d2[2] * scale;
      const rx2 = d2[3] * scale, ry2 = d2[4] * scale, rz2 = d2[5] * scale;

      const posAttr = mesh.geometry.attributes.position;
      const colAttr = mesh.geometry.attributes.color;

      for (let s = 0; s <= SAMPLES_PER_ELEM; s++) {
        const xi = s / SAMPLES_PER_ELEM;
        const xi2 = xi * xi;
        const xi3 = xi2 * xi;

        // Cubic Hermite shape functions
        const N1 = 1 - 3 * xi2 + 2 * xi3;
        const N2 = Le * (xi - 2 * xi2 + xi3);
        const N3 = 3 * xi2 - 2 * xi3;
        const N4 = Le * (-xi2 + xi3);

        // Linear axial & torsion; Hermite bending (theta_z = +dv/dx, theta_y = -dw/dx)
        const ux = (1 - xi) * ux1 + xi * ux2;
        const uy = N1 * uy1 + N2 * rz1 + N3 * uy2 + N4 * rz2;
        const uz = N1 * uz1 - N2 * ry1 + N3 * uz2 - N4 * ry2;
        const rx = (1 - xi) * rx1 + xi * rx2;

        const cx = x1 + xi * Le + ux;
        const cy = ga.xyz[1] + uy;
        const cz = ga.xyz[2] + uz;

        // Rotate rectangular cross-section corners by twist angle rx about beam axis
        const cRx = Math.cos(rx);
        const sRx = Math.sin(rx);
        const corners = [
          [-hb, -hh],
          [hb, -hh],
          [hb, hh],
          [-hb, hh],
        ];

        const dispNorm = Math.hypot(ux, uy, uz, rx * 0.25 * L_tot) / Math.max(this.amplitude * L_tot, 1e-6);
        this._dispColor(dispNorm, tmpCol);

        for (let k = 0; k < 4; k++) {
          const ly = corners[k][0];
          const lz = corners[k][1];
          const ry_c = ly * cRx - lz * sRx;
          const rz_c = ly * sRx + lz * cRx;
          const vIdx = s * 4 + k;
          posAttr.setXYZ(
            vIdx,
            cx + ry_c * ey.x + rz_c * ez.x,
            cy + ry_c * ey.y + rz_c * ez.y,
            cz + ry_c * ey.z + rz_c * ez.z
          );
          colAttr.setXYZ(vIdx, tmpCol.r, tmpCol.g, tmpCol.b);
        }
      }

      posAttr.needsUpdate = true;
      colAttr.needsUpdate = true;
      mesh.geometry.computeVertexNormals();
      mesh.geometry.computeBoundingSphere();
    }

    // Update node spheres
    for (const item of this.defNodeSpheres) {
      const d = mode.nodal_displacements[item.g.idx];
      item.mesh.position.set(
        item.g.xyz[0] + d[0] * scale,
        item.g.xyz[1] + d[1] * scale,
        item.g.xyz[2] + d[2] * scale
      );
    }

    // Update CONM2 mass bodies (translation + 3D rotation)
    for (const item of this.defMassObjects) {
      const d = mode.nodal_displacements[item.g.idx];
      item.group.position.set(
        item.g.xyz[0] + d[0] * scale,
        item.g.xyz[1] + d[1] * scale,
        item.g.xyz[2] + d[2] * scale
      );
      item.group.rotation.set(d[3] * scale, d[4] * scale, d[5] * scale, "XYZ");
    }
  }

  _updateHud() {
    if (!this.modes.length) return;
    const m = this.modes[this.currentModeIdx];
    const tag = m.is_rigid_body
      ? `<span style="color:#94a3b8">Rigid-Body Mode</span>`
      : m.analytical_desc
      ? `<span style="color:#34d399">${m.analytical_desc}</span>`
      : `<span style="color:#38bdf8">Elastic Mode</span>`;
    this.hudEl.innerHTML =
      `<div><strong>Mode ${m.mode_no}</strong> · ${tag}</div>` +
      `<div>f = <strong>${m.cycles_hz.toFixed(4)} Hz</strong> &nbsp;|&nbsp; ω = ${m.radians.toFixed(2)} rad/s &nbsp;|&nbsp; λ = ${m.eigenvalue.toExponential(3)}</div>`;
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    const now = performance.now();
    const dt = Math.min((now - this.lastTime) / 1000, 0.1);
    this.lastTime = now;

    if (this.playing && this.modes.length > 0) {
      this.phase += dt * 3.2 * this.speed;
      this._updateDeformation(Math.sin(this.phase));
    }

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
