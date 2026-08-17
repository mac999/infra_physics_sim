// InfraSim viewer: mesh + deformation playback + picking. Concise English UI.
import * as THREE from "three";
import { OrbitControls } from "/static/vendor/OrbitControls.js";

const $ = (id) => document.getElementById(id);
const state = {
  project: null, meshInfo: null, scenario: null, steps: [],
  stepFields: new Map(), curStep: 0, scale: 200, playing: null,
  base: null, geom: null, meshObj: null, maxAbs: 1e-9,
};
// neutral grey for elements that do not respond; matches the Isaac renderer
const NEUTRAL = [0.72, 0.72, 0.72];

// ---------- three.js setup ----------
const canvas = $("gl");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(50, 2, 0.01, 5000);
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const sun = new THREE.DirectionalLight(0xffffff, 1.1);
sun.position.set(30, -40, 60);
scene.add(sun);
const grid = new THREE.GridHelper(40, 20, 0x39404b, 0x20242b);
grid.rotateX(Math.PI / 2);
scene.add(grid);

function resize() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== w || canvas.height !== h) {
    renderer.setSize(w, h, false);
    camera.aspect = w / Math.max(h, 1);
    camera.updateProjectionMatrix();
  }
}
(function loop() { resize(); controls.update(); renderer.render(scene, camera); requestAnimationFrame(loop); })();

// ---------- colormap (viridis-like stops) ----------
const CMAP = [[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]];
function cmap(t) {
  t = Math.min(1, Math.max(0, t)) * (CMAP.length - 1);
  const i = Math.min(CMAP.length - 2, Math.floor(t)), f = t - i;
  return CMAP[i].map((c, k) => (c + (CMAP[i + 1][k] - c) * f) / 255);
}
function drawLegend() {
  const ctx = $("legend-canvas").getContext("2d");
  for (let x = 0; x < 160; x++) {
    const [r, g, b] = cmap(x / 159);
    ctx.fillStyle = `rgb(${r * 255},${g * 255},${b * 255})`;
    ctx.fillRect(x, 0, 1, 10);
  }
}
drawLegend();

// ---------- mesh ----------
async function loadMesh() {
  const r = await fetch("/api/mesh");
  if (!r.ok) return;
  state.meshInfo = await r.json();
  const pos = new Float32Array(state.meshInfo.positions);
  state.base = pos.slice();
  const geom = new THREE.BufferGeometry();
  geom.setAttribute("position", new THREE.BufferAttribute(pos, 3));
  geom.setIndex(state.meshInfo.indices);
  geom.computeVertexNormals();
  const colors = new Float32Array(pos.length).fill(0.75);
  geom.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  const mat = new THREE.MeshStandardMaterial({ vertexColors: true, metalness: 0.05, roughness: 0.75, side: THREE.DoubleSide });
  if (state.meshObj) scene.remove(state.meshObj);
  state.geom = geom;
  state.meshObj = new THREE.Mesh(geom, mat);
  scene.add(state.meshObj);
  fitView(geom);
}
function fitView(geom) {
  geom.computeBoundingSphere();
  const s = geom.boundingSphere;
  const r = s.radius;
  camera.up.set(0, 0, 1);
  camera.position.set(s.center.x + r * 0.9, s.center.y - r * 1.5, s.center.z + r * 0.7);
  controls.target.copy(s.center);
  controls.update();
}

// ---------- deformation playback ----------
async function getStep(i) {
  if (state.stepFields.has(i)) return state.stepFields.get(i);
  const r = await fetch(`/api/results/${state.scenario}/step/${i}`);
  if (!r.ok) return null;
  const u = new Float32Array((await r.json()).u);
  state.stepFields.set(i, u);
  return u;
}
async function applyStep(i) {
  if (!state.geom || !state.scenario) return;
  const u = await getStep(i);
  if (!u) return;
  state.curStep = i;
  $("step-label").textContent = `${i} / t=${(state.steps[i] ?? 0).toFixed(2)}s`;
  const pos = state.geom.attributes.position.array;
  const col = state.geom.attributes.color.array;
  let mx = state.maxAbs;
  for (let v = 0; v < u.length / 3; v++) mx = Math.max(mx, Math.abs(u[v * 3 + 2]));
  state.maxAbs = mx;
  const useC = $("cmap-chk").checked;
  // colormap only elements that actually respond; others stay neutral
  const resp = new Uint8Array(pos.length / 3);
  for (const el of state.meshInfo?.elements ?? []) {
    const end = el.v_start + el.v_count;
    let emax = 0;
    for (let v = el.v_start; v < end; v++) emax = Math.max(emax, Math.abs(u[v * 3 + 2]));
    if (emax > 0.01 * mx) resp.fill(1, el.v_start, end);
  }
  for (let v = 0; v < pos.length / 3; v++) {
    for (let k = 0; k < 3; k++) pos[v * 3 + k] = state.base[v * 3 + k] + u[v * 3 + k] * state.scale;
    const t = Math.abs(u[v * 3 + 2]) / mx;
    const [r, g, b] = useC && resp[v] ? cmap(t) : NEUTRAL;
    col[v * 3] = r; col[v * 3 + 1] = g; col[v * 3 + 2] = b;
  }
  state.geom.attributes.position.needsUpdate = true;
  state.geom.attributes.color.needsUpdate = true;
  state.geom.computeVertexNormals();
  $("legend-min").textContent = "0 m";
  $("legend-max").textContent = mx.toExponential(2) + " m";
}

// ---------- picking ----------
const ray = new THREE.Raycaster(), mouse = new THREE.Vector2();
canvas.addEventListener("click", async (ev) => {
  if (!state.meshObj) return;
  const rect = canvas.getBoundingClientRect();
  mouse.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
  mouse.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
  ray.setFromCamera(mouse, camera);
  const hit = ray.intersectObject(state.meshObj)[0];
  if (!hit) return;
  const vi = state.geom.index.array[hit.faceIndex * 3];
  const el = state.meshInfo.elements.find(e => vi >= e.v_start && vi < e.v_start + e.v_count);
  if (!el) return;
  const r = await fetch(`/api/element/${el.guid}`);
  const info = await r.json();
  let u = [0, 0, 0];
  const f = state.stepFields.get(state.curStep);
  if (f) u = [f[vi * 3], f[vi * 3 + 1], f[vi * 3 + 2]];
  renderProps(info, hit.point, u);
});
function renderProps(info, p, u) {
  const rows = [["GUID", info.guid], ["Class", info.class], ["Name", info.name || "–"],
    ["Picked point", `${p.x.toFixed(2)}, ${p.y.toFixed(2)}, ${p.z.toFixed(2)}`],
    ["uz @ step", `${u[2].toExponential(3)} m`],
    ...Object.entries(info.props || {})];
  $("props").innerHTML = "<table>" +
    rows.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join("") + "</table>";
}

// ---------- controls wiring ----------
$("time-slider").addEventListener("input", e => applyStep(+e.target.value));
$("scale-slider").addEventListener("input", e => {
  state.scale = +e.target.value;
  $("scale-label").textContent = "×" + state.scale;
  applyStep(state.curStep);
});
$("wire-chk").addEventListener("change", e => { if (state.meshObj) state.meshObj.material.wireframe = e.target.checked; });
$("cmap-chk").addEventListener("change", () => applyStep(state.curStep));
$("play-btn").addEventListener("click", () => {
  if (state.playing) { clearInterval(state.playing); state.playing = null; $("play-btn").textContent = "▶ Play"; return; }
  $("play-btn").textContent = "⏸ Pause";
  state.playing = setInterval(() => {
    const n = state.steps.length; if (!n) return;
    const next = (state.curStep + 1) % n;
    $("time-slider").value = next;
    applyStep(next);
  }, 120);
});
$("theme-btn").addEventListener("click", () => {
  const b = document.body;
  b.dataset.theme = b.dataset.theme === "dark" ? "light" : "dark";
});
document.querySelectorAll(".stage-btn").forEach(btn =>
  btn.addEventListener("click", async () => {
    await fetch(`/api/pipeline/${btn.dataset.stage}`, { method: "POST" });
    pollStatus(true);
  }));
$("scenario-sel").addEventListener("change", e => selectScenario(e.target.value));

async function selectScenario(name) {
  state.scenario = name;
  state.stepFields.clear();
  state.maxAbs = 1e-9;
  const res = state.project.results?.[name];
  state.steps = res ? res.steps : [];
  $("time-slider").max = Math.max(0, state.steps.length - 1);
  $("time-slider").value = 0;
  const v = $("scenario-verdict");
  if (res) {
    v.textContent = (res.pass ? "PASS" : "FAIL") +
      ` · max |uz| ${res.max_abs_uz_m.toExponential(2)} m` +
      (res.extrapolation_warnings ? " · ⚠ extrapolation" : "");
    v.className = "verdict " + (res.pass ? "pass" : "fail");
    applyStep(res.max_at_step);
    $("time-slider").value = res.max_at_step;
  } else { v.textContent = "not simulated yet"; v.className = "verdict"; }
}

// ---------- project/status ----------
async function loadProject() {
  state.project = await (await fetch("/api/project")).json();
  $("project-name").textContent = state.project.name;
  // deform scale comes from the config, not from a hardcoded UI default
  const ds = state.project.deform_scale;
  if (ds) {
    state.scale = ds;
    $("scale-slider").max = Math.max(+$("scale-slider").max, ds);
    $("scale-slider").value = ds;
    $("scale-label").textContent = "×" + ds;
  }
  const sel = $("scenario-sel");
  sel.innerHTML = state.project.scenarios.map(s => `<option>${s}</option>`).join("");
  if (state.project.eval) {
    const e = state.project.eval;
    $("eval-box").textContent =
      `R²(uz) ${e.r2_uz.toFixed(4)} · RMSE ${e.rmse_uz_m.toExponential(2)} m · max-defl err ${e.max_deflection_err_pct.toFixed(2)}%`;
  }
  if (state.project.scenarios.length) selectScenario(state.project.scenarios[0]);
}
let pollTimer = null;
async function pollStatus(force) {
  const s = await (await fetch("/api/status")).json();
  const chip = $("status-chip");
  chip.textContent = s.state === "idle" ? "idle" : `${s.stage ?? ""} · ${s.state}`;
  chip.className = "chip " + s.state;
  document.querySelectorAll(".stage-btn").forEach(b => b.disabled = s.state === "running");
  if (s.state === "running" || force) {
    clearTimeout(pollTimer);
    pollTimer = setTimeout(() => pollStatus(false), 1500);
  // mesh first: loadProject() applies a step onto the geometry loadMesh() builds
  } else if (s.state === "done") { await loadMesh(); await loadProject(); }
}

// ---------- splitters ----------
function initSplitter(id, panel, dir) {
  const sp = $(id);
  let startX = 0, startW = 0;
  sp.addEventListener("pointerdown", e => {
    startX = e.clientX; startW = panel.getBoundingClientRect().width;
    sp.classList.add("drag"); sp.setPointerCapture(e.pointerId);
  });
  sp.addEventListener("pointermove", e => {
    if (!sp.classList.contains("drag")) return;
    const dx = (e.clientX - startX) * dir;
    panel.style.width = Math.max(150, startW + dx) + "px";
  });
  sp.addEventListener("pointerup", e => { sp.classList.remove("drag"); sp.releasePointerCapture(e.pointerId); });
}
initSplitter("split-left", $("left-panel"), 1);
initSplitter("split-right", $("right-panel"), -1);

// ---------- boot ----------
// mesh first: loadProject() applies a step onto the geometry loadMesh() builds
await loadMesh();
await loadProject();
pollStatus(false);
