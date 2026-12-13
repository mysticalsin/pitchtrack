"use strict";
// PitchTrack Studio: one page, four steps. Plain DOM, no framework.

const $ = (id) => document.getElementById(id);
const STEPS = ["clip", "calibrate", "run", "results"];
const LABELS = {
  penalty_top_left: "Penalty box: far left corner",
  penalty_top_right: "Penalty box: far right corner",
  penalty_goalline_left: "Penalty box: goal-line left",
  penalty_goalline_right: "Penalty box: goal-line right",
  goalarea_top_left: "Six-yard box: far left corner",
  goalarea_top_right: "Six-yard box: far right corner",
  goalarea_goalline_left: "Six-yard box: goal-line left",
  goalarea_goalline_right: "Six-yard box: goal-line right",
};
const S = {
  clip: null, landmarks: {}, order: [], samplePoints: {}, sampleWidth: 68,
  points: {}, skipped: new Set(), history: [], job: null, poll: null, reached: 0,
};

async function api(path, opts = {}) {
  const r = await fetch(path, {
    headers: opts.body ? { "Content-Type": "application/json" } : {},
    ...opts,
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const data = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error(data.error || `HTTP ${r.status}`);
  return data;
}
function showErr(el, e) { el.textContent = e ? String(e.message || e) : ""; el.hidden = !e; }
function fmtS(s) {
  if (s == null) return "-";
  s = Math.round(s);
  return s >= 60 ? `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s` : `${s} s`;
}

// ---- steps ---------------------------------------------------------------
function show(step) {
  const i = STEPS.indexOf(step);
  S.reached = Math.max(S.reached, i);
  STEPS.forEach((s, j) => {
    $(`step-${s}`).hidden = s !== step;
    const li = document.querySelector(`#rail li[data-step="${s}"]`);
    li.className = s === step ? "current" : j <= S.reached ? "done" : "";
  });
  window.scrollTo({ top: 0, behavior: "smooth" });
}
$("rail").addEventListener("click", (e) => {
  const li = e.target.closest("li");
  if (li && li.classList.contains("done")) show(li.dataset.step);
});

// ---- 1 clip --------------------------------------------------------------
async function init() {
  const lm = await api("/api/landmarks");
  S.landmarks = lm.landmarks; S.order = Object.keys(lm.landmarks);
  S.samplePoints = lm.sample_points; S.sampleWidth = lm.sample_width;
  const { clips } = await api("/api/clips");
  if (clips.some((c) => c.sample)) $("sample-box").hidden = false;
  S.sampleClip = clips.find((c) => c.sample);
}

function chooseClip(clip) {
  S.clip = clip;
  $("clip-info").hidden = false;
  $("clip-info").innerHTML = `<span><b>${escapeHtml(clip.name)}</b> &nbsp; <span class="muted">${clip.width}×${clip.height}, ${clip.fps} fps, ${clip.seconds} s</span></span>`;
  $("clip-secs").textContent = `${clip.seconds} s`;
  startCalibration();
}
function escapeHtml(s) { return s.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }

function upload(file) {
  showErr($("clip-err"), null);
  const xhr = new XMLHttpRequest();
  xhr.open("PUT", `/api/upload?name=${encodeURIComponent(file.name)}`);
  $("upbar").hidden = false;
  xhr.upload.onprogress = (e) => {
    if (!e.lengthComputable) return;
    $("upbar").firstElementChild.style.width = `${(100 * e.loaded) / e.total}%`;
    $("uptext").textContent = `Uploading ${file.name}: ${Math.round((100 * e.loaded) / e.total)}%`;
  };
  xhr.onload = () => {
    let data = {};
    try { data = JSON.parse(xhr.responseText); } catch (_) { /* shown below */ }
    $("upbar").hidden = true; $("uptext").textContent = "";
    if (xhr.status !== 200) return showErr($("clip-err"), data.error || `upload failed (HTTP ${xhr.status})`);
    chooseClip(data);
  };
  xhr.onerror = () => { $("upbar").hidden = true; showErr($("clip-err"), "upload failed: is the server still running?"); };
  xhr.send(file);
}
$("file").addEventListener("change", (e) => e.target.files[0] && upload(e.target.files[0]));
const drop = $("drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]));
$("pathform").addEventListener("submit", async (e) => {
  e.preventDefault();
  showErr($("clip-err"), null);
  try { chooseClip(await api("/api/clips", { method: "POST", body: { path: $("path").value } })); }
  catch (err) { showErr($("clip-err"), err); }
});
$("use-sample").addEventListener("click", () => chooseClip(S.sampleClip));

// ---- 2 calibrate ---------------------------------------------------------
function startCalibration() {
  S.points = {}; S.skipped = new Set(); S.history = [];
  $("width").value = S.clip.sample ? S.sampleWidth : 68;
  $("stock").hidden = !S.clip.sample;
  $("overlay").hidden = true; $("cal-msg").textContent = "";
  $("frame").src = `/api/clips/${S.clip.id}/frame.jpg`;
  $("frame").onload = () => drawMarks();
  show("calibrate");
  refreshCal();
}
function current() { return S.order.find((n) => !(n in S.points) && !S.skipped.has(n)); }

function refreshCal() {
  const cur = current();
  $("now-name").textContent = cur ? LABELS[cur] : "all done";
  $("lm-list").innerHTML = S.order.map((n) => {
    const cls = n in S.points ? "set" : S.skipped.has(n) ? "skip" : n === cur ? "cur" : "";
    return `<li class="${cls}">${LABELS[n]}</li>`;
  }).join("");
  const n = Object.keys(S.points).length;
  $("check").disabled = n < 4;
  $("to-run").disabled = n < 4;
  $("skip").disabled = !cur;
  $("undo").disabled = !S.history.length;
  drawDiagram(cur);
  drawMarks();
}

function drawDiagram(cur) {
  // goal at the bottom, as in the radar: svg y = 18 - metres from the goal line
  const Y = (y) => 18 - y;
  const L = S.landmarks;
  let s = `<rect x="-24" y="-3" width="48" height="23" fill="#1f3a26"/>`;
  s += `<g fill="none" stroke="#dfe7df" stroke-width="0.35">
    <line x1="-24" y1="${Y(0)}" x2="24" y2="${Y(0)}"/>
    <rect x="-20.16" y="${Y(16.5)}" width="40.32" height="16.5"/>
    <rect x="-9.16" y="${Y(5.5)}" width="18.32" height="5.5"/>
    <rect x="-3.66" y="${Y(0)}" width="7.32" height="1.6"/>
    <path d="M -7.3 ${Y(16.5)} A 9.15 9.15 0 0 1 7.3 ${Y(16.5)}"/></g>`;
  for (const n of S.order) {
    const [x, y] = L[n];
    const fill = n === cur ? "#00d2ff" : n in S.points ? "#f5f5f5" : S.skipped.has(n) ? "#555" : "#9a9a9a";
    const r = n === cur ? 1.25 : 0.8;
    s += `<circle cx="${x}" cy="${Y(y)}" r="${r}" fill="${fill}" stroke="#0d0f11" stroke-width="0.25"/>`;
  }
  s += `<text x="0" y="${Y(-1.6)}" fill="#9a9a9a" font-size="1.6" text-anchor="middle">goal</text>`;
  $("diagram").innerHTML = s;
}

function drawMarks() {
  const img = $("frame");
  if (!img.naturalWidth) return;
  const W = img.naturalWidth, H = img.naturalHeight, r = W / 140;
  const svg = $("marks");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.innerHTML = Object.entries(S.points).map(([n, [x, y]], i) =>
    `<circle cx="${x}" cy="${y}" r="${r}" fill="none" stroke="#00d2ff" stroke-width="${r / 3}"/>
     <text x="${x + r * 1.4}" y="${y - r * 1.2}" fill="#00d2ff" font-size="${r * 2.2}" font-weight="700"
       stroke="#000" stroke-width="${r / 4}" paint-order="stroke">${S.order.indexOf(n) + 1}</text>`).join("");
}

$("frame").addEventListener("click", (e) => {
  const cur = current();
  if (!cur) return;
  const img = e.currentTarget, rect = img.getBoundingClientRect();
  const x = ((e.clientX - rect.left) * img.naturalWidth) / rect.width;
  const y = ((e.clientY - rect.top) * img.naturalHeight) / rect.height;
  S.points[cur] = [Math.round(x * 10) / 10, Math.round(y * 10) / 10];
  S.history.push(cur);
  $("overlay").hidden = true; $("cal-msg").textContent = "";
  refreshCal();
});
$("overlay").addEventListener("click", () => { $("overlay").hidden = true; });
$("skip").addEventListener("click", () => { const c = current(); if (c) { S.skipped.add(c); S.history.push(c); refreshCal(); } });
$("undo").addEventListener("click", () => {
  const n = S.history.pop();
  if (!n) return;
  delete S.points[n]; S.skipped.delete(n);
  $("overlay").hidden = true; refreshCal();
});
$("reset").addEventListener("click", () => startCalibration());
$("stock").addEventListener("click", () => {
  S.points = JSON.parse(JSON.stringify(S.samplePoints)); S.skipped = new Set(); S.history = Object.keys(S.points);
  $("width").value = S.sampleWidth;
  refreshCal();
});
$("check").addEventListener("click", async () => {
  const b = $("check"); b.classList.add("busy"); $("cal-msg").textContent = "Fitting…";
  try {
    const r = await api("/api/calibrate", { method: "POST", body: { clip: S.clip.id, points: S.points, width: +$("width").value } });
    $("overlay").src = r.overlay; $("overlay").hidden = false;
    $("cal-msg").innerHTML = r.error_m == null
      ? "Exact fit with 4 points, so it cannot check itself. Do the blue lines sit on the white ones? Add more points to measure the error."
      : `Mean landmark error <b>${r.error_m.toFixed(2)} m</b>: ${r.error_m < 0.3 ? "good." : r.error_m < 1 ? "usable; a click may be slightly off." : "a click is probably on the wrong corner. Undo and redo it."} Blue lines should sit on the white ones. Click the image to go back.`;
  } catch (err) { $("cal-msg").textContent = err.message; }
  b.classList.remove("busy");
});
$("to-run").addEventListener("click", () => {
  const stock = S.clip.sample && JSON.stringify(S.points) === JSON.stringify(S.samplePoints) && +$("width").value === S.sampleWidth;
  $("cache-opt").hidden = !stock;
  $("run-opts").hidden = false; $("live").hidden = true; showErr($("run-err"), null);
  show("run");
});

// ---- 3 run ---------------------------------------------------------------
const ORDER = ["detect", "track", "intercept", "render", "done"];
$("start").addEventListener("click", async () => {
  showErr($("run-err"), null);
  const b = $("start"); b.classList.add("busy");
  try {
    const body = {
      clip: S.clip.id, points: S.points, width: +$("width").value, defender_kmh: +$("kmh").value,
      max_seconds: $("max-s").value ? +$("max-s").value : null,
      use_cache: !$("cache-opt").hidden && $("use-cache").checked,
    };
    S.job = await api("/api/jobs", { method: "POST", body });
    $("run-opts").hidden = true; $("live").hidden = false;
    $("live-img").src = `/api/jobs/${S.job.id}/live.mjpg?t=${Date.now()}`;
    $("live-pill").className = "pill"; $("live-pill").textContent = "● LIVE";
    clearInterval(S.poll);
    S.poll = setInterval(pollJob, 500);
    pollJob();
  } catch (err) { showErr($("run-err"), err); }
  b.classList.remove("busy");
});
$("cancel").addEventListener("click", () => S.job && api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }).catch(() => {}));

async function pollJob() {
  let j;
  try { j = await api(`/api/jobs/${S.job.id}`); } catch (_) { return; }
  const si = ORDER.indexOf(j.stage);
  document.querySelectorAll("#stages li").forEach((li) => {
    const k = ORDER.indexOf(li.dataset.s);
    li.className = k < si || j.state === "done" ? "ok" : k === si ? "on" : "";
    if (li.dataset.s === "detect" && j.cached) li.textContent = "Detect players + register the pitch (saved)";
  });
  const frac = j.total ? j.done / j.total : 0;
  $("bar").firstElementChild.style.width = `${Math.round(100 * (j.state === "done" ? 1 : frac))}%`;
  $("n-frame").textContent = j.total > 1 ? `${j.done} / ${j.total}` : "-";
  $("n-fps").textContent = j.fps ? `${j.fps} frames/s` : "-";
  let eta = "-";
  if (j.eta_s != null) {
    const at = new Date(Date.now() + j.eta_s * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    eta = `${fmtS(j.eta_s)} (≈ ${at})`;
  }
  $("n-eta").textContent = eta;
  $("n-el").textContent = fmtS(j.elapsed_s);
  const words = { detect: "Detecting players and registering the pitch: blue lines are where the camera thinks the markings are, white boxes are detections, the radar is in metres.",
    track: "Tracking players across frames…", intercept: "Running the dragonfly test on every runner…",
    render: "Rendering the final video: this is the actual output, frame by frame.", done: "Done." };
  $("live-cap").textContent = words[j.stage] || "Starting…";
  if (j.state === "running" || j.state === "queued") return;
  clearInterval(S.poll);
  $("live-pill").className = "pill off"; $("live-pill").textContent = j.state.toUpperCase();
  if (j.state === "done") return showResults(j);
  $("run-opts").hidden = false;
  showErr($("run-err"), j.state === "cancelled" ? "Stopped. Change the options and start again." : `Something went wrong: ${j.message}`);
}

// ---- 4 results -----------------------------------------------------------
function showResults(j) {
  const R = j.result, base = j.files_base, t = `?t=${Date.now()}`;
  $("headline").innerHTML = R.moments
    ? `Dragonfly line caught the runner in <b>${Math.round(100 * R.dragonfly_rate)}%</b> of ${R.moments.toLocaleString()} moments. Chasing: ${Math.round(100 * R.chasing_rate)}%.`
    : "No runner fast enough for the dragonfly test in this clip. The tracking results are below.";
  $("v16").src = base + "pitchtrack_16x9.mp4" + t;
  $("v9").src = base + "pitchtrack_9x16.mp4" + t;
  $("traj").src = base + "trajectories.png" + t;
  $("heat").src = base + "heatmaps.png" + t;
  $("summary").textContent = R.summary;
  $("downloads").innerHTML = R.files.map((f) => `<li><a href="${base}${f}" download>${f}</a></li>`).join("");
  show("results");
}
$("again").addEventListener("click", () => { S.reached = 0; show("clip"); });

init().catch((e) => showErr($("clip-err"), `Could not reach the server: ${e.message}`));
