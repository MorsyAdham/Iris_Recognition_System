// Iris recognition, local app. Polls /api/state, streams /video.mjpg, drives register / users / settings.
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const EYES = ["L", "R"];
const EYE_NAME = { L: "Left", R: "Right" };
const POLL_MS = 250;
const GATE_MS = 500;        // gate table and chart refresh
const HINT_HOLD_MS = 800;   // a new guidance message must persist this long before it shows
const RESULT_HOLD_MS = 3000; // a decision stays on screen at least this long
const SVG = "http://www.w3.org/2000/svg";

const HINTS = {
  no_face: ["No face in view", "Sit facing the camera, about 30 cm away"],
  too_far: ["Move closer", null],
  eye_closed: ["Open your eyes wide", "Look straight at the camera"],
  blurry: ["Hold still", "The eye image is blurred; more light helps"],
  moving: ["Hold still", "Keep your head steady for a moment"],
  hold_still: ["Hold still", "Look straight at the camera"],
};
const FAIL_LABEL = {
  too_far: "Too far", blurry: "Blurred", eye_closed: "Eye closed", moving: "Moving",
};

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  let body = null;
  try { body = await res.json(); } catch { /* empty body */ }
  if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
  return body;
}
const fmt = (v, d = 2) => (v === null || v === undefined || !Number.isFinite(v) ? "–" : v.toFixed(d));
const clock = (t) => new Date(t * 1000).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
function failLabel(reason) {
  if (reason.startsWith("seg:")) return "Segmentation failed";
  return FAIL_LABEL[reason] || reason;
}

// ------------------------------------------------------------ routing
let view = "live";
function route() {
  view = (location.hash || "#live").slice(1);
  if (!["live", "users", "settings"].includes(view)) view = "live";
  for (const v of ["live", "users", "settings"]) $(`#view-${v}`).hidden = v !== view;
  $$(".rail-link").forEach((a) => {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  setVideo(view === "live" && lastState && lastState.status === "running");
  if (view === "users") loadUsers();
  if (view === "settings") loadSettings();
}
window.addEventListener("hashchange", route);

// ------------------------------------------------------------ live: video
let videoOn = false;
let videoCamera = null;
function setVideo(on) {
  const img = $("#video");
  const camera = lastState ? lastState.camera : null;
  if (on && (!videoOn || camera !== videoCamera)) {
    img.src = `/video.mjpg?c=${camera}&t=${Date.now()}`;
    img.hidden = false;
    videoOn = true;
    videoCamera = camera;
  } else if (!on && videoOn) {
    img.removeAttribute("src");
    img.hidden = true;
    videoOn = false;
  }
}

// ------------------------------------------------------------ live: state
let lastState = null;
const loadedSeq = { L: -1, R: -1 };
const passedAt = { L: null, R: null };
let snapshotAt = null;
let ambientAt = 0;
let savedNotice = null;   // {name, until}

function escapeHtml(t) {
  return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const setHTML = (el, html) => { if (el.innerHTML !== html) el.innerHTML = html; };

function renderStatus(s) {
  const line = $("#status-line");
  if (s.status === "running") {
    const size = s.frame_size ? ` · ${s.frame_size[0]}×${s.frame_size[1]}` : "";
    setHTML(line, `Camera <b>${s.camera}</b>${size} · <b>${s.users}</b> registered · threshold <b>${fmt(s.threshold)}</b>`);
  } else {
    setText(line, { starting: "Starting", idle: "Reconnecting the camera", searching: "Looking for a camera", no_camera: "No camera", error: "Error" }[s.status] || s.status);
  }
  const showVideo = s.status === "running";
  $("#stage-empty").hidden = showVideo;
  if (!showVideo) {
    const [title, text] = {
      starting: ["Starting the camera", "Loading the face tracker. The first run downloads it (about 4 MB)."],
      idle: ["Reconnecting the camera", "The camera is released while no page is open."],
      searching: ["Looking for a camera", "Trying each camera index. This takes a few seconds."],
      no_camera: ["No camera found", `${s.message || ""}. Connect a webcam or choose another index in Settings.`],
      error: ["Something went wrong", s.message || ""],
    }[s.status] || [s.status, s.message || ""];
    setText($("#stage-empty-title"), title);
    setText($("#stage-empty-text"), text);
  }
  if (view === "live") setVideo(showVideo);
}

// guidance: a new message must persist HINT_HOLD_MS before it replaces the old one
let hintShown = "no_face", hintCandidate = null, hintSince = 0;
function stableHint(hint) {
  const now = Date.now();
  if (hint === hintShown) { hintCandidate = null; return hintShown; }
  if (hint !== hintCandidate) { hintCandidate = hint; hintSince = now; }
  if (now - hintSince >= HINT_HOLD_MS) { hintShown = hint; hintCandidate = null; }
  return hintShown;
}

function renderGuide(s) {
  const running = s.status === "running";
  const radii = Object.values(s.eyes).map((e) => e.scores.iris_px).filter((v) => v !== null);
  const r = radii.length ? Math.max(...radii) : 0;
  const min = s.min_iris_px;
  const hint = running ? stableHint(s.hint) : "off";
  let title, sub, tone;
  if (!running) [title, sub, tone] = ["Camera off", "", ""];
  else if (hint === null) [title, sub, tone] = ["Good, hold this position", `${s.good_per_s} good frame${s.good_per_s === 1 ? "" : "s"} in the last second`, "ok"];
  else {
    [title, sub] = HINTS[hint] || ["Hold still", ""];
    if (hint === "too_far") sub = `Iris ${fmt(r, 0)} px across the radius, needs ${min} px`;
    tone = "warn";
  }
  setText($("#guide-title"), title);
  setText($("#guide-sub"), sub || "");
  $("#guide-dot").className = `guide-dot ${tone}`;
  const fill = $("#distance-fill");
  fill.style.width = `${Math.min(100, (r / (min * 2)) * 100)}%`;
  fill.classList.toggle("ok", r >= min);
}

// quality gate: one meter per check and eye; the tick marks the gate's limit
const GATE_ROWS = [
  { key: "iris_px", label: "Iris size", unit: "px", d: 1, fail: "too_far", limit: (g) => g.min_iris_px, need: (g) => `≥ ${g.min_iris_px} px` },
  { key: "sharpness", label: "Sharpness", unit: "", d: 0, fail: "blurry", limit: (g) => g.min_sharpness, need: (g) => `≥ ${g.min_sharpness}` },
  { key: "openness", label: "Eye open", unit: "", d: 2, fail: "eye_closed", limit: (g) => g.min_openness, need: (g) => `≥ ${fmt(g.min_openness)}` },
  { key: "motion", label: "Motion", unit: "", d: 2, fail: "moving", limit: (g) => g.max_motion, need: (g) => `≤ ${fmt(g.max_motion)}`, inverse: true },
];
function buildMeters() {
  const box = $("#meters");
  for (const row of GATE_ROWS) {
    box.insertAdjacentHTML("beforeend", `<div class="m-label">${row.label}<small data-need="${row.key}"></small></div>` +
      EYES.map((e) => `<div class="meter" data-key="${row.key}" data-eye="${e}"><div class="m-track"><div class="m-fill"></div><div class="m-tick"></div></div><span class="m-value na">–</span></div>`).join(""));
  }
  box.insertAdjacentHTML("beforeend", `<div class="m-label">Iris code<small>≥ 25% valid</small></div>` +
    EYES.map((e) => `<div class="m-seg na" data-seg="${e}">–</div>`).join(""));
}
function renderGate(s) {
  for (const row of GATE_ROWS) {
    const limit = row.limit(s.gate);
    setText($(`[data-need="${row.key}"]`), row.need(s.gate));
    for (const e of EYES) {
      const m = $(`.meter[data-key="${row.key}"][data-eye="${e}"]`);
      const eye = s.eyes[e];
      const v = eye ? eye.scores[row.key] : null;
      const fill = $(".m-fill", m), val = $(".m-value", m);
      if (v === null || v === undefined) {
        fill.style.width = "0%"; setText(val, "–"); val.className = "m-value na"; continue;
      }
      // the bar is "how well it passes": the limit sits at the middle tick
      const frac = row.inverse ? 1 - Math.min(1, v / (limit * 2)) : Math.min(1, v / (limit * 2));
      fill.style.width = `${(frac * 100).toFixed(1)}%`;
      fill.classList.toggle("fail", eye.failed.includes(row.fail));
      setText(val, `${fmt(v, row.d)}${row.unit ? " " + row.unit : ""}`);
      val.className = "m-value";
    }
  }
  for (const e of EYES) {
    const el = $(`[data-seg="${e}"]`), eye = s.eyes[e];
    let text = "–", cls = "na";
    if (eye) {
      const segFail = eye.failed.find((f) => f.startsWith("seg:"));
      if (segFail) [text, cls] = [`Failed: ${segFail.slice(4).replaceAll("_", " ")}`, "fail"];
      else if (eye.good) [text, cls] = ["Encoded", ""];
      else [text, cls] = ["Waiting for the gate", "na"];
    }
    setText(el, text);
    el.className = `m-seg ${cls}`;
  }
  setText($("#gate-rate"), `${s.good_per_s} good frame${s.good_per_s === 1 ? "" : "s"}/s`);
}

// distance chart: drawn at the box's real pixel size, so dots and text are never stretched
function renderChart(s) {
  const box = $("#chart");
  const w = Math.round(box.clientWidth), h = Math.round(box.clientHeight);
  if (w < 50 || h < 50) return;
  const pad = { l: 34, r: 6, t: 10, b: 18 };
  const y0 = 0.15, y1 = 0.55;
  const now = Date.now() / 1000;
  const X = (t) => pad.l + ((t - (now - 60)) / 60) * (w - pad.l - pad.r);
  const Y = (d) => pad.t + ((y1 - Math.min(y1, Math.max(y0, d))) / (y1 - y0)) * (h - pad.t - pad.b);
  const thr = s.threshold;
  const pts = (s.history || []).filter((p) => p.t >= now - 60);
  const p = [];
  p.push(`<rect class="zone" x="${pad.l}" y="${Y(thr)}" width="${w - pad.l - pad.r}" height="${Y(y0) - Y(thr)}"/>`);
  for (const v of [0.2, 0.3, 0.4, 0.5]) {
    p.push(`<line class="grid" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`);
  }
  p.push(`<line class="chance" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(0.5)}" y2="${Y(0.5)}"/>`,
    `<text x="${w - pad.r - 2}" y="${Y(0.5) - 5}" text-anchor="end">strangers ≈ 0.5</text>`,
    `<line class="thr" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(thr)}" y2="${Y(thr)}"/>`,
    `<text class="zone-label" x="${pad.l + 6}" y="${Y(thr) + 14}">match zone ≤ ${thr.toFixed(2)}</text>`,
    `<text x="${pad.l}" y="${h - 3}">60 s ago</text><text x="${w - pad.r}" y="${h - 3}" text-anchor="end">now</text>`);
  for (const q of pts) p.push(`<circle class="pt${q.d <= thr ? " in" : ""}" cx="${X(q.t).toFixed(1)}" cy="${Y(q.d).toFixed(1)}" r="2.5"/>`);
  if (pts.length >= 3) {   // trend: rolling median of 5
    const med = pts.map((_, i) => {
      const win = pts.slice(Math.max(0, i - 2), i + 3).map((q) => q.d).sort((a, b) => a - b);
      return win[Math.floor(win.length / 2)];
    });
    p.push(`<polyline class="trend" points="${pts.map((q, i) => `${X(q.t).toFixed(1)},${Y(med[i]).toFixed(1)}`).join(" ")}"/>`);
  }
  if (pts.length) {
    const last = pts[pts.length - 1];
    p.push(`<circle class="last" cx="${X(last.t).toFixed(1)}" cy="${Y(last.d).toFixed(1)}" r="4.5"/>`);
  }
  box.innerHTML = `<svg xmlns="${SVG}" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}">${p.join("")}</svg>`;

  const value = $("#readout-value"), note = $("#readout-note");
  if (pts.length) {
    const recent = pts.slice(-5).map((q) => q.d).sort((a, b) => a - b);
    const m = recent[Math.floor(recent.length / 2)];
    setText(value, m.toFixed(3));
    value.classList.toggle("match", m <= thr);
    const under = pts.filter((q) => q.d <= thr).length;
    setText(note, `${under} of ${pts.length} frames in the match zone`);
  } else {
    setText(value, "–");
    value.classList.remove("match");
    setText(note, s.users ? "no good frames in the last minute" : "no one registered to compare with");
  }
}

function renderLog(s) {
  const items = (s.decisions || []).slice().reverse().slice(0, 5);
  const html = items.length
    ? items.map((d) => `<li><span class="who-l ${d.known ? "" : "unknown"}"><small>${clock(d.at).slice(0, 5)}</small>${d.known ? escapeHtml(d.name) : "Not registered"}</span><span class="d">${fmt(d.distance, 3)}</span></li>`).join("")
    : `<li class="log-empty">None yet</li>`;
  setHTML($("#log"), html);
}

function renderEyes(s) {
  for (const e of EYES) {
    const row = $(`.eye-row[data-eye="${e}"]`);
    const eye = s.eyes[e];
    const pill = $('[data-role="pill"]', row);
    if (!eye) {
      pill.className = "pill";
      setText(pill, s.status === "running" ? "Not in view" : "Camera off");
    } else {
      pill.className = `pill ${eye.good ? "good" : eye.failed.some((f) => f.startsWith("seg:")) ? "bad" : "warn"}`;
      setText(pill, eye.good ? "Passed" : failLabel(eye.failed[0] || ""));
    }
    if (eye && eye.seq >= 0 && eye.seq !== loadedSeq[e]) {   // images change only when the eye passed the gate
      loadedSeq[e] = eye.seq;
      passedAt[e] = Date.now();
      for (const kind of ["crop", "overlay"]) swapImage($(`img[data-kind="${kind}"]`, row), `/api/eye/${e}/${kind}.jpg?s=${eye.seq}`);
      if (eye.has_strip) swapImage($('img[data-kind="strip"]', row), `/api/eye/${e}/strip.jpg?s=${eye.seq}`);
    }
    setText($('[data-role="time"]', row), passedAt[e]
      ? `Last passed ${Math.round((Date.now() - passedAt[e]) / 1000)} s ago`
      : "No capture has passed yet");
  }
  if (s.snapshot_at && s.snapshot_at !== snapshotAt) {
    snapshotAt = s.snapshot_at;
    swapImage($("#snapshot"), `/api/snapshot.jpg?t=${snapshotAt}`, () => {
      $("#snap-empty").hidden = true;
      const amb = $("#ambient");   // the backdrop: the latest capture, blurred to colour only (every 5 s at most)
      if (Date.now() - ambientAt > 5000) {
        ambientAt = Date.now();
        amb.src = $("#snapshot").src;
        amb.classList.add("on");
      }
    });
    setText($("#snap-time"), clock(snapshotAt));
  }
}

// load an image off-screen and swap it in only when it has arrived: no blank flashes
function swapImage(img, src, done) {
  const pre = new Image();
  pre.onload = () => { img.src = src; img.hidden = false; if (done) done(); };
  pre.src = src;
}

// ------------------------------------------------------------ live: result card
function show(id) {
  for (const p of ["result-idle", "result-known", "result-unknown", "result-register"]) $(`#${p}`).hidden = p !== id;
}
let shown = null, shownSince = 0, shownUpdated = 0;
const resultKey = (r) => (r ? (r.known ? `u:${r.user_id}` : "unknown") : "none");
function heldResult(r) {
  // a decision stays on screen RESULT_HOLD_MS; its figures refresh at most once a second
  const now = Date.now();
  if (resultKey(r) !== resultKey(shown)) {
    if (shown && now - shownSince < RESULT_HOLD_MS) return shown;
    shown = r; shownSince = shownUpdated = now;
  } else if (r && now - shownUpdated >= 1000) {
    shown = r; shownUpdated = now;
  }
  return shown;
}

function renderResult(s) {
  if (s.mode === "register" && s.enrollment) { shown = null; return renderRegister(s); }
  const r = heldResult(s.result);
  if (!r) {
    show("result-idle");
    const saved = savedNotice && Date.now() < savedNotice.until;
    setText($("#idle-title"), saved ? `Saved ${savedNotice.name}` : s.status === "running" ? "Waiting for a good frame" : "Camera off");
    setText($("#idle-sub"), saved ? "Look at the camera again to be identified." : "A decision needs 3 good frames that agree.");
    return;
  }
  const eyes = Object.entries(r.eyes).map(([e, d]) => `${EYE_NAME[e].toLowerCase()} ${fmt(d, 3)}`).join(", ");
  if (r.known) {
    show("result-known");
    setText($("#known-name"), r.name);
    const photo = $("#known-photo"), initial = $("#known-initial");
    if (r.has_thumb) {
      const src = `/api/users/${r.user_id}/thumb.jpg`;
      if (!photo.src.endsWith(src)) photo.src = src;
      photo.hidden = false; initial.hidden = true;
    } else {
      photo.hidden = true; initial.hidden = false;
      setText(initial, r.name.slice(0, 1).toUpperCase());
    }
    const pct = Math.round(r.confidence * 100);
    $("#ring-fg").style.strokeDashoffset = (169.6 * (1 - r.confidence)).toFixed(1);
    setText($("#conf-value"), `${pct}%`);
    setHTML($("#known-detail"), `Distance <b>${fmt(r.distance, 3)}</b> ≤ ${fmt(r.threshold)}${eyes ? `<br>${eyes}` : ""}`);
  } else {
    show("result-unknown");
    setHTML($("#unknown-detail"), s.users === 0
      ? "No one is registered yet."
      : r.candidate
        ? `Closest is ${escapeHtml(r.candidate)} at <b>${fmt(r.distance, 3)}</b>; a match needs ≤ ${fmt(r.threshold)}.`
        : "No enrolled eye to compare with.");
    $("#prompt").style.visibility = s.prompt ? "visible" : "hidden";
  }
}

function renderRegister(s) {
  show("result-register");
  const p = s.enrollment;
  for (const e of EYES) {
    const slots = $(`#slots-${e}`);
    if (slots.children.length !== p.target) {
      slots.innerHTML = Array.from({ length: p.target }, (_, i) => `<div class="slot${i === p.min - 1 ? " min" : ""}"></div>`).join("");
    }
    [...slots.children].forEach((slot, i) => {
      if (i < p.counts[e] && !slot.firstChild) {
        slot.innerHTML = `<img src="/api/register/shot/${e}/${i}.jpg?t=${Date.now()}" alt="${EYE_NAME[e]} eye, shot ${i + 1}">`;
      } else if (i >= p.counts[e] && slot.firstChild) {
        slot.innerHTML = "";
      }
    });
  }
  setText($("#reg-title"), p.complete ? "All shots taken" : p.ready ? "Enough to save" : "Look at the camera");
  const hint = stableHint(s.hint);
  const [h1, h2] = hint === null ? ["Good, keep looking at the camera", ""] : HINTS[hint] || ["Hold still", ""];
  setText($("#reg-hint"), p.complete ? "Type the name and save." : `${h1}${h2 ? `. ${h2}` : ""}`);
  const name = $("#reg-name");
  if (name.disabled === p.ready) {
    name.disabled = !p.ready;
    if (p.ready) name.focus();
  }
  setText($("#reg-name-note"), p.ready
    ? (p.complete ? "Both eyes are complete." : `Shots continue up to ${p.target} per eye; you can save now.`)
    : `The name field opens once one eye has ${p.min} shots.`);
  $("#btn-save").disabled = !p.ready || !name.value.trim();
}

let lastSlow = 0;
async function poll() {
  try {
    const s = await api("/api/state");
    lastState = s;
    renderStatus(s);
    if (view === "live") {
      renderGuide(s);
      renderResult(s);
      if (Date.now() - lastSlow >= GATE_MS) {
        lastSlow = Date.now();
        renderGate(s);
        renderChart(s);
        renderLog(s);
        renderEyes(s);
      }
    }
  } catch (err) {
    setText($("#status-line"), `Server not reachable (${err.message})`);
  } finally {
    setTimeout(poll, POLL_MS);
  }
}

// ------------------------------------------------------------ live: actions
$("#btn-register").addEventListener("click", async () => {
  $("#reg-name").value = "";
  setText($("#reg-error"), "");
  await api("/api/register/start", { method: "POST" });
});
$("#btn-dismiss").addEventListener("click", () => api("/api/prompt/dismiss", { method: "POST" }));
$("#btn-cancel").addEventListener("click", () => api("/api/register/cancel", { method: "POST" }));
$("#reg-name").addEventListener("input", () => {
  $("#btn-save").disabled = !($("#reg-name").value.trim() && lastState?.enrollment?.ready);
});
$("#reg-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const name = $("#reg-name").value.trim();
  if (!name) return;
  setText($("#reg-error"), "");
  $("#btn-save").disabled = true;
  try {
    const user = await api("/api/register/save", { method: "POST", body: JSON.stringify({ name }) });
    savedNotice = { name: user.name, until: Date.now() + 6000 };
    $("#reg-name").value = "";
  } catch (e) {
    setText($("#reg-error"), e.message);
    $("#btn-save").disabled = false;
  }
});
buildMeters();

// ------------------------------------------------------------ users
async function loadUsers() {
  let users;
  try {
    users = await api("/api/users");
  } catch (e) {
    $("#users-count").textContent = `Could not load users (${e.message})`;
    return;
  }
  $("#users-count").textContent = `${users.length} registered`;
  $("#users-table").hidden = users.length === 0;
  $("#users-empty").hidden = users.length !== 0;
  const date = (iso) => new Date(iso).toLocaleString([], { year: "numeric", month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  $("#users-body").innerHTML = users.map((u) => {
    const thumb = u.has_thumb
      ? `<img class="avatar" src="/api/users/${u.id}/thumb.jpg" alt="${escapeHtml(u.name)}">`
      : `<div class="avatar avatar-none" aria-hidden="true">${escapeHtml(u.name.slice(0, 1).toUpperCase())}</div>`;
    const eye = (e) => (u.eyes[e] ? `<td class="num">${u.eyes[e]} shots</td>` : `<td class="num dash">–</td>`);
    return `<tr data-id="${u.id}">
      <td>${thumb}</td>
      <td class="name">${escapeHtml(u.name)}</td>
      ${eye("L")}${eye("R")}
      <td class="hide-sm">${date(u.created)}</td>
      <td class="id hide-sm">${u.id}</td>
      <td class="act"><button class="btn btn-small btn-danger" type="button" data-act="ask">Delete</button></td>
    </tr>`;
  }).join("");
}
$("#users-body").addEventListener("click", async (ev) => {
  const btn = ev.target.closest("button");
  if (!btn) return;
  const row = btn.closest("tr");
  const cell = $(".act", row);
  const name = $(".name", row).textContent;
  if (btn.dataset.act === "ask") {
    cell.innerHTML = `<span class="confirm">Delete ${escapeHtml(name)}?</span><button class="btn btn-small btn-danger" type="button" data-act="delete">Delete</button><button class="btn btn-small" type="button" data-act="keep">Keep</button>`;
    $('[data-act="keep"]', cell).focus();
  } else if (btn.dataset.act === "keep") {
    cell.innerHTML = `<button class="btn btn-small btn-danger" type="button" data-act="ask">Delete</button>`;
  } else if (btn.dataset.act === "delete") {
    btn.disabled = true;
    try {
      await api(`/api/users/${row.dataset.id}`, { method: "DELETE" });
    } catch (e) {
      cell.innerHTML = `<span class="error">${escapeHtml(e.message)}</span>`;
      return;
    }
    loadUsers();
  }
});

// ------------------------------------------------------------ settings
async function loadSettings() {
  const s = await api("/api/settings");
  $("#set-camera").value = s.camera === null ? "" : String(s.camera);
  $("#set-threshold").value = s.threshold.toFixed(2);
  $("#set-threshold").min = s.threshold_range[0];
  $("#set-threshold").max = s.threshold_range[1];
  $("#cam-current").textContent = s.camera_in_use === null ? "In use: none" : `In use: camera ${s.camera_in_use}`;
  $("#thr-note").textContent = `Default ${s.default_threshold.toFixed(2)}, chosen on the CASIA dataset; not yet calibrated for webcam captures.`;
}
$("#settings-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const err = $("#set-error"), ok = $("#set-ok");
  err.hidden = ok.hidden = true;
  const camera = $("#set-camera").value;
  try {
    await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({ camera: camera === "" ? null : Number(camera), threshold: Number($("#set-threshold").value) }),
    });
    ok.hidden = false;
    setTimeout(() => { ok.hidden = true; }, 2500);
    setTimeout(loadSettings, 1500);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
});

route();
poll();
