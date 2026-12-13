// Iris recognition, local app. Polls /api/state, streams /video.mjpg, drives register / users / settings.
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];
const EYES = ["L", "R"];
const EYE_NAME = { L: "Left", R: "Right" };
const POLL_MS = 250;
const GATE_MS = 500;        // gate table and chart refresh
const HINT_HOLD_MS = 800;   // a new guidance message must persist this long before it shows
const RESULT_HOLD_MS = 800;  // a decision stays on screen at least this long (no flicker, no lag)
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
  const res = await fetch(path, { cache: "no-store", headers: { "Content-Type": "application/json" }, ...options });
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
const VIEWS = ["live", "users", "analysis", "settings"];
let view = "live";
function route() {
  view = (location.hash || "#live").slice(1);
  if (!VIEWS.includes(view)) view = "live";
  for (const v of VIEWS) $(`#view-${v}`).hidden = v !== view;
  $$(".rail-link").forEach((a) => {
    if (a.dataset.view === view) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  setVideo(view === "live" && !uploadMode && lastState && lastState.status === "running");
  if (view === "users") loadUsers();
  if (view === "settings") loadSettings();
  if (view === "analysis") loadSessions();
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
    const many = s.faces && s.faces.length > 1 ? ` · <b>${s.faces.length}</b> faces: click one to follow it` : "";
    setHTML(line, `Camera <b>${s.camera}</b>${size} · <b>${s.users}</b> registered · threshold <b>${fmt(s.threshold)}</b>${many}`);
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
  if (view === "live") setVideo(showVideo && !uploadMode);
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
  setText($("#dist-title"), `Match distance · ${s.matcher.title}`);
  const [y0, y1] = s.matcher.chart_range;
  const chance = s.matcher.chance;
  const now = Date.now() / 1000;
  const X = (t) => pad.l + ((t - (now - 60)) / 60) * (w - pad.l - pad.r);
  const Y = (d) => pad.t + ((y1 - Math.min(y1, Math.max(y0, d))) / (y1 - y0)) * (h - pad.t - pad.b);
  const thr = s.threshold;
  const pts = (s.history || []).filter((p) => p.t >= now - 60);
  const p = [];
  p.push(`<rect class="zone" x="${pad.l}" y="${Y(thr)}" width="${w - pad.l - pad.r}" height="${Y(y0) - Y(thr)}"/>`);
  const step = (y1 - y0) > 0.6 ? 0.2 : 0.1;
  for (let v = Math.ceil((y0 + 0.01) / step) * step; v < y1 + 1e-9; v += step) {
    p.push(`<line class="grid" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(v)}" y2="${Y(v)}"/><text x="${pad.l - 6}" y="${Y(v) + 4}" text-anchor="end">${v.toFixed(1)}</text>`);
  }
  if (chance) {
    p.push(`<line class="chance" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(chance)}" y2="${Y(chance)}"/>`,
      `<text x="${w - pad.r - 2}" y="${Y(chance) - 5}" text-anchor="end">strangers ≈ ${chance}</text>`);
  }
  p.push(`<line class="thr" x1="${pad.l}" x2="${w - pad.r}" y1="${Y(thr)}" y2="${Y(thr)}"/>`,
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

// one row of the "all three matchers" table: answer, confidence bar and %, distance against the threshold
function mtRow(m) {
  const tag = m.decides ? '<span class="mt-tag">decides</span>' : "";
  const title = `<span class="mt-title" title="${escapeHtml(m.title)}">${escapeHtml(m.title.replace(" (SFace)", ""))}${tag}</span>`;
  const cls = `mt-row ${m.state}${m.decides ? " decides" : ""}`;
  if (m.state === "unavailable") {
    return `<li class="${cls}" title="${escapeHtml(m.message || "")}">${title}<span class="mt-answer">Unavailable</span>
      <span class="mt-pct">–</span><span class="mt-bar"></span><span class="mt-dist">model not loaded</span></li>`;
  }
  const pct = m.confidence === null || m.confidence === undefined ? null : Math.round(m.confidence * 100);
  const dist = m.distance !== null && m.distance !== undefined ? m.distance : m.latest;
  const op = m.state === "known" ? "≤" : m.state === "unknown" ? ">" : "vs";
  const answer = m.state === "known" ? escapeHtml(m.name)
    : m.state === "unknown" ? `Not registered${m.candidate ? ` <small>(closest ${escapeHtml(m.candidate)})</small>` : ""}`
      : "Identifying…";
  return `<li class="${cls}">${title}<span class="mt-answer">${answer}</span>
    <span class="mt-pct">${pct === null ? "–" : `${pct}%`}</span>
    <span class="mt-bar"><i style="width:${pct === null ? 0 : pct}%"></i></span>
    <span class="mt-dist">${dist === null || dist === undefined ? "no reading yet" : `distance ${fmt(dist, 3)} ${op} ${fmt(m.threshold)}`}</span></li>`;
}

function renderMatchers(s) {
  const reg = s.mode === "register";
  $("#result-mt").hidden = reg;
  $("#result").classList.toggle("registering", reg);
  const faces = s.faces || [];
  const many = faces.length > 1;
  setText($("#mt-note"), !faces.length ? "No face yet" : many ? "for the selected person" : "for the face in view");
  if (!reg) setHTML($("#mt-list"), (s.matchers || []).map(mtRow).join(""));
  // people in view: one chip each, the selected one pressed; a click follows (or, registering, picks) that face
  const people = $("#people");
  people.hidden = !many;
  if (!many) return;
  const picked = reg && s.enrollment ? s.enrollment.track : s.focus;
  const chips = faces.slice().sort((a, b) => b.box[0] - a.box[0]).map((f) => {   // mirrored: left to right on screen
    const t = f.tentative;
    const [text, kind] = f.decided ? (f.known ? [`${f.name} ${Math.round(f.confidence * 100)}%`, "good"] : ["Not registered", "warn"])
      : t ? [`${t.known ? t.name : "Not registered"}?`, ""] : ["Identifying…", ""];
    return `<button type="button" class="person-chip" data-track="${f.track}" aria-pressed="${f.track === picked}">`
      + `<span class="dot ${kind}"></span>${escapeHtml(text)}</button>`;
  }).join("");
  setHTML(people, (reg ? '<span class="note">Who to register:</span>' : "") + chips);
}
$("#people").addEventListener("click", async (ev) => {
  const chip = ev.target.closest(".person-chip");
  if (chip) { try { await api("/api/focus", { method: "POST", body: JSON.stringify({ track: Number(chip.dataset.track) }) }); } catch { /* gone */ } }
});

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
  const eyes = Object.entries(r.eyes).filter(([e]) => e in EYE_NAME).map(([e, d]) => `${EYE_NAME[e].toLowerCase()} ${fmt(d, 3)}`).join(", ");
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
    $$(".calib").forEach((el) => { el.hidden = !!s.calibrated; });
    setHTML($("#known-detail"), `Distance <b>${fmt(r.distance, 3)}</b> ≤ ${fmt(r.threshold)}${eyes ? `<br>${eyes}` : ""}`);
    setHTML($("#known-by"), `Decided by <b>${escapeHtml(r.matcher_title || r.matcher)}</b> · ${r.votes} frames`);
  } else {
    show("result-unknown");
    setHTML($("#unknown-by"), `Decided by <b>${escapeHtml(r.matcher_title || r.matcher)}</b>`);
    $$(".calib").forEach((el) => { el.hidden = !!s.calibrated; });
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
  const pickFace = p.track === null || (p.lost && s.faces.length > 1);
  setText($("#reg-title"), pickFace ? "Click the person to register" : p.complete ? "All shots taken" : p.ready ? "Enough to save" : "Look at the camera");
  const hint = stableHint(s.hint);
  const [h1, h2] = hint === null ? ["Good, keep looking at the camera", ""] : HINTS[hint] || ["Hold still", ""];
  setText($("#reg-hint"), p.complete ? "Type the name and save." : `${h1}${h2 ? `. ${h2}` : ""}`);
  const name = $("#reg-name");
  if (name.disabled === p.ready) {
    name.disabled = !p.ready;
    if (p.ready) name.focus();
  }
  const face = ` Face shots ${p.raw}/${p.raw_target}.`;
  setText($("#reg-name-note"), (p.ready
    ? (p.complete ? "All shots taken." : `Shots continue up to ${p.target} per eye; you can save now.`)
    : `The name field opens once one eye has ${p.min} shots, or there are 3 face shots.`) + face);
  $("#btn-save").disabled = !p.ready || !name.value.trim();
}

let lastSlow = 0;
async function poll() {
  try {
    // upload mode does not touch the engine: the camera is released while it is open
    const s = await api(view === "live" && uploadMode ? "/api/state?touch=0" : "/api/state");
    lastState = s;
    renderStatus(s);
    if (view === "analysis") renderJob(s.job);
    if (view === "live" && uploadMode) {
      setHTML($("#status-line"), `Camera off · <b>${s.users}</b> registered · ${escapeHtml(s.matcher.title)} threshold <b>${fmt(s.threshold)}</b>`);
    } else if (view === "live") {
      renderGuide(s);
      renderResult(s);
      renderMatchers(s);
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
    const raw = u.raw ? `<td class="num">${u.raw}</td>` : `<td class="num dash" title="registered before face shots were kept">–</td>`;
    return `<tr data-id="${u.id}">
      <td>${thumb}</td>
      <td class="name">${escapeHtml(u.name)}</td>
      ${eye("L")}${eye("R")}${raw}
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
let settingsData = null;
function showMatcherThreshold(name) {
  const m = settingsData.matchers.find((x) => x.name === name);
  const t = $("#set-threshold");
  t.min = m.threshold_range[0];
  t.max = m.threshold_range[1];
  t.value = m.threshold.toFixed(2);
  $("#thr-range").textContent = `${m.title}: between ${m.threshold_range[0]} and ${m.threshold_range[1]}.`
    + (m.chance ? ` Two unrelated irises give about ${m.chance}.` : "");
  $("#thr-note").textContent = name === "iris"
    ? `Default ${m.default_threshold.toFixed(2)}, chosen on the CASIA dataset; not calibrated for webcam captures.`
    : `Default ${m.default_threshold.toFixed(2)} is a starting guess: fit it on the Analysis page from recorded sessions.`;
}
async function loadSettings() {
  const s = await api("/api/settings");
  settingsData = s;
  $("#set-camera").value = s.camera === null ? "" : String(s.camera);
  $("#set-matcher").innerHTML = s.matchers.map((m) => `<option value="${m.name}">${escapeHtml(m.title)}</option>`).join("");
  $("#set-matcher").value = s.matcher;
  showMatcherThreshold(s.matcher);
  $("#cam-current").textContent = s.camera_in_use === null ? "In use: none" : `In use: camera ${s.camera_in_use}`;
  for (const [id, value, [lo, hi]] of [["enroll", s.enroll_shots, s.enroll_range], ["raw", s.raw_shots, s.raw_range]]) {
    const input = $(`#set-${id}`);
    input.min = lo; input.max = hi; input.value = value;
    $(`#${id}-range`).textContent = `Between ${lo} and ${hi}.`;
  }
}
$("#set-matcher").addEventListener("change", () => showMatcherThreshold($("#set-matcher").value));
$("#settings-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const err = $("#set-error"), ok = $("#set-ok");
  err.hidden = ok.hidden = true;
  const camera = $("#set-camera").value;
  try {
    await api("/api/settings", {
      method: "POST",
      body: JSON.stringify({ camera: camera === "" ? null : Number(camera), threshold: Number($("#set-threshold").value),
        matcher: $("#set-matcher").value, enroll_shots: Number($("#set-enroll").value),
        raw_shots: Number($("#set-raw").value) }),
    });
    ok.hidden = false;
    setTimeout(() => { ok.hidden = true; }, 2500);
    setTimeout(loadSettings, 1500);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
});

// ------------------------------------------------------------ analysis
// One question per session: who is this, and do the three matchers agree?
const MATCHERS = [   // display order: what each looks at, in plain words
  { id: "face", title: "Face", what: "the whole face (SFace network)" },
  { id: "eye", title: "Eye region", what: "lids, folds and brow around each eye" },
  { id: "iris", title: "Iris code", what: "the iris texture, the CASIA method" },
];
const MATCHER_TITLE = Object.fromEntries(MATCHERS.map((m) => [m.id, m.title]));
const MATCHER_TITLE_FULL = { iris: "Iris code", eye: "Eye region", face: "Face (SFace)" };
const USER_COLORS = ["#0a84ff", "#30d158", "#bf5af2", "#ffd60a", "#64d2ff", "#ff9f0a"];
let sessionsData = [], selected = null, lastJobKey = "";

function sessionLabel(s) {
  const m = s.stamp.match(/^(\d{4})(\d{2})(\d{2})-(\d{2})(\d{2})/);
  return m ? `${m[3]}/${m[2]} ${m[4]}:${m[5]}` : s.stamp;
}

// What the session list says in one line: the name most matchers gave, or why there is none.
function sessionSummary(s) {
  if (!s.analyzed) return { text: "Not analysed", cls: "" };
  const names = Object.values(s.votes || {}).filter((v) => v && v !== "Not registered");
  if (!names.length) return { text: "Not recognised", cls: "no" };
  const top = names.sort((a, b) => names.filter((x) => x === b).length - names.filter((x) => x === a).length)[0];
  const n = names.filter((x) => x === top).length;
  return { text: `${top} · ${n} of ${Object.keys(s.votes).length}`, cls: "yes" };
}

async function loadSessions() {
  let data;
  try {
    data = await api("/api/sessions");
  } catch (e) {
    setText($("#an-status"), `Could not load sessions (${e.message})`);
    return;
  }
  sessionsData = data.sessions;
  renderJob(data.job);
  setText($("#sess-count"), `${sessionsData.length}`);
  $("#sess-list").innerHTML = sessionsData.length ? sessionsData.map((s) => {
    const sum = sessionSummary(s);
    return `<li><button type="button" class="sess${s.id === selected ? " on" : ""}" data-id="${s.id}">
      <span class="sess-top"><b>${escapeHtml(s.label)}</b><small>${sessionLabel(s)}</small></span>
      <span class="sess-sum ${sum.cls}">${escapeHtml(sum.text)}</span></button></li>`;
  }).join("") : `<li class="log-empty">No sessions yet</li>`;
  if (!selected && sessionsData.length) selectSession(sessionsData[0].id);
}

$("#sess-list").addEventListener("click", (ev) => {
  const b = ev.target.closest("button.sess");
  if (b) selectSession(b.dataset.id);
});

async function selectSession(id) {
  selected = id;
  $$("#sess-list button.sess").forEach((b) => b.classList.toggle("on", b.dataset.id === id));
  const s = sessionsData.find((x) => x.id === id);
  $("#an-empty").hidden = true;
  const rep = $("#report");
  rep.hidden = false;
  if (!s || !s.analyzed) {
    rep.innerHTML = `<div class="rep-head"><div><h2>${escapeHtml(id.split("/")[0])}</h2>
      <p class="rep-finding">${s ? s.frames : 0} frames recorded, not analysed yet.</p></div>
      <div class="rep-actions"><button class="btn btn-primary" type="button" data-act="analyze">Analyse</button></div></div>`;
    return;
  }
  try {
    renderReport(id, await api(`/api/sessions/${id}/analysis`));
  } catch (e) {
    rep.innerHTML = `<p class="error">${escapeHtml(e.message)}</p>`;
  }
}

function userColor(users, uid) {
  const ids = Object.keys(users);
  return USER_COLORS[Math.max(0, ids.indexOf(uid)) % USER_COLORS.length];
}
const median = (v) => { const s = v.slice().sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };

// One matcher's answer for the session, from the saved analysis.
function verdict(a, id) {
  const m = a.matchers[id];
  if (!m) return null;
  const users = Object.entries(m.per_user).filter(([, v]) => v.length)
    .map(([uid, v]) => ({ uid, name: a.users[uid] || uid, med: median(v), n: v.length }))
    .sort((x, y) => x.med - y.med);
  const total = Object.values(m.share).reduce((s, c) => s + c, 0);
  const key = m.vote.result && m.vote.result !== "unknown" ? m.vote.result : "unknown";
  const agree = total ? (m.share[key] || 0) / total : 0;
  let answer, cls;
  if (!users.length) { answer = "Nothing to compare"; cls = "none"; }
  else if (!m.vote.decided) { answer = "No decision"; cls = "none"; }
  else if (key === "unknown") { answer = "Not registered"; cls = "no"; }
  else { answer = a.users[key] || key; cls = "yes"; }
  return { m, users, agree, answer, cls, known: cls === "yes" };
}

// Distance of the closest user against the threshold: a track with the limit marked.
function limitBar(d, thr, scaleMax, color) {
  const pct = (x) => `${Math.min(100, (x / scaleMax) * 100).toFixed(1)}%`;
  return `<span class="lim" aria-hidden="true"><span class="lim-fill" style="width:${pct(d)};background:${color}"></span><span class="lim-thr" style="left:${pct(thr)}"></span></span>`;
}

function details(a, id, v) {
  const m = v.m;
  const scaleMax = Math.max(m.threshold * 2, ...v.users.map((u) => u.med)) * 1.05;
  const rows = v.users.map((u) => `<tr>
      <th scope="row"><i class="sw" style="background:${userColor(a.users, u.uid)}"></i>${escapeHtml(u.name)}</th>
      <td class="num">${u.med.toFixed(3)}</td>
      <td class="bar">${limitBar(u.med, m.threshold, scaleMax, userColor(a.users, u.uid))}</td>
      <td>${u.med <= m.threshold ? "within the limit" : "too far"}</td></tr>`).join("");
  const n = m.timeline.length;
  const cells = m.timeline.map((f, i) => {
    const fill = !f.usable || f.d === null ? "rgba(255,255,255,.08)" : f.user ? userColor(a.users, f.user) : "var(--negative)";
    return `<rect x="${i}" y="0" width="1" height="1" fill="${fill}"/>`;
  }).join("");
  const seen = [...new Set(m.timeline.filter((f) => f.usable && f.d !== null).map((f) => f.user || "unknown"))];
  const legend = seen.map((k) => `<span><i class="sw" style="background:${k === "unknown" ? "var(--negative)" : userColor(a.users, k)}"></i>${k === "unknown" ? "Not registered" : escapeHtml(a.users[k] || k)}</span>`).join("")
    + (m.timeline.some((f) => !f.usable || f.d === null) ? `<span><i class="sw" style="background:rgba(255,255,255,.16)"></i>Frame not usable</span>` : "");
  return `<div class="det">
    <div><h4>Median distance to each registered person</h4>
      <table class="det-table"><tbody>${rows}</tbody></table>
      <p class="note">The mark on each bar is the limit (${m.threshold.toFixed(2)}). Shorter is more alike.</p></div>
    <div><h4>Answer for each frame, start to end</h4>
      <svg class="tl" viewBox="0 0 ${n} 1" preserveAspectRatio="none" role="img" aria-label="Answer for each of ${n} frames">${cells}</svg>
      <p class="legend">${legend}</p></div>
  </div>`;
}

function finding(vs) {
  const shown = vs.filter((x) => x.v);
  const list = (ts) => (ts.length > 1 ? `${ts.slice(0, -1).join(", ")} and ${ts[ts.length - 1].toLowerCase()}` : ts[0]);
  const groups = {};
  for (const x of shown) (groups[x.v.answer] = groups[x.v.answer] || []).push(x.title);
  const known = Object.entries(groups).filter(([ans]) => shown.find((x) => x.v.answer === ans).v.known)
    .sort((p, q) => q[1].length - p[1].length);
  if (!known.length) return "No matcher recognised this person.";
  if (known[0][1].length === shown.length) return `All ${shown.length} matchers say this is ${known[0][0]}.`;
  const say = (ans, ts, verb) => `${list(ts)} ${ts.length > 1 ? "say" : "says"} ${verb(ans)}`;
  return Object.entries(groups).sort((p, q) => (q[0] === known[0][0]) - (p[0] === known[0][0]))
    .map(([ans, ts]) => {
      const v = shown.find((x) => x.v.answer === ans).v;
      return say(ans, ts, (x) => (v.known ? `this is ${x}` : x.toLowerCase()));
    }).join(". ") + ".";
}

function renderReport(id, a) {
  const [label, stamp] = id.split("/");
  const img = (name, alt) => (name ? `<img src="/api/sessions/${label}/${stamp}/img/${name}" alt="${alt}">` : `<span class="img-none">no image</span>`);
  const vs = MATCHERS.filter((x) => a.matchers[x.id]).map((x) => ({ ...x, v: verdict(a, x.id) }));
  const rows = vs.map(({ id: mid, title, what, v }) => {
    const best = v.users[0];
    const closest = best
      ? `<span class="close-d">${best.med.toFixed(3)}</span><span class="close-of">${escapeHtml(best.name)}, limit ${v.m.threshold.toFixed(2)}</span>
         ${limitBar(best.med, v.m.threshold, Math.max(v.m.threshold * 2, best.med) * 1.05, best.med <= v.m.threshold ? "var(--positive)" : "var(--negative)")}`
      : `<span class="close-of">${mid === "iris" ? "no one has iris shots" : "no one has face shots yet"}</span>`;
    return `<details class="vrow">
      <summary>
        <span class="v-m"><b>${title}</b><small>${what}</small></span>
        <span class="v-a ${v.cls}">${escapeHtml(v.answer)}</span>
        <span class="v-p">${v.users.length && v.m.vote.decided ? `<b>${Math.round(v.agree * 100)}%</b><small>of ${v.m.usable} usable frames</small>` : `<small>${v.m.usable} of ${a.frames} frames usable</small>`}</span>
        <span class="v-c">${closest}</span>
        <span class="v-more" aria-hidden="true">Details</span>
      </summary>
      ${v.users.length ? details(a, mid, v) : `<p class="note det">Register someone (Live screen, or "Enroll" above) to compare this session with.</p>`}
    </details>`;
  }).join("");

  const s = (a.samples || [])[Math.floor(((a.samples || []).length - 1) / 2)];
  const eye = (e) => s && s.eyes[e];
  const sample = s ? `<div class="seen">
      ${s.face ? `<figure>${img(s.face, "Face as the face matcher sees it")}<figcaption>Face</figcaption></figure>` : ""}
      ${["R", "L"].filter(eye).map((e) => `<figure>${img(eye(e).region, `${EYE_NAME[e]} eye region`)}<figcaption>${EYE_NAME[e]} eye region</figcaption></figure>`).join("")}
      ${["R", "L"].filter(eye).map((e) => `<figure>${img(eye(e).overlay, `${EYE_NAME[e]} iris segmentation`)}<figcaption>${EYE_NAME[e]} iris · ${eye(e).iris_ok ? "found" : "rejected"}</figcaption></figure>`).join("")}
    </div>` : "";

  $("#report").innerHTML = `<div class="rep-head">
      <div><h2>${escapeHtml(label)} <small>${sessionLabel({ stamp })} · ${a.frames} frames · ${a.seconds} s</small></h2>
        <p class="rep-finding">${escapeHtml(finding(vs))}</p>
        ${a.calibrated ? "" : `<p class="note">The limits are first guesses: they are set once a second person has been recorded.</p>`}</div>
      <div class="rep-actions">
        <form class="enroll-form" id="enroll-form"><input id="enroll-name" type="text" maxlength="60" required aria-label="Name to register this session under">
          <button class="btn btn-primary" type="submit">Register as this name</button></form>
        <button class="btn" type="button" data-act="analyze">Analyse again</button>
      </div></div>
    <p class="error" id="rep-error" role="alert" hidden></p>
    <div class="verdicts" aria-label="Answer of each matcher">
      <div class="vhead"><span>Matcher</span><span>Says</span><span>Frames agreeing</span><span>Closest person: distance</span><span></span></div>
      ${rows}
    </div>
    ${sample ? `<h3 class="rep-sub">What the matchers saw, one frame at ${s.t.toFixed(0)} s</h3>${sample}` : ""}`;
  $("#enroll-name").value = label;
}

$("#report").addEventListener("click", async (ev) => {
  const b = ev.target.closest('button[data-act="analyze"]');
  if (!b || !selected) return;
  b.disabled = true;
  try {
    renderJob(await api(`/api/sessions/${selected}/analyze`, { method: "POST" }));
  } catch (e) {
    b.disabled = false;
    setText($("#an-status"), e.message);
  }
});
$("#report").addEventListener("submit", async (ev) => {
  if (ev.target.id !== "enroll-form") return;
  ev.preventDefault();
  const err = $("#rep-error");
  err.hidden = true;
  try {
    const u = await api(`/api/sessions/${selected}/enroll`, { method: "POST", body: JSON.stringify({ name: $("#enroll-name").value.trim() }) });
    setText($("#an-status"), `Registered ${u.name} from this session. Analyse a session again to compare with them.`);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
});

$("#rec-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const err = $("#rec-error");
  err.hidden = true;
  try {
    const job = await api("/api/sessions/record", { method: "POST",
      body: JSON.stringify({ label: $("#rec-label").value.trim(), seconds: Number($("#rec-seconds").value) }) });
    selected = job.session;
    renderJob(job);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
});

function renderJob(job) {
  const box = $("#job");
  const running = job && job.status === "running";
  $("#btn-record").disabled = running;
  if (!job) { box.hidden = true; return; }
  box.hidden = false;
  $("#job-fill").style.width = `${Math.round((job.progress || 0) * 100)}%`;
  $("#job-fill").classList.toggle("fail", job.status === "error");
  const what = job.kind === "record" ? `Recording ${job.session}: ${job.saved || 0} frames` : `Analysing ${job.session}: ${job.message}`;
  setText($("#job-text"), job.status === "error" ? `${job.session}: ${job.message}` : job.status === "done" ? `${job.session}: analysed` : what);
  const key = `${job.session}|${job.kind}|${job.status}`;
  if (key !== lastJobKey) {
    const finished = lastJobKey && job.status !== "running";
    lastJobKey = key;
    if (finished || job.kind === "analyze") loadSessions().then(() => { if (finished && selected === job.session) selectSession(job.session); });
  }
}

// ------------------------------------------------------------ upload mode
// Photos and videos instead of the camera: each file is analysed on the server like camera
// frames and shown as a card. Register mode pools the files' shots into one new user.
let uploadMode = localStorage.getItem("iris-mode") === "upload";
let upTask = "identify", upLimits = null, upItems = [], upBusy = false;

function setMode(mode) {
  uploadMode = mode === "upload";
  localStorage.setItem("iris-mode", mode);
  $$(".seg-btn[data-mode]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
  $("#live-body").hidden = uploadMode;
  $("#upload-body").hidden = !uploadMode;
  setText($("#live-title"), uploadMode ? "Identify from files" : "Live identification");
  setVideo(!uploadMode && view === "live" && lastState && lastState.status === "running");
  if (uploadMode) loadUploadLimits();
}
$$(".seg-btn[data-mode]").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

function setTask(task) {
  upTask = task;
  $$(".seg-btn[data-task]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.task === task)));
  setText($("#up-task-note"), task === "identify"
    ? "Each file is identified on its own. A video is decided by the same vote as the camera."
    : "All the files below are pooled into one new user: pick several photos of one person, or a video.");
  renderUploads();
}
$$(".seg-btn[data-task]").forEach((b) => b.addEventListener("click", () => setTask(b.dataset.task)));

async function loadUploadLimits() {
  upLimits = await api("/api/upload/limits");
  const l = upLimits, ext = (xs) => xs.map((x) => x.slice(1).toUpperCase()).join(", ");
  $("#up-files").accept = [...l.photo_types, ...l.video_types].join(",");
  setText($("#up-limits"), `Photos: ${ext(l.photo_types)}, up to ${l.max_photo_mb} MB each. `
    + `Videos: ${ext(l.video_types)}, up to ${l.max_video_mb} MB; ${l.video_rate} frames a second are used, `
    + `at most ${l.video_max_frames} per video. Registration keeps up to ${l.enroll_shots} iris shots per eye `
    + `and ${l.raw_shots} face shots (Settings).`);
  renderUploads();
}

function fileProblem(file) {
  if (!upLimits) return null;
  const ext = `.${file.name.split(".").pop().toLowerCase()}`;
  const photo = upLimits.photo_types.includes(ext), vid = upLimits.video_types.includes(ext);
  if (!photo && !vid) return `${ext.toUpperCase().slice(1)} is not a supported type`;
  const mb = photo ? upLimits.max_photo_mb : upLimits.max_video_mb;
  if (file.size > mb * 1048576) return `${(file.size / 1048576).toFixed(1)} MB is over the ${mb} MB limit`;
  return null;
}

async function handleFiles(files) {
  if (upBusy || !files.length) return;
  if (!upLimits) await loadUploadLimits();
  upBusy = true;
  $("#up-error").hidden = true;
  const list = [...files];
  for (let i = 0; i < list.length; i++) {
    const f = list[i];
    setText($("#up-progress"), `Analysing ${i + 1} of ${list.length}: ${f.name}`);
    const problem = fileProblem(f);
    if (problem) { upItems.unshift({ error: problem, file: f.name }); renderUploads(); continue; }
    try {
      const res = await fetch(`/api/upload?filename=${encodeURIComponent(f.name)}`,
        { method: "POST", body: f, headers: { "Content-Type": "application/octet-stream" } });
      const body = await res.json().catch(() => null);
      if (!res.ok) throw new Error((body && body.detail) || `${res.status} ${res.statusText}`);
      upItems.unshift(body);
      if (body.people.length === 1) upPicked.add(`${body.id}:${body.people[0].person}`);
    } catch (err) {
      upItems.unshift({ error: err.message, file: f.name });
    }
    renderUploads();
  }
  setText($("#up-progress"), "");
  upBusy = false;
  $("#up-files").value = "";
}
$("#up-files").addEventListener("change", (ev) => handleFiles(ev.target.files));
const drop = $("#drop");
["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => handleFiles(ev.dataTransfer.files));
$("#up-clear").addEventListener("click", () => { upItems = []; upPicked.clear(); renderUploads(); });

const reasonsText = (rs) => rs.map((r) => (r === "no_face" ? "No face found" : failLabel(r))).join(", ");

function upAnswer(r, p) {
  const res = p.result;
  if (upTask === "register") {
    const m = p.material;
    const nothing = !m.L && !m.R && !m.raw;
    return `<p class="result-label">Material for registration</p>
      <p class="result-name${nothing ? " muted-name" : ""}">${nothing ? "Nothing usable" : `${m.L + m.R} iris, ${m.raw} face`}</p>
      <p class="result-sub">Iris shots left ${m.L}, right ${m.R}; face shots ${m.raw}.</p>`;
  }
  const calib = (r.calibrated ? "" : ' <span class="pill warn">uncalibrated</span>')
    + `<span class="by">Decided by <b>${escapeHtml(MATCHER_TITLE_FULL[r.matcher] || r.matcher)}</b></span>`;
  if (!res) {
    const f = p.frame_list;
    let why;
    if (r.kind === "photo") why = f[0].reasons.length ? reasonsText(f[0].reasons) : "No matcher could read this face";
    else {
      const v = p.matchers[r.matcher];
      why = v && v.usable ? `${v.usable} usable frames, but never 3 in a row that agree`
        : `No usable frame: ${reasonsText([...new Set(f.flatMap((x) => x.reasons))]) || "none passed"}`;
    }
    return `<p class="result-label">Result${calib}</p><p class="result-name muted-name">No decision</p><p class="result-sub">${escapeHtml(why)}</p>`;
  }
  const votes = r.kind === "video" ? ` · ${res.votes} vote${res.votes === 1 ? "" : "s"}` : "";
  if (res.known) {
    const pic = res.has_thumb ? `<img class="who-photo" src="/api/users/${res.user_id}/thumb.jpg" alt="">`
      : `<div class="who-photo who-initial" aria-hidden="true">${escapeHtml(res.name.slice(0, 1).toUpperCase())}</div>`;
    return `<p class="result-label">Identified${calib}</p>
      <div class="who up-who">${pic}<div class="who-text"><p class="result-name">${escapeHtml(res.name)}</p>
      <p class="result-sub">Distance <b>${fmt(res.distance, 3)}</b> ≤ ${fmt(res.threshold)}${votes} · ${Math.round(res.confidence * 100)}%</p></div></div>`;
  }
  return `<p class="result-label">Result${calib}</p><p class="result-name">Not registered</p>
    <p class="result-sub">${r.users === 0 ? "No one is registered yet." : res.candidate
      ? `Closest is ${escapeHtml(res.candidate)} at <b>${fmt(res.distance, 3)}</b>; a match needs ≤ ${fmt(res.threshold)}${votes}.`
      : "No enrolled shot to compare with."}</p>`;
}

function upEyes(r, p) {
  return EYES.filter((e) => p.eyes[e]).map((e) => {
    const x = p.eyes[e], part = `${p.person}${e}`;
    const img = (k) => (x.images.includes(k) ? `<img src="/api/upload/${r.id}/${part}/${k}.jpg" alt="${EYE_NAME[e]} eye ${k}">` : "");
    const pill = x.good ? '<span class="pill good">Passed</span>'
      : `<span class="pill bad">${escapeHtml(reasonsText(x.failed) || "Failed")}</span>`;
    return `<div class="eye-row">
      <figure class="tile">${img("crop")}<figcaption>${EYE_NAME[e]} eye</figcaption></figure>
      <figure class="tile">${img("overlay")}<figcaption>Segmentation</figcaption></figure>
      <div class="eye-meta"><div class="eye-head"><h2>${EYE_NAME[e]} eye</h2>${pill}</div>
      <div class="strip-box">${x.images.includes("strip") ? `<img class="strip" src="/api/upload/${r.id}/${part}/strip.jpg" alt="${EYE_NAME[e]} iris unwrapped">` : ""}<span>Unwrapped iris</span></div>
      <p class="eye-time">iris ${fmt(x.scores.iris_px, 0)} px · sharpness ${fmt(x.scores.sharpness, 0)}</p></div></div>`;
  }).join("");
}

function upMatchers(r, p) {
  return Object.entries(p.matchers).map(([n, a]) => {
    const base = { matcher: n, title: MATCHER_TITLE_FULL[n] || n, decides: n === r.matcher };
    if (!a) return mtRow({ ...base, state: "waiting", latest: null, confidence: null });
    const decided = r.kind === "photo" || a.final;
    const state = !decided ? "waiting" : a.known ? "known" : "unknown";
    return mtRow({ ...base, ...a, state, latest: a.distance, confidence: decided ? a.confidence : null });
  }).join("");
}

function upFrames(r, p) {
  if (r.kind !== "video") return "";
  const bad = p.frame_list.filter((f) => !f.eyes.L?.good && !f.eyes.R?.good);
  const list = bad.slice(0, 12).map((f) => `<li>${f.t.toFixed(2)} s: ${escapeHtml(reasonsText(f.reasons) || "segmentation failed")}</li>`).join("");
  return `<details class="up-frames"><summary>Seen in ${p.frames} of ${r.frames} frames; ${p.frames - bad.length} passed the gate for at least one eye</summary>
    ${bad.length ? `<ul>${list}${bad.length > 12 ? `<li>and ${bad.length - 12} more</li>` : ""}</ul>` : ""}</details>`;
}

// faces picked for registration: "<upload id>:<person>"; a file showing one person is picked by default
const upPicked = new Set();
const pickKey = (r, p) => `${r.id}:${p.person}`;

function upPerson(r, p) {
  const many = r.people.length > 1;
  const pick = upTask === "register"
    ? `<label class="up-pick"><input type="checkbox" data-pick="${pickKey(r, p)}"${upPicked.has(pickKey(r, p)) ? " checked" : ""}> Register this face</label>` : "";
  return `<section class="up-person">
      ${many || pick ? `<div class="up-person-head">${many ? `<h3>Person ${p.person}</h3>` : ""}${pick}</div>` : ""}
      <div class="up-answer">${upAnswer(r, p)}</div>
      <div class="up-eyes">${upEyes(r, p)}</div>
      <ul class="mt-list">${upMatchers(r, p)}</ul>
      ${upFrames(r, p)}
    </section>`;
}

function upCard(r) {
  if (r.error) {
    return `<article class="panel up-card up-bad"><div class="panel-head"><h2>${escapeHtml(r.file)}</h2><p>Rejected</p></div>
      <p class="error up-err">${escapeHtml(r.error)}</p></article>`;
  }
  const n = r.people.length, who = n === 0 ? "no face" : n === 1 ? "1 person" : `${n} people`;
  const meta = r.kind === "photo" ? `Photo · ${who}` : `Video · ${r.frames} frames over ${r.seconds.toFixed(1)} s · ${who}`;
  const body = n ? r.people.map((p) => upPerson(r, p)).join("")
    : `<div class="up-person"><p class="result-label">Result</p><p class="result-name muted-name">No face found</p>
       <p class="result-sub">${r.kind === "video" ? "No frame showed a face." : "Use a photo where the face is clearly visible and facing the camera."}</p></div>`;
  return `<article class="panel up-card"><div class="panel-head"><h2>${escapeHtml(r.file)}</h2><p>${meta}</p></div>
    <div class="up-body">
      <img class="up-frame" src="/api/upload/${r.id}/frame/frame.jpg" alt="${r.kind === "video" ? "A frame of the video" : "The photo"}${n > 1 ? ", each person boxed with their number" : ""}">
      <div class="up-people">${body}</div>
    </div></article>`;
}

function renderUploads() {
  const ok = upItems.filter((r) => !r.error);
  $("#up-empty").hidden = upItems.length > 0;
  $$(".up-card", $("#up-results")).forEach((el) => el.remove());
  $("#up-results").insertAdjacentHTML("beforeend", upItems.map(upCard).join(""));
  setText($("#up-count"), upItems.length ? `${upItems.length} file${upItems.length === 1 ? "" : "s"}` : "");
  $("#up-clear").hidden = !upItems.length;
  const reg = upTask === "register";
  $("#up-reg").hidden = !reg;
  if (!reg || !upLimits) return;
  const people = ok.flatMap((r) => r.people.filter((p) => upPicked.has(pickKey(r, p))));
  const sum = (k) => people.reduce((a, p) => a + p.material[k], 0);
  const L = sum("L"), R = sum("R"), raw = sum("raw"), keep = upLimits.enroll_shots, keepRaw = upLimits.raw_shots;
  const ready = L >= upLimits.min_captures || R >= upLimits.min_captures || raw >= upLimits.min_raw;
  const unpicked = ok.filter((r) => r.people.length > 1 && !r.people.some((p) => upPicked.has(pickKey(r, p)))).length;
  setText($("#up-reg-note"), ok.length
    ? `${people.length} face${people.length === 1 ? "" : "s"} picked. Iris shots: left ${L}, right ${R} (up to ${keep} per eye kept); `
      + `face shots ${raw} (up to ${keepRaw} kept). `
      + (ready ? "Enough to save." : `Need ${upLimits.min_captures} of one eye or ${upLimits.min_raw} face shots.`)
      + (unpicked ? ` ${unpicked} file${unpicked === 1 ? " shows" : "s show"} several people: tick the face to register.` : "")
    : "Add photos or a video of the person to register.");
  $("#up-save").disabled = !ready || !$("#up-name").value.trim();
}
$("#up-results").addEventListener("change", (ev) => {
  const key = ev.target.dataset && ev.target.dataset.pick;
  if (!key) return;
  if (ev.target.checked) upPicked.add(key); else upPicked.delete(key);
  renderUploads();
});
$("#up-name").addEventListener("input", renderUploads);
$("#up-reg-form").addEventListener("submit", async (ev) => {
  ev.preventDefault();
  const err = $("#up-error");
  err.hidden = true;
  try {
    const ids = upItems.filter((r) => !r.error).flatMap((r) => r.people.filter((p) => upPicked.has(pickKey(r, p))).map((p) => pickKey(r, p)));
    const user = await api("/api/upload/register", { method: "POST", body: JSON.stringify({ name: $("#up-name").value, ids }) });
    upItems = [];
    upPicked.clear();
    $("#up-name").value = "";
    setTask("identify");
    setText($("#up-progress"), `Saved ${user.name}: ${Object.entries(user.eyes).map(([e, n]) => `${EYE_NAME[e].toLowerCase()} eye ${n}`).join(", ") || "no iris"}, ${user.raw} face shots.`);
  } catch (e) {
    err.textContent = e.message;
    err.hidden = false;
  }
});

// several faces: a click on one in the video makes the panels follow it (or registers it)
$("#video").addEventListener("click", async (ev) => {
  const img = ev.currentTarget, rect = img.getBoundingClientRect();
  if (!img.naturalWidth) return;
  const scale = Math.min(rect.width / img.naturalWidth, rect.height / img.naturalHeight);   // object-fit: contain
  const w = img.naturalWidth * scale, h = img.naturalHeight * scale;
  const u = (ev.clientX - rect.left - (rect.width - w) / 2) / w, v = (ev.clientY - rect.top - (rect.height - h) / 2) / h;
  if (u < 0 || u > 1 || v < 0 || v > 1) return;
  try { await api("/api/focus", { method: "POST", body: JSON.stringify({ x: 1 - u, y: v }) }); } catch { /* no face there */ }
});

route();
setMode(uploadMode ? "upload" : "live");
poll();
