/* Iris recognition, explained: every number and chart is drawn from window.EXPLAIN (data.js, written by python -m iris.explain). */
(function () {
  "use strict";
  var D = window.EXPLAIN || {};
  var NS = "http://www.w3.org/2000/svg";
  var C = { ink: "#07080c", ink2: "#3d4553", same: "#30d158", diff: "#ff453a", sameInk: "#127a35", diffInk: "#c22a20",
            panel: "#e1e6ed", accent: "#0a84ff", night2: "#13161d", night3: "#1d212b", onNight: "#f5f5f7", onNight2: "#a7adb9" };
  var reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;

  function get(path) {
    return path.split(".").reduce(function (o, k) { return o == null ? undefined : o[k]; }, D);
  }
  var FMT = {
    pct2: function (x) { return (x * 100).toFixed(2) + "%"; },
    pct1: function (x) { return (x * 100).toFixed(1) + "%"; },
    pctinv1: function (x) { return ((1 - x) * 100).toFixed(1) + "%"; },
    f2: function (x) { return Number(x).toFixed(2); },
    f3: function (x) { return Number(x).toFixed(3); },
    int: function (x) { return Math.round(x).toLocaleString("en-US"); },
    px0: function (x) { return Math.round(x) + " px"; },
    ms1: function (x) { return Number(x).toFixed(1) + " ms"; },
    shape: function (x) { return x.join(" × "); },
    text: function (x) { return String(x); }
  };

  // ------------------------------------------------------------------ numbers in the text
  document.querySelectorAll("[data-v]").forEach(function (n) {
    var parts = n.getAttribute("data-v").split("|");
    var v = get(parts[0]);
    if (v !== undefined && v !== null) n.textContent = FMT[parts[1] || "text"](v);
  });

  // "Open the app" only makes sense when the local app serves this page (not on GitHub Pages or from the file)
  if (/^(127\.0\.0\.1|localhost|\[::1\])$/.test(location.hostname)) {
    document.querySelectorAll(".app-link").forEach(function (a) { a.hidden = false; });
  }

  // ------------------------------------------------------------------ svg helpers
  function el(name, attrs, parent, text) {
    var e = document.createElementNS(NS, name);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  function scale(d0, d1, r0, r1) { return function (v) { return r0 + (v - d0) / (d1 - d0) * (r1 - r0); }; }
  function areaPath(xs, ys, x, y, y0) {
    var d = "M" + x(xs[0]) + "," + y0;
    for (var i = 0; i < xs.length; i++) d += "L" + x(xs[i]) + "," + y(ys[i]);
    return d + "L" + x(xs[xs.length - 1]) + "," + y0 + "Z";
  }
  function linePath(xs, ys, x, y) {
    return xs.map(function (v, i) { return (i ? "L" : "M") + x(v) + "," + y(ys[i]); }).join("");
  }
  function stepsFromHist(edges, counts) {
    var tot = counts.reduce(function (a, b) { return a + b; }, 0) || 1, xs = [], ys = [];
    for (var i = 0; i < counts.length; i++) { xs.push(edges[i], edges[i + 1]); ys.push(counts[i] / tot, counts[i] / tot); }
    return { xs: xs, ys: ys };
  }
  function ticks(svg, x, y0, values, fmt) {
    values.forEach(function (v) { el("text", { x: x(v), y: y0 + 22, "text-anchor": "middle" }, svg, fmt ? fmt(v) : v); });
  }
  function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function lerp(a, b, t) { return a + (b - a) * t; }

  // ------------------------------------------------------------------ distance against slide: same eye and a different eye
  function shiftChart(svg, dark) {
    var s = get("pictures.shift");
    if (!s || !svg) return [];
    var W = 640, H = 380, L = 54, R = 16, T = 20, B = 50;
    var x = scale(s.shifts[0], s.shifts[s.shifts.length - 1], L, W - R), y = scale(0, 0.7, H - B, T);
    var thr = D.matching.threshold;
    el("rect", { x: L, y: y(thr), width: W - R - L, height: (H - B) - y(thr), fill: dark ? C.night3 : C.panel }, svg);
    el("rect", { x: L, y: y(thr) - 1.5, width: W - R - L, height: 3, fill: dark ? C.onNight2 : C.ink2 }, svg);
    el("text", { x: W - R - 8, y: y(thr) + 22, "text-anchor": "end", class: "lab" }, svg, "same person below " + thr.toFixed(2));
    [0, 0.2, 0.4, 0.6].forEach(function (v) { el("text", { x: L - 10, y: y(v) + 5, "text-anchor": "end" }, svg, v.toFixed(1)); });
    ticks(svg, x, H - B, [-8, -4, 0, 4, 8], function (v) { return (v > 0 ? "+" : "") + v; });
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg, "columns slid");
    var paths = [];
    [["other", dark ? C.diff : C.diffInk, "different eye"], ["same", dark ? C.same : C.sameInk, "same eye"]].forEach(function (p) {
      var ys = s.curves[p[0]];
      if (!ys) return;
      var path = el("path", { d: linePath(s.shifts, ys, x, y), fill: "none", stroke: p[1], "stroke-width": 5, "stroke-linejoin": "round", pathLength: 1 }, svg);
      var k = ys.indexOf(Math.min.apply(null, ys));
      var lab = el("text", { x: x(s.shifts[k]) + (p[0] === "same" ? 12 : 0), y: y(ys[k]) + (p[0] === "same" ? 26 : -14), class: "lab",
                             "text-anchor": p[0] === "same" ? "start" : "middle", style: "fill:" + p[1] }, svg, p[2] + " " + ys[k].toFixed(2));
      paths.push({ path: path, lab: lab });
    });
    return paths;
  }
  shiftChart(document.getElementById("chart-shift"), false);
  document.querySelectorAll(".walk-rest .shift").forEach(function (svg) { shiftChart(svg, true); });

  (function filterChart() {
    var f = D.filter, svg = document.getElementById("chart-filter");
    if (!f || !svg) return;
    var W = 640, H = 220, n = f.real.length;
    var x = scale(0, n - 1, 20, W - 20), y = scale(-1, 1, H - 30, 20);
    el("rect", { x: 20, y: y(0) - 1, width: W - 40, height: 2, fill: C.panel }, svg);
    var idx = f.real.map(function (_, i) { return i; });
    el("path", { d: linePath(idx, f.real, x, y), fill: "none", stroke: C.ink, "stroke-width": 4 }, svg);
    el("path", { d: linePath(idx, f.imag, x, y), fill: "none", stroke: C.accent, "stroke-width": 4 }, svg);
    el("text", { x: 24, y: 30, class: "lab" }, svg, "even wave: the first bit");
    el("text", { x: 24, y: 52, class: "lab", style: "fill:" + C.accent }, svg, "odd wave: the second bit");
    el("text", { x: W - 20, y: H - 6, "text-anchor": "end" }, svg, "one wavelength = " + f.wavelength + " strip columns");
  })();

  (function voteChart() {
    var svg = document.getElementById("chart-vote"), v = D.vote_example;
    if (!svg || !v) return;
    // real frames from a recorded webcam session: x = failed the checks, N = not registered, A, B = registered users
    var seq = v.frames, W = 640, step = (W - 40) / seq.length;
    var colour = { N: C.diff, x: C.panel }, label = { N: "Not registered", A: "Registered user A", B: "Registered user B" };
    el("text", { x: 20, y: 20, class: "lab" }, svg, "each picture's answer");
    el("text", { x: 20, y: 124, class: "lab" }, svg, "what the screen showed");
    seq.forEach(function (a, i) {
      var x0 = 20 + step * i;
      el("rect", { x: x0 + 2, y: 36, width: step - 4, height: 50, fill: colour[a] || C.same }, svg);
      el("text", { x: x0 + step / 2, y: 67, "text-anchor": "middle", class: "lab" }, svg, a === "x" ? "–" : a === "N" ? "?" : a);
    });
    var i = 0;
    while (i < v.shown.length) {
      var j = i;
      while (j + 1 < v.shown.length && v.shown[j + 1] === v.shown[i]) j++;
      var who = v.shown[i], x0 = 20 + step * i, x1 = 20 + step * (j + 1);
      if (who) {
        el("rect", { x: x0 + 2, y: 138, width: x1 - x0 - 4, height: 40, fill: colour[who] || C.same }, svg);
        el("text", { x: x0 + 12, y: 164, class: "lab" }, svg, x1 - x0 > 130 ? (label[who] || "Registered user " + who) : (who === "N" ? "?" : who));
      }
      i = j + 1;
    }
    el("text", { x: W - 20, y: 206, "text-anchor": "end" }, svg, v.seconds + " s of a recorded session; ? = nobody close enough, – = failed the checks");
  })();

  // ------------------------------------------------------------------ results: the line on the CASIA distances (the live thing)
  (function histogram() {
    var c = get("casia.curves"), svg = document.getElementById("chart-hist"), input = document.getElementById("thr");
    if (!c || !svg || !input) return;
    var W = 760, H = 300, L = 20, R = 20, T = 16, B = 40;
    var x0 = 0.1, x1 = 0.6, x = scale(x0, x1, L, W - R);
    function clip(p) {   // keep the chart's range; each group scaled to its own peak so both shapes are readable
      var xs = [], ys = [], peak = Math.max.apply(null, p.ys);
      p.xs.forEach(function (v, i) { if (v >= x0 && v <= x1) { xs.push(v); ys.push(p.ys[i] / peak); } });
      return { xs: xs, ys: ys };
    }
    var g = clip(stepsFromHist(c.bin_edges, c.genuine_counts)), im = clip(stepsFromHist(c.bin_edges, c.impostor_counts));
    var y = scale(0, 1.08, H - B, T);
    var accept = el("rect", { x: L, y: T, height: H - B - T, fill: C.night3 }, svg);
    el("path", { d: areaPath(im.xs, im.ys, x, y, H - B), fill: C.diff, "fill-opacity": 0.9 }, svg);
    el("path", { d: areaPath(g.xs, g.ys, x, y, H - B), fill: C.same, "fill-opacity": 0.9 }, svg);
    el("text", { x: x(0.29), y: y(1.0) - 4, "text-anchor": "middle", class: "lab" }, svg, "same iris");
    el("text", { x: x(0.48), y: y(1.0) - 4, "text-anchor": "middle", class: "lab" }, svg, "different irises");
    var bar = el("rect", { y: T - 6, width: 4, height: H - B - T + 6, fill: C.onNight }, svg);
    ticks(svg, x, H - B, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], function (v) { return v.toFixed(1); });
    function nearest(t) {
      var best = 0;
      c.thresholds.forEach(function (v, i) { if (Math.abs(v - t) < Math.abs(c.thresholds[best] - t)) best = i; });
      return best;
    }
    var far = document.getElementById("far"), frr = document.getElementById("frr"), farN = document.getElementById("far-n"),
        out = document.getElementById("thr-out"), n = get("casia.metrics.impostor_pairs"),
        presets = document.querySelectorAll(".presets button");
    function pct(v) { return v === 0 ? "0%" : v < 0.001 ? (v * 100).toFixed(3) + "%" : v < 0.1 ? (v * 100).toFixed(2) + "%" : (v * 100).toFixed(1) + "%"; }
    function update() {
      var t = parseFloat(input.value), k = nearest(t), px = x(t);
      accept.setAttribute("width", Math.max(0, px - L));
      bar.setAttribute("x", px - 2);
      out.textContent = t.toFixed(3).replace(/0$/, "");
      far.textContent = pct(c.far[k]);
      frr.textContent = pct(c.frr[k]);
      farN.textContent = Math.round(c.far[k] * n).toLocaleString("en-US");
      presets.forEach(function (b) { b.setAttribute("aria-pressed", String(Math.abs(parseFloat(b.dataset.t) - t) < 0.001)); });
    }
    var eerT = get("casia.metrics.eer_threshold");
    presets.forEach(function (b) {
      if (b.textContent === "Equal errors" && eerT) b.dataset.t = (Math.round(eerT * 200) / 200).toFixed(3);
      b.addEventListener("click", function () { input.value = b.dataset.t; update(); });
    });
    input.value = D.matching.threshold;
    input.addEventListener("input", update);
    update();
  })();

  (function roc() {
    var c = get("casia.curves"), m = get("casia.metrics"), svg = document.getElementById("chart-roc");
    if (!c || !svg) return;
    var W = 760, H = 360, L = 60, R = 20, T = 16, B = 46;
    var lx = scale(-6, 0, L, W - R), y = scale(0.9, 1.0, H - B, T);
    var xs = [], ys = [];
    c.far.forEach(function (f, i) { if (f > 0) { xs.push(Math.log10(Math.max(f, 1e-6))); ys.push(Math.max(0.9, 1 - c.frr[i])); } });
    el("path", { d: areaPath(xs, ys, lx, y, H - B), fill: "#d9efe1" }, svg);
    el("path", { d: linePath(xs, ys, lx, y), fill: "none", stroke: C.sameInk, "stroke-width": 4 }, svg);
    [-6, -5, -4, -3, -2, -1, 0].forEach(function (v) {
      el("text", { x: lx(v), y: H - B + 22, "text-anchor": "middle" }, svg, v === 0 ? "all" : "1 in " + Math.pow(10, -v).toLocaleString("en-US"));
    });
    [0.9, 0.95, 1].forEach(function (v) { el("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end" }, svg, Math.round(v * 100) + "%"); });
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg, "strangers let in");
    var px = lx(Math.log10(m.eer)), py = y(1 - m.eer);
    el("rect", { x: px - 7, y: py - 7, width: 14, height: 14, fill: C.ink }, svg);
    el("text", { x: px + 14, y: py + 24, class: "lab" }, svg, "equal error rate, " + (m.eer * 100).toFixed(2) + "%");
    var qx = lx(-3), qy = y(1 - m["frr_at_far_0.1%"]);
    el("rect", { x: qx - 7, y: qy - 7, width: 14, height: 14, fill: C.accent }, svg);
    el("text", { x: qx + 14, y: qy + 26, class: "lab" }, svg, "1 stranger in 1,000");
  })();

  (function sweep() {
    var s = get("simulation.sweep"), body = document.getElementById("sweep");
    if (!s || !body) return;
    Object.keys(s).sort().forEach(function (t) {
      var f = s[t].fused, tr = document.createElement("tr"), here = Math.abs(parseFloat(t) - D.matching.threshold) < 1e-6;
      tr.innerHTML = "<td>" + parseFloat(t).toFixed(3).replace(/0$/, "") + (here ? " (the app)" : "") + "</td><td>" + FMT.pct1(f.correct_identify) +
        "</td><td>" + FMT.pct1(f.false_reject) + "</td><td>" + FMT.pct1(f.false_accept) + "</td>";
      if (here) tr.style.fontWeight = "650";
      body.appendChild(tr);
    });
  })();

  (function radius() {
    var svg = document.getElementById("chart-radius"), e = D.radius_edges, a = get("casia.iris_r_counts"), b = get("webcam.iris_r_counts");
    if (!svg || !e || !a || !b) return;
    var W = 760, H = 260, L = 20, R = 20, T = 30, B = 40, x = scale(0, e[e.length - 1], L, W - R);
    var pa = stepsFromHist(e, a), pb = stepsFromHist(e, b);
    var top = Math.max(Math.max.apply(null, pa.ys), Math.max.apply(null, pb.ys)) * 1.1, y = scale(0, top, H - B, T);
    el("path", { d: areaPath(pb.xs, pb.ys, x, y, H - B), fill: C.diff }, svg);
    el("path", { d: areaPath(pa.xs, pa.ys, x, y, H - B), fill: C.ink }, svg);
    ticks(svg, x, H - B, [0, 20, 40, 60, 80, 100, 120, 140], function (v) { return v + " px"; });
    el("text", { x: x(get("webcam.iris_r_median")) + 26, y: T + 6, class: "lab" }, svg, "webcam, median " + Math.round(get("webcam.iris_r_median")) + " px");
    el("text", { x: x(get("casia.segmentation.iris_r_median")), y: T - 12, class: "lab", "text-anchor": "end" }, svg,
       "lab, median " + Math.round(get("casia.segmentation.iris_r_median")) + " px");
  })();

  (function webcamChart() {
    var w = D.webcam, svg = document.getElementById("chart-webcam");
    if (!w || !svg) return;
    var W = 760, H = 360, L = 150, R = 20, T = 10, B = 40, rows = [["iris", "Iris code"], ["eye", "Eye region"], ["face", "Face"]];
    var e = w.edges, x = scale(0, 0.9, L, W - R), rowH = (H - T - B) / rows.length;
    rows.forEach(function (r, i) {
      var m = w.matchers[r[0]];
      if (!m) return;
      var base = T + rowH * (i + 1) - 10, p = stepsFromHist(e, m.genuine_counts), top = Math.max.apply(null, p.ys) * 1.05;
      var y = scale(0, top, base, base - rowH + 26);
      el("rect", { x: L, y: base - 1, width: W - R - L, height: 2, fill: C.panel }, svg);
      el("path", { d: areaPath(p.xs, p.ys, x, y, base), fill: C.same }, svg);
      el("text", { x: 0, y: base - rowH / 2 + 10, class: "lab" }, svg, r[1]);
      el("text", { x: 0, y: base - rowH / 2 + 30 }, svg, "mean " + m.genuine.mean.toFixed(2));
      if (r[0] === "iris" && D.casia) {
        [[D.casia.metrics.genuine_mean, "lab: same iris"], [D.casia.metrics.impostor_mean, "lab: strangers"]].forEach(function (q, j) {
          el("rect", { x: x(q[0]) - 6, y: base - rowH + 28, width: 12, height: 12, fill: C.ink2 }, svg);
          el("text", { x: x(q[0]) + (j ? 12 : -12), y: base - rowH + 39, "text-anchor": j ? "start" : "end" }, svg, q[1]);
        });
      }
    });
    ticks(svg, x, H - B, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], function (v) { return v.toFixed(1); });
  })();

  // ------------------------------------------------------------------ the app: one screen at a time
  (function app() {
    var pages = [
      { name: "Someone new", img: "img/app-live-unknown.jpg", parts: [
        ["Live view", "The camera picture, with a ring on each iris the face model found."],
        ["Guidance", "Plain advice: move closer, hold still, open your eyes."],
        ["Result", "Not registered, and the offer to register."],
        ["Eye crops", "Each eye as cut out, its circles, and its unrolled strip."]] },
      { name: "Registering", img: "img/app-register.jpg", parts: [
        ["Shots per eye", "Good captures fill in by themselves, eye by eye."],
        ["Name and save", "Type a name and save; at least three shots per eye are needed."],
        ["Latest capture", "The last picture that passed the checks."]] },
      { name: "Recognised", img: "img/app-live-known.jpg", parts: [
        ["Result", "The name, the distance and how sure the vote is."],
        ["Distance chart", "Recent distances, below the line."],
        ["Decisions", "A short log of each time the answer changed."]] },
      { name: "Users", img: "img/app-users.jpg", parts: [
        ["User list", "Everyone registered, with shots per eye and the date."],
        ["Delete", "Removes a person and all their data."]] },
      { name: "Analysis", img: "img/app-analysis.jpg", parts: [
        ["Record", "Records a short session through the running camera."],
        ["Verdict", "One sentence: who this is, and whether the matchers agree."],
        ["One row per matcher", "Its answer, the share of pictures that agree, the closest distance."]] },
      { name: "Settings", img: "img/app-settings.jpg", parts: [
        ["Camera", "Which camera to use; found automatically by default."],
        ["Matcher", "Iris code, eye region or face."],
        ["Threshold", "How close a match must be to count."]] }
    ];
    var list = document.getElementById("app-list"), screen = document.getElementById("app-screen"), parts = document.getElementById("app-parts"),
        cap = document.getElementById("app-cap");
    if (!list) return;
    var buttons = [];
    pages.forEach(function (p, i) {
      var li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.textContent = p.name; b.setAttribute("aria-pressed", "false"); b.setAttribute("aria-controls", "app-screen");
      li.appendChild(b); list.appendChild(li); buttons.push(b);
      var img = new Image();
      img.src = p.img; img.alt = "Screenshot of the app: " + p.name.toLowerCase(); img.loading = "lazy"; img.width = 1440; img.height = 900;
      screen.appendChild(img);
      b.addEventListener("click", function () { show(i); });
    });
    function show(i) {
      var p = pages[i];
      buttons.forEach(function (b, j) { b.setAttribute("aria-pressed", String(i === j)); });
      Array.prototype.forEach.call(screen.querySelectorAll("img"), function (m, j) { m.classList.toggle("on", i === j); });
      parts.innerHTML = "";
      p.parts.forEach(function (q) {
        var li = document.createElement("li");
        li.innerHTML = "<b>" + q[0] + "</b><span>" + q[1] + "</span>";
        parts.appendChild(li);
      });
      cap.textContent = "The app: " + p.name.toLowerCase() + ".";
    }
    show(0);
  })();

  // ------------------------------------------------------------------ the walkthrough: one stage that morphs with the scroll
  (function walk() {
    var sec = document.getElementById("walk"), stage = document.getElementById("walk-stage"), say = document.getElementById("walk-say"),
        barList = document.getElementById("walk-bar"), rest = document.getElementById("walk-rest");
    if (!sec || !stage || !rest) return;
    if (reduced) { sec.classList.add("is-rest"); return; }
    var items = Array.prototype.slice.call(rest.children), N = items.length;
    var buttons = [], articles = [];
    items.forEach(function (li, i) {
      var a = document.createElement("article"), text = li.querySelector("div").cloneNode(true);
      a.innerHTML = text.innerHTML;
      say.appendChild(a); articles.push(a);
      var b = document.createElement("button"), item = document.createElement("li");
      b.type = "button"; b.textContent = li.dataset.short; b.setAttribute("aria-label", li.querySelector("h3").textContent);
      b.addEventListener("click", function () { jump(i); });
      item.appendChild(b); barList.appendChild(item); buttons.push(b);
    });
    sec.classList.add("is-live");
    function size() { sec.style.height = Math.round(innerHeight * (N * 0.72 + 1)) + "px"; }
    size();

    var L = {};
    stage.querySelectorAll("[data-l]").forEach(function (n) { L[n.dataset.l] = n; });
    var world = { frame: stage.querySelector(".w-frame"), face: stage.querySelector(".w-face") };
    // where things sit in the camera picture (1440 × 1187 px): the face crop and the left-eye crop
    var R = { frame: [0, 0, 1440, 1187], face: [383, 219, 860, 860], eye: [929, 519, 56, 56] };
    var CAM = [[720, 593.5, 1440], [813, 649, 860], [957, 547, 56]];   // centre x, centre y, width shown
    var chart = shiftChart(L.chart, true);

    // the ring in the close-up (320 px frame) and the strip it unrolls into
    var M = D.macro || { pupil_r: 46.3, iris_r: 152.4, side: 320 };
    var ring = { cx: 161.5, cy: 164.5, rp: M.pupil_r, ri: M.iris_r, side: M.side };
    var canvas = L.unroll, ctx = canvas.getContext("2d"), strip = L.strip, SL = 128;

    // a layer's opacity: fully shown from step a to step b, fading over one step either side
    function shown(P, a, b, fin, fout) {
      fin = fin || 1; fout = fout || 1;
      if (P < a) return clamp(1 - (a - P) / fin);
      if (P > b) return clamp(1 - (P - b) / fout);
      return 1;
    }
    function place(n, x, y, w, h) { n.style.left = x + "px"; n.style.top = y + "px"; n.style.width = w + "px"; n.style.height = h + "px"; }
    function camAt(P) {
      var t = clamp(P), i = 0;
      if (P >= 1) { i = 1; t = clamp(P - 1); }
      var a = CAM[i], b = CAM[Math.min(2, i + 1)], e = ease(t);
      var w = Math.exp(lerp(Math.log(a[2]), Math.log(b[2]), e));
      // keep the zoom target steady: move the centre in step with the zoom
      var k = (a[2] - w) / ((a[2] - b[2]) || 1);
      return [lerp(a[0], b[0], k), lerp(a[1], b[1], k), w];
    }

    function drawUnroll(t, S) {
      var dpr = Math.min(2, devicePixelRatio || 1), px = Math.round(S * dpr);
      if (canvas.width !== px) { canvas.width = px; canvas.height = px; }
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, px, px);
      if (!strip.complete || !strip.naturalWidth) return;
      var s = px / ring.side, cx = ring.cx * s, cy = ring.cy * s, rp = ring.rp * s, ri = ring.ri * s;
      var bandW = 0.94 * px, bandH = bandW / 4, x0 = 0.03 * px, y0 = px / 2 - bandH / 2;
      var sw = strip.naturalWidth / SL, sh = strip.naturalHeight;
      for (var j = 0; j < SL; j++) {
        var th = 2 * Math.PI * (j + 0.5) / SL;
        var tj = ease(clamp(t * 1.6 - 0.6 * j / SL));
        // ring: the slice runs out from the pupil along the angle (counter-clockwise, as the program unrolls it)
        var ox = cx + rp * Math.cos(th), oy = cy - rp * Math.sin(th);
        var wr = 2 * Math.PI * (rp + ri) / 2 / SL * 1.25, hr = ri - rp;
        // strip: the same slice stands upright in its column
        var sx = x0 + (j + 0.5) * bandW / SL, sy = y0, ws = bandW / SL * 1.06, hs = bandH;
        var phi = lerp(-Math.PI / 2 - th, 0, tj);
        var X = lerp(ox, sx, tj), Y = lerp(oy, sy, tj), w = lerp(wr, ws, tj), h = lerp(hr, hs, tj);
        var c = Math.cos(phi), si = Math.sin(phi);
        ctx.setTransform(c * w, si * w, -si * h, c * h, X, Y);
        ctx.drawImage(strip, j * sw, 0, sw, sh, -0.5, 0, 1, 1);
      }
    }

    var current = -1;
    function render(x) {
      var S = stage.clientWidth;
      if (!S) return;
      var k = Math.min(N - 1, Math.floor(x)), f = x - k;
      var P = k === 0 ? 0 : (k - 1) + ease(clamp(f / 0.5));
      if (k !== current) {
        current = k;
        articles.forEach(function (a, i) { a.classList.toggle("on", i === k); });
        buttons.forEach(function (b, i) { if (i === k) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
      }
      buttons.forEach(function (b, i) { b.style.setProperty("--fill", i < k ? 1 : i === k ? clamp(f).toFixed(3) : 0); });

      // the camera picture, the face and the eye, placed through one moving camera
      var cam = camAt(P), z = S / cam[2], ox = S / 2 - cam[0] * z, oy = S / 2 - cam[1] * z;
      function put(n, r, o) {
        n.style.opacity = o;
        if (o <= 0) return;
        place(n, ox + r[0] * z, oy + r[1] * z, r[2] * z, r[3] * z);
      }
      put(world.frame, R.frame, shown(P, 0, 1));
      put(world.face, R.face, shown(P, 1, 1));
      put(L.crop, R.eye, shown(P, 2, 2.5, 1, 1));
      put(L.gray, R.eye, shown(P, 3, 4.5));
      put(L.search, R.eye, shown(P, 5, 5.5));
      put(L.seg, R.eye, shown(P, 6, 6.6, 1, 0.6));
      L.gate.style.opacity = shown(P, 4, 4, 0.6, 0.6);
      L.gate.style.transform = "translateY(" + ((1 - shown(P, 4, 4, 0.6, 0.6)) * 24).toFixed(1) + "px)";

      // the sharp close-up arrives a little large and settles; then the grid
      var mo = shown(P, 7, 7.6, 1, 0.6);
      L.macro.style.opacity = mo;
      L.macro.style.transform = "scale(" + (1 + 0.12 * (1 - clamp(P - 6))).toFixed(4) + ")";
      L.grid.style.opacity = P <= 8 ? shown(P, 8, 8) : clamp(1 - (P - 8) / 0.3);

      // the ring peels into the strip
      var u = clamp(P - 8);
      canvas.style.opacity = P > 8 && P < 9 ? 1 : 0;
      if (P > 8 && P < 9) drawUnroll(u, S);

      var bandH = 0.94 * S / 4, mid = S / 2 - bandH / 2;
      var stripTop = lerp(mid, 0.16 * S, ease(clamp(P - 10)));
      [L.strip, L.mask].forEach(function (n) { n.style.top = stripTop + "px"; n.style.height = bandH + "px"; });
      L.strip.style.opacity = P >= 9 ? shown(P, 9, 11) : 0;
      L.mask.style.opacity = shown(P, 10, 10, 1, 0.5);
      var codeTop = lerp(0.56 * S, 0.05 * S, ease(clamp(P - 11)));
      L.code.style.top = codeTop + "px"; L.code.style.height = bandH + "px";
      L.code.style.opacity = P < 10 ? 0 : shown(P, 11, 12);
      L.code.style.clipPath = "inset(0 " + ((1 - clamp(P - 10)) * 100).toFixed(2) + "% 0 0)";

      // compare: the two curves draw themselves
      var co = shown(P, 12, 12);
      L.chart.style.opacity = co;
      L.chart.style.top = (0.05 * S + bandH + 0.05 * S) + "px";
      var d = clamp((P - 11) * 1.2);
      chart.forEach(function (c, i) {
        var dd = clamp(d * 1.3 - i * 0.3);
        c.path.style.strokeDasharray = "1 1";
        c.path.style.strokeDashoffset = (1 - dd).toFixed(4);
        c.lab.style.opacity = dd > 0.95 ? 1 : 0;
      });
      L.result.style.opacity = shown(P, 13, 13);
      L.result.style.transform = "scale(" + (0.94 + 0.06 * clamp(P - 12)).toFixed(4) + ")";
    }

    function progress() {
      var r = sec.getBoundingClientRect(), span = r.height - innerHeight;
      return span > 0 ? clamp(-r.top / span) : 0;
    }
    function jump(i) {
      var span = sec.offsetHeight - innerHeight, top = sec.getBoundingClientRect().top + scrollY;
      scrollTo({ top: top + span * (i + 0.6) / N, behavior: "smooth" });
    }
    var ticking = false;
    function frame() { ticking = false; render(progress() * N * 0.9999); }
    function request() { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }
    addEventListener("scroll", request, { passive: true });
    var lastW = innerWidth;   // a phone's address bar resizes the height mid-scroll: only a new width re-measures
    addEventListener("resize", function () { if (innerWidth !== lastW) { lastW = innerWidth; size(); } request(); });
    strip.addEventListener("load", request);
    frame();
  })();

  // ------------------------------------------------------------------ entrances: heading, then text, then figure
  (function entrances() {
    if (reduced || !("IntersectionObserver" in window)) return;
    var sel = ".contents h2, .lineup li, .howto > *, .opener h2, .opener .lead, .inpart, .body > h3, .body > p, .body > table, .body > .note, " +
              ".body > .formula, .body > figure, .photo-row > *, .pair, .side-by-side, .trio, .archrow > *, .numbers > div, .live, .glossary, .app, .walk-rest li";
    var els = Array.prototype.slice.call(document.querySelectorAll(sel)), last = null, n = 0;
    els.forEach(function (e) {
      var parent = e.parentElement;
      n = parent === last ? n + 1 : 0; last = parent;
      e.style.setProperty("--d", Math.min(n, 4) * 75 + "ms");
      e.classList.add("reveal");
    });
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } });
    }, { rootMargin: "0px 0px -8% 0px" });
    els.forEach(function (e) { io.observe(e); });
    addEventListener("beforeprint", function () { els.forEach(function (e) { e.classList.add("in"); }); });
  })();
})();
