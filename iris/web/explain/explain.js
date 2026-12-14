/* Iris recognition, explained: every number and chart is drawn from window.EXPLAIN (data.js, written by python -m iris.explain). */
(function () {
  "use strict";
  var D = window.EXPLAIN || {};
  var NS = "http://www.w3.org/2000/svg";
  var C = { ink: "#07080c", ink2: "#3d4553", same: "#30d158", diff: "#ff453a", sameInk: "#127a35", diffInk: "#c22a20", night: "#07080c",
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
  document.querySelectorAll(".story-rest .shift").forEach(function (svg) { shiftChart(svg, true); });

  // ------------------------------------------------------------------ charts for the dark stage
  var K = { ink: C.onNight, ink2: C.onNight2, fill: C.night3 };

  function filterChart(svg) {
    var f = D.filter;
    if (!f || !svg) return;
    var W = 640, H = 300, n = f.real.length;
    var x = scale(0, n - 1, 20, W - 20), y = scale(-1, 1, H - 40, 70);
    el("rect", { x: 20, y: y(0) - 1, width: W - 40, height: 2, fill: K.fill }, svg);
    var idx = f.real.map(function (_, i) { return i; });
    el("path", { d: linePath(idx, f.real, x, y), fill: "none", stroke: K.ink, "stroke-width": 4 }, svg);
    el("path", { d: linePath(idx, f.imag, x, y), fill: "none", stroke: C.accent, "stroke-width": 4 }, svg);
    el("text", { x: 20, y: 22, class: "lab" }, svg, "even wave: the first bit");
    el("text", { x: 20, y: 46, class: "lab", style: "fill:" + C.accent }, svg, "odd wave: the second bit");
    el("text", { x: W - 20, y: H - 8, "text-anchor": "end" }, svg, "one wavelength = " + f.wavelength + " strip columns");
  }

  function voteChart(svg) {
    var v = D.vote_example;
    if (!svg || !v) return function () {};
    // real frames from a recorded webcam session: x = failed the checks, N = not registered, A, B = registered users
    var seq = v.frames, W = 640, step = (W - 40) / seq.length, parts = [];
    var colour = { N: C.diff, x: K.fill }, label = { N: "Not registered", A: "Registered user A", B: "Registered user B" };
    el("text", { x: 20, y: 20, class: "lab" }, svg, "each picture's answer");
    el("text", { x: 20, y: 124, class: "lab" }, svg, "what the screen showed");
    seq.forEach(function (a, i) {
      var x0 = 20 + step * i, g = el("g", {}, svg);
      el("rect", { x: x0 + 2, y: 36, width: step - 4, height: 50, fill: colour[a] || C.same }, g);
      el("text", { x: x0 + step / 2, y: 67, "text-anchor": "middle", class: "lab", style: "fill:" + C.night }, g, a === "x" ? "–" : a === "N" ? "?" : a);
      parts.push({ i: i, g: g });
    });
    var i = 0;
    while (i < v.shown.length) {
      var j = i;
      while (j + 1 < v.shown.length && v.shown[j + 1] === v.shown[i]) j++;
      var who = v.shown[i], x0 = 20 + step * i, x1 = 20 + step * (j + 1);
      if (who) {
        var g2 = el("g", {}, svg);
        el("rect", { x: x0 + 2, y: 138, width: x1 - x0 - 4, height: 40, fill: colour[who] || C.same }, g2);
        el("text", { x: x0 + 12, y: 164, class: "lab", style: "fill:" + C.night }, g2, x1 - x0 > 130 ? (label[who] || "Registered user " + who) : (who === "N" ? "?" : who));
        parts.push({ i: i, g: g2 });
      }
      i = j + 1;
    }
    el("text", { x: W - 20, y: 206, "text-anchor": "end" }, svg, v.seconds + " s of a recorded session; ? = nobody close enough, – = failed the checks");
    return function (t) {   // t in 0..1: how much of the session has played
      var upto = t * seq.length;
      parts.forEach(function (p) { p.g.style.opacity = p.i < upto ? 1 : 0.08; });
    };
  }

  function histogram(svg) {
    var c = get("casia.curves");
    if (!c || !svg) return null;
    var W = 760, H = 300, L = 20, R = 20, T = 30, B = 40;
    var x0 = 0.1, x1 = 0.6, x = scale(x0, x1, L, W - R);
    function clip(p) {   // keep the chart's range; each group scaled to its own peak so both shapes are readable
      var xs = [], ys = [], peak = Math.max.apply(null, p.ys);
      p.xs.forEach(function (v, i) { if (v >= x0 && v <= x1) { xs.push(v); ys.push(p.ys[i] / peak); } });
      return { xs: xs, ys: ys };
    }
    var g = clip(stepsFromHist(c.bin_edges, c.genuine_counts)), im = clip(stepsFromHist(c.bin_edges, c.impostor_counts));
    var y = scale(0, 1.08, H - B, T);
    var accept = el("rect", { x: L, y: T, height: H - B - T, fill: K.fill }, svg);
    el("path", { d: areaPath(im.xs, im.ys, x, y, H - B), fill: C.diff, "fill-opacity": 0.9 }, svg);
    el("path", { d: areaPath(g.xs, g.ys, x, y, H - B), fill: C.same, "fill-opacity": 0.9 }, svg);
    el("text", { x: x(0.29), y: y(1.0) - 6, "text-anchor": "middle", class: "lab" }, svg, "same iris");
    el("text", { x: x(0.48), y: y(1.0) - 6, "text-anchor": "middle", class: "lab" }, svg, "different irises");
    var bar = el("rect", { y: T - 6, width: 4, height: H - B - T + 6, fill: C.onNight }, svg);
    ticks(svg, x, H - B, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], function (v) { return v.toFixed(1); });
    function nearest(t) {
      var best = 0;
      c.thresholds.forEach(function (v, i) { if (Math.abs(v - t) < Math.abs(c.thresholds[best] - t)) best = i; });
      return best;
    }
    return function (t, show) {   // move the line; returns the two error rates there
      show = show == null ? 1 : show;
      var px = x(t), k = nearest(t);
      accept.setAttribute("width", Math.max(0, px - L)); accept.style.opacity = show;
      bar.setAttribute("x", px - 2); bar.style.opacity = show;
      return { far: c.far[k], frr: c.frr[k] };
    };
  }
  function pct(v) { return v === 0 ? "0%" : v < 0.001 ? (v * 100).toFixed(3) + "%" : v < 0.1 ? (v * 100).toFixed(2) + "%" : (v * 100).toFixed(1) + "%"; }

  // the live line, for the reader to move
  (function tryIt() {
    var set = histogram(document.getElementById("chart-hist")), input = document.getElementById("thr");
    if (!set || !input) return;
    var far = document.getElementById("far"), frr = document.getElementById("frr"), farN = document.getElementById("far-n"),
        out = document.getElementById("thr-out"), n = get("casia.metrics.impostor_pairs"), presets = document.querySelectorAll(".presets button");
    function update() {
      var t = parseFloat(input.value), r = set(t);
      out.textContent = t.toFixed(3).replace(/0$/, "");
      far.textContent = pct(r.far); frr.textContent = pct(r.frr);
      farN.textContent = Math.round(r.far * n).toLocaleString("en-US");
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

  function roc(svg) {
    var c = get("casia.curves"), m = get("casia.metrics");
    if (!c || !svg) return;
    var W = 760, H = 360, L = 60, R = 20, T = 16, B = 46;
    var lx = scale(-6, 0, L, W - R), y = scale(0.9, 1.0, H - B, T);
    var xs = [], ys = [];
    c.far.forEach(function (f, i) { if (f > 0) { xs.push(Math.log10(Math.max(f, 1e-6))); ys.push(Math.max(0.9, 1 - c.frr[i])); } });
    el("path", { d: areaPath(xs, ys, lx, y, H - B), fill: "#173a26" }, svg);
    el("path", { d: linePath(xs, ys, lx, y), fill: "none", stroke: C.same, "stroke-width": 4 }, svg);
    [-6, -4, -2, 0].forEach(function (v) {
      el("text", { x: lx(v), y: H - B + 22, "text-anchor": "middle" }, svg, v === 0 ? "all" : "1 in " + Math.pow(10, -v).toLocaleString("en-US"));
    });
    [0.9, 0.95, 1].forEach(function (v) { el("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end" }, svg, Math.round(v * 100) + "%"); });
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg, "strangers let in");
    var px = lx(Math.log10(m.eer)), py = y(1 - m.eer);
    el("rect", { x: px - 7, y: py - 7, width: 14, height: 14, fill: C.onNight }, svg);
    el("text", { x: px - 14, y: py + 28, class: "lab", "text-anchor": "end" }, svg, "equal error rate, " + (m.eer * 100).toFixed(2) + "%");
    var qx = lx(-3), qy = y(1 - m["frr_at_far_0.1%"]);
    el("rect", { x: qx - 7, y: qy - 7, width: 14, height: 14, fill: C.accent }, svg);
    el("text", { x: qx - 14, y: qy - 16, class: "lab", "text-anchor": "end" }, svg, "1 stranger in 1,000");
  }

  (function sweep() {
    var s = get("simulation.sweep"), body = document.getElementById("sweep");
    if (!s || !body) return;
    Object.keys(s).sort().forEach(function (t) {
      var f = s[t].fused, tr = document.createElement("tr"), here = Math.abs(parseFloat(t) - D.matching.threshold) < 1e-6;
      tr.innerHTML = "<td>" + parseFloat(t).toFixed(3).replace(/0$/, "") + "</td><td>" + FMT.pct1(f.correct_identify) +
        "</td><td>" + FMT.pct1(f.false_reject) + "</td><td>" + FMT.pct1(f.false_accept) + "</td>";
      if (here) tr.className = "here";
      body.appendChild(tr);
    });
  })();

  function radius(svg) {
    var e = D.radius_edges, a = get("casia.iris_r_counts"), b = get("webcam.iris_r_counts");
    if (!svg || !e || !a || !b) return;
    var W = 760, H = 300, L = 20, R = 20, T = 40, B = 40, x = scale(0, e[e.length - 1], L, W - R);
    var pa = stepsFromHist(e, a), pb = stepsFromHist(e, b);
    var top = Math.max(Math.max.apply(null, pa.ys), Math.max.apply(null, pb.ys)) * 1.1, y = scale(0, top, H - B, T);
    el("path", { d: areaPath(pb.xs, pb.ys, x, y, H - B), fill: C.diff }, svg);
    el("path", { d: areaPath(pa.xs, pa.ys, x, y, H - B), fill: C.onNight }, svg);
    ticks(svg, x, H - B, [0, 20, 40, 60, 80, 100, 120, 140], function (v) { return v + " px"; });
    el("text", { x: x(get("webcam.iris_r_median")) + 26, y: T + 6, class: "lab" }, svg, "webcam, median " + Math.round(get("webcam.iris_r_median")) + " px");
    el("text", { x: x(get("casia.segmentation.iris_r_median")), y: T - 16, class: "lab", "text-anchor": "end" }, svg,
       "lab, median " + Math.round(get("casia.segmentation.iris_r_median")) + " px");
  }

  function webcamChart(svg) {
    var w = D.webcam;
    if (!w || !svg) return;
    var W = 760, H = 360, L = 150, R = 20, T = 10, B = 40, rows = [["iris", "Iris code"], ["eye", "Eye region"], ["face", "Face"]];
    var e = w.edges, x = scale(0, 0.9, L, W - R), rowH = (H - T - B) / rows.length;
    rows.forEach(function (r, i) {
      var m = w.matchers[r[0]];
      if (!m) return;
      var base = T + rowH * (i + 1) - 10, p = stepsFromHist(e, m.genuine_counts), top = Math.max.apply(null, p.ys) * 1.05;
      el("rect", { x: L, y: base - 1, width: W - R - L, height: 2, fill: K.fill }, svg);
      var q = m.impostor_counts && m.impostor_counts.length ? stepsFromHist(e, m.impostor_counts) : null;
      if (q) top = Math.max(top, Math.max.apply(null, q.ys) * 1.05);
      var y = scale(0, top, base, base - rowH + 26);
      if (q) el("path", { d: areaPath(q.xs, q.ys, x, y, base), fill: C.diff, "fill-opacity": 0.75 }, svg);
      el("path", { d: areaPath(p.xs, p.ys, x, y, base), fill: C.same, "fill-opacity": q ? 0.85 : 1 }, svg);
      el("text", { x: 0, y: base - rowH / 2 + 10, class: "lab" }, svg, r[1]);
      el("text", { x: 0, y: base - rowH / 2 + 30 }, svg, m.eer != null ? "EER " + (m.eer * 100).toFixed(1) + "%" : "mean " + m.genuine.mean.toFixed(2));
      if (r[0] === "iris" && D.casia) {
        [[D.casia.metrics.genuine_mean, "lab: same iris"], [D.casia.metrics.impostor_mean, "lab: strangers"]].forEach(function (q, j) {
          el("rect", { x: x(q[0]) - 6, y: base - rowH + 28, width: 12, height: 12, fill: C.onNight2 }, svg);
          el("text", { x: x(q[0]) + (j ? 12 : -12), y: base - rowH + 39, "text-anchor": j ? "start" : "end" }, svg, q[1]);
        });
      }
    });
    ticks(svg, x, H - B, [0, 0.2, 0.4, 0.6, 0.8], function (v) { return v.toFixed(1); });
  }

  filterChart(document.getElementById("m-filter"));
  var methodShift = shiftChart(document.getElementById("m-shift"), true);
  var resultHist = histogram(document.getElementById("r-hist"));
  roc(document.getElementById("r-roc"));
  var playVotes = voteChart(document.getElementById("r-vote"));
  radius(document.getElementById("w-radius"));
  webcamChart(document.getElementById("w-matchers"));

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

  // ------------------------------------------------------------------ the story: every scene is a pinned stage driven by the scroll
  function shown(P, a, b, fin, fout) {   // a layer is fully shown from beat a to beat b, fading in and out around them
    fin = fin || 0.6; fout = fout || 0.6;
    if (P < a) return clamp(1 - (a - P) / fin);
    if (P > b) return clamp(1 - (P - b) / fout);
    return 1;
  }
  function nums(s) { return s ? s.split(",").map(Number) : null; }

  function Story(sec, fx) {
    fx = fx || {};
    var rest = sec.querySelector(".story-rest"), stage = sec.querySelector(".stage"), say = sec.querySelector(".story-say"),
        barList = sec.querySelector(".story-bar");
    if (!rest || !stage) return null;
    var items = Array.prototype.slice.call(rest.children), N = items.length;
    var beats = items.map(function (li) {
      return { spot: nums(li.dataset.spot), tag: li.dataset.tag || "", zoom: nums(li.dataset.zoom),
               thr: li.dataset.thr ? parseFloat(li.dataset.thr) : null };
    });
    var layers = Array.prototype.slice.call(stage.querySelectorAll(":scope > [data-on]")).map(function (n) {
      var r = n.dataset.on.split("-").map(Number);
      return { n: n, a: r[0], b: r[1] };
    });
    if (reduced) {   // the finished composition: every beat as a row, with its own picture
      sec.classList.add("is-rest");
      if (!fx.keep) layers.forEach(function (l) {
        var box = document.createElement("div");
        box.className = "moved";
        box.appendChild(l.n);
        items[l.a].appendChild(box);
      });
      if (fx.rest) fx.rest();
      return null;
    }
    var articles = [], buttons = [];
    items.forEach(function (li, i) {
      var a = document.createElement("article");
      a.innerHTML = li.querySelector("div").innerHTML;
      say.appendChild(a); articles.push(a);
      var b = document.createElement("button"), item = document.createElement("li");
      b.type = "button"; b.textContent = li.dataset.short; b.setAttribute("aria-label", li.querySelector("h3").textContent);
      b.addEventListener("click", function () { jump(i); });
      item.appendChild(b); barList.appendChild(item); buttons.push(b);
    });
    var spot = document.createElement("div"), tag = document.createElement("div"), tagText = document.createElement("span");
    spot.className = "spot"; tag.className = "tag"; tag.appendChild(tagText);
    stage.appendChild(spot); stage.appendChild(tag);
    sec.classList.add("is-live");
    var lastW = 0;
    function size() { if (innerWidth !== lastW) { lastW = innerWidth; sec.style.height = Math.round(innerHeight * (N * 0.72 + 1)) + "px"; } }
    size();

    var spotAt = -1;
    function point(k, on) {   // the window and the label glide to what this beat is about
      var b = beats[k];
      if (!on || !b.spot) { spot.style.opacity = 0; tag.style.opacity = 0; spotAt = -1; return; }
      if (spotAt === k) return;
      spotAt = k;
      var x = b.spot[0], y = b.spot[1], x2 = x + b.spot[2], y2 = y + b.spot[3];
      spot.style.clipPath = "polygon(evenodd, 0% 0%, 100% 0%, 100% 100%, 0% 100%, 0% 0%, " + x + "% " + y + "%, " + x + "% " + y2 + "%, " +
        x2 + "% " + y2 + "%, " + x2 + "% " + y + "%, " + x + "% " + y + "%)";
      spot.style.opacity = 1;
      var up = y2 > 80, right = x + b.spot[2] / 2 > 60;
      tagText.textContent = b.tag;
      tag.className = "tag" + (up ? " up" : "") + (right ? " right" : "");
      tag.style.left = (right ? x2 : x) + "%";
      tag.style.top = (up ? y - 2 : y2 + 2.5) + "%";
      tag.style.translate = (right ? "-100%" : "0") + " " + (up ? "-100%" : "0");
      tag.style.opacity = b.tag ? 1 : 0;
    }

    var current = -1;
    function render(x) {
      var S = stage.clientWidth;
      if (!S) return;
      var k = Math.min(N - 1, Math.floor(x)), f = x - k, e = ease(clamp(f / 0.5));
      var P = k === 0 ? 0 : (k - 1) + e;
      if (k !== current) {
        current = k;
        articles.forEach(function (a, i) { a.classList.toggle("on", i === k); });
        buttons.forEach(function (b, i) { if (i === k) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
        spotAt = -1;
      }
      buttons.forEach(function (b, i) { b.style.setProperty("--fill", i < k ? 1 : i === k ? clamp(f).toFixed(3) : 0); });
      point(k, f >= (k === 0 ? 0.08 : 0.5));
      layers.forEach(function (l) { l.n.style.opacity = shown(P, l.a, l.b); l.n.classList.toggle("on", k >= l.a && k <= l.b); });
      var zs = stage.querySelectorAll(".zoom");
      if (zs.length) {
        var z0 = (k > 0 && beats[k - 1].zoom) || [1, 50, 50], z1 = beats[k].zoom || [1, 50, 50], zt = k === 0 ? 1 : e;
        if (!beats[k].zoom && k > 0) z1 = [1, z0[1], z0[2]];
        if (!(k > 0 && beats[k - 1].zoom)) z0 = [1, z1[1], z1[2]];
        var s = lerp(z0[0], z1[0], zt), ox = lerp(z0[1], z1[1], zt), oy = lerp(z0[2], z1[2], zt);
        Array.prototype.forEach.call(zs, function (n) { n.style.transformOrigin = ox + "% " + oy + "%"; n.style.transform = "scale(" + s.toFixed(4) + ")"; });
      }
      if (fx.frame) fx.frame(P, k, f, S, beats, e);
    }
    function jump(i) {
      var span = sec.offsetHeight - innerHeight, top = sec.getBoundingClientRect().top + scrollY;
      scrollTo({ top: top + span * (i + 0.7) / N, behavior: "smooth" });
    }
    function progress() {
      var r = sec.getBoundingClientRect(), span = r.height - innerHeight;
      if (r.bottom < -innerHeight || r.top > 2 * innerHeight) return null;
      return span > 0 ? clamp(-r.top / span) : 0;
    }
    return { tick: function () { var p = progress(); if (p !== null) render(p * N * 0.9999); }, size: size };
  }

  // the idea: no extra moves beyond layers, zoom and the label
  var stories = [];
  stories.push(Story(document.getElementById("idea")));

  // the walkthrough: one camera from the portrait down to the eye, then the close-up, the unroll, the code and the answer
  stories.push((function () {
    var sec = document.getElementById("walk"), stage = document.getElementById("walk-stage");
    if (!sec || !stage) return null;
    var L = {};
    stage.querySelectorAll("[data-l]").forEach(function (n) { L[n.dataset.l] = n; });
    var world = { frame: stage.querySelector(".w-frame"), face: stage.querySelector(".w-face") };
    // where things sit in the camera picture (1440 × 1187 px): the face crop and the left-eye crop, found by template matching
    var R = { frame: [0, 0, 1440, 1187], face: [383, 219, 860, 860], eye: [929, 519, 56, 56] };
    var CAM = [[720, 593.5, 1440], [813, 649, 860], [957, 547, 56]];   // centre x, centre y, width shown
    var chart = shiftChart(L.chart, true);
    var M = D.macro || { pupil_r: 46.3, iris_r: 152.4, side: 320 };
    var ring = { cx: 161.5, cy: 164.5, rp: M.pupil_r, ri: M.iris_r, side: M.side };
    var canvas = L.unroll, ctx = canvas.getContext("2d"), strip = L.strip, SL = 128;

    function place(n, x, y, w, h) { n.style.left = x + "px"; n.style.top = y + "px"; n.style.width = w + "px"; n.style.height = h + "px"; }
    function camAt(P) {
      var t = clamp(P), i = 0;
      if (P >= 1) { i = 1; t = clamp(P - 1); }
      var a = CAM[i], b = CAM[Math.min(2, i + 1)], e = ease(t);
      var w = Math.exp(lerp(Math.log(a[2]), Math.log(b[2]), e));
      var k = (a[2] - w) / ((a[2] - b[2]) || 1);   // the centre moves in step with the zoom, so the target stays put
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
        var th = 2 * Math.PI * (j + 0.5) / SL, tj = ease(clamp(t * 1.6 - 0.6 * j / SL));
        // ring: the slice runs out from the pupil along its angle (counter-clockwise, as the program unrolls it)
        var ox = cx + rp * Math.cos(th), oy = cy - rp * Math.sin(th), wr = 2 * Math.PI * (rp + ri) / 2 / SL * 1.25, hr = ri - rp;
        // strip: the same slice stands upright in its column
        var sx = x0 + (j + 0.5) * bandW / SL, ws = bandW / SL * 1.06;
        var phi = lerp(-Math.PI / 2 - th, 0, tj), X = lerp(ox, sx, tj), Y = lerp(oy, y0, tj), w = lerp(wr, ws, tj), h = lerp(hr, bandH, tj);
        var c = Math.cos(phi), si = Math.sin(phi);
        ctx.setTransform(c * w, si * w, -si * h, c * h, X, Y);
        ctx.drawImage(strip, j * sw, 0, sw, sh, -0.5, 0, 1, 1);
      }
    }
    var story = Story(sec, { keep: true, frame: function (P, k, f, S) {
      var cam = camAt(P), z = S / cam[2], ox = S / 2 - cam[0] * z, oy = S / 2 - cam[1] * z;
      function put(n, r, o) { n.style.opacity = o; if (o > 0) place(n, ox + r[0] * z, oy + r[1] * z, r[2] * z, r[3] * z); }
      put(world.frame, R.frame, shown(P, 0, 1, 1, 1));
      put(world.face, R.face, shown(P, 1, 1, 1, 1));
      put(L.crop, R.eye, shown(P, 2, 2.5, 1, 1));
      put(L.gray, R.eye, shown(P, 3, 4.5, 1, 1));
      put(L.search, R.eye, shown(P, 5, 5.5, 1, 1));
      put(L.seg, R.eye, shown(P, 6, 6.6, 1, 0.6));
      var go = shown(P, 4, 4);
      L.gate.style.opacity = go; L.gate.style.transform = "translateY(" + ((1 - go) * 24).toFixed(1) + "px)";
      L.macro.style.opacity = shown(P, 7, 7.6, 1, 0.6);
      L.macro.style.transform = "scale(" + (1 + 0.12 * (1 - clamp(P - 6))).toFixed(4) + ")";
      L.grid.style.opacity = P <= 8 ? shown(P, 8, 8, 1, 1) : clamp(1 - (P - 8) / 0.3);
      canvas.style.opacity = P > 8 && P < 9 ? 1 : 0;
      if (P > 8 && P < 9) drawUnroll(clamp(P - 8), S);
      var bandH = 0.94 * S / 4, mid = S / 2 - bandH / 2, stripTop = lerp(mid, 0.16 * S, ease(clamp(P - 10)));
      [L.strip, L.mask].forEach(function (n) { n.style.top = stripTop + "px"; n.style.height = bandH + "px"; });
      L.strip.style.opacity = P >= 9 ? shown(P, 9, 11, 1, 1) : 0;
      L.mask.style.opacity = shown(P, 10, 10, 1, 0.5);
      L.code.style.top = lerp(0.56 * S, 0.05 * S, ease(clamp(P - 11))) + "px"; L.code.style.height = bandH + "px";
      L.code.style.opacity = P < 10 ? 0 : shown(P, 11, 12, 1, 1);
      L.code.style.clipPath = "inset(0 " + ((1 - clamp(P - 10)) * 100).toFixed(2) + "% 0 0)";
      L.chart.style.opacity = shown(P, 12, 12, 1, 1);
      L.chart.style.top = (0.1 * S + bandH) + "px";
      var d = clamp((P - 11) * 1.2);
      chart.forEach(function (c, i) {
        var dd = clamp(d * 1.3 - i * 0.3);
        c.path.style.strokeDasharray = "1 1"; c.path.style.strokeDashoffset = (1 - dd).toFixed(4);
        c.lab.style.opacity = dd > 0.95 ? 1 : 0;
      });
      L.result.style.opacity = shown(P, 13, 13, 1, 1);
      L.result.style.transform = "scale(" + (0.94 + 0.06 * clamp(P - 12)).toFixed(4) + ")";
    } });
    if (story) strip.addEventListener("load", function () { story.tick(); });
    return story;
  })());

  // methods: the bars grow on their beat, the two distance curves draw themselves
  stories.push(Story(document.getElementById("methods"), {
    frame: function (P, k, f) {
      var d = k === 3 ? clamp(f / 0.7) : k > 3 ? 1 : 0;
      methodShift.forEach(function (c, i) {
        var dd = clamp(d * 1.3 - i * 0.3);
        c.path.style.strokeDasharray = "1 1"; c.path.style.strokeDashoffset = (1 - dd).toFixed(4);
        c.lab.style.opacity = dd > 0.95 ? 1 : 0;
      });
    },
    rest: function () { document.querySelectorAll(".versus").forEach(function (v) { v.classList.add("on"); }); }
  }));

  // results: the numbers count up, the line slides from beat to beat, the recorded session plays
  (function () {
    var thrOut = document.getElementById("r-thr"), farOut = document.getElementById("r-far"), frrOut = document.getElementById("r-frr");
    var counters = Array.prototype.slice.call(document.querySelectorAll("[data-count]"));
    function count(t) {
      counters.forEach(function (n) { var v = get(n.dataset.count); if (v != null) n.textContent = FMT[n.dataset.fmt](v * t); });
    }
    function line(t, show) {
      if (!resultHist) return;
      var r = resultHist(t, show);
      thrOut.textContent = show > 0.5 ? t.toFixed(2) : "–";
      farOut.textContent = show > 0.5 ? pct(r.far) : "–";
      frrOut.textContent = show > 0.5 ? pct(r.frr) : "–";
    }
    stories.push(Story(document.getElementById("results"), {
      frame: function (P, k, f, S, beats, e) {
        count(k === 0 ? ease(clamp(f / 0.45)) : 1);
        var t0 = k > 0 ? beats[k - 1].thr : null, t1 = beats[k].thr;
        if (t1 != null) line(t0 != null ? lerp(t0, t1, e) : t1, t0 != null ? 1 : e);
        else line(t0 != null ? t0 : 0.4, t0 != null ? 1 - e : 0);
        if (playVotes) playVotes(k === 7 ? clamp(f / 0.75) : k > 7 ? 1 : 0);
      },
      rest: function () { count(1); line(D.matching.threshold, 1); if (playVotes) playVotes(1); }
    }));
  })();

  stories.push(Story(document.getElementById("webcam")));
  stories = stories.filter(Boolean);

  var ticking = false;
  function frame() { ticking = false; stories.forEach(function (s) { s.tick(); }); }
  function request() { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }
  addEventListener("scroll", request, { passive: true });
  addEventListener("resize", function () { stories.forEach(function (s) { s.size(); }); request(); });
  addEventListener("load", request);
  frame();

  // ------------------------------------------------------------------ the bar shows which scene you are in
  (function chapters() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".bar nav a"));
    var secs = links.map(function (a) { return document.querySelector(a.getAttribute("href")); });
    function mark() {
      var y = innerHeight * 0.4, on = -1;
      secs.forEach(function (s, i) { if (s) { var r = s.getBoundingClientRect(); if (r.top <= y && r.bottom > y) on = i; } });
      links.forEach(function (a, i) { if (i === on) a.setAttribute("aria-current", "true"); else a.removeAttribute("aria-current"); });
    }
    addEventListener("scroll", function () { requestAnimationFrame(mark); }, { passive: true });
    mark();
  })();

  // ------------------------------------------------------------------ entrances: heading, then text, then figure
  (function entrances() {
    if (reduced || !("IntersectionObserver" in window)) return;
    var sel = ".contents h2, .lineup li, .howto > *, .story-head > *, .part-h, .live, .app, .glossary, .story-rest li";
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
