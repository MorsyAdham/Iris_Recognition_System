/* How it works: every number and chart is drawn from window.EXPLAIN (data.js, written by python -m iris.explain). */
(function () {
  "use strict";
  var D = window.EXPLAIN || {};
  var NS = "http://www.w3.org/2000/svg";
  var C = { ink: "#f5f5f7", muted: "#a1a1a6", same: "#4ade80", diff: "#ff7a6b", mint: "#1f4a2e", pink: "#5c2a24",
            bg: "#000000", surface: "#2c2c2e", grey: "#8e8e93", deep: "#0a0a0a", deepInk: "#636366" };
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
  document.querySelectorAll("[data-v]").forEach(function (el) {
    var parts = el.getAttribute("data-v").split("|");
    var v = get(parts[0]);
    if (v !== undefined && v !== null) el.textContent = FMT[parts[1] || "text"](v);
  });

  // the "Open the app" link only makes sense when the local app serves this page (not on GitHub Pages)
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
  function stepsFromHist(edges, counts) {   // histogram -> step outline points (bin centres for a smooth area)
    var tot = counts.reduce(function (a, b) { return a + b; }, 0) || 1;
    var xs = [], ys = [];
    for (var i = 0; i < counts.length; i++) {
      xs.push(edges[i], edges[i + 1]);
      ys.push(counts[i] / tot, counts[i] / tot);
    }
    return { xs: xs, ys: ys };
  }
  function ticks(svg, x, y0, values, fmt) {
    values.forEach(function (v) { el("text", { x: x(v), y: y0 + 22, "text-anchor": "middle" }, svg, fmt ? fmt(v) : v); });
  }

  // ------------------------------------------------------------------ where the time goes: tiles as tall as their time
  (function stages() {
    var t = get("pictures.timings_ms"), box = document.getElementById("stages");
    if (!t || !box) return;
    var rows = [["Face landmarks", t.landmarks], ["Crop and gate", t.crop_gate], ["Segmentation", t.segment],
                ["Unwrap", t.unwrap], ["Encode", t.encode], ["Compare with " + t.gallery + " people", t.match]];
    var top = Math.max.apply(null, rows.map(function (r) { return r[1]; }));
    rows.forEach(function (r) {
      var d = document.createElement("div");
      d.className = "tt";
      d.style.setProperty("--h", Math.max(0.2, r[1] / top).toFixed(3));
      d.innerHTML = "<b>" + (r[1] < 10 ? r[1].toFixed(1) : r[1].toFixed(0)) + " ms</b><span>" + r[0] + "</span>";
      box.appendChild(d);
    });
  })();

  // ------------------------------------------------------------------ small charts (built first: the steps reuse one)
  function shiftChart(svg, compact) {
    var s = get("pictures.shift");
    if (!s || !svg) return;
    var W = 640, H = compact ? 300 : 300, L = 54, R = 20, T = 20, B = 46;
    var x = scale(s.shifts[0], s.shifts[s.shifts.length - 1], L, W - R), y = scale(0, 0.7, H - B, T);
    el("rect", { x: L, y: y(D.matching.threshold), width: W - R - L, height: (H - B) - y(D.matching.threshold), fill: C.mint }, svg);
    el("text", { x: W - R - 8, y: H - B - 10, "text-anchor": "end", class: "lab" }, svg, "match zone, below " + D.matching.threshold.toFixed(2));
    [0, 0.2, 0.4, 0.6].forEach(function (v) { el("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end" }, svg, v.toFixed(1)); });
    ticks(svg, x, H - B, [-8, -4, 0, 4, 8], function (v) { return (v > 0 ? "+" : "") + v; });
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg, "columns slid");
    [["other", C.diff], ["same", C.same]].forEach(function (p) {
      var ys = s.curves[p[0]];
      if (!ys) return;
      el("path", { d: linePath(s.shifts, ys, x, y), fill: "none", stroke: p[1], "stroke-width": 4, "stroke-linejoin": "round" }, svg);
      s.shifts.forEach(function (v, i) { el("circle", { cx: x(v), cy: y(ys[i]), r: 5, fill: p[1] }, svg); });
    });
    var same = s.curves.same;
    if (same) {
      var k = same.indexOf(Math.min.apply(null, same));
      el("text", { x: x(s.shifts[k]) + 10, y: y(same[k]) + 22, class: "lab" }, svg, same[k].toFixed(2));
    }
  }
  shiftChart(document.getElementById("chart-shift"));

  (function filterChart() {
    var f = D.filter, svg = document.getElementById("chart-filter");
    if (!f || !svg) return;
    var W = 640, H = 220, n = f.real.length;
    var x = scale(0, n - 1, 20, W - 20), y = scale(-1, 1, H - 30, 20);
    el("rect", { x: 20, y: y(0) - 1, width: W - 40, height: 2, fill: "#3a3a3c" }, svg);
    var idx = f.real.map(function (_, i) { return i; });
    el("path", { d: linePath(idx, f.real, x, y), fill: "none", stroke: C.ink, "stroke-width": 4 }, svg);
    el("path", { d: linePath(idx, f.imag, x, y), fill: "none", stroke: C.same, "stroke-width": 4 }, svg);
    el("text", { x: 24, y: 30, class: "lab" }, svg, "even wave: first bit");
    el("text", { x: 24, y: 50, class: "lab", fill: C.same, style: "fill:" + C.same }, svg, "odd wave: second bit");
    el("text", { x: W - 20, y: H - 6, "text-anchor": "end" }, svg, "one wavelength = " + f.wavelength + " strip columns");
  })();

  (function voteChart() {
    var svg = document.getElementById("chart-vote"), v = D.vote_example;
    if (!svg || !v) return;
    // real frames from a recorded webcam session: x = failed the gate, N = not registered, A, B = registered users
    var seq = v.frames, W = 640, step = (W - 40) / seq.length;
    var colour = { N: C.pink, x: "#3a3a3c" }, label = { N: "Not registered", A: "Registered user A", B: "Registered user B" };
    el("text", { x: 20, y: 22, class: "lab" }, svg, "each frame's answer");
    el("text", { x: 20, y: 132, class: "lab" }, svg, "what the screen shows");
    seq.forEach(function (a, i) {
      var cx = 20 + step * (i + 0.5);
      el("circle", { cx: cx, cy: 62, r: Math.min(18, step / 2 - 3), fill: colour[a] || C.mint }, svg);
      if (a !== "x") el("text", { x: cx, y: 67, "text-anchor": "middle", class: "lab" }, svg, a === "N" ? "?" : a);
    });
    var i = 0;
    while (i < v.shown.length) {
      var j = i;
      while (j + 1 < v.shown.length && v.shown[j + 1] === v.shown[i]) j++;
      var who = v.shown[i], x0 = 20 + step * i, x1 = 20 + step * (j + 1);
      if (who) {
        el("rect", { x: x0, y: 146, width: x1 - x0 - 3, height: 40, fill: colour[who] || C.mint }, svg);
        el("text", { x: x0 + 10, y: 172, class: "lab" }, svg, x1 - x0 > 110 ? (label[who] || "Registered user " + who) : (who === "N" ? "?" : who));
      }
      i = j + 1;
    }
    el("text", { x: W - 20, y: 206, "text-anchor": "end" }, svg, v.seconds + " s of a recorded session, " + v.matcher + " matcher; ? = nobody close enough, grey = failed the gate");
  })();

  // ------------------------------------------------------------------ pipeline: nine steps on one held stage
  var stepCount = 0, showStep = function () {};
  (function steps() {
    var P = D.pictures, G = D.gate || {}, say = document.getElementById("steps-say"), media = document.getElementById("steps-media"),
        index = document.getElementById("steps-index"), rest = document.getElementById("steps-rest");
    if (!P || !say) return;
    var eye = P.eyes.L, s = eye.scores;
    var rows = [
      { name: "Camera", img: P.frame, cover: true, say: "The webcam sends a full picture many times a second. Here a stock photo plays the camera.",
        small: P.frame_size.join(" × ") + " pixels", alt: "The stock photo used as the camera picture" },
      { name: "Face landmarks", img: P.landmarks, cover: true, say: "A face model puts 478 points on the face; five on each iris give its centre and size.",
        small: "MediaPipe Face Landmarker", alt: "The face with landmark dots and the eye outlines drawn" },
      { name: "Eye crop", img: eye.crop, say: "A square " + G.crop_scale + " times the iris radius is cut from the picture and scaled to " + G.crop_size + " px.",
        small: "Every eye then arrives at the same size, whatever the distance.", alt: "The left eye, cropped" },
      { name: "Quality gate", img: eye.gray, say: "Is the eye big enough, sharp, open and still? A frame that fails is skipped, never guessed.",
        small: "This eye: iris " + Math.round(s.iris_px) + " px (needs " + G.min_iris_px + "), sharpness " + Math.round(s.sharpness) +
               " (needs " + G.min_sharpness + "), open " + s.openness.toFixed(2) + " (needs " + G.min_openness.toFixed(2) + ").",
        alt: "The eye crop in grey, the red channel of the photo" },
      { name: "Segmentation", img: eye.seg, say: "Two circles are traced: the pupil in red and the iris edge in green. Eyelids, lashes and reflections are left out.",
        small: Math.round(eye.valid_fraction * 100) + "% of the ring is usable.", alt: "The eye with pupil and iris circles and the usable iris tinted green" },
      { name: "Rubber sheet", img: eye.strip, wide: true, say: "The ring between the circles is unrolled into a flat strip.",
        small: D.strip_rows + " × " + D.strip_cols + " points, whatever the pupil size.", alt: "The iris ring unrolled into a strip" },
      { name: "Iris code", img: eye.code, wide: true, say: "A filter reads the texture and keeps two yes-or-no answers per point.",
        small: (eye.code_bits || 8192).toLocaleString("en-US") + " bits; grey ones are not trusted.", alt: "The iris code as black and white bits" },
      { name: "Matching", chart: true, say: "The code is compared with every registered eye: the share of bits that differ.",
        small: "Same eye: low. A different eye: about 0.5.", alt: "" },
      { name: "Decision", img: "img/app-result-card.jpg", say: "Below " + D.matching.threshold.toFixed(2) + " on " + D.matching.votes +
        " good frames in a row, the name appears. Otherwise: not registered, and an offer to register.",
        small: "The app's result card.", alt: "The app's result card naming the registered person" }
    ];
    stepCount = rows.length;
    function picture(r) {
      if (r.chart) {
        var svg = document.createElementNS(NS, "svg");
        svg.setAttribute("viewBox", "0 0 640 300"); svg.setAttribute("class", "chart");
        svg.setAttribute("role", "img"); svg.setAttribute("aria-label", "Distance against shift for the same eye and the other eye");
        shiftChart(svg, true);
        return svg;
      }
      var m = new Image();
      m.src = r.img; m.alt = r.alt; m.decoding = "async";
      if (r.wide) m.className = "wide";
      if (r.cover) m.className = "cover";
      return m;
    }
    var buttons = [];
    rows.forEach(function (r, i) {
      // the held stage: words, picture and an index button per step
      var d = document.createElement("div");
      d.className = "say";
      d.innerHTML = "<h3>" + r.name + "</h3><p>" + r.say + "<small>" + r.small + "</small></p>";
      say.appendChild(d);
      media.appendChild(picture(r));
      var li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.textContent = r.name; b.setAttribute("aria-label", "Step " + (i + 1) + " of " + rows.length + ": " + r.name);
      b.addEventListener("click", function () { jumpTo(i); });
      li.appendChild(b); index.appendChild(li); buttons.push(b);
      // the finished composition (reduced motion, phones that rest)
      var row = document.createElement("li");
      row.innerHTML = "<div><h3>" + r.name + "</h3><p>" + r.say + "<small>" + r.small + "</small></p></div>";
      row.appendChild(picture(r));
      rest.appendChild(row);
    });
    var current = -1;
    showStep = function (k, frac) {
      k = Math.max(0, Math.min(rows.length - 1, k));
      buttons.forEach(function (b, j) { b.style.setProperty("--fill", j < k ? 1 : j === k ? frac : 0); });
      if (k === current) return;
      current = k;
      [say.children, media.children, index.children].forEach(function (list) {
        Array.prototype.forEach.call(list, function (n, j) { n.classList.toggle("on", j === k); });
      });
    };
    function jumpTo(i) {
      var sec = document.getElementById("pipeline"), span = sec.offsetHeight - innerHeight;
      window.scrollTo({ top: sec.offsetTop + span * (i + 0.5) / rows.length, behavior: reduced ? "auto" : "smooth" });
    }
    showStep(0, 0);
  })();

  // ------------------------------------------------------------------ results: threshold on the CASIA histogram (the live thing)
  (function histogram() {
    var c = get("casia.curves"), svg = document.getElementById("chart-hist"), input = document.getElementById("thr");
    if (!c || !svg) return;
    var W = 760, H = 300, L = 20, R = 20, T = 16, B = 40;
    var x0 = 0.1, x1 = 0.6, x = scale(x0, x1, L, W - R);
    var g = stepsFromHist(c.bin_edges, c.genuine_counts), im = stepsFromHist(c.bin_edges, c.impostor_counts);
    function clip(p) {   // keep the chart's range; each group scaled to its own peak so both shapes are readable
      var xs = [], ys = [], peak = Math.max.apply(null, p.ys);
      p.xs.forEach(function (v, i) { if (v >= x0 && v <= x1) { xs.push(v); ys.push(p.ys[i] / peak); } });
      return { xs: xs, ys: ys };
    }
    g = clip(g); im = clip(im);
    var y = scale(0, 1.08, H - B, T);
    var accept = el("rect", { x: L, y: T, height: H - B - T, fill: C.surface }, svg);
    el("path", { d: areaPath(im.xs, im.ys, x, y, H - B), fill: C.diff, "fill-opacity": 0.85 }, svg);
    el("path", { d: areaPath(g.xs, g.ys, x, y, H - B), fill: C.same, "fill-opacity": 0.85 }, svg);
    var bar = el("rect", { y: T - 6, width: 4, height: H - B - T + 6, fill: C.ink }, svg);
    var lab = el("text", { y: T + 10, class: "lab" }, svg, "accept");
    ticks(svg, x, H - B, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6], function (v) { return v.toFixed(1); });
    function nearest(t) {
      var best = 0;
      c.thresholds.forEach(function (v, i) { if (Math.abs(v - t) < Math.abs(c.thresholds[best] - t)) best = i; });
      return best;
    }
    var far = document.getElementById("far"), frr = document.getElementById("frr"), farN = document.getElementById("far-n"),
        out = document.getElementById("thr-out"), n = get("casia.metrics.impostor_pairs");
    function pct(v) { return v === 0 ? "0%" : v < 0.001 ? (v * 100).toFixed(3) + "%" : v < 0.1 ? (v * 100).toFixed(2) + "%" : (v * 100).toFixed(1) + "%"; }
    function update() {
      var t = parseFloat(input.value), k = nearest(t), px = x(t);
      accept.setAttribute("width", Math.max(0, px - L));
      bar.setAttribute("x", px - 2);
      lab.setAttribute("x", Math.max(L + 6, px - 60));
      out.textContent = t.toFixed(3).replace(/0$/, "");
      far.textContent = pct(c.far[k]);
      frr.textContent = pct(c.frr[k]);
      farN.textContent = Math.round(c.far[k] * n).toLocaleString("en-US");
    }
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
    el("path", { d: areaPath(xs, ys, lx, y, H - B), fill: C.mint }, svg);
    el("path", { d: linePath(xs, ys, lx, y), fill: "none", stroke: C.same, "stroke-width": 4 }, svg);
    [-6, -5, -4, -3, -2, -1, 0].forEach(function (v) {
      el("text", { x: lx(v), y: H - B + 22, "text-anchor": "middle" }, svg, v === 0 ? "all" : "1 in " + Math.pow(10, -v).toLocaleString("en-US"));
    });
    [0.9, 0.95, 1].forEach(function (v) { el("text", { x: L - 10, y: y(v) + 4, "text-anchor": "end" }, svg, Math.round(v * 100) + "%"); });
    el("text", { x: (L + W - R) / 2, y: H - 4, "text-anchor": "middle" }, svg, "strangers accepted");
    var px = lx(Math.log10(m.eer)), py = y(1 - m.eer);
    el("circle", { cx: px, cy: py, r: 8, fill: C.ink }, svg);
    el("text", { x: px + 14, y: py + 22, class: "lab" }, svg, "equal error rate, " + (m.eer * 100).toFixed(2) + "%");
    var qx = lx(-3), qy = y(1 - m["frr_at_far_0.1%"]);
    el("circle", { cx: qx, cy: qy, r: 8, fill: C.diff }, svg);
    el("text", { x: qx + 14, y: qy + 24, class: "lab" }, svg, "1 in 1,000");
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
       "CASIA, median " + Math.round(get("casia.segmentation.iris_r_median")) + " px");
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
      el("rect", { x: L, y: base - 1, width: W - R - L, height: 2, fill: "#3a3a3c" }, svg);
      el("path", { d: areaPath(p.xs, p.ys, x, y, base), fill: C.same }, svg);
      el("text", { x: 0, y: base - rowH / 2 + 10, class: "lab" }, svg, r[1]);
      el("text", { x: 0, y: base - rowH / 2 + 30 }, svg, "mean " + m.genuine.mean.toFixed(2));
      if (r[0] === "iris" && D.casia) {
        [[D.casia.metrics.genuine_mean, "CASIA same eye"], [D.casia.metrics.impostor_mean, "CASIA strangers"]].forEach(function (q, j) {
          el("circle", { cx: x(q[0]), cy: base - rowH + 34, r: 7, fill: C.grey }, svg);
          el("text", { x: x(q[0]) + (j ? 12 : -12), y: base - rowH + 39, "text-anchor": j ? "start" : "end" }, svg, q[1]);
        });
      }
    });
    ticks(svg, x, H - B, [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], function (v) { return v.toFixed(1); });
  })();

  (function arch() {
    var svg = document.getElementById("chart-arch");
    if (!svg) return;
    function pill(x, y, w, h, fill, text, sub) {
      el("rect", { x: x, y: y, width: w, height: h, rx: h / 2, fill: fill }, svg);
      el("text", { x: x + w / 2, y: y + h / 2 + (sub ? -2 : 5), "text-anchor": "middle" }, svg, text);
      if (sub) el("text", { x: x + w / 2, y: y + h / 2 + 15, "text-anchor": "middle", style: "font-weight:400" }, svg, sub);
    }
    function link(x1, y1, x2, y2) {
      el("line", { x1: x1, y1: y1, x2: x2, y2: y2, stroke: C.deepInk, "stroke-width": 3 }, svg);
    }
    link(110, 50, 110, 104); link(110, 150, 110, 204); link(200, 227, 300, 227); link(410, 250, 410, 274);
    pill(10, 6, 200, 44, C.mint, "Browser page", null);
    pill(10, 104, 200, 46, C.pink, "Web server", "FastAPI + uvicorn");
    pill(10, 204, 200, 46, C.surface, "Camera worker", "one thread");
    pill(300, 204, 210, 46, C.mint, "Pipeline", "MediaPipe, OpenCV, NumPy");
    pill(300, 274, 210, 46, C.pink, "db folder", "users, shots, settings");
    el("text", { x: 230, y: 84, style: "fill:" + C.deepInk + ";font-weight:400" }, svg, "video stream and state, 4 times a second");
    el("text", { x: 230, y: 184, style: "fill:" + C.deepInk + ";font-weight:400" }, svg, "camera frames in, answers out");
  })();

  // ------------------------------------------------------------------ the app: screen on a disc
  (function app() {
    var pages = [
      { name: "Someone new", img: "img/app-live-unknown.jpg", disc: C.pink, parts: [
        ["Live view", "The camera picture, with a green ring on each iris the face model found.", 38, 30],
        ["Guidance", "Plain advice: move closer, hold still, open your eyes.", 28, 59],
        ["Result card", "Not registered, and the offer to register.", 89, 20],
        ["Eye crops", "Each eye as cut out, its circles, and its unrolled strip.", 79, 47],
        ["Quality gate", "One meter per check and eye; the mark is the pass line.", 22, 82],
        ["Distance chart", "The last minute of match distances against the threshold.", 55, 82]] },
      { name: "Registering", img: "img/app-register.jpg", disc: C.mint, parts: [
        ["Shots per eye", "Good captures fill in automatically, up to five per eye.", 84, 21],
        ["Name and save", "Type a name and save; at least three shots per eye are needed.", 76, 30],
        ["Latest capture", "The last frame that passed the gate.", 85, 72]] },
      { name: "Recognised", img: "img/app-live-known.jpg", disc: C.mint, parts: [
        ["Result card", "The name, the match distance and how sure the vote is.", 87, 22],
        ["Distance chart", "Recent distances sitting inside the match zone.", 46, 82],
        ["Decisions", "A short log of each time the answer changed.", 64, 79]] },
      { name: "Users", img: "img/app-users.jpg", disc: C.pink, parts: [
        ["User list", "Everyone registered, with shots per eye and the date.", 30, 14],
        ["Delete", "Removes a person and all their data.", 92, 15]] },
      { name: "Analysis", img: "img/app-analysis.jpg", disc: C.mint, parts: [
        ["Record", "Records a short session through the running camera.", 16, 40],
        ["Verdict", "One sentence: who this is, and whether the matchers agree.", 46, 21],
        ["One row per matcher", "Its answer, the share of frames that agree, the closest distance.", 62, 36],
        ["Sample frame", "What each matcher saw in one frame.", 50, 59]] },
      { name: "Settings", img: "img/app-settings.jpg", disc: C.pink, parts: [
        ["Camera", "Which camera to use; auto-detect by default.", 81, 19],
        ["Matcher", "Iris code, eye region or face.", 81, 41],
        ["Threshold", "How close a match must be to count.", 81, 69]] }
    ];
    var list = document.getElementById("app-list"), screen = document.getElementById("app-screen"), parts = document.getElementById("app-parts"),
        disc = document.getElementById("app-disc"), cap = document.getElementById("app-cap");
    if (!list) return;
    var buttons = [];
    pages.forEach(function (p, i) {
      var li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.textContent = p.name; b.setAttribute("aria-pressed", "false");
      b.setAttribute("aria-controls", "app-screen");
      li.appendChild(b); list.appendChild(li); buttons.push(b);
      var img = new Image();
      img.src = p.img; img.alt = "Screenshot of the app: " + p.name.toLowerCase(); img.loading = "lazy";
      img.width = 1440; img.height = 900;
      screen.appendChild(img);
      b.addEventListener("click", function () { show(i); });
    });
    function show(i) {
      var p = pages[i];
      buttons.forEach(function (b, j) { b.setAttribute("aria-pressed", String(i === j)); });
      Array.prototype.forEach.call(screen.querySelectorAll("img"), function (m, j) { m.classList.toggle("on", i === j); });
      screen.querySelectorAll(".tag").forEach(function (t) { t.remove(); });
      parts.innerHTML = "";
      p.parts.forEach(function (q) {
        var t = document.createElement("span");
        t.className = "tag"; t.textContent = q[0]; t.style.left = q[2] + "%"; t.style.top = q[3] + "%";
        t.setAttribute("aria-hidden", "true");
        screen.appendChild(t);
        var li = document.createElement("li");
        li.innerHTML = "<b>" + q[0] + "</b><span>" + q[1] + "</span>";
        parts.appendChild(li);
      });
      disc.style.backgroundColor = p.disc;
      cap.textContent = p.name;
    }
    show(0);
  })();

  // ------------------------------------------------------------------ the held scenes, driven by native scroll
  var scenes = Array.prototype.slice.call(document.querySelectorAll("[data-scene]"));
  var root = document.documentElement, bar = document.querySelector(".progress");
  if (!reduced) root.classList.add("live");
  scenes.forEach(function (sec) { sec.classList.add(reduced ? "is-rest" : "is-live"); });
  function clamp(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }
  var drive = {
    eye: function (sec, p) {
      sec.style.setProperty("--p", p.toFixed(4));
      var lines = sec.querySelectorAll(".stair > span"), k = Math.min(lines.length - 1, Math.floor(p * 1.15 * lines.length));
      Array.prototype.forEach.call(lines, function (l, i) { l.classList.toggle("on", i === k); l.classList.toggle("past", i < k); });
    },
    steps: function (sec, p) {
      var x = p * stepCount * 0.999;
      showStep(Math.floor(x), x - Math.floor(x));
    },
    unroll: function (sec, p) {
      var a = clamp((p - 0.1) / 0.4), b = clamp((p - 0.55) / 0.35);
      sec.style.setProperty("--a", ease(a).toFixed(4));
      sec.style.setProperty("--b", ease(b).toFixed(4));
      var beat = p < 0.3 ? 0 : p < 0.62 ? 1 : 2;
      Array.prototype.forEach.call(sec.querySelectorAll(".unroll-beats li"), function (l, i) { l.classList.toggle("on", i === beat); });
    }
  };
  function ease(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  // each scene follows the scroll with a little weight: its progress eases toward where the page is
  var hero = document.querySelector(".hero"), smooth = new Map(), ticking = false;
  function frame() {
    ticking = false;
    var vh = innerHeight, live = root.classList.contains("live"), again = false;
    scenes.forEach(function (sec) {
      var r = sec.getBoundingClientRect(), span = r.height - vh;
      var target = live && span > 0 ? clamp(-r.top / span) : 1;
      var cur = smooth.has(sec) ? smooth.get(sec) : target;
      cur += (target - cur) * 0.14;
      if (Math.abs(target - cur) < 0.0005) cur = target; else again = true;
      smooth.set(sec, cur);
      if (r.bottom < -vh || r.top > 2 * vh) return;
      (drive[sec.getAttribute("data-scene")] || function () {})(sec, cur);
    });
    if (hero && live) {
      var h = clamp(scrollY / (hero.offsetHeight || 1));
      hero.style.setProperty("--h", h.toFixed(4));
    }
    if (bar) bar.style.setProperty("--read", clamp(scrollY / (document.documentElement.scrollHeight - vh)).toFixed(4));
    if (again) request();
  }
  function request() { if (!ticking) { ticking = true; requestAnimationFrame(frame); } }
  addEventListener("scroll", request, { passive: true });
  addEventListener("resize", request);
  frame();
  requestAnimationFrame(function () { root.classList.add("ready"); });

  // ------------------------------------------------------------------ entrances
  var items = document.querySelectorAll(".rise");
  if ("IntersectionObserver" in window && !reduced) {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (!en.isIntersecting) return;
        var kids = en.target.parentElement ? Array.prototype.indexOf.call(en.target.parentElement.children, en.target) : 0;
        en.target.style.transitionDelay = Math.min(kids, 4) * 80 + "ms";
        en.target.classList.add("in");
        io.unobserve(en.target);
      });
    }, { rootMargin: "0px 0px -10% 0px" });
    items.forEach(function (n) { io.observe(n); });
  } else {
    items.forEach(function (n) { n.classList.add("in"); });
  }
})();
