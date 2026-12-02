/* OpenEmbed project page: the hero animation, counters, tabs, charts, copy buttons, the figure viewer, and the
   dataset browser. Numbers come from the paper (Figure 1 and the data-usage table) and from our MMEB-V2 evaluation.
   The page follows the visitor's light or dark setting; charts redraw when it changes. */
(function () {
  "use strict";

  var REDUCE = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  var DARK = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
  var SVGNS = "http://www.w3.org/2000/svg";
  function isDark() { return !!(DARK && DARK.matches); }

  // MMEB-V2 image score (mean Hit@1 over 36 tasks) by model-size group; * measured by us
  var GROUPS = ["0.8B", "2B", "4B", "8–9B"];
  var SERIES = [
    { name: "OpenEmbed", ours: true, color: "#e5484d", dark: "#ff6b6f", marker: "star", values: [74.9333, 79.0694, 80.4639, 81.0528], note: "fully open" },
    { name: "WeMM-Embedding*", color: "#475569", dark: "#a5b4c8", marker: "circle", dash: "7 5", values: [null, 79.70, 80.83, 81.80], note: "open weights" },
    { name: "Ovis-VL-Embedding", color: "#94a3b8", dark: "#64748b", marker: "triangle", dash: "2 5", values: [null, 80.62, null, 83.96], note: "open weights" },
    { name: "Qwen3-VL-Embedding*", color: "#3b5bdb", dark: "#748ffc", marker: "square", values: [null, 74.98, null, 80.13], note: "open weights" },
    { name: "DME", color: "#8b5cf6", dark: "#b197fc", marker: "diamond", dash: "9 4 2 4", values: [null, 75.91, null, 79.76], note: "no public weights" },
    { name: "VLM2Vec-V2", color: "#0f9d8a", dark: "#38d9a9", marker: "dot", values: [null, 64.92, null, null], note: "fully open" }
  ];
  function col(s) { return isDark() ? s.dark : s.color; }

  // DOCCI test text-to-image Recall@1 and ViDoRe V3 nDCG@10 (8 public sets, English queries);
  // r: reported, p: recomputed from public per-query results, others measured by us
  var BEYOND = [
    { title: "DOCCI text-to-image R@1", rows: [
      ["OpenEmbed-9B", 96.4, "", true], ["OpenEmbed-2B", 94.7, "", true], ["Gemini Embedding 2", 93.4, "r"],
      ["Nova Multimodal Embeddings", 84.0, "r"], ["Voyage Multimodal 3.5", 83.8, "r"], ["Nemotron 3.5 Embed 8B", 83.1, ""]] },
    { title: "ViDoRe V3 nDCG@10", rows: [
      ["Nemotron 3.5 Embed 8B", 61.6, ""], ["OpenEmbed-9B", 59.7, "", true], ["OpenEmbed-2B", 56.9, "", true],
      ["Voyage Multimodal 3.5", 56.7, "p"], ["Gemini Embedding 2", 55.0, "p"], ["Nova Multimodal Embeddings", 51.4, "r"]] }
  ];

  // the final 2B stage-1 recipe: curated records per dataset group, and the pairs its stage 1 presents
  var MIX = [
    { name: "MMEB splits and same-source sets", short: "MMEB + same-source", n: 30, records: 1.3, pairs: 7.2, color: "#3b5bdb" },
    { name: "Added sources (VQA, news, maps)", short: "Added sources", n: 15, records: 3.9, pairs: 6.5, color: "#f08c00" },
    { name: "Text retrieval", short: "Text retrieval", n: 10, records: 3.9, pairs: 2.7, color: "#0f9d8a" },
    { name: "ImageNet-21k, Places365", short: "ImageNet-21k, Places", n: 2, records: 14.6, pairs: 2.6, color: "#868e96" },
    { name: "Documents, visual documents", short: "Documents", n: 21, records: 2.5, pairs: 4.0, color: "#7048e8" },
    { name: "Grounding, knowledge retrieval", short: "Grounding, knowledge", n: 6, records: 1.7, pairs: 2.4, color: "#e64980" },
    { name: "Image editing", short: "Image editing", n: 25, records: 23.0, pairs: 0.755, color: "#a0522d" }
  ];

  function el(name, attrs, parent) {
    var e = document.createElementNS(SVGNS, name);
    for (var k in attrs) { if (attrs[k] !== undefined && attrs[k] !== null) e.setAttribute(k, attrs[k]); }
    if (parent) parent.appendChild(e);
    return e;
  }

  // ---------- tooltip ----------
  var tip = document.createElement("div");
  tip.className = "tip";
  tip.setAttribute("role", "status");
  document.body.appendChild(tip);
  function showTip(html, evt) {
    tip.innerHTML = html;
    tip.classList.add("on");
    var x = evt.clientX + 14, y = evt.clientY + 14;
    var r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = evt.clientX - r.width - 14;
    if (y + r.height > window.innerHeight - 8) y = evt.clientY - r.height - 14;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTip() { tip.classList.remove("on"); }

  // ---------- markers (hollow ones and the star's outline take the page background, see style.css) ----------
  function marker(g, kind, x, y, color, ours) {
    var s = ours ? 9 : 5.5;
    if (kind === "star") {
      var pts = [];
      for (var i = 0; i < 10; i++) {
        var a = -Math.PI / 2 + i * Math.PI / 5, rr = i % 2 ? s * 0.45 : s;
        pts.push((x + rr * Math.cos(a)).toFixed(2) + "," + (y + rr * Math.sin(a)).toFixed(2));
      }
      return el("polygon", { points: pts.join(" "), fill: color, class: "star", "stroke-width": 1.2 }, g);
    }
    if (kind === "square") return el("rect", { x: x - s, y: y - s, width: 2 * s, height: 2 * s, class: "hollow", stroke: color, "stroke-width": 2 }, g);
    if (kind === "triangle") return el("polygon", { points: [x, y - s * 1.15, x + s, y + s * 0.75, x - s, y + s * 0.75].join(" "), class: "hollow", stroke: color, "stroke-width": 2 }, g);
    if (kind === "diamond") return el("polygon", { points: [x, y - s * 1.2, x + s, y, x, y + s * 1.2, x - s, y].join(" "), class: "hollow", stroke: color, "stroke-width": 2 }, g);
    if (kind === "dot") return el("circle", { cx: x, cy: y, r: s, fill: color }, g);
    return el("circle", { cx: x, cy: y, r: s, class: "hollow", stroke: color, "stroke-width": 2 }, g);
  }

  // ---------- chart: MMEB-V2 image score by model size ----------
  // Charts are drawn at the width of their box (redrawn on resize), so their text keeps its size on phones.
  var hiddenSeries = {};
  function sizeChart(host) {
    host.innerHTML = "";
    var W = Math.max(300, Math.min(920, host.clientWidth || 760)), narrow = W < 560;
    var H = narrow ? 330 : 420, L = narrow ? 38 : 56, R = narrow ? 96 : 150, T = 24, B = 44;
    var y0 = 62, y1 = 86;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart-svg", role: "img",
      "aria-label": "MMEB-V2 image score by model size for OpenEmbed and other embedding models" }, host);
    var xs = function (i) { return L + (W - L - R) * (i + 0.5) / GROUPS.length; };
    var ys = function (v) { return T + (H - T - B) * (y1 - v) / (y1 - y0); };
    for (var v = 65; v <= 85; v += 5) {
      el("line", { x1: L, x2: W - R + 20, y1: ys(v), y2: ys(v), class: "grid" }, svg);
      el("text", { x: L - 10, y: ys(v) + 4, class: "tick", "text-anchor": "end" }, svg).textContent = v;
    }
    GROUPS.forEach(function (gname, i) {
      el("text", { x: xs(i), y: H - B + 26, class: "tick", "text-anchor": "middle" }, svg).textContent = gname;
    });
    if (!narrow) {
      el("text", { x: 14, y: T + (H - T - B) / 2, class: "axis", transform: "rotate(-90 14 " + (T + (H - T - B) / 2) + ")", "text-anchor": "middle" }, svg).textContent = "Image score";
    }
    SERIES.slice().reverse().forEach(function (s) {
      var g = el("g", { class: "series" + (s.ours ? " ours" : "") }, svg);
      if (hiddenSeries[s.name]) g.style.display = "none";
      s.g = g;
      var pts = [];
      s.values.forEach(function (v, i) { if (v !== null) pts.push([xs(i), ys(v), v, i]); });
      if (pts.length > 1) {
        el("polyline", { points: pts.map(function (p) { return p[0] + "," + p[1]; }).join(" "), fill: "none", stroke: col(s),
          "stroke-width": s.ours ? 4 : 2.2, "stroke-dasharray": s.dash || null, "stroke-linejoin": "round", "stroke-linecap": "round" }, g);
      }
      pts.forEach(function (p) {
        var m = marker(g, s.marker, p[0], p[1], col(s), s.ours);
        var hit = el("circle", { cx: p[0], cy: p[1], r: 13, fill: "transparent", class: "hit" }, g);
        var html = "<b>" + s.name.replace("*", "") + "</b> · " + GROUPS[p[3]] + "<br>Image score <b>" + p[2].toFixed(2) + "</b><br><span>" +
          s.note + (s.name.indexOf("*") >= 0 ? ", measured by us" : (s.ours ? ", our evaluation" : ", reported")) + "</span>";
        [m, hit].forEach(function (t) {
          t.addEventListener("mousemove", function (e) { showTip(html, e); });
          t.addEventListener("mouseleave", hideTip);
        });
        if (s.ours && p[3] < GROUPS.length - 1) {
          el("text", { x: p[0], y: p[1] + 26, class: "val ours", "text-anchor": "middle" }, g).textContent = p[2].toFixed(1);
        }
      });
      if (s.ours) {   // the name and the 9B score right of the last star, as in the paper's figure
        var last = pts[pts.length - 1];
        el("text", { x: last[0] + 16, y: last[1] - 2, class: "label ours" }, g).textContent = "OpenEmbed";
        el("text", { x: last[0] + 16, y: last[1] + 16, class: "val ours" }, g).textContent = last[2].toFixed(1);
      }
      if (s.name === "VLM2Vec-V2") {
        el("text", { x: pts[0][0] + 14, y: pts[0][1] + 5, class: "label", fill: col(s) }, g).textContent = "VLM2Vec-V2 (fully open)";
      }
    });
  }

  function sizeLegend(legendHost) {
    SERIES.forEach(function (s) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "legend-item" + (s.ours ? " ours" : "");
      b.setAttribute("aria-pressed", "true");
      b.innerHTML = '<span class="sw"></span>' + s.name;
      s.sw = b.querySelector(".sw");
      s.sw.style.background = col(s);
      b.addEventListener("click", function () {
        var on = b.getAttribute("aria-pressed") !== "true";
        b.setAttribute("aria-pressed", on ? "true" : "false");
        hiddenSeries[s.name] = !on;
        if (s.g) s.g.style.display = on ? "" : "none";
      });
      legendHost.appendChild(b);
    });
  }

  // ---------- chart: horizontal bars ----------
  var SHORT_NAMES = { "Gemini Embedding 2": "Gemini Emb. 2", "Nova Multimodal Embeddings": "Nova MM Emb.",
    "Voyage Multimodal 3.5": "Voyage MM 3.5", "Nemotron 3.5 Embed 8B": "Nemotron 3.5 8B" };
  function barChart(host, spec, grown) {
    var old = host.querySelector("svg");
    if (old) old.remove();
    var W = Math.max(280, Math.min(560, host.clientWidth || 520)), narrow = W < 430;
    var rowH = 34, L = narrow ? 118 : 200, R = 54, T = 8;
    var H = T + rowH * spec.rows.length + 6;
    var max = 100, min = spec.title.indexOf("ViDoRe") >= 0 ? 40 : 70;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart-svg bars", role: "img", "aria-label": spec.title }, host);
    spec.rows.forEach(function (r, i) {
      var y = T + i * rowH;
      var w = (W - L - R) * (r[1] - min) / (max - min);
      el("text", { x: L - 10, y: y + rowH / 2 + 5, class: "bar-label" + (r[3] ? " ours" : ""), "text-anchor": "end" }, svg).textContent =
        narrow && SHORT_NAMES[r[0]] ? SHORT_NAMES[r[0]] : r[0];
      el("rect", { x: L, y: y + 6, width: W - L - R, height: rowH - 12, rx: 6, class: "bar-bg" }, svg);
      var bar = el("rect", { x: L, y: y + 6, width: REDUCE || grown ? w : 0, height: rowH - 12, rx: 6, class: "bar" + (r[3] ? " ours" : ""), "data-w": w }, svg);
      var t = el("text", { x: L + w + 8, y: y + rowH / 2 + 5, class: "bar-val" + (r[3] ? " ours" : "") }, svg);
      t.textContent = r[1].toFixed(1);
      if (r[2]) { var sup = el("tspan", { "baseline-shift": "super", class: "mark" }, t); sup.textContent = r[2]; }
      bar.addEventListener("mousemove", function (e) {
        showTip("<b>" + r[0] + "</b><br>" + spec.title + " <b>" + r[1].toFixed(1) + "</b>" +
          (r[2] === "r" ? "<br><span>reported</span>" : r[2] === "p" ? "<br><span>recomputed from public per-query results</span>" : "<br><span>measured by us</span>"), e);
      });
      bar.addEventListener("mouseleave", hideTip);
    });
    return svg;
  }

  // ---------- chart: the data mix as two stacked bars ----------
  function mixChart(host) {
    host.innerHTML = "";
    var W = Math.max(300, Math.min(920, host.clientWidth || 760)), narrow = W < 560;
    var L = narrow ? 0 : 150, R = 2, barH = narrow ? 34 : 40, head = narrow ? 26 : 0;
    var rows = [["records", "Curated records", "51M in 109 sets"], ["pairs", "Pairs in stage 1", "26.1M presented"]];
    var gap = narrow ? 18 : 32, H = 14 + rows.length * (head + barH) + gap;
    var svg = el("svg", { viewBox: "0 0 " + W + " " + H, class: "chart-svg mix", role: "img",
      "aria-label": "Records in the curated corpus and pairs presented by stage 1, by dataset group" }, host);
    rows.forEach(function (row, k) {
      var key = row[0], y = 8 + k * (head + barH + gap) + head;
      var total = MIX.reduce(function (a, m) { return a + m[key]; }, 0);
      if (narrow) {
        var tx = el("text", { x: 0, y: y - 9, class: "mix-head" }, svg);
        tx.textContent = row[1] + "  ";
        el("tspan", { class: "mix-sub" }, tx).textContent = row[2];
      } else {
        el("text", { x: 0, y: y + 17, class: "mix-head" }, svg).textContent = row[1];
        el("text", { x: 0, y: y + 35, class: "mix-sub" }, svg).textContent = row[2];
      }
      var x = L;
      MIX.forEach(function (m) {
        var w = (W - L - R) * m[key] / total;
        var r = el("rect", { x: x, y: y, width: Math.max(w - 1.5, 0.5), height: barH, rx: 3, fill: m.color, class: "seg" }, svg);
        var share = 100 * m[key] / total;
        if (w > 34) {
          el("text", { x: x + w / 2, y: y + barH / 2 + 5, class: "seg-label", "text-anchor": "middle" }, svg).textContent = share.toFixed(0) + "%";
        }
        r.addEventListener("mousemove", function (e) {
          showTip("<b>" + m.name + "</b> · " + m.n + " datasets<br>" + m.records + "M records · " +
            (m.pairs < 1 ? Math.round(m.pairs * 1000) + "K" : m.pairs + "M") + " pairs in stage 1<br><span>" +
            share.toFixed(1) + "% of the " + (key === "records" ? "records" : "pairs") + "</span>", e);
        });
        r.addEventListener("mouseleave", hideTip);
        x += w;
      });
    });
  }

  function mixLegend(legendHost) {
    MIX.forEach(function (m) {
      var d = document.createElement("div");
      d.className = "mix-item";
      d.innerHTML = '<span class="sw" style="background:' + m.color + '"></span><b>' + m.short + "</b><span>" + m.n + " datasets</span>";
      legendHost.appendChild(d);
    });
  }

  // ---------- hero: points drifting on a shared space ----------
  var redrawHero = function () {};
  function hero() {
    var c = document.getElementById("space");
    if (!c || !c.getContext) return;
    var ctx = c.getContext("2d"), dpr = Math.min(window.devicePixelRatio || 1, 2);
    var cols = ["#3b5bdb", "#e5484d", "#f59f00", "#0f9d8a", "#8b5cf6"];
    var pts = [], w = 0, h = 0, raf = null;
    function size() {
      var r = c.getBoundingClientRect();
      w = r.width; h = r.height;
      c.width = w * dpr; c.height = h * dpr;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      var n = Math.round(Math.min(90, Math.max(36, w * h / 14000)));
      pts = [];
      for (var i = 0; i < n; i++) {
        pts.push({ x: Math.random() * w, y: Math.random() * h, vx: (Math.random() - 0.5) * 0.25, vy: (Math.random() - 0.5) * 0.25,
          r: 1.6 + Math.random() * 2.2, c: cols[i % cols.length] });
      }
    }
    function draw() {
      var dark = isDark(), line = dark ? "rgba(138, 162, 255," : "rgba(59, 91, 219,", reach = dark ? 0.24 : 0.16;
      ctx.clearRect(0, 0, w, h);
      for (var i = 0; i < pts.length; i++) {
        var p = pts[i];
        for (var j = i + 1; j < pts.length; j++) {
          var q = pts[j], dx = p.x - q.x, dy = p.y - q.y, d2 = dx * dx + dy * dy;
          if (d2 < 120 * 120) {
            ctx.strokeStyle = line + (reach * (1 - Math.sqrt(d2) / 120)).toFixed(3) + ")";
            ctx.lineWidth = 1;
            ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(q.x, q.y); ctx.stroke();
          }
        }
      }
      pts.forEach(function (p) {
        ctx.fillStyle = p.c;
        ctx.globalAlpha = dark ? 0.7 : 0.55;
        ctx.beginPath(); ctx.arc(p.x, p.y, p.r, 0, Math.PI * 2); ctx.fill();
      });
      ctx.globalAlpha = 1;
    }
    redrawHero = draw;
    function step() {
      pts.forEach(function (p) {
        p.x += p.vx; p.y += p.vy;
        if (p.x < 0 || p.x > w) p.vx *= -1;
        if (p.y < 0 || p.y > h) p.vy *= -1;
      });
      draw();
      raf = window.requestAnimationFrame(step);
    }
    size();
    window.addEventListener("resize", function () { size(); if (REDUCE) draw(); });
    if (REDUCE) { draw(); return; }
    // run only while the hero is on screen
    new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (e.isIntersecting && !raf) raf = window.requestAnimationFrame(step);
        else if (!e.isIntersecting && raf) { window.cancelAnimationFrame(raf); raf = null; }
      });
    }).observe(c);
  }

  // ---------- counters ----------
  function counters() {
    var items = document.querySelectorAll("[data-count]");
    function run(e) {
      var target = parseFloat(e.dataset.count), dec = parseInt(e.dataset.decimals || "0", 10), suf = e.dataset.suffix || "";
      if (REDUCE) { e.textContent = target.toFixed(dec) + suf; return; }
      var t0 = null;
      function frame(t) {
        if (!t0) t0 = t;
        var k = Math.min(1, (t - t0) / 1100), v = target * (1 - Math.pow(1 - k, 3));
        e.textContent = v.toFixed(dec) + suf;
        if (k < 1) window.requestAnimationFrame(frame);
      }
      window.requestAnimationFrame(frame);
    }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (x) { if (x.isIntersecting) { run(x.target); io.unobserve(x.target); } });
    }, { threshold: 0.6 });
    items.forEach(function (e) { io.observe(e); });
  }

  // ---------- tabs ----------
  function tabs() {
    document.querySelectorAll("[role=tablist]").forEach(function (list) {
      var btns = list.querySelectorAll("[role=tab]");
      function select(b) {
        btns.forEach(function (x) {
          var on = x === b;
          x.setAttribute("aria-selected", on ? "true" : "false");
          x.tabIndex = on ? 0 : -1;
          document.getElementById(x.getAttribute("aria-controls")).hidden = !on;
        });
        growBars(document.getElementById(b.getAttribute("aria-controls")));
      }
      btns.forEach(function (b, i) {
        b.addEventListener("click", function () { select(b); });
        b.addEventListener("keydown", function (e) {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            var n = btns[(i + (e.key === "ArrowRight" ? 1 : btns.length - 1)) % btns.length];
            n.focus(); select(n);
          }
        });
      });
    });
  }

  function growBars(scope) {
    if (!scope || REDUCE) return;
    scope.querySelectorAll("rect.bar").forEach(function (r) {
      r.setAttribute("width", 0);
      window.requestAnimationFrame(function () {
        r.style.transition = "width 0.9s cubic-bezier(.2,.7,.2,1)";
        r.setAttribute("width", r.dataset.w);
      });
    });
  }

  // ---------- reveal on scroll, active nav link ----------
  function reveal() {
    var items = document.querySelectorAll(".reveal");
    if (REDUCE || !("IntersectionObserver" in window)) { items.forEach(function (e) { e.classList.add("in"); }); return; }
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (x) {
        if (x.isIntersecting) {
          x.target.classList.add("in");
          io.unobserve(x.target);
          if (x.target.id === "results" || x.target.querySelector("rect.bar")) growBars(x.target.querySelector("[role=tabpanel]:not([hidden])") || x.target);
        }
      });
    }, { threshold: 0.12 });
    items.forEach(function (e) { io.observe(e); });

    var links = {};
    document.querySelectorAll(".nav-links a").forEach(function (a) { links[a.getAttribute("href").slice(1)] = a; });
    var nav = new IntersectionObserver(function (es) {
      es.forEach(function (x) {
        if (x.isIntersecting && links[x.target.id]) {
          Object.keys(links).forEach(function (k) { links[k].classList.toggle("active", k === x.target.id); });
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    Object.keys(links).forEach(function (id) { var s = document.getElementById(id); if (s) nav.observe(s); });
  }

  // ---------- copy buttons and the figure viewer ----------
  function copies() {
    document.querySelectorAll("button.copy").forEach(function (b) {
      b.addEventListener("click", function () {
        var text = document.getElementById(b.dataset.copy).innerText;
        navigator.clipboard.writeText(text).then(function () {
          b.textContent = "Copied";
          setTimeout(function () { b.textContent = "Copy"; }, 1500);
        });
      });
    });
  }

  // ---------- the dataset browser: one category, a search, and the first cards until "Show all" ----------
  function datasets() {
    var grid = document.getElementById("ds-grid");
    if (!grid) return;
    var cards = Array.prototype.slice.call(grid.querySelectorAll(".ds"));
    var chips = Array.prototype.slice.call(document.querySelectorAll(".ds-filters .chip"));
    var search = document.getElementById("ds-search"), more = document.getElementById("ds-more"), count = document.getElementById("ds-count");
    var cat = "all", all = false, FIRST = 12;
    function apply() {
      var terms = search.value.trim().toLowerCase().split(/\s+/).filter(Boolean);
      var narrowed = cat !== "all" || terms.length > 0, matched = 0, shown = 0;
      cards.forEach(function (c) {
        var hit = (cat === "all" || c.dataset.cat === cat) &&
          terms.every(function (t) { return c.dataset.text.indexOf(t) >= 0; });
        if (hit) matched++;
        var show = hit && (all || narrowed || matched <= FIRST);
        c.hidden = !show;
        if (show) shown++;
      });
      more.hidden = all || narrowed || matched <= FIRST;
      count.textContent = narrowed ? matched + " of " + cards.length + " datasets" :
        (shown < matched ? "Showing " + shown + " of " + matched + " datasets" : matched + " datasets");
    }
    chips.forEach(function (b) {
      b.addEventListener("click", function () {
        cat = b.dataset.cat;
        chips.forEach(function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
        apply();
      });
    });
    search.addEventListener("input", apply);
    more.addEventListener("click", function () { all = true; apply(); });
    apply();
  }

  function viewer() {
    var box = document.getElementById("lightbox");
    if (!box) return;
    var img = box.querySelector("img");
    document.querySelectorAll(".figure img, img.ex-img").forEach(function (f) {
      f.addEventListener("click", function () {
        img.src = f.src; img.alt = f.alt;
        box.hidden = false;
        document.body.classList.add("noscroll");
      });
    });
    function close() { box.hidden = true; document.body.classList.remove("noscroll"); }
    box.addEventListener("click", close);
    document.addEventListener("keydown", function (e) { if (e.key === "Escape" && !box.hidden) close(); });
  }

  document.addEventListener("DOMContentLoaded", function () {
    hero();
    counters();
    var sc = document.getElementById("chart-size"), bh = document.getElementById("chart-beyond"), mc = document.getElementById("chart-mix");
    var barCards = [];
    if (sc) sizeLegend(document.getElementById("legend-size"));
    if (bh) BEYOND.forEach(function (spec) {
      var card = document.createElement("div");
      card.className = "bar-card";
      card.innerHTML = "<h4>" + spec.title + "</h4>";
      bh.appendChild(card);
      barCards.push([card, spec]);
    });
    if (mc) mixLegend(document.getElementById("legend-mix"));
    var drawn = false;
    function drawAll() {
      if (sc && sc.offsetParent) sizeChart(sc);
      barCards.forEach(function (c) { if (c[0].offsetParent) barChart(c[0], c[1], drawn); });
      if (mc) mixChart(mc);
      drawn = true;
    }
    drawAll();
    // charts in a hidden tab have no width yet: draw them when their tab opens
    document.querySelectorAll("[role=tab]").forEach(function (b) {
      b.addEventListener("click", function () {
        setTimeout(function () {   // after the tab list has shown the panel
          var panel = document.getElementById(b.getAttribute("aria-controls"));
          if (panel.contains(sc)) sizeChart(sc);
          barCards.forEach(function (c) { if (panel.contains(c[0])) barChart(c[0], c[1], false); });
          growBars(panel);
        }, 0);
      });
    });
    var timer = null;
    window.addEventListener("resize", function () {
      clearTimeout(timer);
      timer = setTimeout(drawAll, 150);
    });
    // the visitor switches between light and dark: recolor the charts, the legend, and the hero
    if (DARK) {
      var recolor = function () {
        SERIES.forEach(function (s) { if (s.sw) s.sw.style.background = col(s); });
        drawAll();
        redrawHero();
      };
      if (DARK.addEventListener) DARK.addEventListener("change", recolor);
      else if (DARK.addListener) DARK.addListener(recolor);
    }
    tabs();
    reveal();
    copies();
    viewer();
    datasets();
    var launch = document.getElementById("launch-video");   // no autoplay for readers who ask for reduced motion
    if (launch && REDUCE) { launch.removeAttribute("autoplay"); launch.pause(); }
  });
})();
