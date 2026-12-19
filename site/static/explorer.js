// Results explorer: every test utterance, filterable and sortable. Data: data/<lang>.json,
// written by site/analysis.py (edits and diffs are precomputed with the eval's scoring code).
(function () {
  "use strict";
  var root = document.getElementById("xp");
  if (!root) return;
  var PAGE = 20, cache = {}, st = { lang: null, sort: "id", a: 0, b: 1, filter: "all", q: "", page: 0 }, cur = null;
  var $ = function (id) { return document.getElementById(id); };
  var esc = function (s) { return String(s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  var pct = function (e, n) { return (100 * e / n).toFixed(1) + "%"; };
  var err = function (r, i) { return r[5][i][0] / r[4]; };

  function load(lang) {
    if (cache[lang]) return Promise.resolve(cache[lang]);
    $("xp-status").textContent = "載入中";
    return fetch("data/" + lang + ".json").then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (d) { cache[lang] = d; return d; });
  }

  function options(sel, items, value) {
    sel.innerHTML = items.map(function (it) { return '<option value="' + esc(it[0]) + '">' + esc(it[1]) + "</option>"; }).join("");
    sel.value = String(value);
  }

  function setup(d) {
    cur = d;
    var ms = d.models.map(function (m, i) { return [i, m]; });
    if (st.a >= ms.length) st.a = 0;
    if (st.b >= ms.length || st.b === st.a) st.b = ms.length > 1 ? (st.a === 0 ? 1 : 0) : 0;
    options($("xp-a"), ms, st.a);
    options($("xp-b"), ms, st.b);
    var sorts = [["id", "資料集原始順序"], ["gap", "A 與 B 的差距，大到小"], ["dur", "音檔長度，長到短"]];
    d.models.forEach(function (m, i) { sorts.push(["m" + i, m + " 的" + d.unit + "，高到低"]); });
    if (!sorts.some(function (s) { return s[0] === st.sort; })) st.sort = "id";
    options($("xp-sort"), sorts, st.sort);
    $("xp-dl").innerHTML = '下載這個語言的逐句結果：<a href="data/' + d.lang + '.csv" download>CSV</a>、<a href="data/' +
      d.lang + '.jsonl" download>JSONL</a>';
    render();
  }

  function rows() {
    var d = cur, a = st.a, b = st.b, q = st.q.trim().toLowerCase();
    var out = d.rows.map(function (r, i) { return [r, i]; }).filter(function (x) {
      var r = x[0], ea = r[5][a][0], eb = r[5][b][0];
      switch (st.filter) {
        case "a_ok_b_bad": if (!(ea === 0 && eb > 0)) return false; break;
        case "b_ok_a_bad": if (!(eb === 0 && ea > 0)) return false; break;
        case "a_better": if (!(ea < eb)) return false; break;
        case "b_better": if (!(eb < ea)) return false; break;
        case "all_ok": if (!r[5].every(function (m) { return m[0] === 0; })) return false; break;
        case "all_bad": if (!r[5].every(function (m) { return m[0] > 0; })) return false; break;
        case "over": if (!r[5].some(function (m) { return m[0] > r[4]; })) return false; break;
      }
      if (q) {
        var hay = (r[0] + "\n" + r[2] + "\n" + r[3] + "\n" + r[5].map(function (m) { return m[2]; }).join("\n")).toLowerCase();
        if (hay.indexOf(q) < 0) return false;
      }
      return true;
    });
    var key = st.sort;
    if (key === "gap") out.sort(function (x, y) { return Math.abs(err(y[0], a) - err(y[0], b)) - Math.abs(err(x[0], a) - err(x[0], b)) || x[1] - y[1]; });
    else if (key === "dur") out.sort(function (x, y) { return y[0][1] - x[0][1] || x[1] - y[1]; });
    else if (key.charAt(0) === "m") { var i = +key.slice(1); out.sort(function (x, y) { return err(y[0], i) - err(x[0], i) || x[1] - y[1]; }); }
    return out;
  }

  function render() {
    if (player) player.pause();
    var d = cur, list = rows(), pages = Math.max(1, Math.ceil(list.length / PAGE));
    if (st.page >= pages) st.page = pages - 1;
    var slice = list.slice(st.page * PAGE, st.page * PAGE + PAGE);
    $("xp-status").textContent = "符合條件 " + list.length.toLocaleString() + " 句，共 " + d.rows.length.toLocaleString() + " 句";
    var keys = d.keys || [];
    var mlab = function (i) { return '<span class="mlab ' + esc(keys[i] || "") + '"><i class="mdot" aria-hidden="true"></i>' + esc(d.models[i]) + "</span>"; };
    var hl = d.lang === "en" ? "en" : "zh-Hant";
    $("xp-list").innerHTML = slice.map(function (x) {
      var r = x[0];
      var on = player && !player.paused && playing === (d.audio + r[0] + ".mp3");
      var play = d.audio ? '<button type="button" class="xp-play" data-src="' + esc(d.audio + r[0]) + '.mp3" aria-pressed="' + on +
        '" aria-label="' + (on ? "暫停 " : "播放 ") + esc(r[0]) + '"><span aria-hidden="true">' + (on ? "❚❚" : "▶") + "</span>" + (on ? "暫停" : "播放") + "</button>" : "";
      var ms = r[5].map(function (m, i) {
        var e = m[0] / r[4];
        return '<tr class="' + esc(keys[i] || "") + (m[0] === 0 ? " ok" : "") + '"><th scope="row">' + mlab(i) + '</th><td class="num err"><span class="eb" style="--e:' +
          Math.min(e, 1).toFixed(3) + '" aria-hidden="true"></span>' + pct(m[0], r[4]) + '</td><td class="hyp" lang="' + hl + '">' + m[1] + "</td></tr>";
      }).join("");
      return '<article class="pair xr"><header class="xr-head"><code>' + esc(r[0]) + '</code><span class="dur">' + r[1].toFixed(2) + " 秒</span>" + play + "</header>" +
        '<table class="hyps"><tbody><tr class="ref"><th scope="row">參考答案</th><td class="num">—</td><td class="hyp" lang="' + hl + '">' + esc(r[3]) +
        "</td></tr>" + ms + "</tbody></table><details><summary>正規化前的原始文字</summary><ul><li>參考答案：" + esc(r[2]) + "</li>" +
        r[5].map(function (m, i) { return "<li><code>" + esc(d.models[i]) + "</code>：" + (esc(m[2]) || "（空）") + "</li>"; }).join("") + "</ul></details></article>";
    }).join("") || '<p class="meta empty">沒有符合條件的句子。</p>';
    $("xp-page").textContent = "第 " + (st.page + 1) + " / " + pages + " 頁";
    $("xp-prev").disabled = st.page === 0;
    $("xp-next").disabled = st.page >= pages - 1;
  }

  function go(lang) {
    st.lang = lang; st.page = 0;
    load(lang).then(setup).catch(function (e) { $("xp-status").textContent = "資料載入失敗（" + e.message + "）"; });
  }

  var player = null, playing = null;
  function mark() {
    [].forEach.call(root.querySelectorAll(".xp-play"), function (x) {
      var on = !player.paused && x.dataset.src === playing;
      var id = x.dataset.src.split("/").pop().replace(/\.mp3$/, "");
      x.setAttribute("aria-pressed", String(on));
      x.setAttribute("aria-label", (on ? "暫停 " : "播放 ") + id);
      x.innerHTML = '<span aria-hidden="true">' + (on ? "❚❚" : "▶") + "</span>" + (on ? "暫停" : "播放");
    });
  }
  root.addEventListener("click", function (ev) {
    var b = ev.target.closest(".xp-play");
    if (!b) return;
    if (!player) {
      player = new Audio();
      ["play", "pause", "ended"].forEach(function (n) { player.addEventListener(n, mark); });
      player.addEventListener("error", function () { $("xp-status").textContent = "音檔載入失敗"; mark(); });
    }
    var same = playing === b.dataset.src && !player.paused;
    if (same) { player.pause(); return; }
    playing = b.dataset.src; player.src = playing;
    var p = player.play();
    if (p && p.catch) p.catch(function () { mark(); });
  });
  $("xp-lang").addEventListener("change", function (e) { go(e.target.value); });
  [["xp-sort", "sort"], ["xp-filter", "filter"]].forEach(function (p) {
    $(p[0]).addEventListener("change", function (e) { st[p[1]] = e.target.value; st.page = 0; render(); });
  });
  [["xp-a", "a"], ["xp-b", "b"]].forEach(function (p) {
    $(p[0]).addEventListener("change", function (e) { st[p[1]] = +e.target.value; st.page = 0; render(); });
  });
  var t = null;
  $("xp-q").addEventListener("input", function (e) { clearTimeout(t); t = setTimeout(function () { st.q = e.target.value; st.page = 0; render(); }, 150); });
  function turn(dlt) { st.page += dlt; render(); $("xp-list").scrollIntoView({ block: "start" }); }
  $("xp-prev").addEventListener("click", function () { turn(-1); });
  $("xp-next").addEventListener("click", function () { turn(1); });
  var want = (location.hash || "").slice(1);
  var sel = $("xp-lang");
  if (want && [].some.call(sel.options, function (o) { return o.value === want; })) sel.value = want;
  if (sel.value) go(sel.value);
})();
