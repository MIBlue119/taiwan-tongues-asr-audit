// Small progressive enhancements shared by every page. The pages work without it.
(function () {
  "use strict";

  // Wide tables: mark the frame when it actually overflows, so it gets a scroll cue, keyboard focus
  // and an accessible name. Frames that fit drop their own scrolling so the header row can stick.
  function frames() {
    document.querySelectorAll(".tbl").forEach(function (f) {
      var over = f.scrollWidth > f.clientWidth + 1;
      f.classList.toggle("overflows", over);
      if (over) {
        f.setAttribute("tabindex", "0");
        f.setAttribute("role", "region");
        if (!f.hasAttribute("aria-label")) {
          var h = f.previousElementSibling;
          while (h && !/^H[2-4]$/.test(h.tagName)) h = h.previousElementSibling;
          f.setAttribute("aria-label", (h ? h.textContent.trim() + "，" : "") + "表格可左右捲動");
        }
      } else {
        f.removeAttribute("tabindex");
        f.removeAttribute("role");
      }
    });
  }
  frames();
  var rt = null;
  window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(frames, 150); });

  // Contents: mark the section being read.
  var links = document.querySelectorAll(".toc a[href^='#']");
  if (links.length && "IntersectionObserver" in window) {
    var map = {};
    links.forEach(function (a) { map[a.getAttribute("href").slice(1)] = a; });
    var current = null;
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (e) {
        if (e.isIntersecting) {
          if (current) current.removeAttribute("aria-current");
          current = map[e.target.id];
          if (current) current.setAttribute("aria-current", "location");
        }
      });
    }, { rootMargin: "0px 0px -75% 0px" });
    Object.keys(map).forEach(function (id) {
      var el = document.getElementById(id);
      if (el) io.observe(el);
    });
  }

  // Only one clip plays at a time.
  document.addEventListener("play", function (e) {
    if (!(e.target instanceof HTMLMediaElement)) return;
    document.querySelectorAll("audio").forEach(function (a) { if (a !== e.target && !a.paused) a.pause(); });
  }, true);
})();
