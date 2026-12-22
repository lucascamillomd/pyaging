/* pyaging Clock Catalogue — bespoke DOM controller. Depends on clock_explorer_core.js. */
(function () {
  "use strict";

  function staticBase() {
    var s = document.currentScript || document.querySelector('script[src*="clock_explorer.js"]');
    return s ? s.src.replace(/clock_explorer\.js.*$/, "") : "_static/";
  }

  var core = window.ClockExplorerCore;
  var FACET_LABELS = {
    data_type: "Data type", species: "Species", platform: "Platform",
    model_type: "Model type", unit: "Unit", tissue: "Tissue",
    last_author: "Last author", journal: "Journal", predicts: "Predicts",
    training_target: "Training target", population: "Population", approved_by_author: "Verified",
  };
  var COLUMNS = [
    { key: "clock_name", label: "Clock", def: true, cls: "ce-col-clock" },
    { key: "ask_ai", label: "Ask AI", def: true, action: true, cls: "ce-col-ask" },
    { key: "citations", label: "Citations", def: true, num: true, cls: "ce-col-num" },
    { key: "downloads", label: "Downloads", def: true, num: true, cls: "ce-col-num" },
    { key: "approved_by_author", label: "Verified", def: true, cls: "ce-col-approval" },
    { key: "data_type", label: "Data type", def: true, cls: "ce-col-short" },
    { key: "species", label: "Species", def: true, cls: "ce-col-short" },
    { key: "year", label: "Year", def: true, num: true, cls: "ce-col-num" },
    { key: "n_features", label: "N features", def: false, num: true, cls: "ce-col-num" },
    { key: "unit", label: "Unit", def: false, cls: "ce-col-short" },
    { key: "model_type", label: "Model", def: false, cls: "ce-col-long" },
    { key: "platform", label: "Platform", def: false, cls: "ce-col-long" },
    { key: "predicts", label: "Predicts", def: true, cls: "ce-col-long" },
    { key: "tissue", label: "Tissue", def: true, cls: "ce-col-long" },
    { key: "population", label: "Population", def: false, cls: "ce-col-long" },
    { key: "last_author", label: "Last author", def: false, cls: "ce-col-long" },
    { key: "journal", label: "Journal", def: false, cls: "ce-col-long" },
  ];
  var DETAIL_FIELDS = [
    ["predicts", "Predicts"], ["training_target", "Training target"], ["unit", "Unit"], ["tissue", "Tissue"],
    ["platform", "Platform"], ["population", "Population"], ["model_type", "Model type"],
    ["n_features", "N features"], ["year", "Year"], ["citations", "Citations"],
    ["citations_date", "Citations checked"], ["downloads", "Downloads"],
    ["last_author", "Last author"], ["journal", "Journal"], ["species", "Species"],
    ["data_type", "Data type"], ["approved_by_author", "Verified"],
    ["research_only", "Research use only"],
  ];
  // Every sortable table column is offered in the quick-sort dropdown so a
  // column-header click always has a matching option and render() can re-sync
  // the dropdown instead of leaving it showing a stale key.
  var SORT_OPTIONS = [{ key: "default", label: "Verified first, then name" }].concat(
    COLUMNS.filter(function (c) { return !c.action; }).map(function (c) { return { key: c.key, label: c.label }; })
  );

  var state = {
    clocks: [], selected: {}, search: "", sortKey: "default", sortDir: "asc",
    expanded: {},
  };
  var mount, body, searchEl, leadEl, toastRegion, sortSelEl, sortDirBtn, leadType = null;
  var rowIndex = {}; // the table row now showing each clock
  var filterBtns, activeChipsEl, checkboxIndex, openPopover = null;

  function el(tag, cls, txt) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (txt != null) e.textContent = txt;
    return e;
  }
  // Sorting by a column that is normally left out brings it in next to the
  // clock name, so the order on screen always has a visible reason.
  function cols() {
    var shown = COLUMNS.filter(function (c) { return c.def; });
    var sorted = COLUMNS.filter(function (c) { return !c.def && c.key === state.sortKey; });
    return shown.slice(0, 2).concat(sorted, shown.slice(2));
  }
  function visible() {
    var filtered = core.filterClocks(state.clocks, state.selected, state.search);
    return state.sortKey === "default" ? core.defaultOrder(filtered, state.search) : core.sortClocks(filtered, state.sortKey, state.sortDir);
  }
  function fmt(v) {
    var formatted = core.formatValue(v);
    return formatted === "" ? "—" : formatted;
  }
  // Counts get thousands separators; years do not.
  function cellText(key, v) {
    return core.NUMERIC[key] && key !== "year" && v != null && v !== "" ? Number(v).toLocaleString("en-US") : fmt(v);
  }
  function columnClass(col) { return (col.num ? "ce-num " : "") + (col.cls || ""); }
  function approvalBadge(value) {
    var verified = String(value || "").toLowerCase() === "by authors";
    return el("span", "ce-approval " + (verified ? "is-approved" : "is-pending"), verified ? "By authors" : "Not yet");
  }

  // ---------- filter bar ----------
  function boxKey(f, value) { return f + " " + value; }
  function selectedCount(f) { return (state.selected[f] || []).length; }

  function closePopover(returnFocus) {
    if (!openPopover) return;
    var pop = openPopover, btn = pop.previousSibling;
    openPopover = null;
    pop.style.display = "none";
    btn.setAttribute("aria-expanded", "false");
    if (returnFocus === true) btn.focus();
  }

  function updateFilterBadges() {
    filterBtns.forEach(function (fb) {
      var n = selectedCount(fb.field);
      fb.badge.textContent = n ? String(n) : "";
      fb.badge.style.display = n ? "" : "none";
      if (n) fb.btn.classList.add("active"); else fb.btn.classList.remove("active");
    });
  }

  function toggleValue(f, value, on) {
    var sel = state.selected[f] || (state.selected[f] = []);
    var i = sel.indexOf(value);
    if (on && i === -1) sel.push(value);
    else if (!on && i !== -1) sel.splice(i, 1);
    if (!sel.length) delete state.selected[f];
    updateFilterBadges();
    updateActiveChips();
    render();
  }

  function buildFilterBar() {
    var facets = core.computeFacets(state.clocks);
    filterBtns = [];
    checkboxIndex = {};
    var bar = el("div", "ce-filterbar");
    core.FACET_FIELDS.forEach(function (f) {
      var opts = facets[f];
      if (!opts || !opts.length) return;
      var wrap = el("div", "ce-filter");

      var btn = el("button", "ce-btn ce-filter-btn");
      btn.type = "button";
      btn.setAttribute("aria-expanded", "false");
      btn.appendChild(document.createTextNode(FACET_LABELS[f] || f));
      btn.appendChild(el("span", "ce-filter-caret", "▾"));
      var badge = el("span", "ce-filter-badge");
      badge.style.display = "none";
      btn.appendChild(badge);

      var pop = el("div", "ce-filter-pop");
      pop.style.display = "none";
      pop.addEventListener("click", function (e) { e.stopPropagation(); });

      var search = el("input", "ce-filter-search");
      search.type = "search";
      search.placeholder = "Search " + (FACET_LABELS[f] || f).toLowerCase() + "…";
      search.setAttribute("aria-label", "Search " + (FACET_LABELS[f] || f).toLowerCase());
      var list = el("div", "ce-filter-list");
      // Build the (potentially long, free-text) checkbox list lazily on first
      // open, so mounting the page doesn't materialize thousands of hidden rows.
      var listBuilt = false;
      function buildList() {
        opts.forEach(function (o) {
          var row = el("label", "ce-filter-opt");
          var cb = el("input");
          cb.type = "checkbox";
          cb.checked = (state.selected[f] || []).indexOf(o.value) !== -1;
          cb.addEventListener("change", function () { toggleValue(f, o.value, cb.checked); });
          checkboxIndex[boxKey(f, o.value)] = cb;
          row.appendChild(cb);
          row.appendChild(el("span", "ce-opt-label", o.value));
          row.appendChild(el("span", "ce-opt-count", String(o.count)));
          row._label = String(o.value).toLowerCase();
          row._value = row._label;
          list.appendChild(row);
        });
      }
      // Counts reflect the other active filters and the search, so an option
      // never promises rows it cannot deliver. Options with none are hidden.
      function refreshCounts() {
        var others = {}, live = {};
        for (var k in state.selected) if (k !== f) others[k] = state.selected[k];
        core.computeFacets(core.filterClocks(state.clocks, others, state.search))[f].forEach(function (o) {
          live[o.value.toLowerCase()] = o.count;
        });
        [].forEach.call(list.childNodes, function (row) {
          var n = live[row._value] || 0;
          row.lastChild.textContent = String(n);
          row._empty = !n && !row.firstChild.checked;
          row.style.display = row._empty ? "none" : "";
        });
      }
      search.addEventListener("input", function () {
        var q = search.value.trim().toLowerCase();
        for (var i = 0; i < list.childNodes.length; i++) {
          var row = list.childNodes[i];
          row.style.display = !row._empty && (!q || row._label.indexOf(q) !== -1) ? "" : "none";
        }
      });
      pop.appendChild(search);
      pop.appendChild(list);

      btn.addEventListener("click", function (e) {
        e.stopPropagation();
        var isOpen = pop.style.display !== "none";
        closePopover();
        if (!isOpen) {
          if (!listBuilt) { buildList(); listBuilt = true; }
          pop.style.display = "block";
          openPopover = pop;
          btn.setAttribute("aria-expanded", "true");
          // Reset the in-dropdown search: clear the box AND re-show every row
          // (setting value alone does not fire the input handler).
          search.value = "";
          refreshCounts();
          // Slide the popover left just enough to stay inside the viewport.
          var room = document.documentElement.clientWidth - 8 - wrap.getBoundingClientRect().left - pop.offsetWidth;
          pop.style.left = Math.min(0, room) + "px";
          search.focus();
        }
      });

      // Tabbing past the last option closes the popover.
      wrap.addEventListener("focusout", function (e) {
        if (openPopover === pop && e.relatedTarget && !wrap.contains(e.relatedTarget)) closePopover();
      });
      wrap.appendChild(btn);
      wrap.appendChild(pop);
      bar.appendChild(wrap);
      filterBtns.push({ field: f, btn: btn, badge: badge });
    });
    return bar;
  }

  function buildActiveChips() {
    activeChipsEl = el("div", "ce-active");
    updateActiveChips();
    return activeChipsEl;
  }
  function updateActiveChips() {
    if (!activeChipsEl) return;
    activeChipsEl.innerHTML = "";
    core.FACET_FIELDS.forEach(function (f) {
      (state.selected[f] || []).forEach(function (value) {
        var chip = el("span", "ce-active-chip");
        chip.appendChild(el("span", "ce-active-label", (FACET_LABELS[f] || f) + ": " + value));
        var x = el("button", "ce-active-x", "×");
        x.type = "button";
        x.title = "Remove filter";
        x.setAttribute("aria-label", "Remove filter " + (FACET_LABELS[f] || f) + ": " + value);
        x.addEventListener("click", function () {
          var cb = checkboxIndex[boxKey(f, value)];
          if (cb) cb.checked = false;
          toggleValue(f, value, false);
        });
        chip.appendChild(x);
        activeChipsEl.appendChild(chip);
      });
    });
    activeChipsEl.style.display = activeChipsEl.childNodes.length ? "flex" : "none";
  }

  // ---------- most-downloaded leaderboard ----------
  // Top 10 clocks by Hub downloads within each data type, one tab per data
  // type; citations break ties (download counters start at zero on new repos
  // and aggregate daily, so early on the tiebreak decides the order).
  // Clicking an entry finds that clock in the table and expands its row.
  function byDownloads(a, b) {
    return (b.downloads || 0) - (a.downloads || 0) || (b.citations || 0) - (a.citations || 0);
  }
  function buildLeaderboard() {
    var groups = {}, order = [];
    state.clocks.forEach(function (c) {
      var dt = c.data_type || "other";
      if (!groups[dt]) { groups[dt] = []; order.push(dt); }
      groups[dt].push(c);
    });
    if (!order.length) return el("span");
    order.sort(function (a, b) {
      return groups[b].length - groups[a].length || a.localeCompare(b);
    });
    if (!groups[leadType]) leadType = order[0];

    // Until live counts arrive (or if the Hub is unreachable) the ranking is by
    // citations, so the label says so.
    var hasCounts = state.clocks.some(function (c) { return c.downloads > 0; });
    var wrap = el("div", "ce-lead");
    var head = el("div", "ce-lead-head");
    head.appendChild(el("span", "ce-lead-label", hasCounts ? "Most downloaded" : "Most cited"));
    var tabs = el("div", "ce-lead-tabs");
    tabs.setAttribute("role", "group");
    tabs.setAttribute("aria-label", "Data type");
    var chips = el("div", "ce-lead-chips");
    function show(dt) {
      leadType = dt;
      [].forEach.call(tabs.childNodes, function (t) { t.setAttribute("aria-pressed", String(t._type === dt)); });
      chips.textContent = "";
      groups[dt].slice().sort(byDownloads).slice(0, 10).forEach(function (c, i) {
        var chip = el("button", "ce-lead-chip");
        chip.type = "button";
        chip.title = "Show " + c.clock_name + " in the table";
        chip.appendChild(el("span", "ce-lead-rank", String(i + 1)));
        chip.appendChild(el("span", "ce-lead-name", c.clock_name));
        var n = hasCounts ? c.downloads : c.citations;
        if (n > 0) chip.appendChild(el("span", "ce-lead-metric", cellText("downloads", n)));
        chip.addEventListener("click", function () { showClock(c.clock_name); });
        chips.appendChild(chip);
      });
    }
    order.forEach(function (dt) {
      var t = el("button", "ce-lead-tab", dt);
      t.type = "button"; t._type = dt;
      t.addEventListener("click", function () { show(dt); });
      tabs.appendChild(t);
    });
    show(leadType);
    head.appendChild(tabs);
    wrap.appendChild(head);
    wrap.appendChild(chips);
    return wrap;
  }

  // Clear everything that could hide the clock, then open and reveal its row.
  function showClock(name) {
    clearState();
    state.search = name;
    state.expanded[name] = true;
    syncControls();
    render();
    if (rowIndex[name]) rowIndex[name].scrollIntoView({ block: "center" });
  }
  function clearState() {
    state.selected = {}; state.search = ""; state.expanded = {};
    state.sortKey = "default"; state.sortDir = "asc";
  }
  // Push state into the existing controls instead of rebuilding them, which
  // would drop keyboard focus and close menus.
  function syncControls() {
    searchEl.value = state.search;
    for (var k in checkboxIndex) checkboxIndex[k].checked = false;
    core.FACET_FIELDS.forEach(function (f) {
      (state.selected[f] || []).forEach(function (v) { var cb = checkboxIndex[boxKey(f, v)]; if (cb) cb.checked = true; });
    });
    updateFilterBadges();
    updateActiveChips();
  }

  // ---------- toolbar ----------
  function buildToolbar() {
    var bar = el("div", "ce-toolbar");

    var search = searchEl = el("input", "ce-search");
    search.type = "search";
    search.setAttribute("aria-label", "Search clocks");
    search.placeholder = "Search clocks…";
    search.value = state.search;
    // Redraw once typing pauses, so a slow phone never holds up the keys.
    var typing;
    search.addEventListener("input", function () {
      state.search = search.value;
      clearTimeout(typing);
      typing = setTimeout(render, 80);
    });
    bar.appendChild(search);

    sortSelEl = el("select", "ce-sort");
    sortSelEl.setAttribute("aria-label", "Sort by");
    SORT_OPTIONS.forEach(function (o) {
      var opt = el("option", null, o.label); opt.value = o.key;
      if (o.key === state.sortKey) opt.selected = true;
      sortSelEl.appendChild(opt);
    });
    sortSelEl.addEventListener("change", function () {
      state.sortKey = sortSelEl.value;
      // Same first direction as clicking the column header: numbers high to low.
      state.sortDir = core.NUMERIC[state.sortKey] ? "desc" : "asc";
      render();
    });
    sortDirBtn = el("button", "ce-btn ce-sortdir", state.sortDir === "desc" ? "▼" : "▲");
    sortDirBtn.type = "button";
    sortDirBtn.title = "Toggle sort direction";
    sortDirBtn.setAttribute("aria-label", "Toggle sort direction");
    sortDirBtn.addEventListener("click", function () {
      state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
      render();
    });

    var dl = el("button", "ce-btn", "Download CSV");
    dl.type = "button";
    dl.addEventListener("click", function () {
      var rows = visible();
      var keys = [], seen = {};
      rows.forEach(function (c) {
        for (var k in c) {
          if (c.hasOwnProperty(k) && k !== "notebook" && !seen[k]) { seen[k] = true; keys.push(k); }
        }
      });
      var csv = core.toCSV(rows, keys);
      var blob = new Blob(["\ufeff" + csv], { type: "text/csv" });
      var a = el("a"); a.href = URL.createObjectURL(blob); a.download = "pyaging_clocks.csv";
      document.body.appendChild(a); a.click(); document.body.removeChild(a);
      URL.revokeObjectURL(a.href);
    });

    var reset = el("button", "ce-btn", "Reset");
    reset.type = "button";
    reset.addEventListener("click", function () {
      clearState(); syncControls(); render();
    });

    var count = el("span", "ce-count");
    count.id = "ce-count";
    count.setAttribute("role", "status");

    [sortSelEl, sortDirBtn, dl, reset, count].forEach(function (n) { bar.appendChild(n); });
    return bar;
  }

  // ---------- ask an AI assistant about a clock ----------
  // Icon paths: @lobehub/icons-static-svg (MIT), https://github.com/lobehub/lobe-icons
  var ASK_ICONS = {
    chatgpt: "M21.55 10.004a5.416 5.416 0 00-.478-4.501c-1.217-2.09-3.662-3.166-6.05-2.66A5.59 5.59 0 0010.831 1C8.39.995 6.224 2.546 5.473 4.838A5.553 5.553 0 001.76 7.496a5.487 5.487 0 00.691 6.5 5.416 5.416 0 00.477 4.502c1.217 2.09 3.662 3.165 6.05 2.66A5.586 5.586 0 0013.168 23c2.443.006 4.61-1.546 5.361-3.84a5.553 5.553 0 003.715-2.66 5.488 5.488 0 00-.693-6.497v.001zm-8.381 11.558a4.199 4.199 0 01-2.675-.954c.034-.018.093-.05.132-.074l4.44-2.53a.71.71 0 00.364-.623v-6.176l1.877 1.069c.02.01.033.029.036.05v5.115c-.003 2.274-1.87 4.118-4.174 4.123zM4.192 17.78a4.059 4.059 0 01-.498-2.763c.032.02.09.055.131.078l4.44 2.53c.225.13.504.13.73 0l5.42-3.088v2.138a.068.068 0 01-.027.057L9.9 19.288c-1.999 1.136-4.552.46-5.707-1.51h-.001zM3.023 8.216A4.15 4.15 0 015.198 6.41l-.002.151v5.06a.711.711 0 00.364.624l5.42 3.087-1.876 1.07a.067.067 0 01-.063.005l-4.489-2.559c-1.995-1.14-2.679-3.658-1.53-5.63h.001zm15.417 3.54l-5.42-3.088L14.896 7.6a.067.067 0 01.063-.006l4.489 2.557c1.998 1.14 2.683 3.662 1.529 5.633a4.163 4.163 0 01-2.174 1.807V12.38a.71.71 0 00-.363-.623zm1.867-2.773a6.04 6.04 0 00-.132-.078l-4.44-2.53a.731.731 0 00-.729 0l-5.42 3.088V7.325a.068.068 0 01.027-.057L14.1 4.713c2-1.137 4.555-.46 5.707 1.513.487.833.664 1.809.499 2.757h.001zm-11.741 3.81l-1.877-1.068a.065.065 0 01-.036-.051V6.559c.001-2.277 1.873-4.122 4.181-4.12.976 0 1.92.338 2.671.954-.034.018-.092.05-.131.073l-4.44 2.53a.71.71 0 00-.365.623l-.003 6.173v.002zm1.02-2.168L12 9.25l2.414 1.375v2.75L12 14.75l-2.415-1.375v-2.75z",
    claude: "M4.709 15.955l4.72-2.647.08-.23-.08-.128H9.2l-.79-.048-2.698-.073-2.339-.097-2.266-.122-.571-.121L0 11.784l.055-.352.48-.321.686.06 1.52.103 2.278.158 1.652.097 2.449.255h.389l.055-.157-.134-.098-.103-.097-2.358-1.596-2.552-1.688-1.336-.972-.724-.491-.364-.462-.158-1.008.656-.722.881.06.225.061.893.686 1.908 1.476 2.491 1.833.365.304.145-.103.019-.073-.164-.274-1.355-2.446-1.446-2.49-.644-1.032-.17-.619a2.97 2.97 0 01-.104-.729L6.283.134 6.696 0l.996.134.42.364.62 1.414 1.002 2.229 1.555 3.03.456.898.243.832.091.255h.158V9.01l.128-1.706.237-2.095.23-2.695.08-.76.376-.91.747-.492.584.28.48.685-.067.444-.286 1.851-.559 2.903-.364 1.942h.212l.243-.242.985-1.306 1.652-2.064.73-.82.85-.904.547-.431h1.033l.76 1.129-.34 1.166-1.064 1.347-.881 1.142-1.264 1.7-.79 1.36.073.11.188-.02 2.856-.606 1.543-.28 1.841-.315.833.388.091.395-.328.807-1.969.486-2.309.462-3.439.813-.042.03.049.061 1.549.146.662.036h1.622l3.02.225.79.522.474.638-.079.485-1.215.62-1.64-.389-3.829-.91-1.312-.329h-.182v.11l1.093 1.068 2.006 1.81 2.509 2.33.127.578-.322.455-.34-.049-2.205-1.657-.851-.747-1.926-1.62h-.128v.17l.444.649 2.345 3.521.122 1.08-.17.353-.608.213-.668-.122-1.374-1.925-1.415-2.167-1.143-1.943-.14.08-.674 7.254-.316.37-.729.28-.607-.461-.322-.747.322-1.476.389-1.924.315-1.53.286-1.9.17-.632-.012-.042-.14.018-1.434 1.967-2.18 2.945-1.726 1.845-.414.164-.717-.37.067-.662.401-.589 2.388-3.036 1.44-1.882.93-1.086-.006-.158h-.055L4.132 18.56l-1.13.146-.487-.456.061-.746.231-.243 1.908-1.312-.006.006z",
    gemini: "M20.616 10.835a14.147 14.147 0 01-4.45-3.001 14.111 14.111 0 01-3.678-6.452.503.503 0 00-.975 0 14.134 14.134 0 01-3.679 6.452 14.155 14.155 0 01-4.45 3.001c-.65.28-1.318.505-2.002.678a.502.502 0 000 .975c.684.172 1.35.397 2.002.677a14.147 14.147 0 014.45 3.001 14.112 14.112 0 013.679 6.453.502.502 0 00.975 0c.172-.685.397-1.351.677-2.003a14.145 14.145 0 013.001-4.45 14.113 14.113 0 016.453-3.678.503.503 0 000-.975 13.245 13.245 0 01-2.003-.678z",
  };
  function svgEl(tag, attrs) {
    var e = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (var k in attrs) e.setAttribute(k, attrs[k]);
    return e;
  }
  // Each path is defined once and referenced from every row.
  function buildIconSprite() {
    var sprite = svgEl("svg", { "class": "ce-sprite", "aria-hidden": "true", width: 0, height: 0 });
    for (var id in ASK_ICONS) {
      var symbol = svgEl("symbol", { id: "ce-icon-" + id, viewBox: "0 0 24 24" });
      symbol.appendChild(svgEl("path", { d: ASK_ICONS[id], "fill-rule": "evenodd" }));
      sprite.appendChild(symbol);
    }
    return sprite;
  }
  function askLink(link, clockName, labelled) {
    var a = el("a", "ce-ask-link is-" + link.id);
    a.href = link.url;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    var label = "Ask " + link.name + " about " + clockName;
    a.setAttribute("aria-label", label);
    a.title = link.copy ? label + " (copies the prompt to paste)" : label;
    var icon = svgEl("svg", { "class": "ce-ask-icon", "aria-hidden": "true" });
    icon.appendChild(svgEl("use", { href: "#ce-icon-" + link.id }));
    a.appendChild(icon);
    if (labelled) a.appendChild(el("span", null, link.name));
    function copyPrompt() {
      copyText(link.prompt).then(
        function () { showToast("Prompt copied. Paste it into " + link.name + "."); },
        function () { showToast("Could not copy the prompt. Copy it below and paste it into " + link.name + ".", link.prompt); }
      );
    }
    a.addEventListener("click", function (e) {
      e.stopPropagation(); // the row underneath opens on click
      if (link.copy) copyPrompt();
    });
    // A middle click opens the tab too, but fires auxclick instead of click.
    if (link.copy) a.addEventListener("auxclick", function (e) { if (e.button === 1) copyPrompt(); });
    return a;
  }
  function askLinks(c, labelled) {
    return core.askLinks(c).map(function (link) { return askLink(link, c.clock_name, labelled); });
  }
  function askRow(c) {
    var row = el("div", "ce-ask");
    row.appendChild(el("span", "ce-ask-label", "Ask AI"));
    askLinks(c, true).forEach(function (a) { row.appendChild(a); });
    return row;
  }

  function copyText(text) {
    // The clipboard API is missing on plain http pages.
    if (!navigator.clipboard) return Promise.reject(new Error("no clipboard"));
    return navigator.clipboard.writeText(text);
  }

  // A brief message at the bottom of the screen. With `manual`, it stays until
  // dismissed and holds that text, selected, for copying by hand.
  var toast = null, toastTimer;
  function hideToast() {
    if (!toast) return;
    var box = toast.box, hadFocus = box.contains(document.activeElement);
    clearTimeout(toastTimer);
    box.classList.add("is-leaving");
    setTimeout(function () { box.remove(); }, 160);
    if (hadFocus && toast.opener) toast.opener.focus({ preventScroll: true });
    toast = null;
  }
  function showToast(message, manual) {
    hideToast();
    var box = el("div", "ce-toast" + (manual ? " has-text" : ""));
    box.appendChild(el("p", null, message));
    toast = { box: box, opener: document.activeElement };
    toastRegion.appendChild(box);
    if (!manual) { toastTimer = setTimeout(expireToast, 5000); return; }
    var field = el("textarea");
    field.readOnly = true; field.rows = 6; field.value = manual;
    field.setAttribute("aria-label", "Text to copy");
    var close = el("button", "ce-btn", "Close");
    close.type = "button";
    close.addEventListener("click", hideToast);
    box.appendChild(field); box.appendChild(close);
    field.focus({ preventScroll: true });
    field.select();
  }
  // The assistant's tab opens on top of this one: a message that ran out
  // unseen gets its time again when the reader comes back.
  function expireToast() {
    if (!document.hidden) { hideToast(); return; }
    var unseen = toast;
    document.addEventListener("visibilitychange", function () {
      if (toast === unseen) toastTimer = setTimeout(expireToast, 5000);
    }, { once: true });
  }

  // ---------- detail ----------
  function buildDetailBox(c) {
    var box = el("div", "ce-detail");
    if (c.notes) box.appendChild(el("p", "ce-notes", c.notes));
    box.appendChild(usageSnippet(c));
    box.appendChild(askRow(c));
    var grid = el("dl", "ce-detail-grid simple");
    DETAIL_FIELDS.forEach(function (pair) {
      if (fmt(c[pair[0]]) === "—") return;
      var item = el("div");
      item.appendChild(el("dt", null, pair[1]));
      item.appendChild(el("dd", null, cellText(pair[0], c[pair[0]])));
      grid.appendChild(item);
    });
    box.appendChild(grid);
    var links = el("div", "ce-links");
    if (c.doi) { var a = el("a", "ce-link", "Paper (DOI)"); a.href = c.doi; a.target = "_blank"; a.rel = "noopener"; links.appendChild(a); }
    if (c.notebook) { var nb = el("a", "ce-link", "Implementation notebook"); nb.href = staticBase() + "../" + c.notebook; nb.target = "_blank"; nb.rel = "noopener"; links.appendChild(nb); }
    box.appendChild(links);
    return box;
  }
  function usageSnippet(c) {
    var code = 'pya.pred.predict_age(adata, "' + c.clock_name + '")';
    var row = el("div", "ce-usage");
    row.appendChild(el("code", null, code));
    var b = el("button", "ce-copy", "Copy");
    b.type = "button";
    b.setAttribute("aria-label", "Copy code for " + c.clock_name);
    b.addEventListener("click", function () {
      copyText(code).then(function () {
        b.textContent = "Copied"; b.classList.add("is-done");
        setTimeout(function () { b.textContent = "Copy"; b.classList.remove("is-done"); }, 1600);
      }, function () { showToast("Could not copy. Copy the code below by hand.", code); });
    });
    row.appendChild(b);
    return row;
  }
  function detailRow(c, colspan, open) {
    var tr = el("tr", "ce-detail-row" + (open ? " is-open" : ""));
    var td = el("td", "ce-detail-cell");
    td.colSpan = colspan;
    var wrap = el("div", "ce-detail-wrap");
    wrap.appendChild(buildDetailBox(c));
    td.appendChild(wrap); tr.appendChild(td);
    return tr;
  }

  // ---------- table ----------
  function buildRow(c, shown) {
    var tr = el("tr", "ce-row");
    var exp = el("td", "ce-expander");
    var caret = el("button", "ce-caret");
    caret.type = "button";
    caret.setAttribute("aria-label", "Details for " + c.clock_name);
    caret.setAttribute("aria-expanded", String(!!state.expanded[c.clock_name]));
    exp.appendChild(caret);
    tr.appendChild(exp);
    shown.forEach(function (col) {
      var td = el("td", columnClass(col));
      if (col.action) {
        askLinks(c, false).forEach(function (a) { td.appendChild(a); });
      } else if (col.key === "approved_by_author") {
        td.appendChild(approvalBadge(c[col.key]));
      } else {
        var text = cellText(col.key, c[col.key]);
        td.appendChild(document.createTextNode(text));
        if (col.cls === "ce-col-long" || col.cls === "ce-col-short") td.title = text;
      }
      tr.appendChild(td);
    });
    // Open and close in place. Rebuilding the table here sent the scroll box
    // back to the top and left the opened details out of view.
    tr.addEventListener("click", function (e) {
      // A double-click or a drag selects text; it should not toggle the row.
      var picked = window.getSelection();
      if (!caret.contains(e.target) && (e.detail > 1 || (String(picked) && picked.containsNode(tr, true)))) return;
      var open = !state.expanded[c.clock_name], next = tr.nextSibling;
      if (open) state.expanded[c.clock_name] = true; else delete state.expanded[c.clock_name];
      caret.setAttribute("aria-expanded", String(open));
      var details = next && next.classList.contains("ce-detail-row") ? next : null;
      if (open) {
        if (!details) { details = detailRow(c, shown.length + 1, false); tr.after(details); void details.offsetHeight; }
        details.classList.add("is-open");
      } else if (details) {
        details.classList.remove("is-open");
        var wrap = details.querySelector(".ce-detail-wrap");
        if (!parseFloat(getComputedStyle(wrap).transitionDuration)) details.remove();
        else wrap.addEventListener("transitionend", function (ev) {
          if (ev.target === wrap && ev.propertyName === "grid-template-rows" && !details.classList.contains("is-open")) details.remove();
        });
      }
      syncUrl();
    });
    return tr;
  }
  function buildTable(rows) {
    var scroller = el("div", "ce-scroll");
    var table = el("table", "ce-table");
    var shown = cols();
    var thead = el("thead"), htr = el("tr");
    htr.appendChild(el("th", "ce-expander-col", ""));
    shown.forEach(function (col) {
      var th = el("th", columnClass(col));
      if (col.action) { th.textContent = col.label; htr.appendChild(th); return; }
      var sortBtn = el("button", "ce-th", col.label);
      sortBtn.type = "button";
      sortBtn.dataset.key = col.key;
      th.appendChild(sortBtn);
      if (state.sortKey === col.key) {
        th.classList.add(state.sortDir === "desc" ? "sort-desc" : "sort-asc");
        th.setAttribute("aria-sort", state.sortDir === "desc" ? "descending" : "ascending");
      }
      sortBtn.addEventListener("click", function () {
        if (state.sortKey === col.key) state.sortDir = state.sortDir === "desc" ? "asc" : "desc";
        else { state.sortKey = col.key; state.sortDir = col.num ? "desc" : "asc"; }
        render();
        var again = body.querySelector('.ce-th[data-key="' + col.key + '"]');
        if (again) again.focus({ preventScroll: true });
      });
      htr.appendChild(th);
    });
    thead.appendChild(htr); table.appendChild(thead);

    var tbody = el("tbody");
    var span = shown.length + 1;
    rowIndex = {};
    rows.forEach(function (c) {
      tbody.appendChild(rowIndex[c.clock_name] = buildRow(c, shown));
      if (state.expanded[c.clock_name]) tbody.appendChild(detailRow(c, span, true));
    });
    if (!rows.length) tbody.appendChild(emptyRow(span));
    table.appendChild(tbody); scroller.appendChild(table);
    return scroller;
  }

  function emptyRow(span) {
    var tr = el("tr"), td = el("td", "ce-empty"), box = el("div", "ce-empty-box");
    td.colSpan = span;
    box.appendChild(el("strong", null, "No clocks match"));
    box.appendChild(el("span", null, "Try fewer words or remove a filter."));
    var b = el("button", "ce-btn", "Clear search and filters");
    b.type = "button";
    b.addEventListener("click", function () { clearState(); syncControls(); render(); searchEl.focus(); });
    box.appendChild(b); td.appendChild(box); tr.appendChild(td);
    return tr;
  }

  // ---------- shareable URL ----------
  // ?q=blood&data_type=proteomics&sort=citations.desc&clock=altumage
  var urlTimer;
  function syncUrl() {
    clearTimeout(urlTimer);
    urlTimer = setTimeout(function () {
      var p = new URLSearchParams();
      if (state.search.trim()) p.set("q", state.search.trim());
      core.FACET_FIELDS.forEach(function (f) { (state.selected[f] || []).forEach(function (v) { p.append(f, v); }); });
      if (state.sortKey !== "default") p.set("sort", state.sortKey + "." + state.sortDir);
      Object.keys(state.expanded).forEach(function (n) { p.append("clock", n); });
      var q = p.toString();
      history.replaceState(history.state, "", location.pathname + (q ? "?" + q : "") + location.hash);
    }, 250);
  }
  function readUrl() {
    var p = new URLSearchParams(location.search), sort = (p.get("sort") || "").split(".");
    state.search = p.get("q") || "";
    core.FACET_FIELDS.forEach(function (f) { if (p.getAll(f).length) state.selected[f] = p.getAll(f); });
    if (SORT_OPTIONS.some(function (o) { return o.key === sort[0]; })) {
      state.sortKey = sort[0]; state.sortDir = sort[1] === "desc" ? "desc" : "asc";
    }
    var linked = p.getAll("clock").map(function (n) { return n.toLowerCase(); }).filter(function (n) {
      return state.clocks.some(function (c) { return c.clock_name === n; });
    });
    linked.forEach(function (n) { state.expanded[n] = true; });
    return linked[0];
  }

  // ---------- render ----------
  function render() {
    syncUrl();
    var rows = visible();
    var countEl = document.getElementById("ce-count");
    if (countEl) countEl.textContent = rows.length + " / " + state.clocks.length + " clocks";
    if (sortDirBtn) sortDirBtn.textContent = state.sortDir === "desc" ? "▼" : "▲";
    if (sortDirBtn) {
      sortDirBtn.disabled = state.sortKey === "default";
      sortDirBtn.title = state.sortKey === "default" ? "Default order is verified first, then name" : "Toggle sort direction";
      sortDirBtn.setAttribute("aria-label", sortDirBtn.title);
    }
    if (sortSelEl) {
      var hasKey = false;
      SORT_OPTIONS.forEach(function (o) { if (o.key === state.sortKey) hasKey = true; });
      if (hasKey) sortSelEl.value = state.sortKey;
    }
    var old = body.firstChild, left = old ? old.scrollLeft : 0;
    body.innerHTML = "";
    var scroller = body.appendChild(buildTable(rows));
    scroller.scrollLeft = left;
    function edge() {
      body.classList.toggle("has-more", scroller.scrollLeft + scroller.clientWidth < scroller.scrollWidth - 2);
      body.classList.toggle("is-scrolled", scroller.scrollLeft > 2);
    }
    scroller.addEventListener("scroll", edge, { passive: true });
    edge();
  }

  function buildAll() {
    mount.innerHTML = "";
    // The Catalogue page uses the full content width once its sidebars are gone;
    // Task 3's CSS keys off this body class (scoped to where the app mounts).
    document.body.classList.add("ce-fullwidth");
    document.documentElement.classList.remove("ce-loading");
    var layout = el("div", "ce-root");
    layout.appendChild(buildIconSprite());
    // Group the search/sort/view controls, the filter bar, and the active-filter
    // chips into one block above the bounded, self-scrolling table (.ce-scroll),
    // so they stay reachable while the rows scroll inside their box.
    var controls = el("div", "ce-controls");
    leadEl = controls.appendChild(buildLeaderboard());
    controls.appendChild(buildToolbar());
    controls.appendChild(buildFilterBar());
    controls.appendChild(buildActiveChips());
    updateFilterBadges();
    layout.appendChild(controls);
    var main = el("div", "ce-main");
    body = el("div", "ce-body");
    main.appendChild(body);
    layout.appendChild(main);
    toastRegion = layout.appendChild(el("div", "ce-toast-region"));
    toastRegion.setAttribute("role", "status");
    mount.appendChild(layout);
    // Hide the static no-JS/SEO fallback (intro note + full csv-table) now that
    // the live app has mounted. Done in JS so it works even without CSS :has().
    var sib = mount.nextElementSibling;
    while (sib) { sib.style.display = "none"; sib = sib.nextElementSibling; }
    render();
  }

  // Per-clock download counts come live from the Hub API: each clock has its
  // own model repo under the pyaging org, so its repo download counter IS the
  // per-clock metric. Fetched client-side, merged in when it arrives; the
  // catalogue works unchanged if the request fails (cells show an em dash).
  function fetchDownloads() {
    var counts = {};
    function page(url) {
      return fetch(url).then(function (r) {
        if (!r.ok) throw new Error("HF API " + r.status);
        var link = r.headers.get("Link");
        return r.json().then(function (models) {
          models.forEach(function (m) {
            var name = String(m.id || "").split("/")[1];
            var n = m.downloadsAllTime != null ? m.downloadsAllTime : m.downloads;
            if (name && n != null) counts[name] = n;
          });
          var next = link && /<([^>]+)>;\s*rel="next"/.exec(link);
          return next ? page(next[1]) : counts;
        });
      });
    }
    return page("https://huggingface.co/api/models?author=pyaging&expand[]=downloadsAllTime&limit=1000");
  }

  // Fill in the counts without rebuilding: people may already be typing,
  // scrolling or reading by the time the Hub answers.
  function showDownloads() {
    var fresh = buildLeaderboard();
    if (!leadEl.contains(document.activeElement)) { leadEl.replaceWith(fresh); leadEl = fresh; }
    if (state.sortKey === "downloads") { render(); return; }
    var col = cols().map(function (c) { return c.key; }).indexOf("downloads") + 1;
    state.clocks.forEach(function (c) {
      var tr = rowIndex[c.clock_name];
      if (!tr) return;
      tr.children[col].textContent = cellText("downloads", c.downloads);
      var open = tr.nextSibling && tr.nextSibling.querySelector(".ce-detail");
      if (open && !open.contains(document.activeElement)) open.replaceWith(buildDetailBox(c));
    });
  }

  function init() {
    mount = document.getElementById("clock-explorer");
    if (!mount || !core) return;
    document.addEventListener("click", function () { closePopover(); });
    document.addEventListener("keydown", function (e) { if (e.key === "Escape") { closePopover(true); hideToast(); } });
    fetch(staticBase() + "clocks.json")
      .then(function (r) { return r.json(); })
      .then(function (data) {
        state.clocks = data;
        var linked = readUrl();
        buildAll();
        if (rowIndex[linked]) rowIndex[linked].scrollIntoView({ block: "center" });
        fetchDownloads()
          .then(function (counts) {
            state.clocks.forEach(function (c) {
              var n = counts[String(c.clock_name || "").toLowerCase()];
              if (n != null) c.downloads = n;
            });
            showDownloads();
          })
          .catch(function () { /* counts stay blank; the catalogue is fully usable without them */ });
      })
      .catch(function (e) {
        document.documentElement.classList.remove("ce-loading");
        mount.appendChild(el("p", "ce-error", "Could not load clock data. See the table below or the GitHub repository. (" + e + ")"));
      });
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
