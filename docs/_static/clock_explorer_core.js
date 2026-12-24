/* Pure, framework-free logic for the Clock Explorer. Browser + Node. */
(function (root) {
  "use strict";

  var FACET_FIELDS = ["data_type", "species", "platform", "model_type", "unit", "tissue", "last_author", "journal", "predicts", "training_target", "population", "approved_by_author"];
  var NUMERIC = { n_features: true, year: true, citations: true, downloads: true };
  // Search scans every metadata value on a clock except these keys (notebook is
  // an internal link path, not user-facing text worth matching on).
  var SEARCH_EXCLUDE = { notebook: true };

  // Everyday species words, so "mouse blood" finds Mus musculus clocks.
  var ALIASES = { "homo sapiens": "human", "mus musculus": "mouse", "caenorhabditis elegans": "worm nematode" };

  function valuesOf(value) {
    if (value === null || value === undefined || value === "") return [];
    return Array.isArray(value) ? value : [value];
  }

  function formatValue(value, delimiter) {
    return valuesOf(value).map(String).join(delimiter === undefined ? "; " : delimiter);
  }

  function computeFacets(clocks) {
    var facets = {};
    FACET_FIELDS.forEach(function (f) {
      // Group case-insensitively so "Chronological age" and "chronological age"
      // collapse into one option; display the first-seen casing.
      var counts = Object.create(null), display = Object.create(null);
      clocks.forEach(function (c) {
        var seen = Object.create(null);
        valuesOf(c[f]).forEach(function (v) {
          if (v === null || v === undefined || v === "") return;
          var key = String(v).toLowerCase();
          if (seen[key]) return;
          seen[key] = true;
          if (!Object.prototype.hasOwnProperty.call(counts, key)) { counts[key] = 0; display[key] = String(v); }
          counts[key] += 1;
        });
      });
      facets[f] = Object.keys(counts)
        .sort(function (a, b) { return a.localeCompare(b); })
        .map(function (key) { return { value: display[key], count: counts[key] }; });
    });
    return facets;
  }

  function filterClocks(clocks, selected, search) {
    // Every word must match somewhere, in any order and in any field.
    var words = (search || "").trim().toLowerCase().split(/\s+/).filter(Boolean);
    return clocks.filter(function (c) {
      for (var f in selected) {
        if (!Object.prototype.hasOwnProperty.call(selected, f)) continue;
        var vals = selected[f] || [];
        if (vals.length) {
          var clockValues = valuesOf(c[f]).map(function (v) { return String(v).toLowerCase(); });
          var hit = false;
          for (var vi = 0; vi < vals.length; vi++) {
            if (clockValues.indexOf(String(vals[vi]).toLowerCase()) !== -1) { hit = true; break; }
          }
          if (!hit) return false;
        }
      }
      if (words.length) {
        var hay = "";
        for (var k in c) {
          if (!Object.prototype.hasOwnProperty.call(c, k) || SEARCH_EXCLUDE[k]) continue;
          valuesOf(c[k]).forEach(function (val) {
            hay += String(val).toLowerCase() + " ";
          });
        }
        for (var species in ALIASES) if (hay.indexOf(species) !== -1) hay += ALIASES[species] + " ";
        for (var w = 0; w < words.length; w++) if (hay.indexOf(words[w]) === -1) return false;
      }
      return true;
    });
  }

  function sortClocks(clocks, key, dir) {
    var mult = dir === "desc" ? -1 : 1;
    return clocks.slice().sort(function (a, b) {
      var av = a[key], bv = b[key];
      if (NUMERIC[key]) {
        av = av == null || av === "" ? -Infinity : Number(av);
        bv = bv == null || bv === "" ? -Infinity : Number(bv);
        return (av < bv ? -1 : av > bv ? 1 : 0) * mult;
      }
      av = formatValue(av).toLowerCase();
      bv = formatValue(bv).toLowerCase();
      return av.localeCompare(bv) * mult;
    });
  }

  // How well a clock's own name matches the query: exact, prefix, inside, elsewhere.
  function nameRank(clock, search) {
    var q = (search || "").trim().toLowerCase().replace(/\s+/g, "");
    var i = q ? String(clock.clock_name || "").toLowerCase().indexOf(q) : -1;
    if (i === -1) return 3;
    return i > 0 ? 2 : String(clock.clock_name).length === q.length ? 0 : 1;
  }

  function defaultOrder(clocks, search) {
    return clocks.slice().sort(function (a, b) {
      var byName = nameRank(a, search) - nameRank(b, search);
      if (byName) return byName;
      var aVerified = String(a.approved_by_author || "").toLowerCase() === "by authors" ? 0 : 1;
      var bVerified = String(b.approved_by_author || "").toLowerCase() === "by authors" ? 0 : 1;
      if (aVerified !== bVerified) return aVerified - bVerified;
      return String(a.clock_name || "").toLowerCase().localeCompare(String(b.clock_name || "").toLowerCase());
    });
  }

  function toCSV(clocks, columns) {
    function esc(v) {
      if (v == null) return "";
      v = formatValue(v, " | ");
      return /[",\r\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v;
    }
    var lines = [columns.map(esc).join(",")];
    clocks.forEach(function (c) {
      lines.push(columns.map(function (col) { return esc(c[col]); }).join(","));
    });
    return lines.join("\n");
  }

  // ---------- "Ask AI" links ----------
  // A short question about one clock, built only from its catalogue entry.
  function askPrompt(clock) {
    var known = [clock.data_type, clock.year, clock.doi].map(function (v) { return formatValue(v); }).filter(Boolean);
    return 'Concisely describe the "' + clock.clock_name + '" aging clock or biomarker' +
      (known.length ? " (" + known.join(", ") + ")" : "") +
      ": what it predicts, its training data, how it works and its main limitations. Compare it with relevant alternative clocks and explain when to use each." +
      " Say so if you are unsure of anything.";
  }

  // ChatGPT and Claude take the question in the URL. Gemini has no reliable
  // way to do that, so its question is copied for the reader to paste.
  function askLinks(clock) {
    var prompt = askPrompt(clock), q = encodeURIComponent(prompt);
    return [
      { id: "chatgpt", name: "ChatGPT", url: "https://chatgpt.com/?q=" + q, prompt: prompt, copy: false },
      { id: "claude", name: "Claude", url: "https://claude.ai/new?q=" + q, prompt: prompt, copy: false },
      { id: "gemini", name: "Gemini", url: "https://gemini.google.com/app", prompt: prompt, copy: true },
    ];
  }

  var api = {
    FACET_FIELDS: FACET_FIELDS, NUMERIC: NUMERIC,
    valuesOf: valuesOf, formatValue: formatValue,
    computeFacets: computeFacets, filterClocks: filterClocks,
    sortClocks: sortClocks, defaultOrder: defaultOrder, toCSV: toCSV,
    askPrompt: askPrompt, askLinks: askLinks,
  };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  root.ClockExplorerCore = api;
})(typeof window !== "undefined" ? window : this);
