/* Model browser for the sherpa-onnx TTS registry.
 *
 * A static page with no build step and no dependencies. It fetches
 * ./models.json — the registry committed at the same revision as this
 * page (the Pages workflow copies it next to index.html) — and does the
 * search, filtering and routing in the browser.
 *
 * Routes use the hash so they work from a project sub-path with no
 * server-side rewrite rules:
 *   #/                model list
 *   #/model/<id>      one model; previous ids from `aliases` resolve too
 *
 * Models tagged `floravox` are under testing and hidden from the default
 * listing (see HIDDEN_TAG below); ?floravox=1 includes them.
 *
 * Registry strings are only ever inserted with textContent / createTextNode,
 * never as markup, and only http(s) URLs become links.
 */
(() => {
  "use strict";

  const REPO = "https://github.com/AACTools/sherpa-onnx-tts-models";

  // Models tagged `floravox` are still in testing. The site leaves them out
  // of every listing, facet and count unless the visitor opts in with
  // ?floravox=1; direct links to them still open. models.json is untouched.
  const HIDDEN_TAG = "floravox";

  const isHidden = (e) =>
    String(e.engines || "").split(",").includes(HIDDEN_TAG) || (e.tags || []).includes(HIDDEN_TAG);

  const state = {
    models: [],
    pool: [], // models currently eligible for listing (see HIDDEN_TAG)
    showHidden: false,
    byId: new Map(),
    byAlias: new Map(),
    q: "",
    lang: "",
    family: "",
    license: "",
    sort: "language",
    page: 1,
    pageSize: 50,
    view: "list",
    returnId: null, // model whose link gets focus when coming back from the detail view
  };

  const el = {};

  /* ------------------------------------------------------------------ */
  /* Small helpers                                                      */
  /* ------------------------------------------------------------------ */

  const $ = (id) => document.getElementById(id);

  /** Case-, accent- and width-insensitive form for searching and grouping. */
  const fold = (s) => String(s ?? "").normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();

  const cmpText = (a, b) =>
    String(a).localeCompare(String(b), undefined, { sensitivity: "base", numeric: true });

  const fmtInt = (n) => Number(n).toLocaleString("en-GB");

  function fmtSize(mb) {
    if (typeof mb !== "number" || !(mb > 0)) return null;
    if (mb >= 1024) return `${(mb / 1024).toFixed(2)} GiB`;
    if (mb >= 100) return `${Math.round(mb)} MiB`;
    return `${mb.toFixed(1)} MiB`;
  }

  function fmtRate(hz) {
    if (!hz) return null;
    const khz = hz / 1000;
    return `${khz % 1 === 0 ? khz : khz.toFixed(2)} kHz`;
  }

  /** Only http(s) URLs from the registry become clickable. */
  function safeUrl(url) {
    try {
      const u = new URL(url);
      return u.protocol === "http:" || u.protocol === "https:" ? u.href : null;
    } catch {
      return null;
    }
  }

  function extLink(url, label) {
    const href = safeUrl(url);
    return href ? h("a", { href }, label ?? url) : h("span", null, label ?? String(url ?? ""));
  }

  function hostOf(url) {
    const href = safeUrl(url);
    return href ? new URL(href).hostname : "";
  }

  /** element factory: h("a", { href, class: "x" }, "text", childNode, …) */
  function h(tag, attrs, ...children) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs || {})) {
      if (v == null || v === false) continue;
      if (k === "value") node.value = v;
      else if (k === "disabled") node.disabled = Boolean(v);
      else if (k.startsWith("on") && typeof v === "function") node[k] = v;
      else node.setAttribute(k, v === true ? "" : v);
    }
    return append(node, children);
  }

  function append(node, ...children) {
    for (const c of children.flat(Infinity)) {
      if (c == null || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }

  const badge = (label, kind) => h("span", { class: kind ? `badge badge--${kind}` : "badge" }, label);

  const licenseBadge = (e) =>
    e.license === "unknown"
      ? badge("license unknown", "warn")
      : badge(e.license || "license not recorded", e.license ? null : "warn");

  const SORTS = {
    language: (a, b) => cmpText(a._sortLang, b._sortLang) || cmpText(a.id, b.id),
    id: (a, b) => cmpText(a.id, b.id),
    size: (a, b) => (a._size ?? Infinity) - (b._size ?? Infinity) || cmpText(a.id, b.id),
    family: (a, b) => cmpText(a.model_type, b.model_type) || cmpText(a.id, b.id),
  };

  /* ------------------------------------------------------------------ */
  /* Registry indexing                                                  */
  /* ------------------------------------------------------------------ */

  const languageKey = (l) => fold(l.language_name || l.lang_code || "unknown");

  function prepare(entry) {
    const langs = Array.isArray(entry.language) ? entry.language : [];
    entry._langKeys = [...new Set(langs.map(languageKey))];
    entry._search = fold(
      [
        entry.id,
        entry.name,
        entry.description,
        entry.developer,
        entry.model_type,
        entry.quality,
        entry.quantization,
        entry.license,
        entry.engines,
        ...(entry.aliases || []),
        ...(entry.tags || []),
        ...langs.flatMap((l) => [l.lang_code, l.language_name, l.country]),
        ...Object.keys(entry.voice_names || {}),
        ...Object.values(entry.voice_names || {}),
      ]
        .filter(Boolean)
        .join(" "),
    );
    // filesize_mb is 0.0 where the size was never measured — treat that as unknown.
    entry._size = typeof entry.filesize_mb === "number" && entry.filesize_mb > 0 ? entry.filesize_mb : null;
    // "~" sorts after the letters, so models without a language name land last.
    entry._sortLang = fold(langs[0] && langs[0].language_name) || "~";
    return entry;
  }

  function index(models) {
    state.models = Object.values(models).map(prepare);
    state.byId.clear();
    state.byAlias.clear();
    for (const e of state.models) {
      state.byId.set(e.id, e);
      for (const alias of e.aliases || []) state.byAlias.set(alias, e.id);
    }
  }

  function refreshPool() {
    state.pool = state.showHidden ? state.models : state.models.filter((e) => !isHidden(e));
  }

  /** Language facet: one group per language name, so ISO 639-1 / 639-3 and
   *  region-qualified codes for the same language (`en`, `eng`, `en-GB`)
   *  share an option. */
  function languageFacet() {
    const groups = new Map();
    for (const e of state.pool) {
      const seen = new Set();
      for (const l of e.language || []) {
        const key = languageKey(l);
        if (seen.has(key)) continue;
        seen.add(key);
        let g = groups.get(key);
        if (!g) groups.set(key, (g = { label: l.language_name || l.lang_code || "Unknown", count: 0 }));
        g.count += 1;
      }
    }
    return [...groups].sort((a, b) => cmpText(a[1].label, b[1].label) || cmpText(a[0], b[0]));
  }

  function valueFacet(field) {
    const counts = new Map();
    for (const e of state.pool) {
      const v = e[field];
      if (!v) continue;
      counts.set(v, (counts.get(v) || 0) + 1);
    }
    return [...counts].sort((a, b) => cmpText(a[0], b[0]));
  }

  function fillSelect(select, items, allLabel) {
    const options = [h("option", { value: "" }, allLabel)];
    for (const [value, label, count] of items) {
      options.push(h("option", { value }, count == null ? label : `${label} (${fmtInt(count)})`));
    }
    select.replaceChildren(...options);
  }

  function fillFacets() {
    fillSelect(el.lang, languageFacet().map(([key, g]) => [key, g.label, g.count]), "All languages");
    fillSelect(el.family, valueFacet("model_type").map(([v, n]) => [v, v, n]), "All families");
    fillSelect(el.license, valueFacet("license").map(([v, n]) => [v, v, n]), "All licenses");
  }

  /* ------------------------------------------------------------------ */
  /* Filter, sort, paginate                                             */
  /* ------------------------------------------------------------------ */

  function visible() {
    const tokens = fold(state.q).split(/\s+/).filter(Boolean);
    const out = [];
    for (const e of state.pool) {
      if (state.family && e.model_type !== state.family) continue;
      if (state.license && e.license !== state.license) continue;
      if (state.lang && !e._langKeys.includes(state.lang)) continue;
      if (tokens.length && !tokens.every((t) => e._search.includes(t))) continue;
      out.push(e);
    }
    return SORTS[state.sort] ? out.sort(SORTS[state.sort]) : out;
  }

  function filtersActive() {
    return Boolean(state.q || state.lang || state.family || state.license);
  }

  /* ------------------------------------------------------------------ */
  /* Links                                                              */
  /* ------------------------------------------------------------------ */

  const modelHash = (e) => `#/model/${encodeURIComponent(e.id)}`;

  const modelUrl = (e) => `${location.origin}${location.pathname}${modelHash(e)}`;

  function pathLastSegment(url) {
    let last = "";
    try {
      last = new URL(url).pathname.split("/").pop() || "";
    } catch {
      last = String(url).split("/").pop() || "";
    }
    try {
      return decodeURIComponent(last);
    } catch {
      return last;
    }
  }

  /** Where the entry's artifact lives. `url` is either a file (archive,
   *  single .onnx / .gguf) or a pointer to an upstream directory (the HF
   *  `resolve/<rev>/<path>` MMS urls return 404 when opened directly). */
  function artifact(e) {
    const url = e.url || "";
    if (pathLastSegment(url).includes(".")) return { kind: "file", url };
    let view = url;
    try {
      const u = new URL(url);
      if (u.hostname === "huggingface.co" && u.pathname.includes("/resolve/")) {
        u.pathname = u.pathname.replace("/resolve/", "/tree/");
        view = u.href;
      }
    } catch {
      /* not a parseable URL — hand it to extLink, which renders plain text */
    }
    return { kind: "directory", url: view };
  }

  /* ------------------------------------------------------------------ */
  /* List view                                                          */
  /* ------------------------------------------------------------------ */

  function badgesFor(e, { full = false } = {}) {
    const out = [];
    if (full) out.push(badge(e.model_type));
    if (full || e.quantization !== "fp32") out.push(badge(e.quantization || "fp32"));
    if (e.deprecated) out.push(badge("deprecated", "dep"));
    out.push(licenseBadge(e));
    if (!e.sha256) out.push(badge("no checksum", "warn"));
    return out;
  }

  function rowFor(e) {
    const langs = e.language || [];
    const langText = langs.length
      ? `${langs[0].language_name || langs[0].lang_code}${langs.length > 1 ? ` +${langs.length - 1} more` : ""}`
      : null;
    // MMS rows have the same model_type and developer — don't repeat it.
    const meta = [
      e.model_type,
      e.developer,
      langText,
      e.quality && e.quality !== "unknown" ? e.quality : null,
      fmtRate(e.sample_rate),
      fmtSize(e._size),
    ].filter((m, i, arr) => m && m !== arr[i - 1]);
    return h(
      "li",
      { class: "model" },
      h(
        "article",
        null,
        h("h3", null, h("a", { href: modelHash(e) }, e.id), badgesFor(e)),
        e.description ? h("p", { class: "model__desc" }, e.description) : null,
        h("p", { class: "model__meta" }, meta.map((m) => h("span", null, m))),
      ),
    );
  }

  function renderList() {
    const rows = visible();
    const total = rows.length;
    const pages = Math.max(1, Math.ceil(total / state.pageSize));
    state.page = Math.min(Math.max(1, state.page), pages);
    const start = (state.page - 1) * state.pageSize;
    const slice = rows.slice(start, start + state.pageSize);

    if (slice.length) {
      el.results.replaceChildren(...slice.map(rowFor));
    } else {
      el.results.replaceChildren(
        h("li", { class: "empty" }, "No models match these filters. ", clearButton()),
      );
    }

    const all = state.pool.length;
    el.count.textContent = filtersActive()
      ? `${fmtInt(total)} of ${fmtInt(all)} ${all === 1 ? "model" : "models"}`
      : `${fmtInt(total)} ${total === 1 ? "model" : "models"}`;

    el.reset.hidden = !filtersActive();
    el.pager.hidden = pages <= 1;
    el.prev.disabled = state.page <= 1;
    el.next.disabled = state.page >= pages;
    el.pageInfo.textContent = `Showing ${fmtInt(start + 1)}–${fmtInt(start + slice.length)} · page ${state.page} of ${pages}`;
    document.title = "Model browser · sherpa-onnx TTS models";
  }

  function clearButton() {
    return h("button", { type: "button", onclick: resetFilters }, "Clear filters");
  }

  function resetFilters() {
    state.q = state.lang = state.family = state.license = "";
    state.page = 1;
    el.q.value = "";
    el.lang.value = el.family.value = el.license.value = "";
    renderList();
  }

  /* ------------------------------------------------------------------ */
  /* Detail view                                                        */
  /* ------------------------------------------------------------------ */

  const fact = (term, ...value) => h("div", null, h("dt", null, term), h("dd", null, ...value));

  function copyButton(label, getValue, message) {
    return h("button", { type: "button", onclick: () => copyText(getValue(), message) }, label);
  }

  function shaBlock(sha, what) {
    return [
      h("div", { class: "hash" }, h("code", null, sha), copyButton("Copy", () => sha, "SHA-256 copied")),
      h("p", { class: "file__note" }, `SHA-256 of ${what}.`),
    ];
  }

  const noChecksumNote = () =>
    h("p", { class: "note" }, "No checksum is recorded for this entry, so a download cannot be verified against the registry.");

  function fileRow(name, url, { size = null, sha = null, what = null, extra = [] } = {}) {
    return h(
      "div",
      { class: "file" },
      h("div", { class: "file__head" }, extLink(url, name), size ? badge(size) : null, extra),
      h("p", { class: "file__note" }, [hostOf(url) ? `hosted by ${hostOf(url)}` : null].filter(Boolean).join(", ")),
      sha ? shaBlock(sha, what) : null,
    );
  }

  function filesSection(e) {
    const out = [h("h3", null, "Get the model")];
    const art = artifact(e);
    const size = fmtSize(e._size);

    if (art.kind === "file") {
      const fileName = pathLastSegment(art.url);
      out.push(
        fileRow(e.compression ? `Download archive (${fileName})` : `Download file (${fileName})`, art.url, {
          size,
          sha: e.sha256 || null,
          what: e.compression ? "the archive" : "the file",
          extra: [licenseBadge(e)],
        }),
      );
      if (!e.sha256) out.push(noChecksumNote());
    } else {
      out.push(
        h(
          "div",
          { class: "file" },
          h(
            "div",
            { class: "file__head" },
            extLink(art.url, "View upstream files"),
            licenseBadge(e),
            size ? badge(size) : null,
          ),
          h(
            "p",
            { class: "file__note" },
            `This entry points at an upstream directory on ${hostOf(art.url)} rather than a single archive.`,
          ),
        ),
      );
      out.push(e.sha256 ? h("div", { class: "file" }, shaBlock(e.sha256, "model.onnx inside the directory")) : noChecksumNote());
    }

    if (e.extra_files && e.extra_files.length) {
      const base = String(e.url || "").replace(/[^/]*$/, "");
      out.push(h("h4", { class: "detail__subhead" }, "Companion files"));
      for (const f of e.extra_files) {
        out.push(
          fileRow(f.name, f.url || `${base}${f.name}`, {
            size: fmtSize(f.size_mb),
            sha: f.sha256 || null,
            what: "the file",
          }),
        );
      }
    }
    return out;
  }

  function licenseSection(e) {
    const out = [h("h3", null, "License and source")];
    const licenseLine = h("p", null, h("strong", null, "Reported license: "), e.license || "not recorded");
    if (e.license_url) append(licenseLine, " — ", extLink(e.license_url, "license text"));
    out.push(licenseLine);

    if (!e.license || e.license === "unknown") {
      out.push(
        h("p", { class: "note" }, "The license is unknown. Treat the model as all rights reserved until you have checked the terms with the publisher."),
      );
    }
    if (e.source_url) {
      out.push(h("p", null, h("strong", null, "Model card / upstream page: "), extLink(e.source_url)));
    }
    if (e.espeak_data) {
      out.push(
        h(
          "p",
          { class: "note" },
          `The archive also ships espeak-ng phoneme data at ${e.espeak_data}/. espeak-ng is GPL-3.0-or-later and is not covered by the model's license. `,
          extLink(`${REPO}/blob/main/README.md#archive-contents-vs-license`, "Archive contents vs. license"),
        ),
      );
    }
    if (e.deprecated) {
      out.push(
        h("p", { class: "note note--dep" }, h("strong", null, "Deprecated. "), e.deprecation_note || "This model is no longer recommended."),
      );
    }
    return out;
  }

  function factsSection(e) {
    const langs = e.language || [];
    const languageItem = (l) => {
      const bits = [l.lang_code, l.country].filter(Boolean);
      return h("li", null, l.language_name || l.lang_code, bits.length ? ` (${bits.join(", ")})` : null);
    };
    // Multilingual models list dozens of languages — keep the first few inline.
    const languageList = h("ul", null, langs.slice(0, 6).map(languageItem));
    if (langs.length > 6) {
      languageList.append(
        h("li", null, h("details", null, h("summary", null, `${langs.length - 6} more languages`), h("ul", null, langs.slice(6).map(languageItem)))),
      );
    }
    const out = [
      h("h3", null, "Details"),
      h(
        "dl",
        { class: "facts" },
        fact("Model family", e.model_type),
        fact("Developer", e.developer || "not recorded"),
        e.engines ? fact("Engines", e.engines) : null,
        fact("Languages", languageList),
        e.quality && e.quality !== "unknown" ? fact("Quality tag", e.quality) : null,
        fact("Quantization", e.quantization || "not recorded"),
        e.sample_rate ? fact("Sample rate", fmtRate(e.sample_rate)) : null,
        e.num_speakers != null ? fact("Speakers", fmtInt(e.num_speakers)) : null,
        fact("Archive size", fmtSize(e._size) || "not recorded"),
        e.min_sherpa_onnx_version ? fact("Min. sherpa-onnx version", e.min_sherpa_onnx_version) : null,
        e.aliases && e.aliases.length ? fact("Former ids", e.aliases.join(", ")) : null,
      ),
    ];

    const names = Object.entries(e.voice_names || {});
    if (names.length) {
      out.push(
        h(
          "details",
          null,
          h("summary", null, `Voice names (${names.length})`),
          h(
            "div",
            { class: "voices" },
            h(
              "table",
              null,
              h("thead", null, h("tr", null, h("th", { scope: "col" }, "Speaker id"), h("th", { scope: "col" }, "Name"))),
              h("tbody", null, names.map(([sid, name]) => h("tr", null, h("td", null, sid), h("td", null, name)))),
            ),
          ),
        ),
      );
    }
    return out;
  }

  function tagsSection(e) {
    if (!e.tags || !e.tags.length) return [];
    return [h("h3", null, "Tags"), h("ul", { class: "tags" }, e.tags.map((t) => h("li", null, badge(t))))];
  }

  function backLink() {
    return h("p", { class: "detail__top" }, h("a", { class: "detail__back", href: "#/" }, "← All models"));
  }

  /** Shown on a hidden model's page when the visitor hasn't opted in. */
  function hiddenNotice() {
    const reveal = h("button", { type: "button" }, `Show ${HIDDEN_TAG} models`);
    reveal.addEventListener("click", () => {
      el.showHidden.checked = true;
      el.showHidden.dispatchEvent(new Event("change"));
      location.hash = "#/";
    });
    return h("p", { class: "note" }, "This model is hidden from the default listing. ", reveal);
  }

  function renderDetail(e, { renamedFrom = null } = {}) {
    const url = modelUrl(e);
    el.detail.replaceChildren(
      h(
        "article",
        { class: "detail" },
        backLink(),
        isHidden(e) && !state.showHidden ? hiddenNotice() : null,
        renamedFrom
          ? h("p", { class: "note" }, `This model was listed as ${renamedFrom} until a rename. The link now points at its current id.`)
          : null,
        h("h2", { tabindex: "-1" }, e.id),
        h("div", { class: "badges" }, badgesFor(e, { full: true })),
        e.description ? h("p", { class: "detail__desc" }, e.description) : null,
        h(
          "div",
          { class: "share" },
          h("input", { id: "share-link", name: "share-link", type: "text", readonly: true, value: url, "aria-label": "Shareable link" }),
          copyButton("Copy link", () => modelUrl(e), "Link copied"),
        ),
        ...filesSection(e),
        ...licenseSection(e),
        ...factsSection(e),
        ...tagsSection(e),
      ),
    );
    document.title = `${e.id} · Model browser`;
  }

  function renderMissing(id) {
    const search = h("button", { type: "button" }, `Search for “${id}”`);
    search.addEventListener("click", () => {
      state.returnId = null;
      el.q.value = id;
      state.q = id;
      state.page = 1;
      location.hash = "#/";
    });
    el.detail.replaceChildren(
      h(
        "article",
        { class: "detail" },
        backLink(),
        h("h2", { tabindex: "-1" }, "Model not found"),
        h("p", null, `No entry has the id ${id} in this version of the registry. It may have been removed, or the link may predate a rename that is not recorded in aliases.`),
        h("p", null, extLink("./models.json", "Open models.json"), " to check, or ", search, "."),
      ),
    );
    document.title = "Model not found · Model browser";
  }

  /* ------------------------------------------------------------------ */
  /* Views and routing                                                  */
  /* ------------------------------------------------------------------ */

  function showList({ focus = false } = {}) {
    state.view = "list";
    el.detail.hidden = true;
    el.listView.hidden = false;
    renderList();
    if (focus) {
      let target = $("main");
      if (state.returnId && state.byId.has(state.returnId)) {
        const link = el.results.querySelector(`a[href="${modelHash(state.byId.get(state.returnId))}"]`);
        if (link) target = link;
      }
      target.focus();
    }
  }

  function showDetail(e, { focus = false, renamedFrom = null } = {}) {
    state.view = "detail";
    state.returnId = e.id;
    renderDetail(e, { renamedFrom });
    el.listView.hidden = true;
    el.detail.hidden = false;
    window.scrollTo(0, 0);
    if (focus) el.detail.querySelector("h2").focus();
  }

  function showMissing(id, { focus = false } = {}) {
    state.view = "missing";
    renderMissing(id);
    el.listView.hidden = true;
    el.detail.hidden = false;
    if (focus) el.detail.querySelector("h2").focus();
  }

  function route({ focus = false } = {}) {
    const m = /^#\/model\/(.+)$/.exec(location.hash);
    if (!m) {
      showList({ focus });
      return;
    }
    let id = m[1];
    try {
      id = decodeURIComponent(id);
    } catch {
      /* keep the raw value */
    }
    let entry = state.byId.get(id);
    let renamedFrom = null;
    if (!entry && state.byAlias.has(id)) {
      entry = state.byId.get(state.byAlias.get(id));
      renamedFrom = id;
      history.replaceState(null, "", modelHash(entry));
    }
    if (entry) showDetail(entry, { focus, renamedFrom });
    else showMissing(id, { focus });
  }

  /* ------------------------------------------------------------------ */
  /* Clipboard and announcements                                        */
  /* ------------------------------------------------------------------ */

  function announce(message) {
    el.notice.textContent = message;
  }

  async function copyText(value, message) {
    announce((await copyToClipboard(value)) ? message : "Copy failed — select the text and copy it manually.");
  }

  async function copyToClipboard(value) {
    try {
      // Race against a permission prompt that never answers.
      return await Promise.race([
        navigator.clipboard.writeText(value).then(
          () => true,
          () => false,
        ),
        new Promise((resolve) => setTimeout(() => resolve(false), 1000)),
      ]);
    } catch {
      /* no Clipboard API on this context — fall through */
    }
    // Legacy fallback: select an off-screen textarea and copy the selection.
    const area = h("textarea", { class: "visually-hidden", readonly: true }, value);
    document.body.append(area);
    area.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    } finally {
      area.remove();
    }
    return ok;
  }

  /* ------------------------------------------------------------------ */
  /* Footer provenance                                                  */
  /* ------------------------------------------------------------------ */

  function renderMeta(meta) {
    const p = el.meta;
    p.replaceChildren("Registry metadata: Apache-2.0. Showing ");
    if (meta && meta.commit) {
      const short = meta.commit.slice(0, 7);
      p.append(
        extLink(`${REPO}/blob/${meta.commit}/models.json`, "models.json"),
        ` as of commit `,
        extLink(`${REPO}/commit/${meta.commit}`, short),
      );
      if (meta.built_at) p.append(` (site built ${meta.built_at.slice(0, 10)})`);
      p.append(". ");
    } else {
      p.append(extLink("./models.json", "models.json"), " from this directory. ");
    }
    p.append("License and checksum details are reported by the registry and are best-effort — check the linked source before relying on them.");
  }

  /* ------------------------------------------------------------------ */
  /* Startup                                                            */
  /* ------------------------------------------------------------------ */

  async function fetchJson(url, { optional = false } = {}) {
    try {
      const res = await fetch(url, { cache: "no-cache" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (err) {
      if (optional) return null;
      throw err;
    }
  }

  function bindControls() {
    // The skip link must not touch the hash — the router owns location.hash.
    document.querySelector(".skip-link").addEventListener("click", (ev) => {
      ev.preventDefault();
      $("main").focus();
      $("main").scrollIntoView({ block: "start" });
    });

    el.filters.addEventListener("submit", (ev) => ev.preventDefault());

    let timer;
    el.q.addEventListener("input", () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        state.q = el.q.value.trim();
        state.page = 1;
        renderList();
      }, 120);
    });
    el.q.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && el.q.value) {
        ev.preventDefault();
        el.q.value = "";
        state.q = "";
        state.page = 1;
        renderList();
      }
    });

    for (const [select, key] of [[el.lang, "lang"], [el.family, "family"], [el.license, "license"]]) {
      select.addEventListener("change", () => {
        state[key] = select.value;
        state.page = 1;
        renderList();
      });
    }
    el.sort.addEventListener("change", () => {
      state.sort = el.sort.value;
      renderList();
    });

    el.reset.addEventListener("click", resetFilters);

    // Only reachable once a visitor has opted in with ?floravox=1 (the control
    // stays hidden otherwise), so they can switch the hidden models back off.
    el.showHidden.addEventListener("change", () => {
      state.showHidden = el.showHidden.checked;
      refreshPool();
      fillFacets();
      // A facet that only existed because of the hidden models is gone now.
      for (const [select, key] of [[el.lang, "lang"], [el.family, "family"], [el.license, "license"]]) {
        if (state[key] && ![...select.options].some((o) => o.value === state[key])) {
          state[key] = "";
          select.value = "";
        }
      }
      el.showHiddenWrap.hidden = !state.showHidden;
      state.page = 1;
      const url = new URL(location.href);
      if (state.showHidden) url.searchParams.set(HIDDEN_TAG, "1");
      else url.searchParams.delete(HIDDEN_TAG);
      history.replaceState(null, "", url);
      renderList();
    });

    el.pageSize.addEventListener("change", () => {
      state.pageSize = Number(el.pageSize.value) || 50;
      state.page = 1;
      renderList();
    });

    const step = (delta) => {
      state.page += delta;
      renderList();
      el.results.scrollIntoView({ block: "start" });
    };
    el.prev.addEventListener("click", () => step(-1));
    el.next.addEventListener("click", () => step(1));

    // "/" focuses the search box from anywhere that isn't already a text field.
    document.addEventListener("keydown", (ev) => {
      if (ev.key !== "/" || ev.ctrlKey || ev.metaKey || ev.altKey) return;
      const t = ev.target;
      if (t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName))) return;
      ev.preventDefault();
      el.q.focus();
      el.q.select();
    });
  }

  async function init() {
    Object.assign(el, {
      q: $("q"),
      lang: $("lang"),
      family: $("family"),
      license: $("license"),
      sort: $("sort"),
      reset: $("reset"),
      pageSize: $("page-size"),
      prev: $("page-prev"),
      next: $("page-next"),
      pageInfo: $("page-info"),
      pager: $("pager"),
      count: $("result-count"),
      results: $("results"),
      listView: $("list-view"),
      detail: $("detail-view"),
      status: $("status"),
      notice: $("notice"),
      meta: $("registry-meta"),
      filters: $("filters"),
      showHidden: $("show-hidden"),
      showHiddenWrap: $("show-hidden-wrap"),
    });

    renderMeta(null);
    bindControls();
    window.addEventListener("hashchange", () => route({ focus: true }));

    fetchJson("./meta.json", { optional: true }).then(renderMeta, () => {});

    try {
      state.showHidden = new URLSearchParams(location.search).get(HIDDEN_TAG) === "1";
      index(await fetchJson("./models.json"));
      refreshPool();
      fillFacets();
      el.showHidden.checked = state.showHidden;
      el.showHiddenWrap.hidden = !state.showHidden;
      el.status.hidden = true;
      route();
    } catch (err) {
      el.status.classList.add("status--error");
      el.status.replaceChildren(
        h("strong", null, "The registry could not be loaded "),
        `(${err.message}). `,
        extLink(`${REPO}/blob/main/models.json`, "Read models.json on GitHub"),
        " instead.",
      );
    }
  }

  init();
})();
