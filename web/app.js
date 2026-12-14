// Wall Explorer: browse, inspect and play puzzles in the project's normalized
// schema (see src/conngen/data/ocw.py). Data files live in web/data/<source>.json
// and are produced by scripts/prepare_ocw.py.
"use strict";

const SOURCES = {
  ocw: { label: "OCW", file: "data/ocw.json" },
  ocw_randomized: { label: "OCW-Randomized", file: "data/ocw_randomized.json" },
  ocw_wordnet: { label: "OCW-WordNet", file: "data/ocw_wordnet.json" },
  controls: { label: "Controls", file: "data/controls.json" }, // scripts/make_controls.py
};
const MAX_MISTAKES = 4;

const state = {
  source: "ocw",
  view: "walls",
  mode: "board", // board | solution | play
  data: {}, // source -> walls[]
  filtered: [],
  wallId: null,
  games: {}, // wallId -> game state
  // Verifier runs exported by scripts/run_verifier.py --export-web.
  verifier: { runs: [], run: null, results: {} }, // results: run name -> {wallId: result}
};
const MODES = ["board", "solution", "play", "verify"];

const $ = (sel) => document.querySelector(sel);
const esc = (s) =>
  String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
const pct = (x) => (x == null || isNaN(x) ? "–" : `${(100 * x).toFixed(1)}%`);
const mean = (xs) => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN);

// ---------------------------------------------------------------- data

async function loadSource(name) {
  if (!state.data[name]) {
    const res = await fetch(SOURCES[name].file);
    if (!res.ok) throw new Error(`Could not load ${SOURCES[name].file} (${res.status})`);
    const walls = await res.json();
    for (const w of walls) prepareWall(w);
    state.data[name] = walls;
  }
  return state.data[name];
}

// Map each board tile to its group. Matching by index (not by string) keeps
// walls with repeated words playable.
function prepareWall(w) {
  const pool = w.groups.map((g) => [...g.words]);
  w.tileGroup = w.board.map((word) => {
    for (let gi = 0; gi < pool.length; gi++) {
      const k = pool[gi].indexOf(word);
      if (k >= 0) {
        pool[gi].splice(k, 1);
        return gi;
      }
    }
    return -1;
  });
  w.foundCount = w.groups.every((g) => g.found == null) ? null : w.groups.reduce((a, g) => a + (g.found || 0), 0);
  w.searchText = [w.id, ...w.board, ...w.groups.map((g) => g.connection)].join(" \u0001 ").toLowerCase();
}

function currentWalls() {
  return state.data[state.source] || [];
}

async function loadVerifierIndex() {
  try {
    const res = await fetch("data/verifier_index.json", { cache: "no-store" });
    if (!res.ok) return;
    state.verifier.runs = (await res.json()).runs || [];
  } catch {
    state.verifier.runs = [];
  }
  const runs = state.verifier.runs;
  if (runs.length && !runs.some((r) => r.name === state.verifier.run)) state.verifier.run = runs[runs.length - 1].name;
  if (state.verifier.run) await loadVerifierRun(state.verifier.run);
}

async function loadVerifierRun(name) {
  const v = state.verifier;
  if (!v.results[name]) {
    const run = v.runs.find((r) => r.name === name);
    const res = await fetch(`data/${run.file}`, { cache: "no-store" });
    v.results[name] = res.ok ? await res.json() : {};
  }
  v.run = name;
}

function verifierResult(id) {
  const v = state.verifier;
  return v.run ? v.results[v.run]?.[id] ?? null : null;
}

// ---------------------------------------------------------------- routing

function writeHash() {
  const parts = state.view === "stats" ? ["stats", state.source] : ["walls", state.source, state.wallId || "", state.mode];
  const h = "#/" + parts.map(encodeURIComponent).join("/");
  if (location.hash !== h) history.replaceState(null, "", h);
}

function readHash() {
  const [view, source, wallId, mode] = location.hash.replace(/^#\/?/, "").split("/").map(decodeURIComponent);
  if (view === "stats" || view === "walls") state.view = view;
  if (source && SOURCES[source]) state.source = source;
  if (wallId) state.wallId = wallId;
  if (MODES.includes(mode)) state.mode = mode;
}

// ---------------------------------------------------------------- chrome

function renderTabs() {
  $("#source-tabs").innerHTML = Object.entries(SOURCES)
    .map(([k, s]) => `<button data-source="${k}" class="${k === state.source ? "active" : ""}">${esc(s.label)}</button>`)
    .join("");
  for (const b of document.querySelectorAll("#view-tabs button")) b.classList.toggle("active", b.dataset.view === state.view);
  $("#walls-view").hidden = state.view !== "walls";
  $("#stats-view").hidden = state.view !== "stats";
}

function populateSeasonFilter() {
  const seasons = [...new Set(currentWalls().map((w) => w.season).filter((s) => s != null))].sort((a, b) => a - b);
  const sel = $("#f-season");
  const prev = sel.value;
  sel.innerHTML = `<option value="">All</option>` + seasons.map((s) => `<option value="${s}">${s}</option>`).join("");
  sel.value = seasons.includes(Number(prev)) ? prev : "";
}

let toastTimer;
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), 1400);
}

// ---------------------------------------------------------------- list

function applyFilters() {
  const q = $("#search").value.trim().toLowerCase();
  const split = $("#f-split").value;
  const season = $("#f-season").value;
  const found = $("#f-found").value;
  const issuesOnly = $("#f-issues").checked;
  const verdict = $("#f-verdict").value;
  const verdictOk = (w) => {
    if (!verdict) return true;
    const r = verifierResult(w.id);
    if (verdict === "none") return !r;
    if (verdict === "pass" || verdict === "fail") return r?.verdict === verdict;
    return r?.reason === verdict;
  };
  // Variants have no project re-split; fall back to the official split there.
  state.filtered = currentWalls().filter(
    (w) =>
      (!q || w.searchText.includes(q)) &&
      (!split || (w.split || w.official_split) === split) &&
      (!season || String(w.season) === season) &&
      (!found || String(w.foundCount) === found) &&
      (!issuesOnly || w.issues.length) &&
      verdictOk(w),
  );
  if (!state.filtered.some((w) => w.id === state.wallId)) state.wallId = state.filtered[0]?.id ?? null;
  renderList();
  renderDetail();
}

function dotsHtml(w) {
  return `<span class="dots" title="groups found (in solve order)">${w.groups
    .map((g) => `<span class="dot ${g.found === 1 ? "on" : ""} ${g.found == null ? "na" : ""}"></span>`)
    .join("")}</span>`;
}

function renderList() {
  const all = currentWalls().length;
  $("#count").textContent = `${state.filtered.length} of ${all} walls`;
  $("#wall-list").innerHTML = state.filtered
    .map(
      (w) => `<li data-id="${esc(w.id)}" class="${w.id === state.wallId ? "active" : ""}">
        <span class="id">${esc(shortId(w.id))}${w.issues.length ? " ⚠" : ""}${verdictMark(w)}</span>${dotsHtml(w)}
        <span class="sub">${w.expect ? `expect ${esc(w.expect)}` : `S${w.season ?? "?"} · E${w.episode ?? "?"} · ${esc(w.split || w.official_split || "")}`} · ${esc(w.groups.map((g) => g.connection).join(" / "))}</span>
      </li>`,
    )
    .join("");
  $("#wall-list li.active")?.scrollIntoView({ block: "nearest" });
}

const shortId = (id) => id.replace(/^[a-z_]+:/, "");

function verdictMark(w) {
  const r = verifierResult(w.id);
  if (!r) return "";
  if (w.expect) {
    // Controls: the mark says whether the verifier got the EXPECTED verdict, not whether it passed.
    const ok = r.reason === w.expect;
    return ` <span class="vmark ${ok ? "pass" : "fail"}" title="control: expected ${esc(w.expect)}, got ${esc(r.reason)}">${ok ? "✓" : "✗"}</span>`;
  }
  return ` <span class="vmark ${r.verdict === "pass" ? "pass" : "fail"}" title="verifier: ${esc(r.reason)}">${r.verdict === "pass" ? "✓" : "✗"}</span>`;
}

// ---------------------------------------------------------------- detail

function selectedWall() {
  return currentWalls().find((w) => w.id === state.wallId) || null;
}

function step(delta) {
  const i = state.filtered.findIndex((w) => w.id === state.wallId);
  const next = state.filtered[i + delta];
  if (next) {
    state.wallId = next.id;
    renderList();
    renderDetail();
  }
}

function renderDetail() {
  writeHash();
  const el = $("#detail");
  const w = selectedWall();
  if (!w) {
    el.innerHTML = `<div class="empty">No walls match these filters.</div>`;
    return;
  }
  const i = state.filtered.findIndex((x) => x.id === w.id);
  const splitBadges = [
    w.split ? `<span class="badge" title="project re-split (70/15/15 by season)">split: ${esc(w.split)}</span>` : "",
    w.official_split ? `<span class="badge" title="split in the OCW release">official: ${esc(w.official_split)}</span>` : "",
    ...w.issues.map((s) => `<span class="badge warn">${esc(s)}</span>`),
  ].join(" ");

  el.innerHTML = `
    <div class="detail-head">
      <h1>Wall ${esc(shortId(w.id))}</h1>
      <span class="meta">${w.source === "control" ? `Control · expected <b>${esc(w.expect)}</b>` : `Season ${w.season ?? "?"} · Episode ${w.episode ?? "?"}`} · ${i + 1} / ${state.filtered.length}</span>
      ${splitBadges}
      <div class="nav-btns">
        <button class="btn" data-step="-1" ${i <= 0 ? "disabled" : ""} title="Previous (k / ↑)">‹ Prev</button>
        <button class="btn" data-step="1" ${i >= state.filtered.length - 1 ? "disabled" : ""} title="Next (j / ↓)">Next ›</button>
      </div>
    </div>
    <nav class="tabs mode-tabs" aria-label="Mode">
      ${availableModes()
        .map((m) => `<button data-mode="${m}" class="${state.mode === m ? "active" : ""}" title="shortcut: ${m[0]}">${m[0].toUpperCase() + m.slice(1)}</button>`)
        .join("")}
    </nav>
    <div id="mode-body"></div>`;

  const body = $("#mode-body");
  if (state.mode === "verify" && !state.verifier.runs.length) state.mode = "board";
  if (state.mode === "board") body.innerHTML = boardHtml(w);
  else if (state.mode === "solution") body.innerHTML = solutionHtml(w);
  else if (state.mode === "verify") body.innerHTML = verifyHtml(w);
  else renderPlay(w, body);
}

function availableModes() {
  return state.verifier.runs.length ? MODES : MODES.filter((m) => m !== "verify");
}

// ---------------------------------------------------------------- verifier

const REASON_TEXT = {
  ok: "exactly one solution, and it is the intended one",
  intended_fails: "a word is not accepted in its own group, so the intended solution is not a valid split",
  ambiguous: "a second complete split exists in the fit table",
  ambiguous_hidden: "a group found by the adversarial search enables a second complete split",
  invalid_board: "the board does not have 16 distinct words in 4 groups",
};

function verifyHtml(w) {
  const v = state.verifier;
  const runSel = `<label class="run-select">Run <select id="verifier-run">${v.runs
    .map((r) => `<option value="${esc(r.name)}" ${r.name === v.run ? "selected" : ""}>${esc(r.name)} (${r.n} · ${pct(r.pass_rate)} pass · ${esc(r.created)})</option>`)
    .join("")}</select></label>`;
  const r = verifierResult(w.id);
  if (!r) return `${runSel}<p class="note">This wall is not in the selected run.</p>`;

  const pass = r.verdict === "pass";
  const expect = w.expect
    ? `<div class="verdict ${r.reason === w.expect ? "pass" : "fail"}"><b>Control: ${r.reason === w.expect ? "as expected" : "NOT as expected"}</b> · expected ${esc(w.expect)}, got ${esc(r.reason)}<div class="verdict-meta">${esc(w.why || "")}</div></div>`
    : "";
  const head = expect + `<div class="verdict ${pass ? "pass" : "fail"}">
      <b>${pass ? "PASS" : "FAIL"}</b> · ${esc(r.reason)} — ${esc(REASON_TEXT[r.reason] || r.reason)}
      <div class="verdict-meta">${r.n_solutions_closed ?? "–"} solution(s) over intended columns · ${r.n_solutions ?? "–"} after adversarial search · ${r.n_proposals ?? 0} proposal(s) · ${r.false_groups?.length ?? 0} false group(s) · ${r.red_herrings?.length ?? 0} red herring(s)</div>
    </div>`;
  if (!r.columns) return runSel + head;

  const groupOf = {};
  w.groups.forEach((g, gi) => g.words.forEach((x) => (groupOf[x] = gi)));
  const rows = [...w.board].sort((a, b) => groupOf[a] - groupOf[b] || w.groups[groupOf[a]].words.indexOf(a) - w.groups[groupOf[b]].words.indexOf(b));
  const colHead = (c) => {
    const status = c.accepted
      ? `accepted (fair ${c.fair_votes}/3)`
      : c.too_broad
        ? `too broad (${c.n_fit} fit)`
        : c.fair === false
          ? `unfair category (${c.fair_votes}/3)`
          : "words don't fit";
    const cls = c.kind === "intended" ? `g${c.group + 1}` : `proposed ${c.accepted ? "accepted" : "rejected"}`;
    const tag = c.kind === "intended" ? "" : `<span class="ctag">${status}</span>`;
    const spec = c.spec ? `<span class="ctag">code: ${esc(c.spec.kind)}</span>` : "";
    return `<th class="${cls}" title="${esc(c.name)}"><span class="cname">${esc(c.name)}</span>${tag}${spec}</th>`;
  };
  const cell = (c, word) => {
    const x = c.cells[word];
    if (!x) return `<td></td>`;
    const own = (c.kind === "intended" && groupOf[word] === c.group) || (c.proposed_words || []).includes(word);
    const models = Object.entries(x.by_model)
      .map(([m, yes]) => `${m}: ${yes ? "yes" : "no"}${x.why?.[m] ? ` — ${x.why[m]}` : ""}`)
      .join("\n");
    const title = `${models}${x.code ? `\ncode: ${x.code}` : ""}${x.holdout ? `\nheld-out check (shown all four: ${x.anchored_votes}/3)` : ""}`;
    return `<td class="${x.ticked ? "tick" : ""} ${own ? "own" : ""} ${own && !x.ticked ? "miss" : ""}" title="${esc(title)}">${x.votes}/${x.n_judges}${x.code ? `<span class="code" title="${esc(x.code)}">c</span>` : ""}</td>`;
  };
  const table = `<div class="fit-wrap"><table class="fit">
      <thead><tr><th class="wcol">word</th>${r.columns.map(colHead).join("")}</tr></thead>
      <tbody>${rows
        .map((word) => `<tr><td class="wcol g${groupOf[word] + 1}-edge">${esc(word)}</td>${r.columns.map((c) => cell(c, word)).join("")}</tr>`)
        .join("")}</tbody></table></div>
    <p class="note">Cells show judge votes (yes / judges). Shaded = ticked: 2 of 3 votes for a word in its own group, 3 of 3 for any other word or proposed group, or a code check (marked <span class="code">c</span>). Own-group cells come from a held-out check (the word is judged with two other group members as examples, not as the setter's pick). A proposed group counts only if all four words fit and the judges call it a fair category. Outlined = the word's own group; red outline = its own group rejected it. Hover a cell for each judge's answer.</p>`;

  const list = (title, items) => (items.length ? `<h3 class="vsec">${esc(title)}</h3><ul class="vlist">${items.join("")}</ul>` : "");
  const herrings = (r.red_herrings || []).map((h) => `<li><b>${esc(h.word)}</b> — ${h.columns.map((c) => `${esc(c.name)} (${c.votes}${c.code ? ", code" : ""})`).join("; ")}</li>`);
  const falseGroups = (r.false_groups || []).map((g) => `<li><b>${esc(g.connection)}</b>: ${g.words.map(esc).join(", ")}</li>`);
  const alts = (r.alternatives || []).map((a) => `<li>swap <b>${a.swap_words.map(esc).join(", ")}</b> → ${a.groups.map((g) => `[${g.map(esc).join(", ")}]`).join(" ")}</li>`);
  const failing = (r.failing_cells || []).map((f) => `<li><b>${esc(f.word)}</b> not accepted for ${esc(w.groups[f.group].connection)} (${f.votes} votes)</li>`);

  return runSel + head + table + list("Alternative solutions", alts) + list("Rejected in own group", failing) + list("Red herrings", herrings) + list("False groups (kept as misdirection)", falseGroups);
}

function boardHtml(w) {
  return `<div class="board">${w.board.map((x) => `<div class="tile">${esc(x)}</div>`).join("")}</div>
    <p class="note">Board order as stored in the dataset. Press <b>s</b> for the solution or <b>p</b> to play.</p>`;
}

function labelPill(name, v) {
  if (v == null) return "";
  return `<span class="lab ${v ? "yes" : "no"}">${name}</span>`;
}

function groupRowHtml(g, gi, extra = "") {
  return `<div class="group-row g${gi + 1}">
      <div class="conn">${esc(g.connection)}</div>
      <div class="labels">${extra}${labelPill("found", g.found)}${labelPill("named", g.named)}</div>
      <div class="words">${g.words.map(esc).join(", ")}</div>
    </div>`;
}

function solutionHtml(w) {
  const hasLabels = w.groups.some((g) => g.found != null);
  return `<div class="solution">${w.groups.map((g, gi) => groupRowHtml(g, gi, hasLabels ? `<span class="lab">#${g.position}</span>` : "")).join("")}</div>
    <p class="note">${
      hasLabels
        ? `Groups are listed in the order the team solved them (#1 first). <b>found</b> = the team isolated the group; <b>named</b> = the team gave the connection (asked after the wall is resolved, so a group can be named without being found). The fourth group is credited automatically once three are found.`
        : `This source has no recorded human performance.`
    }</p>`;
}

// ---------------------------------------------------------------- play

function newGame(w) {
  return {
    order: shuffle([...w.board.keys()]),
    selected: new Set(),
    solved: [], // group indices in the order the player found them
    revealed: [], // groups shown after losing
    mistakes: 0,
    guesses: [],
    over: false,
  };
}

function shuffle(a) {
  for (let i = a.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function getGame(w) {
  return (state.games[w.id] ||= newGame(w));
}

function renderPlay(w, body) {
  const game = getGame(w);
  const remaining = game.order.filter((t) => !game.solved.includes(w.tileGroup[t]) && !game.revealed.includes(w.tileGroup[t]));
  const rows = [
    ...game.solved.map((gi) => groupRowHtml({ ...w.groups[gi], found: null, named: null }, gi)),
    ...game.revealed.map((gi) => groupRowHtml({ ...w.groups[gi], found: null, named: null }, gi, `<span class="lab">missed</span>`)),
  ].join("");
  const won = game.solved.length === 4;
  const result = game.over
    ? `<span class="result ${won ? "win" : "lose"}">${won ? `Solved with ${game.mistakes} mistake${game.mistakes === 1 ? "" : "s"}` : "Out of mistakes"}</span>`
    : "";

  body.innerHTML = `
    <div class="solution">${rows}</div>
    ${remaining.length ? `<div class="board" style="margin-top:${rows ? 8 : 0}px">${remaining
      .map((t) => `<button class="tile ${game.selected.has(t) ? "sel" : ""}" data-tile="${t}">${esc(w.board[t])}</button>`)
      .join("")}</div>` : ""}
    <div class="play-status">
      <div class="mistakes">Mistakes left ${Array.from({ length: MAX_MISTAKES }, (_, k) => `<span class="pip ${k < game.mistakes ? "used" : ""}"></span>`).join("")}</div>
      ${result}
      <div class="play-actions">
        ${game.over
          ? `<button class="btn primary" data-act="reset">Play again</button>`
          : `<button class="btn" data-act="shuffle">Shuffle</button>
             <button class="btn" data-act="clear" ${game.selected.size ? "" : "disabled"}>Deselect</button>
             <button class="btn primary" data-act="submit" ${game.selected.size === 4 ? "" : "disabled"}>Submit</button>`}
      </div>
    </div>
    ${game.guesses.length ? `<div class="log">Guesses<ol>${game.guesses
      .map((g) => `<li class="${g.result === "one away" ? "one-away" : ""}">${g.words.map(esc).join(", ")} — ${esc(g.result)}</li>`)
      .join("")}</ol></div>` : ""}
    <p class="note">Connections rules: pick four, submit; three of four right shows “one away”; four mistakes end the game.</p>`;
}

function playAction(w, act, tile) {
  const game = getGame(w);
  if (act === "reset") {
    state.games[w.id] = newGame(w);
  } else if (game.over) {
    return;
  } else if (act === "tile") {
    if (game.selected.has(tile)) game.selected.delete(tile);
    else if (game.selected.size < 4) game.selected.add(tile);
  } else if (act === "clear") {
    game.selected.clear();
  } else if (act === "shuffle") {
    game.order = shuffle(game.order);
  } else if (act === "submit" && game.selected.size === 4) {
    submitGuess(w, game);
  }
  renderDetail();
}

function submitGuess(w, game) {
  const tiles = [...game.selected].sort((a, b) => a - b);
  const words = tiles.map((t) => w.board[t]);
  // Compare by word multiset so the same four words are "already guessed"
  // even when a repeated word sits on a different tile.
  const key = [...words].sort().join("\u0001");
  if (game.guesses.some((g) => g.key === key)) {
    toast("Already guessed");
    return;
  }
  const counts = {};
  for (const t of tiles) counts[w.tileGroup[t]] = (counts[w.tileGroup[t]] || 0) + 1;
  const best = Math.max(...Object.values(counts));
  let result;
  if (best === 4) {
    const gi = w.tileGroup[tiles[0]];
    game.solved.push(gi);
    result = `correct: ${w.groups[gi].connection}`;
  } else {
    game.mistakes++;
    result = best === 3 ? "one away" : "wrong";
    toast(best === 3 ? "One away…" : "Not a group");
  }
  game.guesses.push({ key, words, result });
  game.selected.clear();

  if (game.solved.length === 3 && game.mistakes < MAX_MISTAKES) {
    // Last group is forced; credit it like both games do.
    const last = [0, 1, 2, 3].find((gi) => !game.solved.includes(gi));
    game.solved.push(last);
  }
  if (game.solved.length === 4) game.over = true;
  if (game.mistakes >= MAX_MISTAKES) {
    game.over = true;
    game.revealed = [0, 1, 2, 3].filter((gi) => !game.solved.includes(gi));
  }
}

// ---------------------------------------------------------------- stats

function renderStats() {
  writeHash();
  const walls = currentWalls();
  const groups = walls.flatMap((w) => w.groups.map((g) => ({ ...g, wall: w })));
  const labelled = groups.filter((g) => g.found != null);
  const hasLabels = labelled.length > 0;
  const splitKey = (w) => w.split || w.official_split || "—";

  const kpis = [
    [walls.length, "walls"],
    [groups.length, "groups"],
    [hasLabels ? pct(mean(labelled.map((g) => g.found))) : "–", "groups found"],
    [hasLabels ? pct(mean(labelled.map((g) => g.named))) : "–", "connections named"],
    [walls.filter((w) => w.issues.length).length, "walls with issues"],
  ];

  const cards = [];

  // Split table
  const splits = [...new Set(walls.map(splitKey))];
  const order = ["train", "validation", "test"];
  splits.sort((a, b) => order.indexOf(a) - order.indexOf(b));
  cards.push(card(
    "Splits",
    walls.some((w) => w.split) ? "Project re-split: fixed seed, 70/15/15, stratified by season." : "Official splits of this release.",
    table(
      ["split", "walls", "groups", "found", "named"],
      splits.map((s) => {
        const gs = groups.filter((g) => splitKey(g.wall) === s && g.found != null);
        return [s, walls.filter((w) => splitKey(w) === s).length, groups.filter((g) => splitKey(g.wall) === s).length, hasLabels ? pct(mean(gs.map((g) => g.found))) : "–", hasLabels ? pct(mean(gs.map((g) => g.named))) : "–"];
      }),
    ),
  ));

  if (hasLabels) {
    // Found patterns
    const pat = count(walls.filter((w) => w.foundCount != null).map((w) => w.groups.map((g) => g.found).join("")));
    cards.push(card(
      "Found patterns (in solve order)",
      "No wall has exactly three groups found: the fourth is credited automatically.",
      table(["pattern", "walls", "share"], Object.entries(pat).sort((a, b) => b[1] - a[1]).map(([p, c]) => [p, c, pct(c / walls.length)])),
    ));

    // Position
    cards.push(card(
      "Found rate by position",
      "Position = solve order, so it leaks the label. Do not use it as a feature.",
      bars([1, 2, 3, 4].map((p) => {
        const gs = labelled.filter((g) => g.position === p);
        return [`#${p}`, mean(gs.map((g) => g.found))];
      })),
    ));

    // Found x named
    const fn = (f, n) => labelled.filter((g) => g.found === f && g.named === n).length;
    cards.push(card(
      "Found × named",
      "Named-but-not-found groups were recognised after the wall was resolved.",
      table(["", "named", "not named"], [["found", fn(1, 1), fn(1, 0)], ["not found", fn(0, 1), fn(0, 0)]]),
    ));

    // Season
    const seasons = [...new Set(walls.map((w) => w.season))].sort((a, b) => a - b);
    cards.push(card(
      "Found rate by season",
      "Share of groups found.",
      bars(seasons.map((s) => [`S${s}`, mean(labelled.filter((g) => g.wall.season === s).map((g) => g.found))])),
    ));

    // Groups found per wall
    const fc = count(walls.map((w) => w.foundCount));
    cards.push(card(
      "Groups found per wall",
      "",
      bars([0, 1, 2, 4].map((k) => [`${k} found`, (fc[k] || 0) / walls.length])),
    ));
  }

  // Frequent words / connections
  const wordWalls = {};
  for (const w of walls) for (const x of new Set(w.board.map((s) => s.toLowerCase()))) wordWalls[x] = (wordWalls[x] || 0) + 1;
  cards.push(card(
    "Most reused words",
    "Number of walls containing the word (case-insensitive).",
    table(["word", "walls"], Object.entries(wordWalls).sort((a, b) => b[1] - a[1]).slice(0, 15)),
  ));
  const conns = count(groups.map((g) => g.connection.toLowerCase()));
  cards.push(card(
    "Most reused connections",
    "Exact (case-insensitive) connection strings.",
    table(["connection", "groups"], Object.entries(conns).sort((a, b) => b[1] - a[1]).slice(0, 15)),
  ));

  $("#stats-view").innerHTML = `
    <div class="kpis">${kpis.map(([v, l]) => `<div class="kpi"><div class="v">${esc(v)}</div><div class="l">${esc(l)}</div></div>`).join("")}</div>
    <div class="stats-grid">${cards.join("")}</div>`;
}

function count(xs) {
  const c = {};
  for (const x of xs) c[x] = (c[x] || 0) + 1;
  return c;
}
function card(title, sub, inner) {
  return `<section class="card"><h2>${esc(title)}</h2>${sub ? `<p class="sub">${esc(sub)}</p>` : ""}${inner}</section>`;
}
function table(head, rows) {
  const isNum = (v) => typeof v === "number" || /%$/.test(v);
  return `<table><thead><tr>${head.map((h, i) => `<th class="${i ? "num" : ""}">${esc(h)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((r) => `<tr>${r.map((v, i) => `<td class="${i && isNum(v) ? "num" : ""}">${esc(v)}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
}
function bars(rows) {
  return `<div class="bars">${rows
    .map(([l, v]) => `<div class="bar-row"><span>${esc(l)}</span><div class="bar-track"><div class="bar-fill" style="width:${isNaN(v) ? 0 : (100 * v).toFixed(1)}%"></div></div><span class="v">${pct(v)}</span></div>`)
    .join("")}</div>`;
}

// ---------------------------------------------------------------- wiring

let verifierLoaded = false;

async function render() {
  renderTabs();
  try {
    if (!verifierLoaded) {
      verifierLoaded = true;
      await loadVerifierIndex();
      $("#verdict-filter").hidden = !state.verifier.runs.length;
    }
    await loadSource(state.source);
  } catch (e) {
    $("#detail").innerHTML = `<div class="empty">${esc(e.message)}<br>Run <code>python3 scripts/prepare_ocw.py</code>, then serve the <code>web/</code> folder over HTTP.</div>`;
    return;
  }
  if (state.view === "stats") renderStats();
  else {
    populateSeasonFilter();
    applyFilters();
  }
}

function bind() {
  $("#source-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-source]");
    if (!b || b.dataset.source === state.source) return;
    state.source = b.dataset.source;
    state.wallId = null;
    render();
  });
  $("#view-tabs").addEventListener("click", (e) => {
    const b = e.target.closest("button[data-view]");
    if (!b) return;
    state.view = b.dataset.view;
    render();
  });
  $("#detail").addEventListener("change", async (e) => {
    if (e.target.id !== "verifier-run") return;
    await loadVerifierRun(e.target.value);
    applyFilters();
  });
  for (const id of ["#search", "#f-split", "#f-season", "#f-found", "#f-issues", "#f-verdict"]) {
    $(id).addEventListener(id === "#search" ? "input" : "change", applyFilters);
  }
  $("#wall-list").addEventListener("click", (e) => {
    const li = e.target.closest("li[data-id]");
    if (!li) return;
    state.wallId = li.dataset.id;
    renderList();
    renderDetail();
  });
  $("#detail").addEventListener("click", (e) => {
    const t = e.target.closest("[data-step],[data-mode],[data-tile],[data-act]");
    if (!t) return;
    if (t.dataset.step) step(Number(t.dataset.step));
    else if (t.dataset.mode) {
      state.mode = t.dataset.mode;
      renderDetail();
    } else if (t.dataset.tile) playAction(selectedWall(), "tile", Number(t.dataset.tile));
    else if (t.dataset.act) playAction(selectedWall(), t.dataset.act);
  });
  document.addEventListener("keydown", (e) => {
    if (state.view !== "walls" || e.target.matches("input, select, textarea") || e.metaKey || e.ctrlKey || e.altKey) return;
    const k = e.key;
    if (k === "j" || k === "ArrowDown") step(1);
    else if (k === "k" || k === "ArrowUp") step(-1);
    else if (k === "b" || k === "s" || k === "p" || (k === "v" && state.verifier.runs.length)) {
      state.mode = { b: "board", s: "solution", p: "play", v: "verify" }[k];
      renderDetail();
    } else if (k === "/") $("#search").focus();
    else if (k === "Enter" && state.mode === "play") playAction(selectedWall(), "submit");
    else return;
    e.preventDefault();
  });
  window.addEventListener("hashchange", () => {
    const before = [state.view, state.source];
    readHash();
    if (before[0] !== state.view || before[1] !== state.source) render();
    else if (state.view === "walls") {
      renderList();
      renderDetail();
    }
  });
}

// Generated puzzle sets exported by scripts/export_generated_web.py (optional file).
async function loadGeneratedSources() {
  try {
    const res = await fetch("data/gen_sources.json", { cache: "no-store" });
    if (res.ok) Object.assign(SOURCES, await res.json());
  } catch {
    /* no generated sets exported */
  }
}

loadGeneratedSources().then(() => {
  readHash();
  bind();
  render();
});
