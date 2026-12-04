"use strict";

const $ = (id) => document.getElementById(id);

// Team and player names come from other people, so everything is added as text, never HTML.
function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children.filter((c) => c !== null && c !== undefined && c !== false));
  return node;
}

const KITS = {
  ARS: ["#e30613", "#fff"], AVL: ["#670e36", "#95bfe5"], BOU: ["#c8102e", "#111"], BRE: ["#d20000", "#fff"],
  BHA: ["#0057b8", "#fff"], CHE: ["#034694", "#034694"], COV: ["#78c8f0", "#fff"], CRY: ["#1b458f", "#c4122e"],
  EVE: ["#003399", "#003399"], FUL: ["#fff", "#111"], HUL: ["#f5a12d", "#111"], IPS: ["#0044a9", "#fff"],
  LEE: ["#fff", "#ffcd00"], LIV: ["#c8102e", "#c8102e"], MCI: ["#6cabdd", "#6cabdd"], MUN: ["#da291c", "#111"],
  NEW: ["#241f20", "#fff"], NFO: ["#dd0000", "#dd0000"], TOT: ["#fff", "#132257"], SUN: ["#eb172b", "#fff"],
};

function shirt(club, keeper) {
  const [body, sleeve] = keeper ? ["#f4d02f", "#222"] : KITS[club] || ["#888", "#ccc"];
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 44 40");
  svg.setAttribute("class", "shirt");
  svg.setAttribute("aria-hidden", "true");
  const paths = [
    ["M12 3 L2 10 L6 19 L12 16 Z", sleeve],
    ["M32 3 L42 10 L38 19 L32 16 Z", sleeve],
    ["M12 3 L17 2 Q22 8 27 2 L32 3 L32 38 L12 38 Z", body],
  ];
  for (const [d, fill] of paths) {
    const p = document.createElementNS(ns, "path");
    p.setAttribute("d", d);
    p.setAttribute("fill", fill);
    p.setAttribute("stroke", "rgba(0,0,0,0.25)");
    svg.append(p);
  }
  return svg;
}

function playerButton(p, mark, onTap) {
  const armband = p.captain ? "C" : p.vice ? "V" : "";
  const flagged = p.status !== "a" || p.news;
  const gone = ["i", "s", "u", "n"].includes(p.status);
  return el("button", { type: "button", className: `player ${mark || ""}`, onclick: () => (onTap ? onTap(p) : openCard(p.id, p.name)) },
    shirt(p.club, p.pos === 1),
    armband && el("span", { className: "badge cap" }, armband),
    flagged && el("span", { className: "badge flag" + (gone ? " gone" : "") }, "!"),
    el("span", { className: "plate" },
      el("span", { className: "name" }, p.name),
      el("span", { className: "fix" }, p.fixtures[0]),
      el("span", { className: "xp" }, `${p.xp.toFixed(1)} xP`)));
}

function pitch(players, marks = new Map(), onTap = null) {
  const draw = (p) => playerButton(p, marks.get(p.id), onTap);
  const starters = players.filter((p) => !p.bench);
  const field = el("div", { className: "pitch" });
  for (const pos of [1, 2, 3, 4]) {
    field.append(el("div", { className: "line" }, ...starters.filter((p) => p.pos === pos).map(draw)));
  }
  return el("div", {}, field, el("div", { className: "bench" }, ...players.filter((p) => p.bench).map(draw)));
}

// "GW14–18", or just "GW38" when there is only one week to look at.
const weeks = (first, last) => (last > first ? `GW${first}–${last}` : `GW${first}`);

// Label for a player's projected points over every week the model looks at.
const horizonLabel = () => (team.last_gw > team.gw ? `xP, next ${team.last_gw - team.gw + 1} GWs` : `xP, GW${team.gw}`);

const stat = (value, label) => el("div", { className: "stat" }, el("b", {}, String(value)), el("span", {}, label));

function status(message, isError = false) {
  const s = $("status");
  s.hidden = !message;
  s.textContent = message || "";
  s.className = isError ? "error" : "";
}

async function api(path, body) {
  const res = await fetch(path, body && {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
  });
  const data = await res.json().catch(() => null);
  if (!res.ok) {
    throw new Error(typeof data?.detail === "string" ? data.detail : "Something went wrong. Check your inputs.");
  }
  return data;
}

async function busy(button, message, work) {
  status(message);
  if (button) button.disabled = true;
  try {
    await work();
    status("");
  } catch (e) {
    status(e.message, true);
  } finally {
    if (button) button.disabled = false;
  }
}

function readId(input) {
  const value = input.value.trim();
  if (!/^\d{1,8}$/.test(value)) {
    status("IDs are numbers only.", true);
    return null;
  }
  return Number(value);
}

const store = {
  get(key) { try { return localStorage.getItem(`fplbot.${key}`); } catch { return null; } },
  set(key, value) { try { localStorage.setItem(`fplbot.${key}`, value); } catch { /* private mode */ } },
};

// ---- loading progress ----------------------------------------------------

// Fetch the shared data as soon as the page opens. Resolves to whether it worked; if it didn't,
// the next team request loads the data itself and shows any error.
let warm = api("/api/warm").then(() => true, () => false);

function step(id, state) {
  const item = $(`step-${id}`);
  item.className = state;
  item.firstElementChild.textContent = state === "done" ? "✓" : state === "active" ? "" : "○";
}

function emptyPitch() {
  const spots = (n) => Array.from({ length: n }, () => el("span", { className: "ghost" }));
  return [el("div", { className: "pitch" }, ...[1, 4, 4, 2].map((n) => el("div", { className: "line" }, ...spots(n)))),
    el("div", { className: "bench" }, ...spots(4))];
}

$("skeleton").append(...emptyPitch());

// ---- player cards --------------------------------------------------------

const cards = new Map();
function getCard(id) {
  if (!cards.has(id)) cards.set(id, api(`/api/player/${id}`).catch((e) => { cards.delete(id); throw e; }));
  return cards.get(id);
}

const PARTS = { appearance: "Playing time", attack: "Goals and assists", clean_sheet: "Clean sheet",
  conceded: "Goals conceded", saves: "Saves", defcon: "DefCon", bonus: "Bonus" };

function table(head, rows) {
  return el("table", {}, el("thead", {}, el("tr", {}, ...head.map((h) => el("th", {}, h)))),
    el("tbody", {}, ...rows.map((r) => el("tr", {}, ...r.map((c) => el("td", {}, String(c)))))));
}

function cardBody(c) {
  const season = c.season;
  const parts = Object.entries(c.breakdown).filter(([, v]) => Math.abs(v) >= 0.05);
  return [
    el("h3", {}, c.name),
    el("p", { className: "muted" }, `${c.club} · £${c.price.toFixed(1)}m · owned by ${season.owned_percent ?? "?"}%`),
    c.news ? el("p", { className: "news" }, c.news) : "",
    el("div", { className: "stats" }, stat(c.xp.toFixed(1), "xP next GW"), stat(c.xp_horizon.toFixed(1), horizonLabel()),
      stat(c.xmins, "expected mins"),
      c.defcon.threshold ? stat(c.defcon_xp.toFixed(1), "DefCon xP next GW") : ""),
    el("p", { className: "muted" }, c.defcon.threshold
      ? `DefCon: 2 points for ${c.defcon.threshold}+ defensive actions in a match. Averages ${c.defcon.per_90 ?? "?"} per 90.`
      : "Goalkeepers can't earn DefCon points."),
    el("h4", {}, "Recent gameweeks"),
    c.recent.length ? table(["GW", "Pts", "Mins", "xG", "xA", "DefCon"], c.recent.map((w) => [w.gw, w.points, w.minutes, w.xg.toFixed(2), w.xa.toFixed(2),
      c.defcon.threshold ? `${w.defcon}${w.defcon_hits ? " ✓" : ""}` : "–"]))
      : el("p", { className: "muted" }, "No matches yet."),
    el("h4", {}, "Where the xP comes from"),
    parts.length ? table(["From", "xP"], parts.map(([k, v]) => [PARTS[k] || k, v.toFixed(1)]))
      : el("p", { className: "muted" }, "No points projected this gameweek."),
    el("h4", {}, "Next matches"),
    table(["GW", "Opponent", "Team xG", "Clean sheet"], c.matches.map((m) => [m.gw, `${m.opponent} (${m.home ? "H" : "A"})`, m.team_goals.toFixed(1), `${Math.round(m.clean_sheet * 100)}%`])),
    el("h4", {}, "Season"),
    el("p", {}, `${season.points ?? "?"} points · ${season.points_per_game ?? "?"} per game · ${season.starts ?? "?"} starts · ${season.xg_per_90 ?? "?"} xG and ${season.xa_per_90 ?? "?"} xA per 90`),
    el("p", { className: "key" }, "xP = expected points · xG = expected goals · xA = expected assists"),
  ];
}

async function openCard(id, name) {
  document.body.classList.add("has-tapped");
  store.set("tapped", "1");
  const body = $("sheet-body");
  body.dataset.player = id;
  body.replaceChildren(el("h3", {}, name), el("p", { className: "muted" }, "Loading…"));
  if (!$("sheet").open) $("sheet").showModal();
  try {
    const c = await getCard(id);
    if (body.dataset.player === String(id)) body.replaceChildren(...cardBody(c));
  } catch (e) {
    if (body.dataset.player === String(id)) body.replaceChildren(el("h3", {}, name), el("p", {}, e.message));
  }
}

function versus(out, into) {
  const recent = (c, f) => c.recent.reduce((total, w) => total + f(w), 0);
  const rows = [
    ["xP this week", (c) => c.xp, 1], [horizonLabel(), (c) => c.xp_horizon, 1], ["Expected mins", (c) => c.xmins, 0], ["DefCon xP this week", (c) => c.defcon_xp, 1],
    ["Mins, last 5", (c) => recent(c, (w) => w.minutes), 0], ["Points, last 5", (c) => recent(c, (w) => w.points), 0],
    ["xG + xA, last 5", (c) => recent(c, (w) => w.xg + w.xa), 2],
    ["DefCon hits, last 5", (c) => recent(c, (w) => w.defcon_hits), 0],
  ];
  const cell = (v, other, dp) => el("td", { className: v > other ? "better" : "" }, v.toFixed(dp));
  return el("table", { className: "versus" },
    el("thead", {}, el("tr", {}, el("th", {}, out.name), el("th", {}, ""), el("th", {}, into.name))),
    el("tbody", {}, ...rows.map(([label, f, dp]) => el("tr", {}, cell(f(out), f(into), dp), el("td", {}, label), cell(f(into), f(out), dp)))));
}

// ---- lookup --------------------------------------------------------------

let league = null;

function renderLeague() {
  const term = $("league-search").value.trim().toLowerCase();
  const found = league.entries.filter((e) => `${e.team} ${e.manager}`.toLowerCase().includes(term));
  $("league-list").replaceChildren(...found.map((e) => el("button", { type: "button", onclick: () => showTeam(e.entry) },
    e.team, el("span", {}, e.manager))),
  found.length ? "" : el("p", { className: "muted" }, "No team matches that."));
}

async function showLeague(id, button) {
  await busy(button, "Looking up the league…", async () => {
    league = { ...(await api(`/api/league/${id}`)), id };
    $("league-name").textContent = league.name + (league.truncated ? " (first 50 teams)" : "");
    $("league-search").value = "";
    renderLeague();
    $("league").hidden = false;
    store.set("league", id);
    history.replaceState(null, "", `?league=${id}`);
  });
}

let team = null;
let loading = 0;

function showFinder(open) {
  $("lookup").hidden = !open;   // once a team is loaded its name and "Change" sit above the squad
  $("change").hidden = open;
}

// ---- picking players to sell ---------------------------------------------

const selling = new Set();
let squadMode = "stats";

function toggleSell(p) {
  if (!selling.delete(p.id)) selling.add(p.id);
  renderSquad();
}

// Why the current picks can't be solved, or "" if they can.
function sellProblem() {
  const free = Number($("ft").value);
  if (["wildcard", "freehit"].includes($("chip").value) || $("hits").checked || selling.size <= free) return "";
  return `You've picked ${selling.size} to sell but have ${free} free transfer(s). Sell fewer, or allow extra transfers for -4 points.`;
}

function renderSellSummary() {
  const chosen = team.players.filter((p) => selling.has(p.id));
  const problem = sellProblem();
  $("sell-summary").className = problem ? "problem" : "";
  $("sell-summary").replaceChildren(...(chosen.length
    ? [el("b", {}, "Selling: "), ...chosen.map((p) => el("button", { type: "button", className: "chip", ariaLabel: `Keep ${p.name}`, onclick: () => toggleSell(p) }, `${p.name} ✕`)),
      problem ? el("span", {}, problem) : ""]
    : [el("span", { className: "muted" }, "No one picked to sell: we'll choose for you.")]));
}

// Which gameweeks the suggestions will be based on.
function renderLooks() {
  $("looks-text").textContent = $("chip").value === "freehit"
    ? `Free Hit looks at the next gameweek (GW${team.gw}) only.`
    : `Looks at ${weeks(team.gw, team.last_gw)}${team.last_gw > team.gw ? ", with nearer weeks counting more" : " only"}.`;
}

function renderSquad() {
  const picking = squadMode === "sell";
  for (const b of $("mode").children) b.setAttribute("aria-pressed", String(b.dataset.mode === squadMode));
  $("squad-banner").textContent = picking ? "👆 TAP THE PLAYERS YOU WANT TO SELL" : "👆 TAP ANY PLAYER FOR THEIR STATS";
  $("squad-banner").classList.toggle("selling", picking);
  $("team-pitch").replaceChildren(pitch(team.players, new Map([...selling].map((id) => [id, "out"])), picking ? toggleSell : null));
  renderSellSummary();
}

async function showTeam(id, button) {
  const mine = ++loading;
  $("team-section").hidden = true;
  result = null;
  resultKey = null;
  pending = null;   // drop any suggestion still being solved for the previous team
  status("");
  if (button) button.disabled = true;
  step("data", "active");
  step("squad", "waiting");
  $("progress").hidden = false;
  try {
    // Waiting for the warm-up first means a cold server loads the shared data only once.
    const warmed = await warm;
    if (mine !== loading) return;
    if (warmed) step("data", "done");
    step("squad", "active");
    const loaded = await api(`/api/team/${id}`);
    if (mine !== loading) return;
    warm = Promise.resolve(true);   // a squad can't load without the data
    $("progress").hidden = true;
    team = loaded;
    $("league").hidden = true;
    showFinder(false);
    $("team-name").textContent = team.team_name;
    const deadline = new Date(team.deadline).toLocaleString(undefined, { weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
    $("team-sub").textContent = `${team.manager} · GW${team.gw} deadline ${deadline}`;
    $("team-stats").replaceChildren(stat(team.xp, `xP GW${team.gw}`), stat(`£${team.bank.toFixed(1)}m`, "bank"),
      stat(team.free_transfers, "free transfers"));
    $("ft").value = String(team.free_transfers);
    $("bank").value = team.bank.toFixed(1);
    $("chip").replaceChildren(el("option", { value: "" }, "None"),
      ...team.chips.map((c) => el("option", { value: c.code }, c.name)));
    $("notes").replaceChildren(...team.notes.map((n) => el("li", {}, n)));
    selling.clear();
    squadMode = "stats";
    renderSquad();
    renderLooks();
    $("team-section").hidden = false;
    store.set("team", id);
    history.replaceState(null, "", `?team=${id}`);
  } catch (e) {
    if (mine !== loading) return;   // a newer load owns the screen
    $("progress").hidden = true;
    status(e.message, true);
  } finally {
    if (button) button.disabled = false;
  }
}

// ---- screens -------------------------------------------------------------
// Two screens in one page. The address gets "#results" so swipe-back and the back button work,
// and everything typed on the first screen stays put.

let homeScroll = 0;

function showScreen(name) {
  const results = name === "results";
  if (results && $("screen-results").hidden) homeScroll = window.scrollY;
  $("screen-home").hidden = results;
  $("screen-results").hidden = !results;
  document.body.classList.toggle("on-results", results);
  window.scrollTo(0, results ? 0 : homeScroll);
}

function goToResults() {
  if (location.hash !== "#results") history.pushState({ results: true }, "", "#results");
  showScreen("results");
}

function goBack() {
  if (history.state?.results) history.back();
  else {
    history.replaceState(null, "", location.pathname + location.search);
    showScreen("home");
  }
}

window.addEventListener("popstate", () => showScreen(location.hash === "#results" && (result || pending) ? "results" : "home"));

// ---- suggestions ---------------------------------------------------------

const signed = (v) => `${v > 0 ? "+" : ""}${v.toFixed(1)}`;
const lastLooked = () => (result.horizon === 1 ? result.gw : result.team.last_gw);
const ahead = () => weeks(result.gw, lastLooked());
const scoreNote = () => `Score ranks each option on projected points in ${ahead()}${lastLooked() > result.gw ? " (nearer weeks count more)" : ""}, compared with saving your transfer.`;

function optionTitle(o) {
  if (o.roll) return "Save transfer";
  if (o.transfers.length > 2) return `${o.transfers.length} transfers`;
  return o.transfers.map((t) => t.in.name).join(" + ") + " in";
}

function who(p, direction, money) {
  return el("div", { className: `who ${direction}` },
    el("b", {}, `${direction === "in" ? "IN" : "OUT"} ${p.name}`),
    el("div", { className: "muted" }, `${p.club} · ${money}`),
    el("div", { className: "muted" }, `${p.xp.toFixed(1)} xP · ${p.fixtures[0]}`));
}

function transferRow(t) {
  const detail = el("div", {}, el("p", { className: "muted" }, "Loading the comparison…"));
  let asked = false;
  const compare = el("details", {}, el("summary", { className: "more" }, "Compare side by side"), detail);
  compare.addEventListener("toggle", () => {
    if (!compare.open || asked) return;
    asked = true;
    Promise.all([getCard(t.out.id), getCard(t.in.id)])
      .then(([out, into]) => detail.replaceChildren(versus(out, into)))
      .catch((e) => { asked = false; detail.replaceChildren(el("p", { className: "muted" }, e.message)); });
  });
  const statsButton = (p) => el("button", { type: "button", onclick: () => openCard(p.id, p.name) }, `See ${p.name}'s stats`);
  return el("div", { className: "transfer" },
    el("div", { className: "move" }, who(t.out, "out", `sells £${t.out.sell.toFixed(1)}m`),
      el("span", { className: "arrow" }, "→"), who(t.in, "in", `£${t.in.price.toFixed(1)}m`)),
    el("div", { className: "see" }, statsButton(t.out), statsButton(t.in)),
    compare);
}

function lineupNotes(o) {
  const l = o.lineup;
  const names = (list) => list.map((p) => p.name).join(", ");
  const lines = [];
  if (l.formation_before !== l.formation_after) lines.push(["Formation", `${l.formation_before} → ${l.formation_after}`, true]);
  else lines.push(["Formation", `stays ${l.formation_after}`]);
  if (l.promoted.length) lines.push(["Into the team", names(l.promoted)]);
  if (l.benched.length) lines.push(["To the bench", names(l.benched)]);
  if (l.new_on_bench.length) lines.push(["New signing on the bench", names(l.new_on_bench)]);
  lines.push(["Captain", l.captain.changed ? `${l.captain.from ?? "none"} → ${l.captain.to}` : `stays ${l.captain.to}`]);
  if (l.vice.changed) lines.push(["Vice", `${l.vice.from ?? "none"} → ${l.vice.to}`]);
  return el("div", { className: "lineup" }, el("h3", {}, "Your team this week"),
    ...lines.map(([label, text, loud]) => el("p", { className: loud ? "loud" : "" }, el("b", {}, `${label}: `), text)));
}

let result = null;
let resultKey = null;
let pending = null;
let selected = 0;
let writeUp = null;

function renderTabs() {
  $("tabs").replaceChildren(...result.options.map((o, i) => el("button", {
    type: "button", role: "tab", ariaSelected: String(i === selected), onclick: () => select(i),
  }, `${i === 0 ? "★ " : ""}${optionTitle(o)}`,
  el("small", {}, o.roll ? "keep your squad" : `${signed(o.gain)} vs saving`))));
}

function select(i) {
  selected = i;
  renderOption();
}

function renderOption() {
  const o = result.options[selected];
  renderTabs();
  const moves = o.roll
    ? [el("p", {}, "Make no transfer this week and keep it for later.")]
    : o.transfers.map(transferRow);
  const later = o.later.length
    ? el("p", { className: "muted" }, "Possible later moves: " + o.later.map((g) => `GW${g.gw} ${g.out.join(", ")} → ${g.in.join(", ")}`).join("; "))
    : "";
  $("option").replaceChildren(
    el("div", { className: "summary-line" },
      stat(o.xp, `xP GW${result.gw}`),
      o.roll ? "" : stat(signed(o.gain), `score vs saving, ${ahead()}`),
      stat(`£${o.bank_after.toFixed(1)}m`, "bank after"),
      o.hit ? stat(`-${o.hit}`, "points hit") : ""),
    el("p", { className: "key" }, scoreNote()),
    el("div", { className: "card narrow" }, ...moves, lineupNotes(o), later));
  const marks = (side, mark) => new Map(o.transfers.map((t) => [t[side].id, mark]));
  const after = marks("in", "in");
  for (const p of [...o.lineup.promoted, ...o.lineup.benched]) after.set(p.id, "moved");
  $("before").replaceChildren(pitch(result.team.players, marks("out", "out")));
  $("after-title").textContent = `After · ${o.lineup.formation_after} · ${o.xp} xP`;
  $("before-title").textContent = `Before · ${o.lineup.formation_before} · ${result.team.xp} xP`;
  $("after").replaceChildren(pitch(o.squad, after),
    el("p", { className: "key" }, "Green: new signing · Yellow: moved in or out of your starting team"));
  renderExplanation();
}

function showView(view) {
  $("compare").dataset.view = view;
  for (const b of $("switch").children) b.setAttribute("aria-pressed", String(b.dataset.view === view));
}

const gut = () => el("p", { className: "muted" }, "Only a suggestion: go with your gut.");

// The short take sits above the pitch; the detail for the chosen suggestion sits below it.
function renderExplanation() {
  const take = $("take");
  const detail = $("detail");
  detail.hidden = !writeUp;
  if (!writeUp) {
    take.replaceChildren(el("p", { className: "muted" }, "Writing the explanation…"));
    return;
  }
  take.replaceChildren(el("h3", {}, writeUp.headline), el("p", {}, writeUp.summary));
  detail.replaceChildren(
    writeUp.options[selected] ? el("p", {}, el("b", {}, "About this choice: "), writeUp.options[selected]) : "",
    writeUp.risk ? el("p", { className: "risk" }, writeUp.risk) : "",
    gut(),
    el("small", {}, writeUp.source === "template" ? "Automatic summary (AI not available right now)." : "Written by AI from our numbers."));
}

function settings() {
  return {
    entry: team.entry, chip: $("chip").value || null, free_transfers: Number($("ft").value),
    bank: Number($("bank").value), allow_hits: $("hits").checked, sell: [...selling].sort((a, b) => a - b),
  };
}

function setTitle() {
  $("asked").textContent = result.sell.length ? `You asked to sell: ${result.sell.join(", ")}` : "";
  $("results-title").textContent = `GW${result.gw} suggestions` + (result.chip_name ? ` · ${result.chip_name}` : "");
}

async function suggest() {
  if (sellProblem()) {
    renderSellSummary();
    $("sell-summary").scrollIntoView({ block: "center" });
    return;
  }
  const body = settings();
  const key = JSON.stringify(body);
  goToResults();
  if (key === resultKey && result) {   // nothing changed: show what we already have
    $("loading").hidden = true;
    $("results").hidden = false;
    setTitle();
    return;
  }
  if (pending === key) return;
  pending = key;
  result = null;
  resultKey = null;
  $("results").hidden = true;
  $("loading").hidden = false;
  $("loading").classList.remove("error");
  $("loading-text").textContent = "Testing transfer combinations…";
  $("asked").textContent = "";
  $("results-title").textContent = "Your suggestions";
  try {
    const mine = await api("/api/suggest", body);
    if (pending !== key) return;   // settings or team changed while we waited
    result = mine;
    resultKey = key;
    selected = 0;
    writeUp = null;
    setTitle();
    showView("after");
    renderOption();
    $("loading").hidden = true;
    $("results").hidden = false;
    // Slower than the numbers, so it fills in after the moves are on screen.
    api("/api/explain", body)
      .catch(() => ({ headline: "AI unavailable", summary: "The suggested moves still apply.", options: [], risk: "", source: "template" }))
      .then((text) => {
        if (result !== mine) return;
        writeUp = text;
        if (text.source === "template") resultKey = null;   // try the AI again next time
        renderExplanation();
      });
  } catch (e) {
    if (pending !== key) return;
    $("loading").classList.add("error");
    $("loading-text").textContent = `${e.message} Go back and try again.`;
  } finally {
    if (pending === key) pending = null;
  }
}

$("league-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = readId($("league-id"));
  if (id) showLeague(id, e.submitter);
});
$("team-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const id = readId($("team-id"));
  if (id) showTeam(id, e.submitter);
});
$("suggest-form").addEventListener("submit", (e) => {
  e.preventDefault();
  suggest();
});
$("mode").addEventListener("click", (e) => { if (e.target.dataset.mode) { squadMode = e.target.dataset.mode; renderSquad(); } });
for (const id of ["ft", "chip", "hits"]) $(id).addEventListener("change", renderSellSummary);
$("chip").addEventListener("change", renderLooks);
$("change").addEventListener("click", () => {
  showFinder(true);
  $("lookup").scrollIntoView({ block: "start" });
});
$("back").addEventListener("click", goBack);
$("league-search").addEventListener("input", renderLeague);
$("share").addEventListener("click", async () => {
  const link = `${location.origin}${location.pathname}?league=${league.id}`;
  try {
    await navigator.clipboard.writeText(link);
    $("share").textContent = "Copied ✓";
  } catch {
    window.prompt("Copy this link", link);   // clipboard needs https or localhost
  }
});
$("switch").addEventListener("click", (e) => { if (e.target.dataset.view) showView(e.target.dataset.view); });
$("sheet-close").addEventListener("click", () => $("sheet").close());
$("sheet").addEventListener("click", (e) => { if (e.target === $("sheet")) $("sheet").close(); });  // backdrop

// Shareable links: ?league=ID or ?team=ID (add &suggest=1 to run straight away).
// With neither, reopen the team this device used last.
if (store.get("tapped")) document.body.classList.add("has-tapped");
if (location.hash) history.replaceState(null, "", location.pathname + location.search);   // a reload starts at screen one
const params = new URLSearchParams(location.search);
const numeric = (v) => (/^\d{1,8}$/.test(v || "") ? Number(v) : null);
const fromLink = { team: numeric(params.get("team")), league: numeric(params.get("league")) };
const savedLeague = fromLink.league || numeric(store.get("league"));
if (savedLeague) $("league-id").value = savedLeague;
const startTeam = fromLink.team || (fromLink.league ? null : numeric(store.get("team")));
if (startTeam) {
  showTeam(startTeam).then(() => { if (params.get("suggest") === "1" && team) suggest(); });
} else if (fromLink.league) {
  showLeague(fromLink.league);
}
