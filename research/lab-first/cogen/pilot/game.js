"use strict";
const el = id => document.getElementById(id);
const deck = JSON.parse(el("data").textContent);
const letter = n => String.fromCharCode(65 + n);
const original = Array.from({length: 10}, (_, i) => i);
let phase, row, visible, response, readyAt, run;
let mode = 4;
let freeIndex = 0;
let seen = false;
let version = 0;

function show(id, title) {
  for (const section of ["game", "consent", "ratings"]) el(section).hidden = section !== id;
  el("study-link").hidden = id !== "game" || Boolean(run);
  el("leave").hidden = !run;
  el("leave").textContent = phase === "result" ? "Finish study" : "End & discard";
  if (title) {
    window.scrollTo(0, 0);
    el(title).focus({preventScroll:true});
  }
}

function route() {
  ++version;
  run = null;
  response = null;
  readyAt = null;
  el("survey").reset();
  if (location.hash === "#study") {
    phase = "consent";
    show("consent", "consent-title");
    el("prior").checked = seen;
  } else {
    freePlay(false);
  }
}

function freePlay(focus=true) {
  row = deck.demo[freeIndex];
  play(mode, focus);
}

function begin() {
  if (phase !== "consent") return;
  // Eight independent random bits select one of 128 rows and one of two arms.
  const draw = crypto.getRandomValues(new Uint8Array(1))[0];
  const index = draw & 127;
  const count = (draw & 128) ? 10 : 4;
  row = deck.study[index];
  run = {
    protocol: "paper-shapes-v1", consent: true, prior_play: el("prior").checked,
    prior_view_in_tab: seen, item_id: row.id, manifest_index: index, options: count,
    interrupted: false
  };
  play(count, true);
}

async function play(count, focus) {
  const current = ++version;
  phase = "loading";
  readyAt = null;
  response = null;
  visible = count === 4 ? row.quick : original;
  el("game").classList.toggle("ten", count === 10);
  el("game").classList.toggle("study", Boolean(run));
  el("play-label").textContent = run ? "Study round" : "Free play";
  el("modes").hidden = Boolean(run);
  for (const button of el("modes").children) {
    button.setAttribute("aria-pressed", String(Number(button.value) === count));
  }
  el("stimulus").style.visibility = "hidden";
  el("actions").hidden = false;
  el("feedback").hidden = el("saved").hidden = true;
  el("saved").textContent = el("verdict").textContent = "";
  el("last-key").textContent = letter(count - 1);
  el("clue").textContent = row.clue;
  el("options").replaceChildren(...visible.map((slot, i) => {
    const button = document.createElement("button");
    button.className = "tile";
    button.setAttribute("aria-label", "Shape " + letter(i));
    button.setAttribute("aria-keyshortcuts", letter(i));
    button.dataset.slot = slot;
    button.innerHTML = '<kbd>' + letter(i) + '</kbd>' + deck.art[row.context[slot]];
    return button;
  }));
  show("game", focus ? "instruction" : null);
  // All polygons are inline. Reveal the clue and tiles together after font
  // layout, on a visible animation frame. Discard stale navigation callbacks.
  await document.fonts.ready;
  function reveal() {
    if (current !== version) return;
    if (document.hidden) {
      document.addEventListener("visibilitychange", () => requestAnimationFrame(reveal), {once:true});
      return;
    }
    if (run) {
      run.displayed_slots = [...visible];
      const bounds = el("stimulus").getBoundingClientRect();
      run.fit_on_screen = bounds.top >= 0 && bounds.bottom <= window.innerHeight;
      run.tile_width_px = Math.round(el("options").firstElementChild.getBoundingClientRect().width);
    }
    el("stimulus").style.visibility = "visible";
    seen = true;
    readyAt = performance.now();
    phase = "playing";
  }
  requestAnimationFrame(reveal);
}

function answer(kind, slot=null) {
  if (phase !== "playing" || document.hidden) return;
  const elapsed = performance.now() - readyAt;
  phase = "answered";
  response = {type:kind, slot};
  if (run) {
    run.response = kind;
    run.chosen_slot = slot;
    run.latency_ms = Math.round(elapsed);
    phase = "rating";
    show("ratings", "ratings-title");
  } else if (kind === "skip") {
    advance();
  } else {
    feedback();
  }
}

function feedback() {
  phase = "result";
  show("game", run ? "instruction" : null);
  for (const button of el("options").children) {
    button.disabled = true;
    const slot = Number(button.dataset.slot);
    const match = slot === row.target;
    if (match || slot === response.slot) {
      const text = match ? "Match" : "Your pick";
      button.classList.add(match ? "match" : "picked");
      const badge = document.createElement("span");
      badge.className = "badge";
      badge.textContent = text;
      button.append(badge);
      button.setAttribute("aria-label", button.getAttribute("aria-label") + ", " + text);
    }
  }
  const option = letter(visible.indexOf(row.target));
  el("verdict").textContent = response.slot === row.target ?
    "You found the match!" : "The intended shape is " + option + ".";
  el("actions").hidden = true;
  el("feedback").hidden = false;
  el("next").hidden = Boolean(run);
  el("download").hidden = !run;
  el(run ? "verdict" : "next").focus({preventScroll:true});
}

function advance() {
  freeIndex = (freeIndex + 1) % deck.demo.length;
  freePlay();
}

function finishRatings(skip) {
  if (!run || phase !== "rating") return;
  const data = new FormData(el("survey"));
  run.clarity = skip ? null : Number(data.get("clarity"));
  run.enjoyment = skip ? null : Number(data.get("enjoyment"));
  run.target_slot = row.target;
  run.matched = response.slot === row.target;
  feedback();
}

function download() {
  if (!run || phase !== "result") return;
  const blob = new Blob([JSON.stringify(run, null, 2) + "\n"], {type:"application/json"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "paper-shapes-" + run.item_id + "-" + run.options + ".json";
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
  el("saved").hidden = false;
  el("saved").textContent = "Download requested. Finish study to clear this tab.";
}

for (const name of ["clarity","enjoyment"]) {
  for (let v=1; v<=5; v++) {
    const label = document.createElement("label");
    label.innerHTML = '<input required type="radio" name="' + name + '" value="' + v + '"><span>' + v + '</span>';
    el(name).append(label);
  }
}
for (const button of el("modes").children) button.onclick = () => {
  if (run || mode === Number(button.value)) return;
  mode = Number(button.value);
  freePlay(false);
};
el("options").onclick = event => {
  const button = event.target.closest("button");
  if (button) answer("choice", Number(button.dataset.slot));
};
el("unsure").onclick = () => answer("unsure");
el("skip").onclick = () => answer("skip");
el("next").onclick = () => { if (phase === "result" && !run) advance(); };
el("begin").onclick = begin;
el("leave").onclick = route;
el("decline").onclick = () => { location.hash=""; };
el("survey").onsubmit = event => {event.preventDefault(); finishRatings(false);};
el("skip-ratings").onclick = () => finishRatings(true);
el("download").onclick = download;
window.addEventListener("keydown", e => {
  if (phase !== "playing" || e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.key.length !== 1) return;
  const index = e.key.toUpperCase().charCodeAt(0) - 65;
  if (index >= 0 && index < visible.length) {
    e.preventDefault();
    answer("choice",visible[index]);
  }
});
const interrupt = () => { if (run && phase === "playing") run.interrupted = true; };
window.addEventListener("blur",interrupt);
window.addEventListener("resize",interrupt);
document.addEventListener("visibilitychange",interrupt);
window.addEventListener("hashchange",route);
window.addEventListener("pagehide",() => {run=null; response=null; ++version; phase="inactive";});
window.addEventListener("pageshow",e=>{if (e.persisted) route();});
route();
