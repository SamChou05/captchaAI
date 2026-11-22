"use strict";

const byId = id => document.getElementById(id);
const study = new URLSearchParams(location.search).get("study") === "1";
const slots = ["A", "B", "C", "D"];
const photos = byId("photos");
const options = byId("options");
const responses = byId("responses");
let session = null;
let queue = [];
let position = 0;
let started = null;
let display = null;

function shuffle(values) {
  const copy = [...values];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function lineup(groups, four) {
  return groups.map(group => ({group, order: shuffle(four ? slots : catalog.pairs[group])}));
}

function startStudy() {
  if (session) return;
  const four = Math.random() < 0.5;
  const code = crypto.getRandomValues(new Uint32Array(2)).join("-");
  session = {
    protocol: "refsr-tap-v1",
    run: code,
    consent: true,
    prior_play: byId("prior").checked,
    arm: four ? "four" : "pair",
    trials: [],
  };
  queue = lineup(shuffle([
    ...shuffle(catalog.close).slice(0, 6),
    ...shuffle(catalog.controls).slice(0, 2),
  ]), four);
  byId("consent").hidden = byId("modes").hidden = true;
  byId("skip").hidden = byId("end").hidden = false;
  byId("equalLabel").textContent = four ? "All equal" : "Look equal";
  byId("modeName").textContent = "Study mode";
  document.body.classList.add("studying");
  showPhoto();
}

function picture(group, slot, alt) {
  const img = new Image(512, 512);
  img.alt = alt;
  img.draggable = false;
  img.src = "images/" + group + "-" + slot + ".png";
  return img;
}

function candidate(group, slot, index) {
  const button = document.createElement("button");
  const caption = document.createElement("span");
  caption.className = "caption";
  const letter = document.createElement("b");
  letter.textContent = slots[index];
  caption.append(letter, "Restoration");
  button.append(caption, picture(group, slot, ""));
  button.setAttribute("aria-label", "Choose restoration " + slots[index]);
  button.onclick = event => answer(slot, event);
  return button;
}

function fullyVisible() {
  const viewport = window.visualViewport;
  const left = viewport?.offsetLeft ?? 0;
  const top = viewport?.offsetTop ?? 0;
  const width = viewport?.width ?? window.innerWidth;
  const height = viewport?.height ?? window.innerHeight;
  return [...photos.querySelectorAll("img")].every(img => {
    const rect = img.getBoundingClientRect();
    return rect.left >= left && rect.top >= top &&
      rect.right <= left + width && rect.bottom <= top + height;
  });
}

function enableChoices(ready) {
  for (const button of document.querySelectorAll(".options button, .response button")) {
    button.disabled = !ready;
  }
}

async function showPhoto(retried = false) {
  const trial = queue[position];
  const {group, order} = trial;
  byId("trial").hidden = responses.hidden = byId("loading").hidden = false;
  byId("result").hidden = byId("error").hidden = true;
  byId("loading").textContent = "Preparing photo…";
  const count = study ? (position + 1) + " of 8" : String(position + 1).padStart(2, "0");
  byId("counter").textContent = "Photo " + count;
  photos.classList.add("pending");
  byId("original").replaceChildren(picture(group, "LR", "Blurry original"));
  options.replaceChildren(...order.map((slot, i) => candidate(group, slot, i)));
  enableChoices(false);
  window.scrollTo(0, 0);
  try {
    await Promise.all([...photos.querySelectorAll("img")].map(img => img.decode()));
  } catch {
    if (queue[position] !== trial) return;
    byId("loading").hidden = true;
    byId("error").hidden = false;
    byId("retry").focus();
    return;
  }
  requestAnimationFrame(() => {
    if (queue[position] !== trial) return;
    photos.classList.remove("pending");
    byId("loading").hidden = true;
    enableChoices(true);
    if (!study) byId("studyLink").href = "index.html?study=1&prior=1";
    if (study || position || retried) byId("instruction").focus({preventScroll: true});
    if (study) {
      display = {
        candidate_px: options.querySelector("img").clientWidth,
        original_px: byId("original").querySelector("img").clientWidth,
        fully_visible: fullyVisible(),
        interrupted: document.hidden || !document.hasFocus(),
        retried,
      };
    }
    started = performance.now();
  });
}

function feedback(group, order, choice) {
  const {scores, ranks} = catalog.feedback[group];
  const [i, j] = order.map(slot => slots.indexOf(slot));
  const specialist = scores[i] === scores[j] ? "The specialist model scored them equally."
    : "The specialist model favored " + (scores[i] > scores[j] ? "A" : "B") + ".";
  const index = order.indexOf(choice);
  let title, detail;
  if (index >= 0) {
    const winner = slots.indexOf(choice);
    const other = index === 0 ? j : i;
    const votes = ranks.filter(row => row[winner] < row[other]).length;
    title = "You picked restoration " + slots[index];
    detail = votes + " of 3 reviewers ranked it higher in a set of four.";
    options.children[index].classList.add("chosen");
  } else if (choice === "equal") {
    title = "They looked equal to you";
    detail = ranks.filter(row => row[i] === row[j]).length +
      " of 3 reviewers tied these two in a set of four.";
  } else {
    title = "You were unsure";
    detail = ranks.filter(row => row[i] < row[j]).length +
      " of 3 reviewers ranked A above B in a set of four.";
  }
  byId("picked").textContent = title;
  byId("verdict").textContent = detail + " " + specialist;
  responses.hidden = true;
  byId("result").hidden = false;
  byId("picked").focus();
}

function answer(choice, event) {
  if (started === null || event.detail > 1 || event.timeStamp < started) return;
  const elapsed = Math.round(performance.now() - started);
  started = null;
  enableChoices(false);
  const trial = queue[position];
  if (!study) {
    feedback(trial.group, trial.order, choice);
    return;
  }
  session.trials.push({...trial, choice, elapsed_ms: elapsed, ...display});
  position++;
  if (position === queue.length) {
    byId("trial").hidden = byId("end").hidden = true;
    byId("complete").hidden = false;
    const skipped = session.trials.filter(t => t.choice === "skip").length;
    byId("summary").textContent = "You finished all eight rounds." +
      (skipped ? " You skipped " + skipped + "." : "");
    byId("thanks").focus();
    return;
  }
  photos.classList.add("pending");
  byId("loading").hidden = false;
  byId("loading").textContent = choice === "skip" ? "Photo skipped" : "Choice recorded";
  // Keep a second tap on the same photo out of the next response window.
  setTimeout(() => { if (session) showPhoto(); }, 350);
}

function download() {
  if (session?.trials.length !== 8) return;
  const blob = new Blob([JSON.stringify(session, null, 2)], {type: "application/json"});
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = "restoration-" + session.run + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

function interrupt() {
  if (started !== null && display) display.interrupted = true;
}
document.addEventListener("visibilitychange", interrupt);
window.addEventListener("blur", interrupt);
window.addEventListener("resize", interrupt);
window.visualViewport?.addEventListener("resize", interrupt);
window.addEventListener("pagehide", () => { session = null; queue = []; started = null; });
window.addEventListener("pageshow", e => { if (e.persisted) location.reload(); });
byId("start").onclick = startStudy;
byId("end").onclick = () => { session = null; queue = []; started = null; location.reload(); };
byId("retry").onclick = () => showPhoto(true);
byId("save").onclick = download;
for (const value of ["equal", "unsure", "skip"]) {
  byId(value).onclick = e => answer(value, e);
}
byId("next").onclick = () => {
  position++;
  if (position === queue.length) {
    queue = lineup(catalog.free, false);
    position = 0;
  }
  showPhoto();
};
byId(study ? "studyLink" : "freeLink").setAttribute("aria-current", "page");
if (typeof catalog === "undefined") {
  byId("missing").hidden = false;
} else if (study) {
  byId("prior").checked = new URLSearchParams(location.search).get("prior") === "1";
  byId("consent").hidden = false;
} else {
  queue = lineup(catalog.free, false);
  showPhoto();
}
