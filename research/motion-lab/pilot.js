(() => {
  "use strict";
  const games = globalThis.MotionGames;
  const names = ["handoff", "ferry", "signal"];
  const modes = {
    live: [
      "Continuous",
      "Drag in the scene to start steering, or start the round and use ← →. You have 2.4 seconds.",
    ],
    paused: [
      "Three choices",
      "Set a position by dragging or using ← →. Confirm each of three moves at your pace.",
    ],
    timed: [
      "Timed choices",
      "Set a position by dragging or using ← →. Each of three moves locks after 0.8 seconds.",
    ],
  };
  const get = (id) => document.getElementById(id);
  const field = get("scene"),
    slider = get("position");
  const history = [get("old"), get("near")];
  const buttons = new Map();
  const held = new Set();
  const hz = 30,
    total = 72,
    span = 24;
  const now = () => performance.now();
  const round = (value) => Math.round(value * 100) / 100;
  const clamp = (x) => Math.max(0, Math.min(1, x));
  const rand = (n) => Math.floor(Math.random() * n);
  let selected = "handoff",
    session = null,
    trial,
    view,
    animation,
    pointer = null;
  const stepMode = () => trial.mode !== "live";
  const running = () => view === "lab" && trial?.phase === "running";

  function shuffle(items) {
    for (let i = items.length - 1; i > 0; i--) {
      const j = rand(i + 1);
      [items[i], items[j]] = [items[j], items[i]];
    }
    return items;
  }
  function assign(mode) {
    const plan = [];
    for (const game of names) {
      const seeds = shuffle(Array.from({ length: 12 }, (_, i) => 910001 + i));
      for (const level of [0, 1])
        for (const variant of [0, 1])
          plan.push({ game, seed: seeds.pop(), level, variant, mode });
    }
    return shuffle(plan);
  }
  function fresh() {
    let seed = 1001 + rand(20);
    if (seed === trial?.config.seed) seed = seed === 1020 ? 1001 : seed + 1;
    return {
      game: selected,
      seed,
      level: Number(get("level").value),
      variant: rand(2),
      mode: get("mode").value,
    };
  }
  function show(section) {
    view = section;
    for (const id of ["lab", "setup", "done"]) get(id).hidden = id !== section;
    const study = Boolean(session) || section === "setup";
    get("free").setAttribute("aria-pressed", !study);
    get("study").setAttribute("aria-pressed", study);
    get("practice").hidden = Boolean(session);
    get("study-info").hidden = !session;
  }
  function lockMenu(locked) {
    for (const key of ["level", "mode"]) get(key).disabled = locked;
    for (const button of buttons.values()) button.disabled = locked;
    get("free").disabled = get("study").disabled = locked || Boolean(session);
  }
  function draw(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, 360, 240);
    ctx.save();
    try {
      trial.game.draw(ctx, trial.state);
    } finally {
      ctx.restore();
    }
  }
  function progress(ticks) {
    get("fill").style.width = (100 * ticks) / total + "%";
  }
  function choose(x) {
    trial.x = clamp(x);
    slider.value = String(trial.x);
  }
  function stop() {
    cancelAnimationFrame(animation);
    held.clear();
    if (pointer !== null && field.hasPointerCapture(pointer))
      field.releasePointerCapture(pointer);
    pointer = null;
    slider.disabled = true;
  }
  function load(config, focus = true) {
    stop();
    show("lab");
    const { game, seed, level, variant, mode } = config;
    const mechanic = games[game];
    trial = {
      config,
      mode,
      game: mechanic,
      phase: "ready",
      tick: 0,
      x: 0.5,
      start: null,
      state: mechanic.create(seed, level, variant),
    };
    // Free play has no persistent response or action buffer.
    if (session)
      trial.log = {
        ...config,
        trial: session.records.length + 1,
        attempt: 1,
        actions: [],
        decisions: [],
        tickTimesMs: [],
        observationTimesMs: [],
        promptToStartMs: null,
      };
    get("title").textContent = mechanic.title;
    get("instruction").textContent = mechanic.instruction;
    for (const [key, b] of buttons)
      b.setAttribute("aria-pressed", key === game);
    get("cover").hidden = !session;
    get("cover").textContent =
      mode === "live" ? "Drag here to start" : "Scene opens on start";
    get("history").hidden = true;
    get("frames").classList.toggle("steps", false);
    if (!session) draw(field);
    else {
      field.getContext("2d").clearRect(0, 0, 360, 240);
      get("round").textContent =
        "Round " + (session.records.length + 1) + " of 12";
      get("assigned").textContent = modes[mode][0];
    }
    get("hint").textContent = modes[mode][1];
    get("action").hidden = false;
    get("action").textContent = "Start round";
    get("status").textContent = "";
    get("repeat").hidden = true;
    get("skip").hidden = false;
    choose(0.5);
    progress(0);
    lockMenu(false);
    trial.prompt = now();
    if (focus) get("action").focus({ preventScroll: true });
  }
  function finish(outcome, reason = null) {
    if (!trial || trial.phase === "ended") return;
    const end = now();
    const result =
      outcome === "complete" ? trial.game.result(trial.state) : null;
    trial.phase = "ended";
    stop();
    lockMenu(false);
    if (session) {
      session.records.push({
        ...trial.log,
        outcome,
        reason,
        result,
        success: result?.success ?? null,
        ticks: trial.tick,
        elapsedMs: trial.start === null ? null : round(end - trial.start),
        promptToEndMs: round(end - trial.prompt),
      });
      delete trial.log;
    }
    get("action").hidden = false;
    get("action").textContent =
      session?.records.length === 12 ? "View results" : "Next round";
    get("skip").hidden = true;
    get("repeat").hidden = Boolean(session);
    get("status").textContent = result
      ? result.success
        ? "Goal reached."
        : "Goal missed."
      : outcome === "skipped"
        ? "Round skipped."
        : "Round interrupted.";
    get("action").focus({ preventScroll: true });
  }
  function advanceTick(x, time) {
    trial.game.step(trial.state, x);
    trial.tick++;
    trial.log?.actions.push(x);
    trial.log?.tickTimesMs.push(round(time - trial.start));
  }
  function observe() {
    const t = trial.tick;
    draw(field);
    if (!t) for (const h of history) draw(h);
    get("old-label").textContent = "Frame " + Math.max(0, t - 8);
    get("near-label").textContent = "Frame " + Math.max(0, t - 4);
    trial.observed = now();
    if (t === total) return;
    trial.log?.observationTimesMs.push(round(trial.observed - trial.start));
    get("status").textContent = "Move " + (t / span + 1) + " of 3 · Frame " + t;
  }
  function commit(time) {
    const { tick, x } = trial;
    trial.log?.decisions.push({
      tick,
      frames: [Math.max(0, tick - 8), Math.max(0, tick - 4), tick],
      x,
      atMs: round(time - trial.start),
      decisionMs: round(time - trial.observed),
    });
    // Draw only the snapshots at the next observation. Intermediate states
    // are stepped synchronously, without exposing them to the participant.
    for (let i = 1; i <= span; i++) {
      advanceTick(x, time);
      if (i === span - 8) draw(history[0]);
      if (i === span - 4) draw(history[1]);
    }
    observe();
    progress(trial.tick);
    if (trial.tick === total) finish("complete");
  }
  function start() {
    if (document.hidden) return;
    stop();
    lockMenu(true);
    trial.phase = "running";
    trial.start = now();
    trial.lastFrame = trial.start;
    if (trial.log)
      trial.log.promptToStartMs = round(trial.start - trial.prompt);
    get("cover").hidden = true;
    get("history").hidden = !stepMode();
    get("frames").classList.toggle("steps", stepMode());
    slider.disabled = false;
    slider.focus({ preventScroll: true });
    if (stepMode()) observe();
    else {
      draw(field);
      get("status").textContent = "Steer now";
    }
    get("action").hidden = trial.mode !== "paused";
    get("action").textContent = "Confirm move";
    animation = requestAnimationFrame(frame);
  }
  function frame() {
    if (!running()) return;
    const t = now(),
      dt = t - trial.lastFrame;
    trial.lastFrame = t;
    if (trial.mode !== "paused" && dt > 120) {
      finish("interrupted", "frame-stall");
      return;
    }
    const direction =
      Number(held.has("ArrowRight")) - Number(held.has("ArrowLeft"));
    if (direction) choose(trial.x + (direction * Math.min(dt, 40)) / 850);
    if (trial.mode !== "paused") {
      const due = Math.min(total, Math.floor(((t - trial.start) * hz) / 1000));
      if (stepMode()) {
        if (due >= trial.tick + span) commit(t);
      } else if (due > trial.tick) {
        while (trial.tick < due) advanceTick(trial.x, t);
        draw(field);
        if (trial.tick === total) finish("complete");
      }
      progress(due);
    }
    if (running()) animation = requestAnimationFrame(frame);
  }
  function advance() {
    if (!session) {
      load(fresh());
      return;
    }
    if (session.records.length < session.plan.length) {
      load(session.plan[session.records.length]);
      return;
    }
    show("done");
    const count = (key) =>
      session.records.filter((r) => r.outcome === key).length;
    get("summary").textContent =
      count("complete") +
      " completed · " +
      count("skipped") +
      " skipped · " +
      count("interrupted") +
      " interrupted";
    get("save").focus();
  }
  function discard() {
    session = null;
    get("consent").checked = false;
    get("begin").disabled = true;
    load(fresh());
  }
  for (const key of ["mode", "study-mode"])
    for (const [id, [name]] of Object.entries(modes))
      get(key).add(new Option(name, id));
  for (const name of names) {
    const b = document.createElement("button");
    b.textContent = games[name].title;
    b.onclick = () => {
      selected = name;
      load(fresh(), false);
    };
    buttons.set(name, b);
    get("games").append(b);
  }
  get("level").onchange = get("mode").onchange = () => load(fresh(), false);
  get("free").onclick = () => load(fresh(), false);
  get("study-mode").onchange = () =>
    (get("study-hint").textContent = modes[get("study-mode").value][1]);
  get("study").onclick = () => {
    show("setup");
    get("consent").checked = false;
    get("begin").disabled = true;
    get("study-mode").value = get("mode").value;
    get("study-mode").onchange();
  };
  get("consent").onchange = () =>
    (get("begin").disabled = !get("consent").checked);
  get("begin").onclick = () => {
    if (!get("consent").checked || session) return;
    const mode = get("study-mode").value;
    session = { mode, plan: assign(mode), records: [] };
    advance();
  };
  get("action").onclick = () => {
    if (trial.phase === "ready") start();
    else if (trial.phase === "ended") advance();
    else if (trial.mode === "paused") commit(now());
  };
  get("repeat").onclick = () => {
    if (!session) load(trial.config);
  };
  get("skip").onclick = () => finish("skipped");
  get("discard").onclick = get("clear").onclick = discard;
  get("save").onclick = () => {
    if (!session || view !== "done") return;
    const data = {
      study: "motion-lab-v1",
      consent: true,
      hz,
      total,
      mode: session.mode,
      records: session.records,
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "motion-lab.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  slider.oninput = () => {
    if (running()) choose(Number(slider.value));
  };
  function point(e) {
    const box = field.getBoundingClientRect();
    choose((e.clientX - box.left) / box.width);
  }
  field.onpointerdown = (e) => {
    if (!e.isPrimary || e.button !== 0) return;
    if (view === "lab" && trial.phase === "ready" && trial.mode === "live")
      start();
    if (!running()) return;
    pointer = e.pointerId;
    field.setPointerCapture(pointer);
    point(e);
  };
  field.onpointermove = (e) => {
    if (pointer === e.pointerId && running()) point(e);
  };
  field.onpointerup = (e) => {
    if (pointer === e.pointerId) {
      if (running()) point(e);
      pointer = null;
    }
  };
  field.onlostpointercapture = () => (pointer = null);
  field.onpointercancel = (e) => {
    if (pointer === e.pointerId && running())
      finish("interrupted", "pointer-cancel");
  };
  document.addEventListener("keydown", (e) => {
    if (!running() || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      if (!held.has(e.key))
        choose(trial.x + (e.key === "ArrowLeft" ? -0.025 : 0.025));
      held.add(e.key);
    } else if (
      trial.mode === "paused" &&
      e.key === "Enter" &&
      e.target === slider
    ) {
      e.preventDefault();
      if (!e.repeat) commit(now());
    }
  });
  document.addEventListener("keyup", (e) => held.delete(e.key));
  const interrupt = (reason) => {
    if (running()) finish("interrupted", reason);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) interrupt("hidden");
  });
  window.addEventListener("blur", () => interrupt("focus-lost"));
  window.addEventListener("pagehide", () => {
    if (session) discard();
  });
  load(fresh(), false);
})();
