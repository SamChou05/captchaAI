(() => {
  "use strict";
  const names = {
    left: "Step left",
    right: "Step right",
    forward: "Move forward",
    backward: "Move back",
    turn_left: "Turn left",
    turn_right: "Turn right",
    tilt_up: "Tilt up",
    tilt_down: "Tilt down",
  };
  const glyphs = {
    left: "←",
    right: "→",
    forward: "↑",
    backward: "↓",
    turn_left: "↶",
    turn_right: "↷",
    tilt_up: "⤒",
    tilt_down: "⤓",
  };
  const modes = {
    opposites: "Opposites",
    subtle: "Step or turn",
    eight: "All eight",
  };
  const opposites = [
    ["left", "right"],
    ["forward", "backward"],
    ["turn_left", "turn_right"],
    ["tilt_up", "tilt_down"],
  ];
  const subtle = [
    ["left", "turn_left"],
    ["right", "turn_right"],
  ];
  const catalog = globalThis.JoystickClips;
  const all = Object.keys(names);
  const kinds = ["reference", "generated"];
  const get = (id) => document.getElementById(id);
  const now = () => performance.now(),
    ms = Math.round;
  const seen = new Set(),
    scenes = new Set(),
    plays = new Set();
  let session = null,
    view,
    trial,
    video,
    mode = "opposites",
    count = 0;
  let state = "ready",
    raf = null,
    cb = null;
  const formatButtons = [...get("formats").querySelectorAll("button")];
  function shuffle(items) {
    const a = [...items];
    for (let i = a.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [a[i], a[j]] = [a[j], a[i]];
    }
    return a;
  }
  function options(action, format) {
    if (format === "eight") return all;
    return (format === "subtle" ? subtle : opposites).find((pair) =>
      pair.includes(action),
    );
  }
  function item(c, format) {
    return {
      clip: c,
      format,
      options:
        format === "eight" ? [...all] : shuffle(options(c.action, format)),
    };
  }
  function show(section) {
    view = section;
    for (const key of ["game", "setup", "done"])
      get(key).hidden = section !== key;
    const study = section !== "game" || Boolean(session);
    get("study").setAttribute("aria-pressed", study);
    get("practice").setAttribute("aria-pressed", !study);
    get("discard").hidden = !session;
  }
  function lockNav(playing) {
    get("practice").disabled = get("study").disabled =
      playing || Boolean(session);
  }
  // Match actions across sources. Select six distinct commands without repeating
  // a clip, prioritizing fresh scenes. Optimize ties by randomized candidate order.
  const common = all.filter((a) =>
    kinds.every((k) => catalog.some((c) => c.action === a && c.kind === k)),
  );
  function plan() {
    let chosen = [],
      best = Infinity;
    for (let attempt = 0; attempt < 40; attempt++) {
      const unassigned = new Set(shuffle(common));
      const used = new Set(scenes);
      const trialList = [];
      let cost = 0;
      for (const f of ["subtle", "opposites", "eight"]) {
        const matched =
          f === "subtle" &&
          shuffle(subtle).find((pair) => pair.every((a) => unassigned.has(a)));
        const selected =
          matched || [...unassigned].filter((a) => options(a, f)).slice(0, 2);
        for (const a of selected) {
          unassigned.delete(a);
          for (const k of kinds) {
            const eligible = shuffle(
              catalog.filter((c) => c.kind === k && c.action === a),
            );
            const score = (c) =>
              Number(seen.has(c.id)) * 10 + Number(used.has(c.scene));
            eligible.sort((a, b) => score(a) - score(b));
            cost += score(eligible[0]);
            used.add(eligible[0].scene);
            trialList.push(item(eligible[0], f));
          }
        }
      }
      if (cost < best) {
        chosen = trialList;
        best = cost;
      }
      if (!cost) break;
    }
    return shuffle(chosen);
  }
  function markSeen() {
    seen.add(trial.clip.id);
    scenes.add(trial.clip.scene);
  }
  function nextPractice(focus = true) {
    count++;
    const eligible = shuffle(catalog.filter((c) => options(c.action, mode)));
    const score = (c) =>
      Number(plays.has(c.id)) * 4 +
      Number(seen.has(c.id)) * 2 +
      Number(scenes.has(c.scene)) +
      Number(c.id === trial?.clip.id) * 10;
    eligible.sort((a, b) => score(a) - score(b));
    load(item(eligible[0], mode), focus);
  }
  function clock(seconds) {
    get("clock").textContent = Number.isFinite(seconds)
      ? seconds.toFixed(2) + " s"
      : "—";
  }
  function panel(top, title, message = "") {
    get("phase").textContent = top;
    get("panel-title").textContent = title;
    get("status").textContent = message;
  }
  function stop() {
    cancelAnimationFrame(raf);
    if (video && cb !== null) video.cancelVideoFrameCallback?.(cb);
    cb = null;
    if (video) video.pause();
  }
  function load(spec, focus) {
    stop();
    show("game");
    lockNav(false);
    state = "ready";
    trial = {
      ...spec,
      firstExposure: !seen.has(spec.clip.id),
      firstScene: !scenes.has(spec.clip.scene),
      firstPlay: !plays.has(spec.clip.id),
      prompt: now(),
      start: null,
      end: null,
      click: null,
      presented: 0,
      callbacks: 0,
      stalls: 0,
    };
    const prior = get("clip");
    // Independent media element prevents an old play promise, metadata event
    // or ended event from updating a newer round.
    const v = document.createElement("video");
    video = v;
    v.id = "clip";
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.disablePictureInPicture = true;
    v.setAttribute("aria-label", "Camera motion clip");
    v.classList.toggle("covered", Boolean(session));
    prior.replaceWith(v);
    prior.removeAttribute("src");
    prior.load();
    function handle(name, handler) {
      v.addEventListener(name, () => {
        if (v === video && view === "game") handler();
      });
    }
    handle("loadedmetadata", () => clock(v.duration));
    handle("loadeddata", () => {
      if (state === "ready" && !session) markSeen();
    });
    handle("playing", onPlaying);
    handle("waiting", () => {
      if (state === "playing") trial.stalls++;
    });
    handle("ended", answerScreen);
    handle("pause", () => {
      if (state === "playing" && !v.ended)
        finish("interrupted", null, "paused");
    });
    handle("error", () => {
      if (["ready", "loading", "playing"].includes(state))
        finish("media_error", null, "decode");
    });
    get("fill").style.width = "0%";
    clock(spec.clip.duration);
    get("counter").textContent = session
      ? "Trial " + (session.rows.length + 1) + " / " + session.plan.length
      : "Clip " + String(count).padStart(2, "0");
    get("play").hidden = false;
    get("choices").replaceChildren();
    get("choices").hidden = get("unsure").hidden = get("next").hidden = true;
    get("formats").hidden = Boolean(session);
    get("skip").hidden = false;
    for (const b of formatButtons) {
      b.setAttribute("aria-pressed", b.dataset.mode === mode);
      b.disabled = !catalog.some((c) => options(c.action, b.dataset.mode));
    }
    if (session)
      panel(
        "Local study",
        "Watch the camera",
        "Your choices will appear after one play.",
      );
    else panel("Free play", "Pick a format");
    v.src = spec.clip.path;
    if (focus) get("play").focus({ preventScroll: true });
  }
  function play() {
    if (view !== "game" || state !== "ready" || document.hidden) return;
    state = "loading";
    trial.click = now();
    get("play").hidden = get("formats").hidden = true;
    lockNav(true);
    panel(
      session ? "Local study" : "Free play",
      "Watch the camera",
      "Your choices will appear after one play.",
    );
    const v = video;
    // Frame callbacks estimate frames submitted to the compositor.
    if (v.requestVideoFrameCallback && session) {
      const observe = (time, info) => {
        if (video !== v || !["loading", "playing"].includes(state)) return;
        trial.presented = info.presentedFrames;
        trial.callbacks++;
        cb = v.requestVideoFrameCallback(observe);
      };
      cb = v.requestVideoFrameCallback(observe);
    }
    v.play().catch(() => {
      if (video === v && state === "loading")
        finish("media_error", null, "playback");
    });
  }
  function onPlaying() {
    if (state !== "loading") return;
    state = "playing";
    trial.start = now();
    video.classList.remove("covered");
    markSeen();
    plays.add(trial.clip.id);
    const tick = () => {
      if (state !== "playing") return;
      get("fill").style.width =
        (100 * video.currentTime) / video.duration + "%";
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
  }
  function answerScreen() {
    if (state !== "playing") return;
    state = "answer";
    trial.end = now();
    get("fill").style.width = "100%";
    if (session) video.classList.add("covered");
    panel(modes[trial.format], "What move did you see?");
    const choices = get("choices");
    choices.classList.toggle("many", trial.options.length === 8);
    for (const key of trial.options) {
      const b = document.createElement("button");
      b.className = "option";
      const icon = document.createElement("span");
      icon.className = "glyph";
      icon.setAttribute("aria-hidden", "true");
      icon.textContent = glyphs[key];
      b.append(icon, names[key]);
      b.onclick = () => answer(key);
      choices.append(b);
    }
    choices.hidden = get("unsure").hidden = false;
    get("panel-title").focus({ preventScroll: true });
  }
  function answer(key) {
    if (
      state !== "answer" ||
      (key !== "unsure" && !trial.options.includes(key))
    )
      return;
    finish(key === "unsure" ? "unsure" : "choice", key);
  }
  function finish(outcome, selection = null, reason = null) {
    if (view !== "game" || state === "result") return;
    state = "result";
    stop();
    lockNav(false);
    const t = now(),
      c = trial.clip;
    const agreement = outcome === "choice" ? selection === c.action : null;
    if (session) {
      const quality = video.getVideoPlaybackQuality?.();
      const between = (end, start) =>
        start === null || end === null ? null : ms(end - start);
      session.rows.push({
        trial: session.rows.length + 1,
        id: c.id,
        scene: c.scene,
        kind: c.kind,
        format: trial.format,
        options: trial.options,
        requestedAction: c.action,
        perceivedAction: selection,
        agreement,
        unsure: outcome === "unsure",
        outcome,
        reason,
        attempt: 1,
        firstExposureInTab: trial.firstExposure,
        firstPlaybackInTab: trial.firstPlay,
        firstSceneInTab: trial.firstScene,
        promptToPlayMs: between(trial.click, trial.prompt),
        playToOnsetMs: between(trial.start, trial.click),
        elapsedPlaybackMs: between(trial.end ?? t, trial.start),
        responseMs: between(t, trial.end),
        mediaMs: ms(video.currentTime * 1000),
        durationMs: Number.isFinite(video.duration)
          ? ms(video.duration * 1000)
          : null,
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
        displayWidth: ms(video.getBoundingClientRect().width),
        presentedFrames: trial.presented || null,
        frameCallbacks: trial.callbacks || null,
        droppedFrames: quality?.droppedVideoFrames ?? null,
        stalls: trial.stalls,
      });
    }
    get("play").hidden =
      get("formats").hidden =
      get("choices").hidden =
      get("unsure").hidden =
      get("skip").hidden =
        true;
    let title = {
      choice: "Choice recorded",
      unsure: "Unsure recorded",
      skipped: "Clip skipped",
      interrupted: "Play interrupted",
      media_error: "Clip unavailable",
    }[outcome];
    let detail = "";
    if (outcome === "choice" || outcome === "unsure") {
      if (!session) {
        title =
          outcome === "unsure"
            ? "An uncertain read"
            : agreement
              ? "Same as requested"
              : "Different from request";
        detail =
          "The requested move was “" +
          names[c.action] +
          "”." +
          (outcome === "choice" ? " You saw “" + names[selection] + "”." : "");
      }
    }
    panel(modes[trial.format], title, detail);
    get("next").hidden = false;
    get("next").textContent =
      session && session.rows.length === session.plan.length
        ? "View summary"
        : "Next clip";
    get("next").focus({ preventScroll: true });
  }
  function advance() {
    if (!session) {
      nextPractice();
      return;
    }
    if (session.rows.length < session.plan.length) {
      load(session.plan[session.rows.length], true);
      return;
    }
    show("done");
    const choices = session.rows.filter((r) => r.outcome === "choice");
    const agrees = choices.filter((r) => r.agreement).length;
    const unsure = session.rows.filter((r) => r.unsure).length;
    const skips = session.rows.filter((r) => r.outcome === "skipped").length;
    const other = session.rows.length - choices.length - unsure - skips;
    get("summary").textContent =
      agrees +
      " of " +
      choices.length +
      " named moves agreed with the request. " +
      unsure +
      " unsure, " +
      skips +
      " skipped, " +
      other +
      " interrupted or unavailable.";
    get("save").focus();
  }
  function discard() {
    state = "discarded";
    stop();
    session = null;
    get("consent").checked = false;
    get("begin").disabled = true;
    nextPractice();
  }
  for (const b of formatButtons)
    b.onclick = () => {
      mode = b.dataset.mode;
      nextPractice(false);
    };
  get("play").onclick = play;
  get("unsure").onclick = () => answer("unsure");
  get("skip").onclick = () => finish("skipped");
  get("next").onclick = advance;
  get("discard").onclick = get("clear").onclick = discard;
  get("practice").onclick = () => {
    if (view !== "game") nextPractice(false);
  };
  get("study").onclick = () => {
    show("setup");
    get("consent").checked = false;
    get("begin").disabled = true;
    const size = plan().length;
    get("study-size").textContent = size
      ? "Watch " +
        size +
        " clips once each. You’ll see a mix of camera moves and choice formats."
      : "Add reference and generated clips with matching actions to enable a study.";
    get("consent").disabled = !size;
  };
  get("consent").onchange = () =>
    (get("begin").disabled = !get("consent").checked);
  get("begin").onclick = () => {
    if (!get("consent").checked || session) return;
    session = { plan: plan(), rows: [] };
    advance();
  };
  get("save").onclick = () => {
    if (!session || view !== "done") return;
    const data = {
      study: "joystick-perception-v1",
      consent: true,
      catalog: globalThis.JoystickVersion,
      metric: "agreement with requested command",
      records: session.rows,
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const a = document.createElement("a");
    a.href = url;
    a.download = "joystick-choices.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && ["loading", "playing", "answer"].includes(state))
      finish("interrupted", null, "hidden");
  });
  window.addEventListener("pagehide", () => {
    if (session) discard();
  });
  document.addEventListener("keydown", (e) => {
    if (e.repeat && ["Enter", " "].includes(e.key)) e.preventDefault();
  });
  get("credits").textContent = globalThis.JoystickCredits;
  nextPractice(false);
})();
