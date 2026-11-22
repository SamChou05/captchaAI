(() => {
  "use strict";
  const wan = globalThis.DuetBank === "wan";
  const names = wan
    ? {
        turn_left: "Pan left",
        turn_right: "Pan right",
        tilt_up: "Tilt up",
        tilt_down: "Tilt down",
      }
    : {
        left: "Step left",
        right: "Step right",
        turn_left: "Turn left",
        turn_right: "Turn right",
      };
  const clips = globalThis.DuetClips;
  const get = (id) => document.getElementById(id);
  const sources = { a: get("view-a"), b: get("view-b"), tie: get("tie") };
  const moves = [...get("choices").querySelectorAll("button[data-action]")];
  const votes = [...get("informed").querySelectorAll("button[data-vote]")];
  const panes = [sources.a, sources.b].map((button) =>
    button.querySelector("canvas").getContext("2d"),
  );
  const ghost = get("drag-token");
  const exposed = new Set();
  const played = new Set();
  const now = () => performance.now();
  const elapsed = () => Math.round(now() - trial.prompt);
  let state, trial, session, drag, video, frame, participantToken;
  const informed = () => session?.arm === "informed";
  let count = 0;

  function shuffle(items) {
    const copy = [...items];
    for (let i = copy.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [copy[i], copy[j]] = [copy[j], copy[i]];
    }
    return copy;
  }

  // The catalog contains distinct scene families. Within each study cell,
  // prefer an unseen pair, then a previewed pair over one previously played.
  function pick(items) {
    const ranked = shuffle(items);
    const score = (c) => Number(exposed.has(c.id)) + Number(played.has(c.id));
    return ranked.sort((a, b) => score(a) - score(b))[0];
  }
  function assign() {
    if (!wan) return { arm: "blind" };
    // Each adjacent pair of hexadecimal digits assigns the same packet
    // to opposite arms. A coordinator can therefore balance assignments.
    if (!participantToken) {
      const match = location.hash.match(/^#p=([0-9a-f]{32})$/i);
      participantToken = match
        ? match[1].toLowerCase()
        : Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) =>
            b.toString(16).padStart(2, "0"),
          ).join("");
    }
    const digit = parseInt(participantToken[0], 16);
    return {
      participantToken,
      packet: digit >> 1,
      arm: digit % 2 ? "informed" : "blind",
    };
  }
  function plan(packet) {
    const list = [];
    for (const action of Object.keys(names)) {
      if (wan) {
        const bank = clips
          .filter((c) => c.action === action)
          .sort((a, b) => a.id.localeCompare(b.id));
        list.push(...bank.slice(packet * 2, packet * 2 + 2));
        continue;
      }
      for (const cohort of ["matched", "new"]) {
        list.push(
          pick(clips.filter((c) => c.action === action && c.cohort === cohort)),
        );
      }
    }
    return shuffle(list);
  }
  function practice(focus = true) {
    count++;
    load(pick(clips.filter((c) => c !== trial?.clip)), focus);
  }

  function render(next) {
    state = next;
    const inGame = !["setup", "done"].includes(state);
    const study = !!session || !inGame;
    get("game").hidden = !inGame;
    get("game").dataset.state = state;
    get("setup").hidden = state !== "setup";
    get("done").hidden = state !== "done";
    get("study").setAttribute("aria-pressed", study);
    get("practice").setAttribute("aria-pressed", !study);
    get("single-link").hidden = wan || !!session;
    for (const id of ["study", "practice"]) {
      get(id).disabled = !!session || ["loading", "playing"].includes(state);
    }
    get("discard").hidden = !session || !inGame;
    get("play").hidden = state !== "ready";
    get("skip").hidden = state === "result";
    get("next").hidden = state !== "result";
    for (const id of ["replay", "unsure"]) get(id).hidden = state !== "answer";
    const blindAnswer = state === "answer" && !informed();
    get("tie").hidden = get("choices").hidden = !blindAnswer;
    get("informed").hidden = state !== "answer" || !informed();
    get("command").hidden = !inGame || !informed();
    get("command").textContent =
      inGame && informed()
        ? "Requested move · " + names[trial.clip.action]
        : "";
    for (const button of Object.values(sources)) button.disabled = !blindAnswer;
    get("phase").textContent = study ? "Local study" : "Free play";
  }
  function panel(title, detail) {
    get("panel-title").textContent = title;
    get("status").textContent = detail;
  }
  function cancelFrame() {
    if (video?.cancelVideoFrameCallback) video.cancelVideoFrameCallback(frame);
    else cancelAnimationFrame(frame);
  }
  function stop() {
    cancelFrame();
    video?.pause();
    cancelDrag();
  }
  // Crop the two halves of one decoded frame synchronously. Only the pane
  // positions change; mirroring a pane would reverse horizontal motion.
  function paint() {
    if (video.readyState < 2 || video.seeking) return;
    for (let i = 0; i < 2; i++) {
      const sourceIndex = trial.swapped ? 1 - i : i;
      panes[i].drawImage(video, sourceIndex * 360, 0, 360, 216, 0, 0, 360, 216);
    }
    if (!document.hidden) exposed.add(trial.clip.id);
    if (trial.play) trial.play.firstDrawMs ??= elapsed();
  }
  function watch() {
    panel(
      "Watch both clips",
      informed()
        ? "Look for the clip that best follows the requested move."
        : "Look for the clearer camera move.",
    );
  }
  function load(clip, focus = true) {
    stop();
    trial = {
      clip,
      swapped: Math.random() < 0.5,
      prompt: now(),
      firstExposure: !exposed.has(clip.id),
      firstPlayback: !played.has(clip.id),
      plays: [],
      source: null,
      sourceMs: null,
    };
    render("ready");
    clearSource();
    get("counter").textContent = session
      ? "Trial " + (session.rows.length + 1) + " / " + session.plan.length
      : "Pair " + String(count).padStart(2, "0");
    get("clock").textContent = informed() ? "5.06 s" : "2.13 s";
    get("fill").style.width = "0%";
    for (const pane of panes) pane.clearRect(0, 0, 360, 216);
    watch();
    // A fresh element isolates late events and rejected play promises on skipped trials.
    const prior = get("clip");
    const v = document.createElement("video");
    v.id = "clip";
    v.className = prior.className;
    v.classList.toggle("covered", !!session);
    v.setAttribute("aria-hidden", "true");
    v.muted = true;
    v.playsInline = true;
    v.preload = "auto";
    v.disablePictureInPicture = true;
    video = v;
    prior.replaceWith(v);
    prior.removeAttribute("src");
    prior.load();
    v.onloadeddata = () => {
      if (
        video === v &&
        ((state === "ready" && !session) || state === "loading")
      )
        paint();
    };
    v.onplaying = () => {
      if (video !== v || state !== "loading") return;
      render("playing");
      trial.play.onsetMs = elapsed();
      v.classList.remove("covered");
      played.add(clip.id);
    };
    v.onwaiting = () => {
      if (video === v && state === "playing") trial.play.stalls++;
    };
    v.onpause = () => {
      if (video === v && state === "playing" && !v.ended)
        finish("interrupted", null, null, "paused");
    };
    v.onended = () => {
      if (video !== v || state !== "playing") return;
      trial.play.endMs = elapsed();
      cancelFrame();
      paint();
      get("fill").style.width = "100%";
      render("answer");
      if (informed())
        panel(
          "Which clip followed the request?",
          "Judge how faithfully the camera moved.",
        );
      else
        panel(
          "Which move came through?",
          "Drag the clearer clip onto its move, or tap the clip and then the move.",
        );
      (informed() ? votes[0] : sources.a).focus({ preventScroll: true });
    };
    v.onerror = () => {
      if (video === v && ["ready", "loading", "playing"].includes(state))
        finish("media_error", null, null, "decode");
    };
    v.src = informed() ? clip.fullPath : clip.path;
    if (focus) get("play").focus({ preventScroll: true });
  }
  function play() {
    if (!["ready", "answer"].includes(state) || document.hidden) return;
    cancelDrag();
    clearSource();
    trial.play = {
      clickMs: elapsed(),
      firstDrawMs: null,
      onsetMs: null,
      endMs: null,
      stalls: 0,
      frameCallbacks: video.requestVideoFrameCallback ? 0 : null,
    };
    trial.plays.push(trial.play);
    render("loading");
    watch();
    const v = video;
    get("fill").style.width = "0%";
    // Register before the playing event, which can arrive a frame late.
    const tick = (time, info) => {
      if (v !== video || !["loading", "playing"].includes(state)) return;
      paint();
      if (info) trial.play.frameCallbacks++;
      if (v.duration)
        get("fill").style.width = (100 * v.currentTime) / v.duration + "%";
      frame = v.requestVideoFrameCallback
        ? v.requestVideoFrameCallback(tick)
        : requestAnimationFrame(tick);
    };
    const start = () => {
      if (video !== v || state !== "loading") return;
      tick();
      v.play().catch(() => {
        if (video === v && state === "loading")
          finish("media_error", null, null, "playback");
      });
    };
    // Explicitly decode frame zero on replay before the media clock restarts.
    if (v.ended) {
      v.addEventListener("seeked", start, { once: true });
      v.currentTime = 0;
    } else start();
  }
  function clearSource() {
    trial.source = null;
    trial.sourceMs = null;
    for (const button of Object.values(sources))
      button.setAttribute("aria-pressed", "false");
  }
  function select(key, announce = true) {
    if (state !== "answer") return;
    trial.source = key;
    trial.sourceMs = elapsed();
    for (const [name, button] of Object.entries(sources))
      button.setAttribute("aria-pressed", name === key);
    // Preserve the destination layout while the pointer is moving.
    if (!announce) return;
    get("status").textContent =
      key === "tie"
        ? "Equally clear. Choose the move you saw, or select unsure."
        : "Clip " + key.toUpperCase() + " selected. Choose its move.";
  }
  function target(e) {
    return document
      .elementFromPoint(e.clientX, e.clientY)
      ?.closest("#choices button[data-action]");
  }
  function cancelDrag() {
    const active = drag;
    drag = null;
    if (active?.button.hasPointerCapture(active.id))
      active.button.releasePointerCapture(active.id);
    if (ghost) ghost.hidden = true;
    for (const b of moves) b.classList.remove("drop-target");
  }
  for (const [key, button] of Object.entries(sources)) {
    button.onclick = () => select(key);
    if (key === "tie") continue;
    button.style.touchAction = "none";
    button.onpointerdown = (e) => {
      if (state !== "answer" || !e.isPrimary || e.button !== 0 || drag) return;
      drag = {
        id: e.pointerId,
        button,
        x: e.clientX,
        y: e.clientY,
        active: false,
      };
      button.setPointerCapture(e.pointerId);
    };
    button.onpointermove = (e) => {
      if (drag?.id !== e.pointerId) return;
      if (
        !drag.active &&
        Math.hypot(e.clientX - drag.x, e.clientY - drag.y) < 6
      )
        return;
      if (!drag.active) select(key, false);
      drag.active = true;
      if (ghost) {
        ghost.hidden = false;
        ghost.textContent = key.toUpperCase();
        ghost.style.left = e.clientX + "px";
        ghost.style.top = e.clientY + "px";
      }
      const over = target(e);
      for (const b of moves) b.classList.toggle("drop-target", b === over);
    };
    button.onpointerup = (e) => {
      if (drag?.id !== e.pointerId) return;
      const move = target(e);
      cancelDrag();
      if (move) {
        if (trial.source !== key) select(key);
        finish("choice", move.dataset.action, "drag");
      }
    };
    button.onpointercancel = button.onlostpointercapture = (e) => {
      if (drag?.id === e.pointerId) cancelDrag();
    };
  }
  for (const b of moves) {
    b.hidden = !names[b.dataset.action];
    if (!b.hidden)
      b.querySelector(".action-name").textContent = names[b.dataset.action];
    b.onclick = (e) => {
      if (state !== "answer" || informed() || b.hidden) return;
      if (trial.source === null) {
        get("status").textContent = "Select a clip or Equally clear first.";
        sources.a.focus();
        return;
      }
      finish(
        "choice",
        b.dataset.action,
        e.detail === 0 ? "keyboard_or_assistive" : "tap",
      );
    };
  }
  for (const button of votes) {
    button.onclick = (e) => {
      if (state !== "answer" || !informed()) return;
      trial.source = button.dataset.vote;
      trial.sourceMs = elapsed();
      finish("choice", null, e.detail === 0 ? "keyboard_or_assistive" : "tap");
    };
  }

  function finish(outcome, action = null, method = null, reason = null) {
    if (["result", "setup", "done"].includes(state)) return;
    const elapsedMs = elapsed();
    render("result");
    stop();
    const c = trial.clip;
    const agreement = action === null ? null : action === c.action;
    const originalA = trial.swapped ? "right" : "left";
    const order = {
      a: originalA,
      b: trial.swapped ? "left" : "right",
      tie: "tie",
      neither: "neither",
    };
    const answered = outcome === "choice" || outcome === "unsure";
    const source = answered ? trial.source : null;
    if (session) {
      const end = trial.play?.endMs;
      session.rows.push({
        trial: session.rows.length + 1,
        id: c.id,
        scene: c.scene,
        family: c.family,
        cohort: c.cohort,
        durationMs: Number.isFinite(video.duration)
          ? Math.round(1000 * video.duration)
          : null,
        requestedAction: c.action,
        originalSideA: originalA,
        displayedSource: source,
        originalSource: order[source] ?? null,
        perceivedAction: action,
        agreement,
        outcome,
        method,
        reason,
        firstExposureInTab: trial.firstExposure,
        firstPlaybackInTab: trial.firstPlayback,
        replayCount: Math.max(0, trial.plays.length - 1),
        playHistory: trial.plays,
        promptToPlayMs: trial.plays[0]?.clickMs ?? null,
        elapsedMs,
        responseMs: end == null ? null : elapsedMs - end,
        sourceSelectionMs: source === null ? null : trial.sourceMs,
        mediaMs: Math.round(1000 * video.currentTime),
        paneWidth: Math.round(sources.a.getBoundingClientRect().width),
        droppedFrames:
          video.getVideoPlaybackQuality?.().droppedVideoFrames ?? null,
      });
    }
    const title = {
      choice: session ? "Choice recorded" : "Your read",
      unsure: session ? "Unsure recorded" : "An uncertain read",
      skipped: "Pair skipped",
      interrupted: "View interrupted",
      media_error: "Pair unavailable",
    }[outcome];
    let detail = "";
    if (answered && !session) {
      detail = "Both clips were prompted with “" + names[c.action] + "”.";
      if (action) detail += " You saw “" + names[action] + "”.";
    }
    panel(title, detail);
    get("next").textContent =
      session && session.rows.length === session.plan.length
        ? "View summary"
        : "Next pair";
    get("next").focus({ preventScroll: true });
  }
  function next() {
    if (!session) return practice();
    const nextClip = session.plan[session.rows.length];
    if (nextClip) return load(nextClip);
    render("done");
    const rows = session.rows;
    const count = (outcome) => rows.filter((r) => r.outcome === outcome).length;
    const summary = wan
      ? count("choice") + " choices, "
      : rows.filter((r) => r.agreement).length +
        " of " +
        count("choice") +
        " named moves agreed with the request. ";
    get("summary").textContent =
      summary +
      count("unsure") +
      " unsure, " +
      count("skipped") +
      " skipped, " +
      (count("interrupted") + count("media_error")) +
      " interrupted or unavailable.";
    get("save").focus();
  }
  function discard() {
    stop();
    trial = null;
    session = null;
    get("consent").checked = false;
    get("begin").disabled = true;
    if (wan) setup();
    else practice();
  }
  get("play").onclick = get("replay").onclick = play;
  get("next").onclick = next;
  get("skip").onclick = () => finish("skipped");
  get("unsure").onclick = () => finish("unsure");
  get("practice").onclick = () => {
    if (state === "setup" && !wan) practice();
  };
  function setup() {
    stop();
    render("setup");
    get("consent").checked = false;
    get("begin").disabled = true;
    if (wan) {
      get("question").textContent = "Two clips, one camera move";
      get("instruction").textContent =
        "Compare how the camera moves in two versions of a scene.";
    }
  }
  get("study").onclick = setup;
  get("consent").onchange = () => {
    get("begin").disabled = !get("consent").checked;
  };
  get("begin").onclick = () => {
    if (state !== "setup" || !get("consent").checked) return;
    const assignment = assign();
    session = { ...assignment, plan: plan(assignment.packet), rows: [] };
    if (wan && informed()) {
      get("question").textContent = "Which clip followed the request?";
      get("instruction").textContent =
        "Read the camera move, then choose the clip that shows it more faithfully.";
    } else if (wan) {
      get("question").textContent = "Which move came through?";
      get("instruction").textContent =
        "Drag the clearer clip onto its move, or tap the clip and then the move.";
    }
    next();
  };
  get("clear").onclick = get("discard").onclick = discard;
  get("save").onclick = () => {
    if (state !== "done") return;
    const data = {
      study: wan ? "joystick-duet-wan-v1" : "joystick-duet-v1",
      consent: true,
      catalog: globalThis.DuetVersion,
      arm: session.arm,
      packet: session.packet,
      participantToken: session.participantToken,
      records: session.rows,
    };
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = "joystick-duet.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  document.addEventListener("visibilitychange", () => {
    if (document.hidden && ["loading", "playing", "answer"].includes(state))
      finish("interrupted", null, null, "hidden");
    if (
      !document.hidden &&
      state === "ready" &&
      !session &&
      video.readyState >= 2
    )
      exposed.add(trial.clip.id);
  });
  window.addEventListener("pagehide", () => {
    if (session) discard();
  });
  document.addEventListener("keydown", (e) => {
    if (e.repeat && ["Enter", " "].includes(e.key)) e.preventDefault();
  });
  if (wan) {
    get("nav").hidden = true;
    get("notes").querySelector("p").textContent =
      "For short clips, drag a clip to a move or tap each in turn. For full clips, tap a rating. On a keyboard, use Tab and Enter or Space.";
    get("credits").textContent =
      globalThis.DuetCredits ||
      "Generated with Wan2.2-I2V-A14B for VBench. See BANK.md for the sources and clip preparation.";
    get("consent-copy").textContent =
      "With your consent, this tab records an anonymous session code, your assigned study arm and packet, clip details, choices, replays, and timing in memory. Participation requires no personal details. You can discard your responses or save them with your code and assignment in a JSON file. Closing the tab clears its memory.";
    get("bank-intro").textContent = "Compare eight pairs of camera clips.";
    get("study-size").textContent =
      "You’ll get one of two tasks. Name the clearer move in short clips, or judge which full clip best follows a displayed move.";
    setup();
  } else practice(false);
})();
