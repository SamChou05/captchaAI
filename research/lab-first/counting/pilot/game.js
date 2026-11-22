(() => {
  "use strict";
  const $ = (id) => document.getElementById(id);
  const { study, quick, deck } = JSON.parse($("data").textContent);
  const counts = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9+"];
  const amounts = ["None", "A few", "Many"];
  const codes = [0, 2, 3];
  const label = (value) => (quick ? amounts[codes.indexOf(value)] : value);
  const options = quick ? amounts : counts;
  if (quick) {
    document.body.classList.add("quick");
    $("mine-label").textContent = "You";
    $("prior-label").textContent =
      "I’ve seen a three-choice Count Club picture before.";
    $("study-intro").textContent =
      "Help us compare two ways of asking about amounts in AI images. You’ll get one random picture and wording. Choose an answer, then rate the round before seeing the original prompt and five people’s answers. You can skip or stop at any time.";
    $("clarity-title").textContent = "How clear were the question and choices?";
  }
  const screens = ["consent", "stage", "ratings", "loading", "error"];
  const frame = () => new Promise((resolve) => requestAnimationFrame(resolve));
  let phase,
    slot = 0,
    ticket = 0,
    readyAt = null;
  let record = null,
    answer = null,
    pointer = null,
    interrupted = false;
  let previous = location.hash === "#from-demo",
    downloadUrl = null;

  function show(id) {
    for (const screen of screens) $(screen).hidden = id !== screen;
    $("to-study").hidden = study;
    $("to-game").hidden = !study || id !== "consent";
    $("end").hidden = !study || id === "consent";
  }

  function clear() {
    ticket++;
    answer = null;
    record = null;
    readyAt = null;
    if (downloadUrl) URL.revokeObjectURL(downloadUrl);
    downloadUrl = null;
    $("survey").reset();
    $("votes").replaceChildren();
    for (const id of [
      "status",
      "mine",
      "prompt",
      "review-question",
      "question",
    ])
      $(id).textContent = "";
  }

  function consent() {
    clear();
    phase = "consent";
    show(phase);
    $("seen").checked = previous;
    $("seen").disabled = previous;
    $("photo").removeAttribute("src");
    $("study-title").focus();
  }

  function randomIndex(n) {
    const limit = Math.floor(2 ** 32 / n) * n;
    const buffer = new Uint32Array(1);
    do {
      crypto.getRandomValues(buffer);
    } while (buffer[0] >= limit);
    return buffer[0] % n;
  }

  function begin() {
    if (phase !== "consent") return;
    slot = randomIndex(deck.length);
    record = {
      protocol: quick ? "count-club-amount-1" : "count-club-1",
      consent: true,
      item_id: deck[slot].id,
      source_image: deck[slot].image_id,
      prior_exposure: previous || $("seen").checked,
      load_attempts: 0,
      clarity: null,
      enjoyment: null,
    };
    if (quick) record.wording = randomIndex(2) === 0 ? "short" : "original";
    loadPicture();
  }

  function prepareLabels() {
    const item = deck[slot];
    const fullMenu = record?.wording === "original";
    document.body.classList.toggle("full-menu", fullMenu);
    const displayed = fullMenu ? item.menu : options;
    [...$("keypad").children].forEach(
      (button, i) => (button.textContent = displayed[i]),
    );
    if (fullMenu) {
      $("question").textContent = item.original_question;
    } else {
      const [, start, noun, end] = /^(How many )(.+?)( are .+\?)$/.exec(
        item.question,
      );
      const emphasis = document.createElement("em");
      emphasis.textContent = noun;
      const tail = document.createElement("span");
      tail.textContent = end.trim();
      $("question").replaceChildren(start, emphasis, " ", tail);
    }
    $("hint").hidden = quick && study;
    const pick = quick ? "Pick an answer" : "Pick a count";
    $("hint").textContent = study
      ? pick + ", then rate the round."
      : pick + " to reveal the original prompt.";
    $("position").textContent = study
      ? "Study round"
      : "Picture " + (slot + 1) + " of " + deck.length;
    $("ticks").replaceChildren();
    if (!study)
      deck.forEach((_, i) => {
        const tick = document.createElement("i");
        if (i <= slot) tick.className = "lit";
        $("ticks").append(tick);
      });
    $("skip").hidden = !study;
  }

  async function loadPicture() {
    const current = ++ticket;
    phase = "loading";
    readyAt = null;
    interrupted = false;
    pointer = null;
    if (study) record.load_attempts++;
    show("loading");
    try {
      prepareLabels();
      $("prompt").textContent = "";
      $("ask").hidden = false;
      $("result").hidden = true;
      $("photo").src = deck[slot].src;
      await Promise.all([$("photo").decode(), document.fonts.ready]);
      await frame();
      if (current !== ticket) return;
      show("stage");
      $("question").focus({ preventScroll: true });
      window.scrollTo(0, 0);
      await frame();
      if (current !== ticket) return;
      readyAt = performance.now();
      phase = "ask";
      previous = true;
      if (study) {
        const picture = $("photo").getBoundingClientRect();
        const bottom = $("unsure").getBoundingClientRect().bottom;
        record.image_element_width = Math.round(picture.width);
        record.viewport = [innerWidth, innerHeight];
        record.controls_fit = bottom <= innerHeight && picture.top >= 0;
        interrupted = document.hidden;
      }
    } catch {
      if (current !== ticket) return;
      phase = "error";
      show("error");
      $("error-title").focus();
    }
  }

  function respond(kind, value, event) {
    if (phase !== "ask" || readyAt === null || document.hidden) return;
    const pointerChoice = event.type === "click" && event.detail > 0;
    const down =
      pointerChoice && pointer?.target === event.currentTarget ? pointer : null;
    const selectedAt = down?.time ?? performance.now();
    if (selectedAt < readyAt) return;
    const ms = Math.round(selectedAt - readyAt);
    phase = "answered";
    readyAt = null;
    answer = value;
    if (study) {
      record.response = kind;
      record.count = kind === "count" ? value : null;
      record.response_ms = ms;
      record.interrupted = interrupted;
      record.input_method = pointerChoice
        ? down?.type || "pointer"
        : "keyboard_or_accessibility";
      phase = "ratings";
      show(phase);
      $("rate-title").focus();
    } else {
      reveal();
    }
  }

  function reveal() {
    if (!["ratings", "answered"].includes(phase)) return;
    phase = "result";
    const item = deck[slot];
    $("prompt").textContent = "“" + item.prompt + "”";
    $("review-question").textContent = item.question;
    $("mine").textContent = answer;
    $("votes").replaceChildren();
    for (const n of item.raw_answers) {
      const vote = document.createElement("span");
      vote.textContent = label(n);
      $("votes").append(vote);
    }
    $("ask").hidden = true;
    $("result").hidden = false;
    $("download").hidden = !study;
    $("next").hidden = study;
    $("next").textContent =
      slot === deck.length - 1 ? "Play again" : "Next picture";
    show("stage");
    $("prompt").focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }

  function save() {
    if (phase !== "result" || !record) return;
    try {
      const item = deck[slot];
      const data = {
        ...record,
        question: item.question,
        prompt: item.prompt,
        reviewer_answers: item.raw_answers.map(label),
      };
      if (quick) {
        const original = record.wording === "original";
        Object.assign(data, {
          generator: item.generator,
          family: item.family,
          question: original ? item.original_question : item.question,
          displayed_options: original ? item.menu : amounts,
          answer_code:
            record.count === null ? null : codes[amounts.indexOf(record.count)],
          target_code: item.target,
          requested_amount: label(item.target),
          reviewer_codes: item.raw_answers,
        });
      } else data.requested_count = item.target;
      if (!downloadUrl)
        downloadUrl = URL.createObjectURL(
          new Blob([JSON.stringify(data, null, 2) + "\n"], {
            type: "application/json",
          }),
        );
      const a = document.createElement("a");
      a.href = downloadUrl;
      a.download = "count-club-" + item.id + ".json";
      document.body.append(a);
      a.click();
      a.remove();
      $("status").textContent = "Download requested. Check your downloads.";
    } catch {
      $("status").textContent =
        "Couldn’t prepare the file. Try downloading again.";
    }
  }

  options.forEach((n) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "key";
    button.textContent = n;
    if (n === "9+") button.setAttribute("aria-label", "9 or more");
    button.addEventListener("click", (e) => respond("count", n, e));
    $("keypad").append(button);
  });
  for (const name of ["clarity", "enjoyment"]) {
    for (let i = 1; i <= 5; i++) {
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.type = "radio";
      input.name = name;
      input.value = i;
      input.required = true;
      const span = document.createElement("span");
      span.textContent = i;
      label.append(input, span);
      $(name).append(label);
    }
  }
  $("survey").onsubmit = (e) => {
    e.preventDefault();
    if (phase !== "ratings") return;
    const data = new FormData(e.currentTarget);
    record.clarity = Number(data.get("clarity"));
    record.enjoyment = Number(data.get("enjoyment"));
    reveal();
  };
  $("skip-ratings").onclick = () => {
    if (phase === "ratings") reveal();
  };
  $("begin").onclick = begin;
  $("end").onclick = consent;
  $("retry").onclick = () => {
    if (phase === "error") loadPicture();
  };
  $("unsure").onclick = (e) => respond("unsure", "Not sure", e);
  $("skip").onclick = (e) => {
    if (study) respond("skip", "Skipped", e);
  };
  $("download").onclick = save;
  $("next").onclick = () => {
    if (study || phase !== "result") return;
    clear();
    slot = (slot + 1) % deck.length;
    loadPicture();
  };
  $("ask").onpointerdown = (e) => {
    pointer = {
      target: e.target.closest("button"),
      type: e.pointerType,
      time: performance.now(),
    };
  };
  $("ask").onpointercancel = () => {
    pointer = null;
  };
  document.addEventListener("keydown", (e) => {
    if (
      quick ||
      phase !== "ask" ||
      e.metaKey ||
      e.ctrlKey ||
      e.altKey ||
      e.repeat
    )
      return;
    if (/^[0-9]$/.test(e.key)) {
      e.preventDefault();
      respond("count", counts[Number(e.key)], e);
    }
  });
  function flag() {
    if (phase === "ask") interrupted = true;
  }
  window.addEventListener("blur", flag);
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) flag();
  });
  window.addEventListener("pagehide", () => {
    if (study) consent();
  });
  if (study) consent();
  else loadPicture();
})();
