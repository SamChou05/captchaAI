"use strict";

const byId = (id) => document.getElementById(id);
const app = {
  overview: null,
  record: null,
  auth: "",
  serial: 0,
  fingerprint: null,
  soloInvites: new Map(),
  search: "",
  filter: "all",
  page: 1,
  listKey: "",
  media: null,
  mediaBlob: null,
};
try {
  app.auth = sessionStorage.getItem("cutroom.operator.token") || "";
} catch {
  /* The token can stay in memory. */
}

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function button(label, callback, className = "button") {
  const node = element("button", label, className);
  node.type = "button";
  node.addEventListener("click", callback);
  return node;
}
function safeMedia(raw) {
  if (!raw) return null;
  try {
    const url = new URL(raw, location.origin);
    return ["http:", "https:"].includes(url.protocol) ? url.href : null;
  } catch {
    return null;
  }
}
function announce(message) {
  const node = byId("notice");
  node.textContent = message || "";
  node.hidden = !message;
}
function setConnection(label, online) {
  const node = byId("connection");
  node.replaceChildren(element("span"), document.createTextNode(label));
  node.classList.toggle("online", online);
}
function openDialog(id) {
  const dialog = byId(id);
  const error = dialog.querySelector(".form-error");
  if (error) error.hidden = true;
  if (!dialog.open) dialog.showModal();
}
async function request(path, options = {}) {
  const headers = {};
  if (app.auth) headers.Authorization = "Bearer " + app.auth;
  const init = { method: options.method || "GET", headers, cache: "no-store" };
  if (options.body !== undefined) {
    headers["Content-Type"] = "application/json";
    init.body = JSON.stringify(options.body);
  }
  const response = await fetch(path, init);
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    if (response.status === 401) {
      setConnection("Locked", false);
      if (!byId("auth-dialog").open) openDialog("auth-dialog");
    }
    throw new Error(payload.error || payload.message || "Request failed (" + response.status + ").");
  }
  return options.blob ? response.blob() : response.json();
}
function downloadButton(label, path, filename) {
  return button(label, async (event) => {
    const control = event.currentTarget;
    const original = control.textContent;
    control.disabled = true;
    control.textContent = "Preparing…";
    try {
      const blob = await request(path, { blob: true });
      const url = URL.createObjectURL(blob);
      const download = element("a");
      download.href = url;
      download.download = filename;
      document.body.append(download);
      download.click();
      download.remove();
      setTimeout(() => URL.revokeObjectURL(url), 30_000);
    } catch (error) {
      announce(error.message);
    } finally {
      control.disabled = false;
      control.textContent = original;
    }
  });
}
function attr(value) {
  return String(value).replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function renderPublishers() {
  const host = byId("publisher-list");
  const publishers = app.overview.publishers || [];
  const origin = app.overview.public_origin || location.origin;
  const fingerprint = JSON.stringify([publishers, origin]);
  if (fingerprint === host.dataset.fingerprint) return;
  host.dataset.fingerprint = fingerprint;
  host.replaceChildren();
  const exportAction = downloadButton(
    "Export publisher activity CSV",
    "/api/operator/publishers.csv",
    "publisher-activity.csv",
  );
  if (publishers.length) host.append(exportAction);
  else host.append(element("p", "Register a publisher to get its embed snippet.", "empty"));
  for (const publisher of publishers) {
    const card = element("article", undefined, "publisher-card");
    const head = element("div", undefined, "publisher-head");
    const snippet =
      '<script defer src="' +
      attr(origin.replace(/\/$/, "") + "/embed.js") +
      '" data-publisher="' +
      attr(publisher.id) +
      '" data-mode="gate" data-trigger="#continue-button"></script>';
    const pre = element("pre", snippet, "snippet");
    head.append(
      element("h2", publisher.name || publisher.id),
      button("Copy embed", async (event) => {
        const control = event.currentTarget;
        try {
          await navigator.clipboard.writeText(snippet);
          control.textContent = "Copied";
        } catch {
          const range = document.createRange();
          range.selectNodeContents(pre);
          const selection = window.getSelection();
          selection.removeAllRanges();
          selection.addRange(range);
          control.textContent = "Embed selected";
        }
      }),
    );
    card.append(head, element("p", publisher.origin || "", "detail-meta"));
    const figures = [
      [publisher.offers, "offers"],
      [publisher.claimed ?? publisher.claims, "claims"],
      [publisher.accepted ?? publisher.submissions, "submissions"],
      [publisher.skipped ?? publisher.skips, "skips"],
    ]
      .filter(([value]) => Number.isFinite(value))
      .map(([value, label]) => value + " " + label);
    if (figures.length) card.append(element("p", figures.join(" · "), "detail-meta"));
    card.append(
      pre,
      element(
        "p",
        "Set data-trigger to your button’s selector. Resume the action when the button receives cutroom:continue.",
        "detail-meta",
      ),
    );
    host.append(card);
  }
}
function renderSolo() {
  const host = byId("solo-list");
  const solos = app.overview.solo || [];
  const fingerprint = JSON.stringify([solos, Array.from(app.soloInvites.keys())]);
  if (host.dataset.fingerprint === fingerprint) return;
  host.dataset.fingerprint = fingerprint;
  host.replaceChildren();
  if (!solos.length) {
    host.append(element("p", "No single-editor runs yet.", "empty"));
    return;
  }
  for (const solo of solos) {
    const row = element("div", undefined, "solo-row");
    const details = element("div");
    details.append(element("h3", solo.title || solo.id, "task-title"));
    const done = Boolean(solo.completed_at) || ["complete", "completed", "submitted"].includes(solo.status);
    details.append(element("p", done ? "Complete" : displayStatus(solo.status), "detail-meta"));
    const controls = element("div", undefined, "actions");
    const route = "/api/operator/solo/" + encodeURIComponent(solo.id) + "/";
    const name = (solo.title || "single-editor").replace(/[^a-z0-9_-]+/gi, "-").slice(0, 70);
    const invite = app.soloInvites.get(solo.id);
    if (invite && !done) {
      const open = element("a", "Open editor", "button");
      open.href = invite;
      open.target = "_blank";
      open.rel = "noopener noreferrer";
      controls.append(open);
      controls.append(
        button("Copy invite", async (event) => {
          const control = event.currentTarget;
          try {
            await navigator.clipboard.writeText(invite);
            control.textContent = "Copied";
          } catch {
            let field = row.querySelector("input");
            if (!field) {
              field = element("input");
              field.readOnly = true;
              field.setAttribute("aria-label", "Single-editor invitation URL");
              field.value = invite;
              row.append(field);
            }
            field.focus();
            field.select();
          }
        }),
      );
    }
    if (done) {
      controls.append(
        downloadButton("Download dataset", route + "bundle.zip", name + "-dataset.zip"),
        downloadButton("Trace JSON", route + "trace.json", name + "-trace.json"),
        downloadButton("Edit list", route + "edit.json", name + "-edit.json"),
        downloadButton("Export MP4", route + "film.mp4", name + ".mp4"),
        playFilmButton("Play result", route, solo.title),
      );
    }
    row.append(details, controls);
    host.append(row);
  }
}
const views = { tasks: "Tasks", tests: "Test history", runs: "Runs", publishers: "Publishers" };
const pageSize = 24;
const statusLabels = {
  ready: "Available",
  leased: "Assigned",
  done: "Submitted",
  submitted: "Submitted",
  active: "In progress",
  complete: "Complete",
  skipped: "Skipped",
  expired: "Expired",
};
const kinds = {
  trim: "Choose a moment",
  compare: "Compare two cuts",
  sequence: "Order the clips",
  review: "Review the sequence",
};
const number = (n) => n.toLocaleString();
function displayStatus(status) {
  return statusLabels[status] || status || "Unknown";
}
function badge(status) {
  return element("span", displayStatus(status), "status " + (status || ""));
}
function seconds(ms) {
  return Number.isFinite(ms) ? (ms / 1000).toLocaleString(undefined, { maximumFractionDigits: 3 }) + " s" : "—";
}
function time(value) {
  if (!Number.isFinite(value)) return "—";
  return new Date(value * 1000).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
    second: "2-digit",
  });
}
function textLink(label, url, css = "") {
  const link = element("a", label, css);
  link.href = url;
  return link;
}
function route() {
  const [section, runId, taskId] = location.hash.slice(1).split("/");
  return { section: Object.hasOwn(views, section) ? section : "tasks", runId, taskId };
}
function apiPath(section, runId) {
  return "/api/operator/" + (section === "tests" ? "sandbox" : "runs") + "/" + encodeURIComponent(runId);
}
function routePath(section, runId, taskId) {
  return "#" + [section, runId, taskId].filter(Boolean).map(encodeURIComponent).join("/");
}
function meta(entries) {
  const list = element("dl", undefined, "meta");
  for (const [label, value] of entries) {
    const row = element("div"),
      description = element("dd");
    description.append(value instanceof Node ? value : document.createTextNode(value ?? "—"));
    row.append(element("dt", label), description);
    list.append(row);
  }
  return list;
}
function sectionTitle(title, action) {
  const row = element("div", undefined, "section-head");
  row.append(element("h2", title));
  if (action) row.append(action);
  return row;
}
function panel(title, ...children) {
  const result = element("section", undefined, "panel");
  result.append(element("h2", title), ...children);
  return result;
}
function pageHead(title, subtitle, actions = []) {
  const row = element("header", undefined, "page-head"),
    left = element("div");
  left.append(element("h1", title));
  if (subtitle) left.append(element("p", subtitle, "heading-context"));
  row.append(left);
  if (actions.length) {
    const right = element("div", undefined, "actions");
    right.append(...actions);
    row.append(right);
  }
  return row;
}
function empty(host, message) {
  host.append(element("p", message, "empty"));
}
function collection(section) {
  return (section === "tests" ? app.overview.sandbox_runs : app.overview.runs) || [];
}
function makeTable(labels, classes = []) {
  const wrapper = element("div", undefined, "table-panel");
  const table = element("table"),
    head = table.createTHead().insertRow();
  labels.forEach((label, i) => {
    const cell = element("th", label, classes[i]);
    cell.scope = "col";
    head.append(cell);
  });
  wrapper.append(table);
  return { wrapper, body: table.createTBody() };
}
function addCells(tr, values, classes = []) {
  values.forEach((value, i) => {
    const cell = tr.insertCell();
    if (classes[i]) cell.className = classes[i];
    cell.append(value instanceof Node ? value : document.createTextNode(String(value ?? "—")));
  });
}
function navigateRow(row, link) {
  row.className = "clickable";
  row.addEventListener("click", (event) => {
    if (!event.target.closest("a, button, input,select") && !window.getSelection()?.toString()) link.click();
  });
}
function testLink() {
  const local = app.overview.test_url || "/demo";
  const link = textLink("Open test page", local, "button primary");
  link.target = "_blank";
  link.rel = "noopener";
  return link;
}
function updateNav(section) {
  document.querySelectorAll("nav [data-view]").forEach((link) => {
    if (link.dataset.view === section) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
}
function renderTasks(host, section, runId) {
  const testing = section === "tests",
    runs = collection(section);
  host.append(
    pageHead(
      views[section],
      testing
        ? "Individual checkpoint attempts from the test page."
        : "Assignments and responses in a collection run.",
      testing
        ? [testLink()]
        : [
            textLink("Test history", "#tests", "button"),
            button("New run", () => openDialog("run-dialog"), "button primary"),
          ],
    ),
  );
  if (!runs.length) {
    empty(
      host,
      testing
        ? "No tests recorded yet. Open the test page and press Test challenge."
        : "No runs yet. Create a run to begin collecting tasks.",
    );
    return;
  }
  if (!app.record) {
    empty(host, "This run could not be found.");
    return;
  }
  const scope = element("div", undefined, "scope"),
    label = element("label", testing ? "Test collection" : "Run");
  const select = element("select");
  select.id = "run-select";
  label.htmlFor = select.id;
  for (const r of runs) {
    const option = element("option", r.title);
    option.value = r.id;
    option.selected = r.id === runId;
    select.append(option);
  }
  select.addEventListener("change", () => {
    location.hash = routePath(section, select.value);
  });
  scope.append(label, select);
  if (!testing) scope.append(textLink("Run details", routePath("runs", runId)));
  else
    scope.append(downloadButton("Download trace", apiPath(section, runId) + "/trace.json", "checkpoint-tests.json"));
  host.append(scope);
  const counters = element("div", undefined, "summary-grid");
  const attempts = app.record.attempts,
    tasks = app.record.tasks;
  const counts = testing
    ? [
        ["Tests", tasks.length],
        ["Submitted", attempts.filter((a) => a.status === "submitted").length],
        ["Skipped", attempts.filter((a) => a.status === "skipped").length],
      ]
    : [
        ["Tasks", tasks.length],
        ["Submitted", tasks.filter((t) => t.status === "done").length],
        ["Attempts", attempts.length],
      ];
  for (const [label, value] of counts) {
    const m = element("div", undefined, "metric");
    m.append(element("span", label), element("strong", number(value)));
    counters.append(m);
  }
  host.append(counters);
  const pane = element("section", undefined, "section");
  const controls = element("div", undefined, "toolbar");
  const search = element("input");
  search.type = "search";
  search.placeholder = "Search tasks";
  search.setAttribute("aria-label", "Search tasks");
  search.value = app.search;
  const filter = element("select");
  filter.setAttribute("aria-label", "Filter by status");
  for (const status of [
    "all",
    ...(testing ? ["done", "skipped", "leased", "expired"] : ["ready", "leased", "done"]),
  ]) {
    const o = element("option", status === "all" ? "All statuses" : displayStatus(status));
    o.value = status;
    filter.append(o);
  }
  filter.value = app.filter;
  const rows = element("div");
  const groups = new Map();
  for (const attempt of attempts) {
    if (!groups.has(attempt.task_id)) groups.set(attempt.task_id, []);
    groups.get(attempt.task_id).push(attempt);
  }
  const all = tasks
    .map((task) => {
      const instances = groups.get(task.id) || [];
      const last = instances.at(-1);
      return {
        task,
        instances,
        last,
        clip: inputName(task),
        title: kinds[task.kind] || task.kind,
        updated: Math.max(task.created_at || 0, last?.claimed_at || 0, last?.ended_at || 0, task.completed_at || 0),
      };
    })
    .reverse()
    .sort((a, b) => b.updated - a.updated);
  function updateRows() {
    rows.replaceChildren();
    const q = app.search.trim().toLowerCase();
    const actual = all.filter(
      ({ task, clip, title }) =>
        (app.filter === "all" || task.status === app.filter) &&
        (!q || [task.id, clip, title, task.kind].some((s) => String(s).toLowerCase().includes(q))),
    );
    app.page = Math.min(app.page, Math.max(1, Math.ceil(actual.length / pageSize)));
    if (!actual.length) {
      empty(rows, all.length ? "No tasks match these filters." : "No tasks have been issued.");
      return;
    }
    const classes = ["", "", "", "wide", "wide"],
      { wrapper, body } = makeTable(
        ["Task", "Input", "Status", testing ? "Choice" : "Attempts", "Last activity"],
        classes,
      );
    wrapper.classList.add("task-table");
    const start = (app.page - 1) * pageSize;
    for (const { task, instances, last, clip, title, updated } of actual.slice(start, start + pageSize)) {
      const row = body.insertRow(),
        a = textLink(title, routePath(section, runId, task.id), "primary-link");
      const name = element("div");
      name.append(a, element("span", task.id.slice(0, 8), "sub mono"));
      const choice = last?.gate?.options?.find((o) => o.id === last.selected_option_id)?.label;
      addCells(
        row,
        [name, clip, badge(task.status), testing ? choice || "—" : instances.length, time(updated)],
        classes,
      );
      navigateRow(row, a);
    }
    const foot = element("div", undefined, "list-foot");
    foot.append(
      element(
        "span",
        number(start + 1) + "–" + number(Math.min(start + pageSize, actual.length)) + " of " + number(actual.length),
      ),
    );
    if (actual.length > pageSize) {
      const controls = element("div", undefined, "actions");
      const prev = button("Previous", () => {
          app.page--;
          updateRows();
        }),
        next = button("Next", () => {
          app.page++;
          updateRows();
        });
      prev.disabled = app.page === 1;
      next.disabled = start + pageSize >= actual.length;
      controls.append(prev, next);
      foot.append(controls);
    }
    rows.append(wrapper, foot);
  }
  search.addEventListener("input", () => {
    app.search = search.value;
    app.page = 1;
    updateRows();
  });
  filter.addEventListener("change", () => {
    app.filter = filter.value;
    app.page = 1;
    updateRows();
  });
  controls.append(search, filter);
  pane.append(controls, rows);
  host.append(pane);
  updateRows();
}
function inputClips(task) {
  const data = task.input || {};
  return data.clip ? [data.clip] : data.clips || data.timeline || [];
}
function inputName(task) {
  const clips = inputClips(task);
  return clips.length === 1 ? clips[0].title || clips[0].id : clips.length ? clips.length + " clips" : "—";
}
function describeResult(task, result) {
  if (!result) return "No response submitted.";
  if (task.kind === "trim") return "Keep " + seconds(result.in_ms) + " – " + seconds(result.out_ms);
  if (task.kind === "compare") {
    const i = task.input.candidates.findIndex((o) => o.id === result.candidate_id);
    return i >= 0 ? "Keep cut " + String.fromCharCode(65 + i) : result.candidate_id;
  }
  if (task.kind === "sequence")
    return result.order.map((id) => task.input.clips.find((c) => c.id === id)?.title || id).join(" → ");
  if (task.kind === "review") return result.decision === "approve" ? "Approved" : "Revision requested";
  return JSON.stringify(result);
}
function raw(label, data) {
  const block = element("details", undefined, "records");
  block.append(element("summary", label), element("pre", JSON.stringify(data, null, 2)));
  return block;
}
function showMedia(title, clips, blobUrl = null) {
  if (!clips.length) return;
  const dialog = byId("media-dialog"),
    video = byId("monitor");
  app.media?.abort();
  if (app.mediaBlob) URL.revokeObjectURL(app.mediaBlob);
  app.mediaBlob = blobUrl;
  if (!dialog.open) dialog.showModal();
  byId("media-message").hidden = true;
  let first = true;
  function load(i) {
    app.media?.abort();
    app.media = new AbortController();
    const signal = app.media.signal,
      c = clips[i],
      src = blobUrl || safeMedia(c.src);
    byId("media-title").textContent = title + (clips.length > 1 ? " · " + (i + 1) + " of " + clips.length : "");
    video.removeAttribute("poster");
    if (safeMedia(c.poster)) video.poster = safeMedia(c.poster);
    video.addEventListener(
      "loadedmetadata",
      () => {
        if (Number.isFinite(c.in_ms)) video.currentTime = c.in_ms / 1000;
        video.play().catch(() => {});
      },
      { signal },
    );
    let ended = false;
    function advance() {
      if (ended) return;
      ended = true;
      if (i + 1 < clips.length) load(i + 1);
      else video.pause();
    }
    video.addEventListener(
      "timeupdate",
      () => {
        if (Number.isFinite(c.out_ms) && video.currentTime * 1000 >= c.out_ms) advance();
      },
      { signal },
    );
    video.addEventListener("ended", advance, { signal });
    video.addEventListener(
      "play",
      () => {
        if (ended) load(0);
      },
      { signal },
    );
    if (!src) {
      byId("media-message").textContent = "Preview unavailable.";
      byId("media-message").hidden = false;
      return;
    }
    video.src = src;
    video.load();
    if (first) {
      first = false;
      video.focus({ preventScroll: true });
    }
  }
  load(0);
}
function playFilmButton(label, path, title) {
  return button(label, async (event) => {
    const target = event.currentTarget;
    target.disabled = true;
    try {
      const blob = await request(path + "film.mp4", { blob: true });
      if (target.isConnected) showMedia(title || "Result", [{}], URL.createObjectURL(blob));
    } catch (error) {
      announce(error.message);
    } finally {
      target.disabled = false;
    }
  });
}
function inputPanel(task) {
  const data = task.input || {},
    clips = inputClips(task);
  const block = panel("Input", element("p", inputName(task)));
  if (data.feedback) block.append(element("p", data.feedback));
  const controls = element("div", undefined, "source-list");
  for (const c of clips) {
    if (c.src)
      controls.append(
        button(clips.length === 1 ? "Preview source" : "Preview " + (c.title || c.id), () =>
          showMedia(c.title || "Source", [c]),
        ),
      );
  }
  for (const [i, c] of (data.candidates || []).entries())
    if (data.clip?.src)
      controls.append(
        button("Preview cut " + String.fromCharCode(65 + i), () =>
          showMedia("Candidate cut", [{ ...data.clip, ...c }]),
        ),
      );
  if (controls.childNodes.length) block.append(controls);
  return block;
}
function optionsBlock(attempt) {
  const grid = element("div", undefined, "option-grid");
  for (const option of attempt.gate?.options || []) {
    const selected = option.id === attempt.selected_option_id,
      figure = element("figure", undefined, "option" + (selected ? " chosen" : ""));
    if (safeMedia(option.thumbnail)) {
      const img = element("img");
      img.src = safeMedia(option.thumbnail);
      img.alt = option.label + " frame at " + seconds(option.frame_ms);
      figure.append(img);
    }
    const cap = element("figcaption", option.label + (selected ? " · Selected" : ""));
    cap.append(element("span", seconds(option.in_ms) + " – " + seconds(option.out_ms), "sub"));
    figure.append(cap);
    grid.append(figure);
  }
  return grid;
}
function attemptCard(a, index) {
  const card = element("section", undefined, "panel"),
    header = element("div", undefined, "section-head");
  header.append(element("h3", "Attempt " + (index + 1)), badge(a.status));
  card.append(header);
  const pub = app.overview.publishers.find((p) => p.id === a.publisher);
  const decision = a.events?.find((e) => e.type === "choose");
  card.append(
    meta([
      ["Participant", a.visitor],
      ["Publisher", pub?.name || a.publisher],
      ["Interface", a.presentation === "gate" ? "Checkpoint" : "Full editor"],
      ["Claimed", time(a.claimed_at)],
      ["Ended", time(a.ended_at)],
      ["Response time", seconds(decision?.at_ms)],
    ]),
  );
  if (a.gate?.options?.length) {
    card.append(element("h3", a.gate.prompt, "event-title"), optionsBlock(a));
  }
  if (a.events?.length) {
    card.append(element("h3", "Event trace", "event-title"));
    const { wrapper, body } = makeTable(["Offset", "Event", "Value"]);
    wrapper.classList.add("trace");
    for (const event of a.events) {
      const { at_ms, type, ...rest } = event;
      const keys = Object.keys(rest);
      const value =
        keys.length === 1 && keys[0] === "value"
          ? typeof rest.value === "object"
            ? JSON.stringify(rest.value)
            : String(rest.value)
          : keys.length
            ? JSON.stringify(rest)
            : "—";
      addCells(body.insertRow(), [seconds(at_ms), type, value]);
    }
    card.append(wrapper);
  } else card.append(element("p", "No interaction events recorded.", "help"));
  return card;
}
function taskDetail(host, section, runId, taskId) {
  const parentPath = routePath(section, runId),
    task = app.record?.tasks.find((t) => t.id === taskId);
  const crumbs = element("div", undefined, "crumbs");
  crumbs.append(textLink(views[section], parentPath), element("span", "/"), element("span", taskId, "mono"));
  host.append(crumbs);
  if (!task) {
    empty(host, "This task could not be found.");
    return;
  }
  const attempts = app.record.attempts.filter((a) => a.task_id === taskId);
  const title = kinds[task.kind] || task.kind;
  host.append(pageHead(title, app.record.run.title + " · " + inputName(task), [badge(task.status)]));
  const info = element("div", undefined, "panel");
  info.append(
    meta([
      ["Task ID", element("span", task.id, "mono")],
      ["Source", section === "tests" ? "Test page" : "Collection run"],
      ["Created", time(task.created_at)],
      ["Attempts", attempts.length],
    ]),
  );
  host.append(info);
  const accepted = attempts.find((a) => a.status === "submitted" && a.selected_option_id);
  const choice = accepted?.gate?.options?.find((o) => o.id === accepted.selected_option_id);
  const blocks = element("div", undefined, "input-output section");
  const output = panel(
    "Output",
    element(
      "p",
      choice ? choice.label + " · " + describeResult(task, task.result) : describeResult(task, task.result),
    ),
  );
  if (task.result?.note) output.append(element("p", task.result.note, "muted"));
  if (task.kind === "trim" && task.result && task.input.clip?.src)
    output.append(
      button("Preview selected cut", () => showMedia("Selected cut", [{ ...task.input.clip, ...task.result }])),
    );
  blocks.append(inputPanel(task), output);
  host.append(blocks);
  if (task.parents?.length) {
    const deps = element("div", undefined, "section"),
      links = element("div", undefined, "actions");
    deps.append(sectionTitle("Parent tasks"));
    for (const id of task.parents) {
      const p = app.record.tasks.find((t) => t.id === id);
      links.append(
        textLink(
          (p ? kinds[p.kind] + " · " + inputName(p) : "Task") + " · " + id.slice(0, 8),
          routePath(section, runId, id),
          "button",
        ),
      );
    }
    deps.append(links);
    host.append(deps);
  }
  const log = element("section", undefined, "section");
  log.append(sectionTitle("Attempts", element("span", number(attempts.length), "count")));
  if (attempts.length) attempts.forEach((a, i) => log.append(attemptCard(a, i)));
  else empty(log, "No visitor has claimed this task yet.");
  host.append(log, raw("Raw task data", { task, attempts }));
}
function runActions(record, section = "runs") {
  const actions = element("div", undefined, "actions"),
    r = record.run,
    path = apiPath(section, r.id) + "/";
  actions.append(downloadButton("Trace JSON", path + "trace.json", r.id + "-trace.json"));
  if (r.status === "complete") {
    actions.append(
      downloadButton("Dataset ZIP", path + "bundle.zip", r.id + "-dataset.zip"),
      downloadButton("Edit JSON", path + "edit.json", r.id + "-edit.json"),
      downloadButton("Export MP4", path + "film.mp4", r.id + ".mp4"),
      playFilmButton("Play result", path, r.title),
    );
  } else {
    const sequence = record.tasks.filter((t) => t.kind === "sequence" && t.result?.order).at(-1);
    if (sequence) {
      const cuts = sequence.result.order.map((id) => sequence.input.clips.find((c) => c.id === id));
      if (cuts.every((c) => c?.src))
        actions.append(button("Preview current sequence", () => showMedia("Current sequence", cuts)));
    }
  }
  return actions;
}
function runsView(host, runId) {
  if (runId) {
    const crumb = element("div", undefined, "crumbs");
    crumb.append(textLink("Runs", "#runs"), element("span", "/"), element("span", runId, "mono"));
    host.append(crumb);
    if (!app.record) {
      empty(host, "This run could not be found.");
      return;
    }
    const { run, manifest, tasks, attempts } = app.record;
    host.append(
      pageHead(run.title, "Collection run", [textLink("Inspect tasks", routePath("tasks", runId), "button primary")]),
    );
    host.append(
      panel(
        "Run details",
        meta([
          ["Run ID", run.id],
          ["Status", displayStatus(run.status)],
          ["Created", time(run.created_at)],
          ["Submitted", run.completed + " of " + run.total],
          ["Issued tasks", tasks.length],
          ["Attempts", attempts.length],
        ]),
      ),
    );
    const source = panel("Environment", element("p", manifest.title), element("p", manifest.brief, "muted"));
    const previews = element("div", undefined, "source-list");
    for (const clip of manifest.clips || []) previews.append(button(clip.title, () => showMedia(clip.title, [clip])));
    const full = textLink("Open full editor", "/contribute", "button");
    full.target = "_blank";
    full.rel = "noopener";
    previews.append(full);
    source.append(previews);
    host.append(source, panel("Artifacts", runActions(app.record)));
    return;
  }
  host.append(
    pageHead("Runs", "Collection runs and single-editor controls.", [
      button("New run", () => openDialog("run-dialog"), "button primary"),
    ]),
  );
  const { wrapper, body } = makeTable(["Run", "Status", "Submitted", "Created"]);
  for (const r of collection("tasks")) {
    const row = body.insertRow(),
      anchor = textLink(r.title, routePath("runs", r.id), "primary-link");
    addCells(row, [anchor, badge(r.status), r.completed + " / " + r.total, time(r.created_at)]);
    navigateRow(row, anchor);
  }
  if (body.rows.length) host.append(wrapper);
  else empty(host, "No collection runs yet.");
  const solo = element("section", undefined, "section");
  solo.append(
    sectionTitle(
      "Single-editor controls",
      button("Create invite", () => openDialog("solo-dialog")),
    ),
  );
  const list = element("div");
  list.id = "solo-list";
  solo.append(list);
  host.append(solo);
  renderSolo();
}
function publishersView(host) {
  host.append(
    pageHead("Publishers", "Registered websites and production collection activity.", [
      button("Add publisher", () => openDialog("publisher-dialog"), "button primary"),
    ]),
  );
  const list = element("div");
  list.id = "publisher-list";
  host.append(list);
  renderPublishers();
}
function render() {
  const { section, runId, taskId } = route();
  const selectedRun = runId || collection(section)[0]?.id;
  const key = [section, selectedRun].join("/");
  if (key !== app.listKey) {
    app.search = "";
    app.filter = "all";
    app.page = 1;
    app.listKey = key;
  }
  const workspace = byId("workspace");
  workspace.replaceChildren();
  updateNav(section);
  document.title = views[section] + " · Captcha AI";
  if (section === "publishers") publishersView(workspace);
  else if (section === "runs") runsView(workspace, runId);
  else if (taskId) taskDetail(workspace, section, selectedRun, taskId);
  else renderTasks(workspace, section, selectedRun);
}
async function refresh({ force = false, throwError = false } = {}) {
  const serial = ++app.serial,
    hash = location.hash;
  try {
    const overview = await request("/api/operator/overview");
    const { section, runId } = route(),
      set = (section === "tests" ? overview.sandbox_runs : overview.runs) || [];
    const selected = runId ? set.find((r) => r.id === runId) : set[0];
    let record = null;
    if (selected && (section === "tasks" || section === "tests" || (section === "runs" && runId)))
      record = await request(apiPath(section, selected.id));
    if (serial !== app.serial || hash !== location.hash) return;
    const fingerprint = JSON.stringify([hash, overview, record]);
    app.overview = overview;
    app.record = record;
    setConnection("Connected", true);
    announce("");
    byId("run-dialog-brief").textContent = overview.manifest?.title || "Start a collection run.";
    if (force || fingerprint !== app.fingerprint) {
      const rawWasOpen = app.lastHash === hash && Boolean(byId("workspace").querySelector("details.records[open]"));
      app.fingerprint = fingerprint;
      app.lastHash = hash;
      render();
      if (rawWasOpen) {
        const item = byId("workspace").querySelector("details.records");
        if (item) item.open = true;
      }
    }
  } catch (error) {
    if (serial === app.serial && !byId("auth-dialog").open) {
      setConnection("Disconnected", false);
      announce(error.message);
    }
    if (throwError) throw error;
  }
}
function attachForm(id, action) {
  const form = byId(id);
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const errorNode = form.querySelector(".form-error"),
      submit = form.querySelector('[type="submit"]');
    submit.disabled = true;
    errorNode.hidden = true;
    try {
      await action(form);
      form.closest("dialog").close();
      form.reset();
    } catch (error) {
      errorNode.textContent = error.message;
      errorNode.hidden = false;
    } finally {
      submit.disabled = false;
    }
  });
}
for (const control of document.querySelectorAll("[data-close]")) {
  control.addEventListener("click", () => control.closest("dialog").close());
}
attachForm("run-form", async () => {
  const run = await request("/api/operator/runs", {
    method: "POST",
    body: { title: byId("run-title").value.trim() },
  });
  location.hash = routePath("runs", run.id);
});
attachForm("publisher-form", async () => {
  await request("/api/operator/publishers", {
    method: "POST",
    body: { name: byId("publisher-name").value.trim(), origin: byId("publisher-origin").value.trim() },
  });
  await refresh({ force: true });
});
attachForm("solo-form", async () => {
  const result = await request("/api/operator/solo", {
    method: "POST",
    body: { title: byId("solo-title").value.trim() },
  });
  const invite = safeMedia(result.url);
  if (invite) app.soloInvites.set(result.id, invite);
  await refresh({ force: true });
});
attachForm("auth-form", async () => {
  app.auth = byId("operator-token").value.trim();
  await refresh({ throwError: true, force: true });
  try {
    sessionStorage.setItem("cutroom.operator.token", app.auth);
  } catch {
    /* Keep in memory. */
  }
});
byId("media-dialog").addEventListener("close", () => {
  app.media?.abort();
  const video = byId("monitor");
  video.pause();
  video.removeAttribute("src");
  video.load();
  if (app.mediaBlob) {
    URL.revokeObjectURL(app.mediaBlob);
    app.mediaBlob = null;
  }
});
byId("monitor").addEventListener("error", () => {
  if (!byId("media-dialog").open) return;
  byId("media-message").textContent = "The preview could not be loaded.";
  byId("media-message").hidden = false;
});
document.querySelector(".skip").addEventListener("click", (event) => {
  event.preventDefault();
  byId("main").focus({ preventScroll: true });
  byId("main").scrollIntoView({ block: "start" });
});
window.addEventListener("hashchange", () => {
  updateNav(route().section);
  window.scrollTo(0, 0);
  refresh({ force: true });
});
window.addEventListener("focus", () => {
  if (!document.querySelector("dialog[open]")) refresh();
});
document.addEventListener("visibilitychange", () => {
  if (!document.hidden && !document.querySelector("dialog[open]")) refresh();
});
refresh();
setInterval(() => {
  if (
    !document.hidden &&
    !document.querySelector("dialog[open]") &&
    !byId("workspace").contains(document.activeElement)
  )
    refresh();
}, 6000);
