'use strict';

const publisher = new URLSearchParams(location.search).get('publisher') || '';
const storageKey = 'cutroom:visitor:' + publisher;
const draftKey = 'cutroom:edit:' + publisher;
const screen = document.querySelector('#screen');
const notice = document.querySelector('#notice');
const stage = document.querySelector('#stage-name');
let participant,
  assignment,
  edit,
  pending = false,
  primaryButton,
  validate;
const players = new Set();
const parentOrigin = (() => {
  try {
    return new URL(document.referrer || location.ancestorOrigins?.[0]).origin;
  } catch {
    return '*';
  }
})();

function storage(which, operation, key, value) {
  try {
    const area = window[which];
    if (operation === 'get') return area.getItem(key);
    if (operation === 'set') area.setItem(key, value);
    else area.removeItem(key);
  } catch {
    /* Storage can be unavailable in a publisher iframe. */
  }
  return null;
}
function visitor() {
  if (participant) return participant;
  participant = storage('localStorage', 'get', storageKey) || storage('sessionStorage', 'get', storageKey);
  if (!participant) {
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    participant = Array.from(bytes, (b) => b.toString(16).padStart(2, '0')).join('');
    storage('localStorage', 'set', storageKey, participant);
    storage('sessionStorage', 'set', storageKey, participant);
  }
  return participant;
}
function saveDraft() {
  if (edit) storage('sessionStorage', 'set', draftKey, JSON.stringify(edit));
}
function readDraft() {
  try {
    return JSON.parse(storage('sessionStorage', 'get', draftKey));
  } catch {
    return null;
  }
}
function forgetDraft() {
  edit = null;
  storage('sessionStorage', 'remove', draftKey);
}
function postParent(message) {
  if (window.parent !== window && parentOrigin) window.parent.postMessage(message, parentOrigin);
}
function elapsed() {
  return Math.min(86400000, Math.max(edit.events.at(-1)?.at_ms || 0, Date.now() - edit.start, 0));
}
function record(type, value, target, operation) {
  if (!edit || edit.submission || pending) return;
  // Reserve slots for an explicit truncation count and the final submission.
  if (edit.events.length >= 126) {
    const last = edit.events.at(-1);
    if (last.type === 'overflow') last.value = Math.min(2147483647, last.value + 1);
    else if (edit.events.length < 127) edit.events.push({ type: 'overflow', at_ms: elapsed(), value: 1 });
    saveDraft();
    return;
  }
  const row = { type, at_ms: elapsed() };
  if (value !== undefined) row.value = value;
  if (target !== undefined) row.target = target;
  if (operation !== undefined) row.operation = operation;
  edit.events.push(row);
  saveDraft();
}
function setNotice(message = '') {
  notice.textContent = message;
  notice.hidden = !message;
}
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function button(label, action, cls = '') {
  const node = el('button', 'btn ' + cls, label);
  node.type = 'button';
  node.addEventListener('click', action);
  return node;
}
function heading(title, description) {
  const block = el('div', 'heading');
  block.append(el('h1', '', title));
  if (description) block.append(el('p', 'help', description));
  return block;
}
function resetScreen(name) {
  for (const player of [...players]) player.dispose();
  primaryButton = null;
  validate = null;
  screen.replaceChildren();
  stage.textContent = name;
  setNotice();
}
function formatTime(ms) {
  return (Math.max(0, ms) / 1000).toFixed(2) + 's';
}
async function api(path, payload) {
  const response = await fetch('/api/' + path, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      'X-Relay-Widget': document.querySelector('meta[name="relay-widget-ticket"]')?.content || ''
    },
    body: JSON.stringify({ ...payload, publisher }),
    credentials: 'omit',
    cache: 'no-store'
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(
      typeof data.error === 'string' ? data.error : 'The editor could not save this request.'
    );
    error.status = response.status;
    throw error;
  }
  return data;
}
function showIntro() {
  resetScreen('Visitor studio');
  screen.append(
    heading('Help edit a short reel.', 'Make one edit or review a cut that another visitor left behind.')
  );
  screen.append(
    el(
      'p',
      'help notice-copy',
      'If you join, Captcha AI saves your edit, playback actions, timing, and a random ID for this publisher. A reviewer can read any revision note you submit. You can skip an assignment.'
    )
  );
  const start = button('Open an assignment', () => claim(), 'primary');
  start.id = 'start-work';
  start.disabled = !publisher;
  const actions = el('div', 'actions');
  actions.append(start);
  screen.append(actions);
  if (!publisher) setNotice('Open this studio from a participating publisher.');
}
function terminal(status) {
  assignment = null;
  forgetDraft();
  resetScreen('Visitor studio');
  if (status === 'submitted') {
    screen.append(heading('Edit saved.', 'Your contribution is recorded. You can return to the publisher.'));
  } else if (status === 'skipped') {
    screen.append(heading('Assignment released.', 'Another visitor can pick it up.'));
  } else if (status === 'expired') {
    screen.append(heading('This assignment has closed.', 'You can check for another available edit.'));
  } else {
    screen.append(
      heading(
        'No assignment available.',
        'There is no eligible edit for you right now. New work becomes available as other visitors finish.'
      )
    );
  }
  const actions = el('div', 'actions');
  actions.append(button('Check for another edit', () => claim()));
  screen.append(actions);
  if (status === 'submitted' || status === 'skipped') postParent({ type: 'relay:complete', status });
}
async function claim() {
  if (pending || !publisher) return;
  pending = true;
  screen.querySelectorAll('button').forEach((b) => (b.disabled = true));
  setNotice('Looking for an available edit…');
  try {
    const { assignment: next } = await api('claim', { publisher, participant: visitor() });
    pending = false;
    if (!next) return terminal('empty');
    assignment = next;
    const saved = readDraft();
    edit =
      saved && saved.token === next.token && Array.isArray(saved.events)
        ? saved
        : { token: next.token, start: Date.now(), events: [], draft: {}, submission: null };
    if (!edit.events.length) record('open');
    renderAssignment();
  } catch (error) {
    pending = false;
    if (error.status === 401 || error.status === 403) return refreshAccess(error.message);
    showIntro();
    setNotice('Could not open an assignment. ' + error.message);
  }
}
function setValid() {
  if (primaryButton && validate) primaryButton.disabled = pending || !validate();
}
function lockEditor(lock) {
  screen.inert = lock;
  if (lock) {
    for (const player of players) player.stop();
  }
}
async function finish(skip = false) {
  if (pending || !assignment || (!skip && !validate())) return;
  pending = true;
  lockEditor(true);
  setNotice(skip ? 'Releasing assignment…' : 'Saving your edit…');
  const payload = { token: assignment.token, participant: visitor() };
  if (!skip) {
    if (!edit.submission) {
      edit.submission = {
        result: structuredClone(edit.draft),
        events: edit.events.concat({
          type: 'submit',
          at_ms: elapsed()
        })
      };
      saveDraft();
    }
    Object.assign(payload, edit.submission);
  }
  try {
    await api(skip ? 'skip' : 'submit', payload);
    pending = false;
    lockEditor(false);
    terminal(skip ? 'skipped' : 'submitted');
  } catch (error) {
    pending = false;
    lockEditor(false);
    if (error.status === 401 || error.status === 403) return refreshAccess(error.message);
    if ([404, 409, 410].includes(error.status)) return terminal('expired');
    if (error.status === 400 || error.status === 422) {
      edit.submission = null;
      saveDraft();
    }
    if (!skip && edit.submission) {
      retryView();
    } else {
      setNotice(error.message + ' Please try again.');
      setValid();
    }
  }
}
function refreshAccess(message) {
  resetScreen('Studio access');
  screen.append(heading('Refresh the editing session.', message));
  const actions = el('div', 'actions');
  actions.append(button('Reload studio', () => location.reload(), 'primary'));
  screen.append(actions);
}
function retryView() {
  resetScreen('Recover edit');
  screen.append(
    heading('Confirm your saved edit.', 'The last save was interrupted. Retry it to confirm delivery.')
  );
  const actions = el('div', 'actions');
  primaryButton = button('Retry save', () => finish(), 'primary');
  validate = () => true;
  actions.append(primaryButton);
  screen.append(actions);
}
function toolbar(label, isValid) {
  validate = isValid;
  const actions = el('div', 'actions');
  primaryButton = button(label, () => finish(), 'primary');
  primaryButton.id = 'submit-edit';
  const skip = button('Skip assignment', () => finish(true), 'subtle');
  actions.append(primaryButton, skip);
  screen.append(actions);
  setValid();
}
function detailsBrief() {
  const text = assignment.brief || assignment.input.brief;
  if (!text) return;
  const details = el('details', 'brief');
  details.append(el('summary', '', 'Project brief'), el('p', '', text));
  screen.append(details);
}

// One monitor can play a source interval or a sequence of intervals from different files.
class Monitor {
  constructor(segments, label, target) {
    this.targetId = target;
    this.root = el('div', 'monitor');
    this.label = el('p', 'monitor-label', label);
    this.picture = el('div', 'picture');
    this.video = el('video');
    this.video.playsInline = true;
    this.video.muted = true;
    this.video.preload = 'metadata';
    this.video.setAttribute('aria-label', label);
    this.picture.append(this.video);
    this.transport = el('div', 'transport');
    this.playButton = button('▶', () => this.toggle(), 'transport-button');
    this.playButton.setAttribute('aria-label', 'Play ' + label);
    this.scrub = el('input', 'range');
    this.scrub.type = 'range';
    this.scrub.min = '0';
    this.scrub.step = '1';
    this.scrub.setAttribute('aria-label', 'Seek ' + label);
    this.clock = el('span', 'numeric');
    this.transport.append(this.playButton, this.scrub, this.clock);
    this.root.append(this.label, this.picture, this.transport);
    this.video.addEventListener('loadedmetadata', () => {
      if (!this.segments.length) return;
      this.video.currentTime = this.target / 1000;
      if (this.wantsPlay) this.playMedia();
    });
    this.video.addEventListener('timeupdate', () => {
      if (!this.segments.length) return;
      if (
        this.wantsPlay &&
        !this.video.seeking &&
        this.video.currentTime * 1000 >= this.segments[this.index].out_ms - 20
      ) {
        this.next();
      } else {
        this.paint();
      }
    });
    this.video.addEventListener('ended', () => {
      if (this.wantsPlay) this.next();
    });
    this.video.addEventListener('error', () => {
      this.stop();
      setNotice('Could not load the footage. Retry playback, or skip this assignment.');
    });
    this.scrub.addEventListener('input', () => this.seek(Number(this.scrub.value)));
    this.scrub.addEventListener('change', () => record('seek', Number(this.scrub.value), this.eventTarget()));
    players.add(this);
    this.setSegments(segments);
  }
  eventTarget() {
    return this.targetId || this.segments[this.index]?.id;
  }
  setSegments(segments) {
    this.stop();
    this.segments = segments;
    this.length = segments.reduce((sum, c) => sum + c.out_ms - c.in_ms, 0);
    this.scrub.max = String(this.length);
    this.scrub.disabled = !segments.length;
    this.playButton.disabled = !segments.length;
    this.index = 0;
    if (segments.length) this.activate(0, segments[0].in_ms);
    else {
      this.video.removeAttribute('src');
      this.video.removeAttribute('poster');
      this.video.load();
      this.clock.textContent = '0.00s';
    }
  }
  activate(index, position) {
    this.index = index;
    const clip = this.segments[index];
    this.target = position;
    const source = new URL(clip.src, location.href).href;
    if (this.video.src !== source || this.video.error) {
      if (clip.poster) this.video.poster = clip.poster;
      else this.video.removeAttribute('poster');
      this.video.src = source;
      this.video.load();
    } else if (this.video.readyState >= 1) {
      this.video.currentTime = position / 1000;
      if (this.wantsPlay) this.playMedia();
    }
    this.paint(position);
  }
  seek(offset) {
    if (!this.segments.length) return;
    let rest = Math.min(Math.max(0, offset), Math.max(0, this.length - 1));
    for (const [index, clip] of this.segments.entries()) {
      const span = clip.out_ms - clip.in_ms;
      if (rest < span) return this.activate(index, clip.in_ms + rest);
      rest -= span;
    }
  }
  paint(position) {
    if (!this.segments?.length) return;
    const clip = this.segments[this.index];
    const before = this.segments.slice(0, this.index).reduce((sum, c) => sum + c.out_ms - c.in_ms, 0);
    const sourceTime = position ?? this.video.currentTime * 1000;
    const offset = Math.round(
      before + Math.min(clip.out_ms - clip.in_ms, Math.max(0, sourceTime - clip.in_ms))
    );
    this.scrub.value = String(offset);
    this.clock.textContent = formatTime(offset) + ' / ' + formatTime(this.length);
  }
  next() {
    if (!this.wantsPlay) return;
    if (this.index + 1 < this.segments.length) {
      this.activate(this.index + 1, this.segments[this.index + 1].in_ms);
    } else {
      this.stop();
      this.seek(0);
    }
  }
  playMedia() {
    this.video.play().catch((error) => {
      if (error.name === 'AbortError') return;
      this.stop();
      setNotice('Playback could not start. Try the play control again.');
    });
  }
  toggle() {
    if (this.wantsPlay) {
      this.stop();
      record('pause', undefined, this.eventTarget());
      return;
    }
    for (const peer of players) if (peer !== this) peer.stop();
    if (!this.segments.length) return;
    record('play', undefined, this.eventTarget());
    this.wantsPlay = true;
    this.playButton.textContent = 'Ⅱ';
    this.playButton.setAttribute('aria-label', 'Pause ' + this.label.textContent);
    if (this.video.error) this.activate(this.index, this.target);
    else this.playMedia();
  }
  stop() {
    this.wantsPlay = false;
    this.video.pause();
    this.playButton.textContent = '▶';
    this.playButton.setAttribute('aria-label', 'Play ' + this.label.textContent);
  }
  dispose() {
    this.stop();
    this.segments = [];
    this.video.removeAttribute('src');
    this.video.load();
    players.delete(this);
  }
}
function trimEditor(input) {
  const clip = input.clip;
  const limit = Math.min(clip.duration_ms, input.max_duration_ms || clip.duration_ms);
  const minimum = Math.min(200, limit);
  const draft = edit.draft;
  if (!Number.isInteger(draft.in_ms)) {
    draft.in_ms = 0;
    draft.out_ms = limit;
    saveDraft();
  }
  const monitor = new Monitor([{ ...clip, in_ms: 0, out_ms: clip.duration_ms }], clip.title, clip.id);
  screen.append(monitor.root);
  const ranges = el('div', 'controls-grid');
  const fields = {};
  for (const [key, label] of [
    ['in_ms', 'Start'],
    ['out_ms', 'End']
  ]) {
    const row = el('label', 'trim-label');
    const title = el('span', '', label);
    const output = el('span', 'value');
    title.append(output);
    const slider = el('input', 'range');
    slider.type = 'range';
    slider.min = '0';
    slider.max = String(clip.duration_ms);
    slider.step = '1';
    slider.setAttribute('aria-label', label + ' time');
    fields[key] = { slider, output };
    row.append(title, slider);
    ranges.append(row);
    slider.addEventListener('input', () => {
      monitor.stop();
      const number = Number(slider.value);
      if (key === 'in_ms') draft.in_ms = Math.max(0, Math.min(draft.out_ms - minimum, number));
      else draft.out_ms = Math.max(draft.in_ms + minimum, Math.min(clip.duration_ms, number));
      update();
      monitor.seek(key === 'in_ms' ? draft.in_ms : draft.out_ms - 1);
      saveDraft();
    });
    slider.addEventListener('change', () =>
      record(key === 'in_ms' ? 'trim_in' : 'trim_out', draft[key], clip.id)
    );
  }
  const lengthLabel = el('p', 'timing');
  function update() {
    for (const [key, field] of Object.entries(fields)) {
      field.slider.value = String(draft[key]);
      field.output.textContent = formatTime(draft[key]);
    }
    const length = draft.out_ms - draft.in_ms;
    lengthLabel.textContent = 'Selected ' + formatTime(length) + ' · Limit ' + formatTime(limit);
    setValid();
  }
  const preview = button(
    'Play selected trim',
    () => {
      if (!monitor.segments.length) return;
      monitor.label.textContent = 'Selected trim · ' + clip.title;
      monitor.setSegments([{ ...clip, in_ms: draft.in_ms, out_ms: draft.out_ms }]);
      monitor.toggle();
    },
    'small'
  );
  for (const { slider } of Object.values(fields)) {
    slider.addEventListener('pointerdown', () => {
      const s = monitor.segments[0];
      monitor.label.textContent = clip.title;
      if (s.in_ms !== 0 || s.out_ms !== clip.duration_ms)
        monitor.setSegments([{ ...clip, in_ms: 0, out_ms: clip.duration_ms }]);
    });
    slider.addEventListener('keydown', () => {
      const s = monitor.segments[0];
      monitor.label.textContent = clip.title;
      if (s.in_ms !== 0 || s.out_ms !== clip.duration_ms)
        monitor.setSegments([{ ...clip, in_ms: 0, out_ms: clip.duration_ms }]);
    });
  }
  const tools = el('div', 'inline-controls');
  tools.append(preview, lengthLabel);
  screen.append(ranges, tools);
  update();
  toolbar('Submit trim', () => draft.out_ms > draft.in_ms && draft.out_ms - draft.in_ms <= limit);
}
function compareEditor(input) {
  const grid = el('div', 'compare');
  const options = [];
  function update() {
    for (const { id, control } of options)
      control.setAttribute('aria-pressed', String(edit.draft.candidate_id === id));
    setValid();
  }
  input.candidates.forEach((candidate, index) => {
    const label = 'Cut ' + String.fromCharCode(65 + index);
    const card = el('div', 'cut-choice');
    const monitor = new Monitor(
      [{ ...input.clip, in_ms: candidate.in_ms, out_ms: candidate.out_ms }],
      label,
      candidate.id
    );
    const control = button('Choose ' + label, () => {
      edit.draft.candidate_id = candidate.id;
      record('choose', candidate.id);
      update();
    });
    options.push({ id: candidate.id, control });
    card.append(
      monitor.root,
      el('p', 'timing', formatTime(candidate.in_ms) + ' – ' + formatTime(candidate.out_ms)),
      control
    );
    grid.append(card);
  });
  screen.append(grid);
  update();
  toolbar('Submit choice', () => input.candidates.some((c) => c.id === edit.draft.candidate_id));
}
function sequenceEditor(input) {
  const byId = new Map(input.clips.map((c) => [c.id, c]));
  const allIds = input.clips.map((c) => c.id);
  if (!Array.isArray(edit.draft.order)) {
    edit.draft.order = [...(input.previous_order || allIds)];
    saveDraft();
  }
  const draft = edit.draft;
  const clipLength = (c) => c.out_ms - c.in_ms;
  const chosen = () => draft.order.map((id) => byId.get(id));
  const length = () => chosen().reduce((sum, c) => sum + clipLength(c), 0);
  const limit = input.max_duration_ms || assignment.max_duration_ms;
  const monitor = new Monitor(chosen(), 'Sequence preview');
  const list = el('ol', 'sequence-list');
  const total = el('p', 'timing');
  if (input.feedback) screen.append(el('p', 'feedback', 'Reviewer requested a change. ' + input.feedback));
  screen.append(monitor.root, list, total);
  function drawRows(restoreFocus) {
    list.replaceChildren();
    const ids = [...draft.order, ...allIds.filter((id) => !draft.order.includes(id))];
    ids.forEach((id) => {
      const index = draft.order.indexOf(id),
        clip = byId.get(id);
      const row = el('li');
      const checkLabel = el('label', 'include-label');
      const check = el('input');
      check.type = 'checkbox';
      check.checked = index !== -1;
      check.setAttribute('aria-label', 'Include ' + clip.title);
      check.addEventListener('change', () => {
        if (check.checked) draft.order.push(id);
        else draft.order.splice(index, 1);
        record('move', id, undefined, check.checked ? 'include' : 'exclude');
        redraw('Include ' + clip.title);
      });
      checkLabel.append(check);
      row.append(
        checkLabel,
        el('span', 'shot-number', index < 0 ? '—' : String(index + 1).padStart(2, '0')),
        el('span', 'clip-name', clip.title)
      );
      for (const [delta, arrow] of [
        [-1, '↑'],
        [1, '↓']
      ]) {
        const direction = delta < 0 ? 'earlier' : 'later';
        const label = 'Move ' + clip.title + ' ' + direction;
        const move = button(arrow, () => {
          const at = index + delta;
          [draft.order[index], draft.order[at]] = [draft.order[at], draft.order[index]];
          record('move', id, undefined, direction);
          redraw(label);
        });
        move.className = 'row-control';
        move.setAttribute('aria-label', label);
        move.disabled = index < 0 || index + delta < 0 || index + delta >= draft.order.length;
        row.append(move);
      }
      list.append(row);
    });
    if (restoreFocus) {
      const match = [...list.querySelectorAll('[aria-label]')].find(
        (n) => n.getAttribute('aria-label') === restoreFocus
      );
      if (match && !match.disabled) match.focus();
    }
  }
  function redraw(focus) {
    drawRows(focus);
    monitor.setSegments(chosen());
    total.textContent = formatTime(length()) + ' selected · Limit ' + formatTime(limit);
    setValid();
    saveDraft();
  }
  redraw();
  toolbar('Submit sequence', () => draft.order.length > 0 && length() <= limit);
}
function reviewEditor(input) {
  const draft = edit.draft;
  const monitor = new Monitor(input.timeline, 'Final sequence');
  screen.append(monitor.root);
  const group = el('div', 'choice-line');
  const noteLabel = el('label', 'note-label', 'What should change in the clip order or selection?');
  const note = el('textarea');
  note.maxLength = 500;
  note.rows = 2;
  note.value = draft.note || '';
  note.placeholder = 'e.g. Put the wider shot first.';
  noteLabel.append(note);
  note.addEventListener('input', () => {
    draft.note = note.value;
    saveDraft();
    setValid();
  });
  const choices = [];
  function update() {
    for (const { name, b } of choices) b.setAttribute('aria-pressed', String(draft.decision === name));
    noteLabel.hidden = draft.decision !== 'revise';
    setValid();
  }
  for (const [name, label] of [
    ['approve', 'Approve reel'],
    ['revise', 'Request revision']
  ]) {
    const b = button(label, () => {
      draft.decision = name;
      draft.note = name === 'revise' ? note.value : '';
      record('review', name);
      update();
      if (name === 'revise') note.focus();
    });
    choices.push({ name, b });
    group.append(b);
  }
  const order = input.timeline.map((c) => c.title).join(' → ');
  screen.append(el('p', 'help', order), group, noteLabel);
  update();
  toolbar(
    'Submit review',
    () => draft.decision === 'approve' || (draft.decision === 'revise' && Boolean(draft.note?.trim()))
  );
}
function renderAssignment() {
  if (edit.submission) return retryView();
  const config = {
    trim: ['Trim', 'Set the start and end.', 'Choose the strongest continuous moment in this shot.'],
    compare: ['Compare', 'Which cut works better?', 'Play both cuts and pick the one you would keep.'],
    sequence: [
      'Sequence',
      'Arrange the reel.',
      'Move clips into order. Uncheck any you want to leave out, then preview your cut.'
    ],
    review: [
      'Review',
      'Review the assembled reel.',
      'Play the sequence, then approve it or describe the change it needs.'
    ]
  }[assignment.kind];
  if (!config) {
    resetScreen('Assignment');
    screen.append(heading('This edit type is unavailable.'));
    toolbar('Release assignment', () => false);
    return;
  }
  resetScreen(config[0]);
  if (assignment.run_title) screen.append(el('p', 'meta', assignment.run_title));
  screen.append(heading(config[1], config[2]));
  detailsBrief();
  ({ trim: trimEditor, compare: compareEditor, sequence: sequenceEditor, review: reviewEditor })[
    assignment.kind
  ](assignment.input);
}
new ResizeObserver((entries) => {
  const height = Math.ceil(entries[0].target.getBoundingClientRect().height);
  postParent({ type: 'relay:resize', height });
}).observe(document.querySelector('#studio'));
showIntro();
const savedEdit = readDraft();
if (publisher && savedEdit?.submission) {
  edit = savedEdit;
  assignment = { token: savedEdit.token };
  retryView();
} else if (publisher && savedEdit?.token) {
  claim();
}
