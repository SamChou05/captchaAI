'use strict';

const selector = (id) => document.getElementById(id);
const invite = location.hash.slice(1);
const apiPath = '/api/solo/' + encodeURIComponent(invite);
const video = selector('footage');
let info,
  draft,
  key,
  selected,
  mode = 'source',
  segments = [],
  cursor = 0,
  target = 0,
  playing = false,
  busy = false;
let byId;

function read() {
  try {
    return JSON.parse(sessionStorage.getItem(key));
  } catch {
    return null;
  }
}
function persist() {
  try {
    if (draft) sessionStorage.setItem(key, JSON.stringify(draft));
    else sessionStorage.removeItem(key);
  } catch {
    /* Edits stay usable in memory when storage is disabled. */
  }
}
function notice(text = '') {
  selector('notice').textContent = text;
  selector('notice').hidden = !text;
}
function elapsed() {
  return Math.min(86400000, Math.max(0, Date.now() - draft.start, draft.events.at(-1)?.at_ms || 0));
}
function log(type, fields = {}) {
  if (!draft || draft.pending || busy) return;
  const list = draft.events;
  if (list.length >= 510) {
    if (list.at(-1).type === 'overflow') list.at(-1).value = Math.min(2147483647, list.at(-1).value + 1);
    else list.push({ type: 'overflow', at_ms: elapsed(), value: 1 });
  } else list.push({ type, at_ms: elapsed(), ...fields });
  persist();
}
function seconds(ms) {
  return (ms / 1000).toFixed(2) + 's';
}
function chosen() {
  return draft.order.map((id) => ({ clip_id: id, ...draft.trims[id] }));
}
function length(rows) {
  return rows.reduce((sum, row) => sum + row.out_ms - row.in_ms, 0);
}
function showDelivery(title, detail, retry = false) {
  stop();
  selector('consent').hidden = true;
  selector('workbench').hidden = true;
  selector('delivery').hidden = false;
  selector('delivery-title').textContent = title;
  selector('delivery-info').textContent = detail;
  selector('retry').hidden = !retry;
}
async function load() {
  if (!invite || !/^[A-Za-z0-9_-]{32,128}$/.test(invite)) {
    selector('title').textContent = 'Open a single-editor invitation.';
    selector('brief').textContent = 'Your study organizer can provide a private editing link.';
    return;
  }
  try {
    const response = await fetch(apiPath, { cache: 'no-store', credentials: 'omit' });
    if (!response.ok) throw new Error('This editing invitation could not be opened.');
    info = await response.json();
    byId = new Map(info.manifest.clips.map((clip) => [clip.id, clip]));
    key = 'cutroom:solo:' + info.id;
    selector('title').textContent = info.title;
    selector('brief').textContent = '';
    if (info.status === 'complete') {
      draft = null;
      persist();
      showDelivery('Reel submitted.', 'This single-editor session is complete.');
      return;
    }
    draft = read();
    if (draft?.pending) {
      showDelivery('Confirm delivery.', 'Retry the original submission to confirm it was saved.', true);
    } else if (draft) {
      begin();
    } else selector('consent').hidden = false;
  } catch (error) {
    selector('title').textContent = 'Editor unavailable.';
    notice(error.message + ' Reload the page to try again.');
  }
}
function begin() {
  const sources = info.manifest.clips;
  if (!draft) {
    draft = {
      start: Date.now(),
      events: [],
      order: sources.map((c) => c.id),
      trims: {},
      selected: sources[0].id
    };
    for (const clip of sources)
      draft.trims[clip.id] = { in_ms: 0, out_ms: Math.min(clip.duration_ms, info.manifest.max_duration_ms) };
    log('open');
  }
  selected = byId.has(draft.selected) ? draft.selected : sources[0].id;
  selector('brief').textContent = info.manifest.brief;
  selector('consent').hidden = true;
  selector('delivery').hidden = true;
  selector('workbench').hidden = false;
  drawList();
  displayTrim();
  openSource();
}
function selectShot(id) {
  selected = id;
  draft.selected = id;
  log('select_clip', { value: id });
  displayTrim();
  drawList();
  openSource();
}
function drawList(focus) {
  const list = selector('clips');
  list.replaceChildren();
  const ids = draft.order.concat([...byId.keys()].filter((id) => !draft.order.includes(id)));
  for (const id of ids) {
    const index = draft.order.indexOf(id);
    const clip = byId.get(id);
    const row = document.createElement('li');
    const checkLabel = document.createElement('label');
    checkLabel.className = 'include-label';
    const check = document.createElement('input');
    check.type = 'checkbox';
    check.checked = index >= 0;
    check.setAttribute('aria-label', 'Include ' + clip.title);
    check.onchange = () => {
      if (check.checked) draft.order.push(id);
      else draft.order.splice(index, 1);
      log('move', { value: id, operation: check.checked ? 'include' : 'exclude' });
      drawList(check.getAttribute('aria-label'));
      if (mode === 'reel') openSource();
    };
    checkLabel.append(check);
    const number = document.createElement('span');
    number.className = 'shot-number';
    number.textContent = index < 0 ? '—' : String(index + 1).padStart(2, '0');
    const shot = document.createElement('button');
    shot.type = 'button';
    shot.className = 'shot-button';
    shot.textContent = clip.title;
    shot.setAttribute('aria-pressed', String(selected === id));
    shot.onclick = () => selectShot(id);
    row.append(checkLabel, number, shot);
    for (const [delta, operation, arrow] of [
      [-1, 'earlier', '↑'],
      [1, 'later', '↓']
    ]) {
      const move = document.createElement('button');
      move.type = 'button';
      move.className = 'row-control';
      move.textContent = arrow;
      move.setAttribute('aria-label', 'Move ' + clip.title + ' ' + operation);
      move.disabled = index < 0 || index + delta < 0 || index + delta >= draft.order.length;
      move.onclick = () => {
        const other = index + delta;
        [draft.order[index], draft.order[other]] = [draft.order[other], draft.order[index]];
        log('move', { value: id, operation });
        drawList(move.getAttribute('aria-label'));
        if (mode === 'reel') openSource();
      };
      row.append(move);
    }
    list.append(row);
  }
  if (focus) {
    const item = [...list.querySelectorAll('[aria-label]')].find(
      (node) => node.getAttribute('aria-label') === focus
    );
    if (item && !item.disabled) item.focus();
  }
  updateLength();
}
function updateLength() {
  const duration = length(chosen());
  const max = info.manifest.max_duration_ms;
  const invalid = !duration || duration > max;
  selector('length').textContent =
    seconds(duration) +
    ' total · ' +
    seconds(max) +
    ' maximum' +
    (duration > max ? ' · Shorten or remove a shot.' : '');
  selector('length').classList.toggle('over', invalid);
  selector('submit').disabled = invalid || busy;
  selector('preview-reel').disabled = !duration;
}
function displayTrim() {
  const clip = byId.get(selected),
    trim = draft.trims[selected];
  selector('trim-title').textContent = 'Trim · ' + clip.title;
  for (const [id, key] of [
    ['trim-in', 'in_ms'],
    ['trim-out', 'out_ms']
  ]) {
    selector(id).max = String(clip.duration_ms);
    selector(id).value = String(trim[key]);
  }
  selector('in-label').textContent = seconds(trim.in_ms);
  selector('out-label').textContent = seconds(trim.out_ms);
}
function changeTrim(key, value) {
  const duration = byId.get(selected).duration_ms;
  const trim = draft.trims[selected];
  const minimum = Math.min(200, duration, info.manifest.max_duration_ms);
  if (key === 'in_ms') trim.in_ms = Math.max(0, Math.min(trim.out_ms - minimum, value));
  else trim.out_ms = Math.max(trim.in_ms + minimum, Math.min(duration, value));
  displayTrim();
  updateLength();
  persist();
  if (mode !== 'source') openSource();
  stop();
  seek(key === 'in_ms' ? trim.in_ms : trim.out_ms - 1);
}
function openSource() {
  const clip = byId.get(selected);
  showSegments('source', [{ clip_id: clip.id, in_ms: 0, out_ms: clip.duration_ms }]);
}
function showSegments(which, rows, autoplay = false) {
  stop();
  mode = which;
  segments = rows;
  cursor = 0;
  playing = autoplay;
  selector('seek').max = String(length(segments));
  activate(0, rows[0].in_ms);
  if (autoplay) {
    log('preview', { value: which, target: rows[0].clip_id });
    log('play', { target: rows[0].clip_id });
    selector('play').textContent = 'Ⅱ';
    selector('play').setAttribute('aria-label', 'Pause footage');
  }
}
function activate(index, position) {
  cursor = index;
  target = position;
  const id = segments[index].clip_id,
    clip = byId.get(id);
  const src = new URL(clip.src, location.href).href;
  const prefix = mode === 'reel' ? 'Reel · ' : mode === 'trim' ? 'Trim · ' : 'Source · ';
  selector('media-title').textContent = prefix + clip.title;
  if (video.src !== src || video.error) {
    if (clip.poster) video.poster = clip.poster;
    else video.removeAttribute('poster');
    video.src = src;
    video.load();
  } else if (video.readyState >= 1) {
    video.currentTime = position / 1000;
    if (playing) playMedia();
  }
  paint(position);
}
function paint(time) {
  if (!segments.length) return;
  const segment = segments[cursor];
  const elapsed =
    length(segments.slice(0, cursor)) +
    Math.max(0, Math.min(segment.out_ms - segment.in_ms, time - segment.in_ms));
  selector('seek').value = String(Math.round(elapsed));
  selector('time').textContent = seconds(elapsed) + ' / ' + seconds(length(segments));
}
function seek(offset) {
  let remaining = Math.max(0, Math.min(length(segments) - 1, offset));
  for (const [index, segment] of segments.entries()) {
    const span = segment.out_ms - segment.in_ms;
    if (remaining < span) return activate(index, segment.in_ms + remaining);
    remaining -= span;
  }
}
function stop() {
  playing = false;
  video.pause();
  selector('play').textContent = '▶';
  selector('play').setAttribute('aria-label', 'Play footage');
}
function playMedia() {
  video.play().catch((error) => {
    if (error.name === 'AbortError') return;
    stop();
    notice('Playback could not start. Try playing the footage again.');
  });
}
function advance() {
  if (!playing) return;
  if (cursor + 1 < segments.length) activate(cursor + 1, segments[cursor + 1].in_ms);
  else {
    stop();
    seek(0);
  }
}
video.addEventListener('loadedmetadata', () => {
  video.currentTime = target / 1000;
  if (playing) playMedia();
});
video.addEventListener('timeupdate', () => {
  const time = video.currentTime * 1000;
  if (playing && !video.seeking && segments[cursor] && time >= segments[cursor].out_ms - 20) advance();
  else paint(time);
});
video.addEventListener('ended', advance);
video.addEventListener('error', () => {
  stop();
  notice('Could not load this shot. Retry playback.');
});
selector('play').onclick = () => {
  const id = segments[cursor].clip_id;
  if (playing) {
    stop();
    log('pause', { target: id });
  } else {
    playing = true;
    selector('play').textContent = 'Ⅱ';
    selector('play').setAttribute('aria-label', 'Pause footage');
    log('preview', { value: mode, target: id });
    log('play', { target: id });
    if (video.error) activate(cursor, target);
    else playMedia();
  }
};
selector('seek').oninput = (event) => seek(Number(event.target.value));
selector('seek').onchange = () => log('seek', { target: segments[cursor].clip_id, value: Math.round(target) });
selector('preview-reel').onclick = () => showSegments('reel', chosen(), true);
selector('preview-shot').onclick = () =>
  showSegments('trim', [{ clip_id: selected, ...draft.trims[selected] }], true);
for (const [id, key, type] of [
  ['trim-in', 'in_ms', 'trim_in'],
  ['trim-out', 'out_ms', 'trim_out']
]) {
  selector(id).oninput = (e) => changeTrim(key, Number(e.target.value));
  selector(id).onchange = () => log(type, { target: selected, value: draft.trims[selected][key] });
}
async function submit() {
  if (busy) return;
  if (!draft.pending) {
    const timeline = chosen();
    if (!timeline.length || length(timeline) > info.manifest.max_duration_ms) return;
    draft.pending = { timeline, events: draft.events.concat({ type: 'submit', at_ms: elapsed() }) };
    persist();
  }
  busy = true;
  selector('workbench').inert = true;
  selector('retry').disabled = true;
  stop();
  notice('Saving the finished reel…');
  try {
    const response = await fetch(apiPath, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      cache: 'no-store',
      credentials: 'omit',
      body: JSON.stringify(draft.pending)
    });
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      const error = new Error(data.error || 'Your submission could not be saved.');
      error.status = response.status;
      throw error;
    }
    draft = null;
    persist();
    notice();
    showDelivery('Reel submitted.', 'Your complete edit and its action history have been recorded.');
  } catch (error) {
    if (error.status === 400 || error.status === 422) {
      draft.pending = null;
      persist();
      begin();
    } else if (error.status === 409) {
      await load();
    } else {
      showDelivery('Confirm delivery.', 'Retry the same submission to confirm it was saved.', true);
    }
    notice(error.message);
  } finally {
    busy = false;
    selector('workbench').inert = false;
    selector('retry').disabled = false;
    if (draft && !draft.pending) updateLength();
  }
}
selector('start').onclick = begin;
selector('submit').onclick = submit;
selector('retry').onclick = submit;
load();
