'use strict';

const query = new URLSearchParams(location.search);
const publisher = query.get('publisher') || '';
const sandbox = query.get('sandbox') === '1';
const visitorKey = 'cutroom:visitor:' + publisher;
// A test click is an independent sample. Live panels recover the last unacknowledged pick.
const pendingKey = sandbox ? null : 'cutroom:gate-pending:' + publisher;
const ticket = document.querySelector('meta[name="relay-widget-ticket"]')?.content || '';
const heading = document.querySelector('#prompt');
const instruction = document.querySelector('#instruction');
const choices = document.querySelector('#options');
const statusLine = document.querySelector('#status');
const skip = document.querySelector('#skip');
const retry = document.querySelector('#retry');
const motion = document.querySelector('#motion');
const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');
let assignment;
let submission;
let started;
let finished = false;
let saving = false;
let claiming = false;
let releaseRequest;
let previews = [];
let playing = !reduceMotion.matches;
let mediaTimeout;
let parentOrigin;
try {
  parentOrigin = new URL(document.referrer || location.ancestorOrigins?.[0]).origin;
} catch {
  // A standalone visit has no publisher window.
}

function notify(message) {
  if (parentOrigin && window.parent !== window) window.parent.postMessage(message, parentOrigin);
}

function stored(area, key) {
  if (!key) return null;
  try { return window[area].getItem(key); } catch { return null; }
}

function store(area, key, value) {
  if (!key) return;
  try {
    if (value === null) window[area].removeItem(key);
    else window[area].setItem(key, value);
  } catch { /* The page still works when a browser blocks embedded storage. */ }
}

function getVisitor() {
  const existing = stored('localStorage', visitorKey) || stored('sessionStorage', visitorKey);
  if (existing) return existing;
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const id = Array.from(bytes, b => b.toString(16).padStart(2, '0')).join('');
  store('localStorage', visitorKey, id);
  store('sessionStorage', visitorKey, id);
  return id;
}
const participant = getVisitor();

async function api(action, payload, keepalive = false) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 8000);
  try {
    const response = await fetch('/api/' + action, {
      method: 'POST',
      credentials: 'omit',
      cache: 'no-store',
      keepalive,
      signal: controller.signal,
      headers: { 'Content-Type': 'application/json', 'X-Relay-Widget': ticket },
      body: JSON.stringify({ publisher, participant, presentation: 'gate', ...payload })
    });
    if (!response.ok) {
      const error = new Error('Request failed');
      error.status = response.status;
      throw error;
    }
    return await response.json();
  } finally {
    clearTimeout(timer);
  }
}

function release(token) {
  if (!token) return Promise.resolve(false);
  // A conflict means the lease has already been resolved or expired.
  releaseRequest ||= api('skip', { token }, true).then(
    receipt => receipt.status === 'skipped',
    error => [404, 409, 410].includes(error.status)
  );
  return releaseRequest;
}

async function settleRelease(token) {
  if (await release(token)) forgetSubmission();
  notify({ type: 'relay:settled' });
}

function forgetSubmission() {
  if (submission && stored('sessionStorage', pendingKey) === JSON.stringify(submission)) {
    store('sessionStorage', pendingKey, null);
  }
  submission = null;
}

function complete(status, cleanupPending = false) {
  if (finished) return;
  finished = true;
  clearTimeout(mediaTimeout);
  previews.forEach(preview => preview.setPlaying(false));
  document.querySelector('.question').inert = true;
  skip.disabled = true;
  statusLine.textContent = ({
    submitted: 'Choice saved.',
    skipped: 'Challenge skipped.',
    empty: 'No challenge available.',
    unavailable: 'Challenge unavailable.'
  })[status];
  notify({ type: 'relay:complete', status, cleanupPending });
}

function skipPick() {
  if (finished) return;
  // A click was already sent if a submission exists. Only its receipt can
  // confirm whether the server wrote it before the visitor left.
  complete(submission ? 'unavailable' : 'skipped', true);
  if (!claiming && !saving) settleRelease(assignment?.token || submission?.token);
}

// The thumbnail stays visible if silent autoplay is blocked. On an image error,
// seek the actual source to the sampled frame before making the choice available.
function createPreview(clip, option, comparing) {
  const media = document.createElement('span');
  media.className = 'media';
  const image = new Image();
  image.alt = '';
  media.append(image);
  let video;
  let loopFrame;
  let imageFailed = false;
  let moving = comparing && playing;
  let resolve, reject;
  const ready = new Promise((done, fail) => { resolve = done; reject = fail; });

  function createVideo() {
    if (video) return;
    video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.preload = 'auto';
    video.setAttribute('aria-hidden', 'true');
    media.append(video);
    video.addEventListener('loadedmetadata', position);
    video.addEventListener('seeked', showFrame);
    video.addEventListener('loadeddata', showFrame);
    video.addEventListener('playing', () => {
      showFrame();
      cancelAnimationFrame(loopFrame);
      loopFrame = requestAnimationFrame(checkLoop);
    });
    video.addEventListener('pause', () => cancelAnimationFrame(loopFrame));
    video.addEventListener('ended', () => {
      if (moving) position();
    });
    video.addEventListener('error', () => {
      video.classList.remove('visible');
      if (imageFailed) reject(new Error('Preview unavailable'));
    });
    video.src = clip.src;
  }

  function checkLoop() {
    if (!moving || finished || video.paused) return;
    if (!video.seeking && video.currentTime * 1000 >= option.out_ms) {
      video.currentTime = option.in_ms / 1000;
    }
    loopFrame = requestAnimationFrame(checkLoop);
  }

  function showFrame() {
    if (finished || !video || video.seeking || video.readyState < 2) return;
    if (moving || imageFailed) {
      video.classList.add('visible');
      resolve();
    }
  }

  function position() {
    if (!video || video.readyState < 1) return;
    const target = (moving ? option.in_ms : option.frame_ms) / 1000;
    if (Math.abs(video.currentTime - target) > 0.002) video.currentTime = target;
    if (moving) video.play().catch(() => {
      if (!imageFailed) video.classList.remove('visible');
    });
    else video.pause();
  }

  image.onload = () => resolve();
  image.onerror = () => {
    imageFailed = true;
    createVideo();
    if (video.error) reject(new Error('Preview unavailable'));
    else position();
  };
  image.src = option.thumbnail;
  if (moving) createVideo();
  return {
    media,
    ready,
    setPlaying(next) {
      moving = comparing && next;
      if (moving || imageFailed) {
        createVideo();
        position();
      } else if (video) {
        video.pause();
        video.classList.remove('visible');
      }
    }
  };
}

function setMotion(next) {
  playing = next;
  previews.forEach(preview => preview.setPlaying(next));
  motion.textContent = next ? 'Pause previews' : 'Play previews';
}
motion.addEventListener('click', () => setMotion(!playing));
reduceMotion.addEventListener('change', event => setMotion(!event.matches));

async function savePick() {
  if (finished || saving || !submission) return;
  saving = true;
  skip.hidden = true;
  retry.hidden = true;
  motion.disabled = true;
  statusLine.textContent = 'Saving your pick…';
  try {
    const receipt = await api('submit', submission);
    if (receipt.status !== 'submitted') throw new Error('Missing receipt');
    forgetSubmission();
    if (finished) notify({ type: 'relay:settled' });
    else complete('submitted');
  } catch (error) {
    if (finished) {
      await settleRelease(submission.token);
      return;
    }
    if ([400, 401, 403, 404, 409, 410, 422].includes(error.status)) {
      release(submission.token);
      forgetSubmission();
      complete('unavailable');
    } else {
      statusLine.textContent = 'We couldn’t confirm your pick. Retry or skip this challenge.';
      retry.hidden = false;
      skip.hidden = false;
      retry.focus({ preventScroll: true });
    }
  } finally {
    saving = false;
  }
}

function pick(option, button) {
  if (finished || submission || started === undefined) return;
  const at = Math.min(86400000, Math.max(0, Math.round(performance.now() - started)));
  submission = {
    participant, token: assignment.token, result: option.result,
    events: [
      { type: 'open', at_ms: 0 },
      { type: 'choose', value: option.id, at_ms: at },
      { type: 'submit', at_ms: at }
    ]
  };
  store('sessionStorage', pendingKey, JSON.stringify(submission));
  choices.querySelectorAll('button').forEach(item => { item.disabled = true; });
  button.classList.add('selected');
  savePick();
}

async function showAssignment() {
  const { clip, gate } = assignment.input;
  const comparing = assignment.kind === 'compare';
  heading.textContent = gate.prompt;
  instruction.textContent = comparing
    ? 'Tap the cut you would use in the final video.'
    : 'Tap the frame you would use in the final video.';
  choices.classList.toggle('compare', comparing);
  const buttons = [];
  for (const option of gate.options) {
    const button = document.createElement('button');
    button.className = 'option';
    button.type = 'button';
    button.disabled = true;
    button.setAttribute('aria-label', option.label + ' — ' + clip.title);
    const preview = createPreview(clip, option, comparing);
    previews.push(preview);
    const caption = document.createElement('span');
    caption.className = 'caption';
    caption.textContent = option.label;
    const selector = document.createElement('span');
    selector.className = 'selector';
    selector.setAttribute('aria-hidden', 'true');
    caption.append(selector);
    button.append(preview.media, caption);
    button.addEventListener('click', () => pick(option, button));
    buttons.push(button);
    choices.append(button);
  }
  if (comparing) {
    motion.hidden = false;
    motion.textContent = playing ? 'Pause previews' : 'Play previews';
  }
  mediaTimeout = setTimeout(() => {
    if (!finished) { release(assignment.token); complete('unavailable'); }
  }, 8000);
  await Promise.all(previews.map(preview => preview.ready));
  clearTimeout(mediaTimeout);
  if (finished) return;
  started = performance.now();
  buttons.forEach(button => { button.disabled = false; });
  if (document.hasFocus() && document.activeElement === document.body) {
    heading.focus({ preventScroll: true });
  }
}

async function openGate() {
  if (sandbox !== ticket.startsWith('s.')) {
    complete('unavailable');
    return;
  }
  try {
    const saved = JSON.parse(stored('sessionStorage', pendingKey));
    if (saved?.token && saved.participant === participant && saved.result && Array.isArray(saved.events)) {
      submission = saved;
      heading.textContent = 'Saving your choice';
      await savePick();
      return;
    }
  } catch { store('sessionStorage', pendingKey, null); }
  try {
    claiming = true;
    const { assignment: next } = await api('claim', {});
    claiming = false;
    if (finished) { await settleRelease(next?.token); return; }
    if (!next) { complete('empty'); return; }
    assignment = next;
    await showAssignment();
  } catch {
    claiming = false;
    if (finished) notify({ type: 'relay:settled' });
    else { release(assignment?.token); complete('unavailable'); }
  }
}

skip.addEventListener('click', skipPick);
retry.addEventListener('click', savePick);
window.addEventListener('message', event => {
  if (event.source === window.parent && event.origin === parentOrigin && event.data?.type === 'relay:dismiss') {
    skipPick();
  }
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && !finished) {
    event.preventDefault();
    notify({ type: 'relay:back' });
  }
});
const gateElement = document.querySelector('#gate');
new ResizeObserver(() => {
  notify({ type: 'relay:resize', height: Math.ceil(gateElement.getBoundingClientRect().height) });
}).observe(gateElement);
notify({ type: 'relay:ready' });
openGate();
