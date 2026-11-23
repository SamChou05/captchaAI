(() => {
  'use strict';
  const script = document.currentScript;
  const publisher = script?.dataset.publisher;
  if (!publisher || !/^[a-zA-Z0-9_-]{1,96}$/.test(publisher)) return;
  const base = new URL(script.src).origin;
  const url = new URL('/widget', base);
  url.searchParams.set('publisher', publisher);

  function createFrame(title) {
    const frame = document.createElement('iframe');
    frame.title = title;
    frame.src = url.href;
    frame.referrerPolicy = 'origin';
    frame.setAttribute('sandbox', 'allow-scripts allow-same-origin');
    return frame;
  }

  function fromFrame(event, frame) {
    return event.origin === base && event.source === frame.contentWindow && event.data;
  }

  function resize(frame, height) {
    if (Number.isFinite(height)) {
      frame.style.height = Math.ceil(Math.max(100, Math.min(3200, height))) + 'px';
    }
  }

  function signal(target, type, status) {
    target.dispatchEvent(new CustomEvent(type, {bubbles:true, detail:{publisher, status}}));
  }

  if (script.dataset.mode !== 'gate') {
    const frame = createFrame('Contribute a short edit for Captcha AI');
    frame.loading = 'lazy';
    frame.style.cssText = 'display:block;width:100%;height:370px;border:0;color-scheme:light';
    script.insertAdjacentElement('afterend', frame);
    function onMessage(event) {
      if (!frame.isConnected) { window.removeEventListener('message', onMessage); return; }
      if (!fromFrame(event, frame)) return;
      if (event.data.type === 'relay:resize') resize(frame, event.data.height);
      if (event.data.type === 'relay:complete' && ['submitted','skipped'].includes(event.data.status)) {
        signal(frame, 'cutroom:complete', event.data.status);
      }
    }
    window.addEventListener('message', onMessage);
    return;
  }

  const selector = script.dataset.trigger;
  if (!selector || !window.HTMLDialogElement?.prototype.showModal) return;
  try { document.querySelector(selector); } catch { return; }
  url.searchParams.set('presentation', 'gate');
  const sandbox = script.dataset.sandbox === 'true';
  if (sandbox) url.searchParams.set('sandbox', '1');
  const stylesheet = document.createElement('link');
  stylesheet.rel = 'stylesheet';
  stylesheet.href = new URL('/gate-host.css', base).href;
  document.head.append(stylesheet);

  let active = false;
  let releasing = false;
  document.addEventListener('click', (event) => {
    const trigger = event.target instanceof Element && event.target.closest(selector);
    if (!trigger || event.defaultPrevented || event.button !== 0 ||
        event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    if (active) return;
    if (releasing && !sandbox) {
      // Live visits share one lease. Each sandbox frame owns a separate sample.
      signal(trigger, 'cutroom:continue', 'unavailable');
      return;
    }
    active = true;

    const dialog = document.createElement('dialog');
    dialog.className = 'cutroom-gate-dialog';
    dialog.setAttribute('aria-label', 'Captcha AI challenge');
    const frame = createFrame('Choose a moment for a video');
    frame.className = 'cutroom-gate-frame';
    const loading = document.createElement('div');
    loading.className = 'cutroom-gate-loading';
    loading.textContent = 'Opening challenge…';
    const fallback = document.createElement('button');
    fallback.className = 'cutroom-gate-fallback';
    fallback.type = 'button';
    fallback.textContent = 'Skip challenge';
    loading.append(fallback);
    dialog.append(loading, frame);

    let finished = false;
    let backingOut = false;
    let releaseTimer;
    const loadTimer = window.setTimeout(() => finish('unavailable', true, true), 5000);

    function finish(status, cleanupPending = false, requestDismiss = false) {
      if (finished) return;
      finished = true;
      clearTimeout(loadTimer);
      clearTimeout(releaseTimer);
      window.removeEventListener('message', onMessage);
      dialog.close();
      if (cleanupPending) {
        releasing = true;
        // A fast exit can beat the claim response. Let the hidden frame return its lease.
        const cleanupTimer = window.setTimeout(remove, 17000);
        function remove() {
          clearTimeout(cleanupTimer);
          window.removeEventListener('message', onCleanup);
          dialog.remove();
          releasing = false;
        }
        function onCleanup(event) {
          if (!fromFrame(event, frame)) return;
          if (event.data.type === 'relay:settled' ||
              (event.data.type === 'relay:complete' && !event.data.cleanupPending)) remove();
          else if (requestDismiss && event.data.type === 'relay:ready') {
            frame.contentWindow.postMessage({type:'relay:dismiss'}, base);
          }
        }
        window.addEventListener('message', onCleanup);
        if (requestDismiss) frame.contentWindow?.postMessage({type:'relay:dismiss'}, base);
      } else dialog.remove();
      active = false;
      trigger.focus({preventScroll:true});
      if (backingOut) return;
      if (status === 'submitted' || status === 'skipped') signal(trigger, 'cutroom:complete', status);
      signal(trigger, 'cutroom:continue', status);
    }

    function back() {
      if (backingOut) return;
      backingOut = true;
      // Keep the frame alive briefly while it releases any outstanding work.
      frame.contentWindow?.postMessage({type:'relay:dismiss'}, base);
      releaseTimer = window.setTimeout(() => finish('skipped', true, true), 1500);
    }

    function onMessage(event) {
      if (!fromFrame(event, frame)) return;
      const {type, height, status, cleanupPending} = event.data;
      if (type === 'relay:ready') {
        clearTimeout(loadTimer);
        if (backingOut) frame.contentWindow.postMessage({type:'relay:dismiss'}, base);
        else {
          loading.hidden = true;
          frame.classList.add('cutroom-gate-ready');
          frame.focus();
        }
      }
      if (type === 'relay:resize') resize(frame, height);
      if (type === 'relay:back') back();
      if (type === 'relay:complete' && ['submitted','skipped','empty','unavailable'].includes(status)) {
        finish(status, cleanupPending === true);
      }
    }

    window.addEventListener('message', onMessage);
    dialog.addEventListener('cancel', (event) => { event.preventDefault(); back(); });
    dialog.addEventListener('click', (event) => {
      if (event.target !== dialog) return;
      const box = dialog.getBoundingClientRect();
      if (event.clientX < box.left || event.clientX > box.right ||
          event.clientY < box.top || event.clientY > box.bottom) back();
    });
    fallback.addEventListener('click', () => finish('unavailable', true, true));
    document.body.append(dialog);
    dialog.showModal();
  }, true);
  if (sandbox) script.dataset.sandboxReady = 'true';
})();
