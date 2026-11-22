'use strict';

const {prompt: instructions, questions, forms} = window.STUDY;
const lookup = new Map(questions.map(q => [q.id, q]));
const DESCRIPTIONS = {accept: 'Go ahead', correct: 'Wait', unsure: 'Unsure', timeout: 'Timed out', interrupted: 'Interrupted'};
const LIMIT = 8000;
const app = document.getElementById('app');
const quit = document.getElementById('quit');
const offline = document.getElementById('offline');
let run = null;
let queue = [];
let current = null;
let pending = null;
let phase = '';
let start = null;
let trialStart = null;
let frame = null;

function shuffled(list) {
  const copy = [...list];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function go(next, content) {
  cancelAnimationFrame(frame);
  phase = next;
  start = null;
  app.innerHTML = content;
  quit.hidden = run === null || next === 'complete';
  offline.hidden = !quit.hidden;
  app.focus({preventScroll: true});
  window.scrollTo(0,0);
}
function button(id, handler) {
  document.getElementById(id).onclick = handler;
}

function consent() {
  go('consent', `
    <div class="intro">
      <section>
        <div class="label"><span class="tiny-dot"></span>Edit review</div>
        <h1>Would you let the<br>edit <em>go ahead?</em></h1>
        <p class="lede">Help us learn when people accept or interrupt an assistant’s next move. Every edit is fictional.</p>
        <div class="stats"><span><strong>12</strong> reviews</span><span>About <strong>3</strong> minutes</span></div>
      </section>
      <section class="deck">
        <h2>Before you begin</h2>
        <p>Read each goal at your pace. Once you reveal a draft, you’ll have 8 seconds to decide. Some people find the timer stressful.</p>
        <p>Your choices, timings, prior experience and a random run ID stay in this tab. You can download your record at the end and decide whether to share it.</p>
        <p>Taking part is voluntary. Quit or close the tab to erase the record held here.</p>
        <div class="actions">
          <button class="primary forward" id="agree">I agree</button>
          <button class="quiet" id="decline">Decline</button>
        </div>
      </section>
    </div>`);
  button('agree', begin);
  button('decline', () => end('Study declined.'));
}

function begin() {
  const form = Math.floor(Math.random()*forms.length);
  const id = Array.from(crypto.getRandomValues(new Uint8Array(8)), b => b.toString(16).padStart(2,'0')).join('');
  run = {
    study:'wait-i-meant-v1', consent:'local-v1', session_id:id, form,
    deadline_ms:LIMIT, prior_exposure:'unreported',
    choice_order:shuffled(['accept','correct']), trials:[]
  };
  queue = shuffled(forms[form]);
  go('briefing', `<section class="narrow">
    <div class="label">How to review</div><h2>Read, then decide.</h2>
    <p>${instructions}</p>
    <p>After “Wait,” you can pick a revised edit or leave the draft paused. Your first decision is recorded as soon as you tap. A timeout or interruption pauses the draft.</p>
    <label class="askref" for="experience">Have you seen these study edits before?</label>
    <select id="experience"><option value="unreported">Prefer to skip</option><option value="new">First time</option><option value="seen">Seen them before</option></select>
    <div class="actions"><button class="primary forward" id="start">Start reviews</button></div>
  </section>`);
  button('start', () => {
    run.prior_exposure = document.getElementById('experience').value;
    nextTrial();
  });
}

function context() {
  return `<div class="trial-header">
    <span class="label"><span class="tiny-dot"></span>${current.domain}</span>
    <span class="step">Review ${pending.order} / ${queue.length}</span>
  </div>
  <h2 class="case-name">${current.title}</h2>
  <section class="goal"><div class="label">Your goal</div>
    <p class="value">${current.goal}</p>
    <p class="details">${current.context}</p>
  </section>`;
}

function nextTrial() {
  if (run.trials.length === queue.length) return finish();
  current = lookup.get(queue[run.trials.length]);
  pending = {
    id:current.id,order:run.trials.length+1,context_interrupted:false,read_ms:null,
    choice:null,response_ms:null,goal_to_choice_ms:null,revision_options:null,
    revision:null,revision_ms:null,revision_interrupted:false
  };
  go('reading',`<section class="narrow">${context()}
    <div class="gate"><button id="reveal" disabled class="primary forward">Show proposal</button></div>
  </section>`);
  button('reveal', () => {
    if (phase !== 'reading' || start === null) return;
    pending.read_ms = Math.round(performance.now() - start);
    showProposal();
  });
  frame = requestAnimationFrame(() => {
    start = performance.now();
    trialStart = start;
    document.getElementById('reveal').disabled = false;
  });
}

function showProposal() {
  const opts = run.choice_order.map(c => `<button class="primary" disabled id="${c}">${DESCRIPTIONS[c]}</button>`).join('');
  go('review',`<section class="narrow">${context()}
    <section class="proposal">
      <div class="role-label"><span class="label">Assistant draft</span><span id="countdown" class="timer" aria-hidden="true">8 s</span></div>
      <p class="value">${current.proposal}</p><div class="track" aria-hidden="true"><i></i></div>
    </section>
    <div class="choice-row">${opts}</div><button id="unsure" disabled class="quiet full">Unsure</button>
  </section>`);
  const timer = document.getElementById('countdown');
  const bar = document.querySelector('.track i');
  const optsList = ['accept','correct','unsure'];
  for (const key of optsList) button(key, () => decide(key));
  function tick() {
    if (document.hidden) return decide('interrupted');
    if (start === null) {
      start = performance.now();
      for (const key of optsList) document.getElementById(key).disabled = false;
    }
    const remaining = LIMIT - (performance.now()-start);
    if (remaining <= 0) return decide('timeout');
    const stamp = Math.ceil(remaining/1000)+' s';
    if (timer.textContent !== stamp) timer.textContent = stamp;
    bar.style.transform = `scaleX(${remaining/LIMIT})`;
    frame = requestAnimationFrame(tick);
  }
  frame = requestAnimationFrame(tick);
}

function decide(choice) {
  if (phase !== 'review') return;
  const elapsed = start === null ? 0 : performance.now()-start;
  if (document.hidden) choice = 'interrupted';
  else if (elapsed >= LIMIT) choice = 'timeout';
  pending.choice = choice;
  if (choice === 'timeout' || choice === 'interrupted') {
    const label = choice==='timeout' ? 'The 8 seconds elapsed.' : 'The review was interrupted.';
    go('paused', `<section class="narrow">
      <div class="label">Review ${pending.order} / ${queue.length}</div>
      <h2>Draft paused.</h2><p>${label}</p>
      <button id="next" class="primary forward">Continue</button>
    </section>`);
    button('next', saveTrial);
    return;
  }
  pending.response_ms = Math.floor(elapsed);
  pending.goal_to_choice_ms = Math.floor(performance.now()-trialStart);
  if (choice==='correct') return revision();
  saveTrial();
}

function revision() {
  // Pull alternatives from the shared content, independent of the answer key.
  const options = shuffled(new Set(questions.filter(q => q.title===current.title).map(q => q.proposal)));
  pending.revision_options = options;
  go('revision', `<section class="narrow">${context()}
    <h3 class="revision-title">Which edit did you mean?</h3>
    <div class="revision-stack">${options.map((s,i)=>`<button disabled id="option${i}">${s}</button>`).join('')}</div>
    <button class="quiet full" disabled id="hold">Leave paused</button>
  </section>`);
  function revise(edit) {
    if (phase!=='revision' || start===null) return;
    pending.revision=edit;
    pending.revision_ms=Math.round(performance.now()-start);
    saveTrial();
  }
  const keys=options.map((s,i) => 'option'+i).concat('hold');
  keys.forEach((k,i) => button(k, () => revise(options[i] ?? null)));
  frame=requestAnimationFrame(() => {
    start=performance.now();
    keys.forEach(k => document.getElementById(k).disabled=false);
  });
}

function saveTrial() {
  run.trials.push(pending);
  nextTrial();
}

function finish() {
  let stats='';
  for (const [choice,label] of Object.entries(DESCRIPTIONS)) {
    const n=run.trials.filter(q=>q.choice===choice).length;
    if (n) stats+=`<div><dt>${label}</dt><dd>${n}</dd></div>`;
  }
  go('complete', `<section class="narrow">
    <div class="label">Your session</div>
    <h2>${run.trials.length} reviews complete.</h2>
    <dl class="report">${stats}</dl>
    <p>Download a copy if you’d like to keep your responses. Closing this tab erases the copy in memory.</p>
    <div class="actions"><button class="primary" id="export">Download record</button>
    <button class="quiet" id="erase">Erase from tab</button></div>
    <p class="small" id="save-note" role="status"></p>
  </section>`);
  button('erase', () => end('Session erased.'));
  button('export', () => {
    const blob = new Blob([JSON.stringify(run,null,2)+'\n'],{type:'application/json'});
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href=url;
    a.download=`wait-session-${run.session_id}.json`;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(()=>URL.revokeObjectURL(url),1000);
    document.getElementById('save-note').textContent='Download requested. A saved copy stays on your device until you delete it.';
  });
}

function end(title) {
  run=null;pending=null;current=null;queue=[];trialStart=null;
  go('ended', `<section class="narrow"><h2>${title}</h2><p>You can close this tab.</p></section>`);
}

quit.onclick=()=>end('Session erased.');
document.addEventListener('visibilitychange',()=>{
  if (!document.hidden) return;
  if (phase==='review') decide('interrupted');
  if (phase==='reading') pending.context_interrupted=true;
  if (phase==='revision') pending.revision_interrupted=true;
});
window.addEventListener('pagehide',()=>{ if (run) end('Session erased.'); });
consent();
