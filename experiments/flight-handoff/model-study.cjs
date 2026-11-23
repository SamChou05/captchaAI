'use strict';

const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const {isDeepStrictEqual} = require('node:util');
const {listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');
const {launchChromium, benchmarkServer, openTrip} = require('./browser.cjs');
const {reconstruct} = require('./stitch.cjs');

const designs = {
  main: {trainStart: 41001, trainCount: 48, testStart: 51001, testCount: 72, fitSeeds: [7, 17, 27]},
  development: {trainStart: 42001, trainCount: 2, testStart: 52001, testCount: 2, fitSeeds: [7]}
};
const actionBudget = 12;
const segmentSize = 2;
const parallelTrips = 4;
const training = {epochs: 3, batch_size: 4};
const actions = new Set(['oneWay', 'roundTrip', 'from', 'to', 'departure', 'returning',
  'morePassengers', 'fewerPassengers', 'first', 'coach', 'submit']);

async function readIfPresent(file) {
  try { return JSON.parse(await fs.readFile(file, 'utf8')); }
  catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}

async function save(file, data) {
  await fs.mkdir(path.dirname(file), {recursive: true});
  const temp = file + '.' + process.pid + '.tmp';
  await fs.writeFile(temp, JSON.stringify(data, null, 2) + '\n');
  await fs.rename(temp, file);
}

// One outstanding request, one JSON response. A model process lives across an
// entire phase, but each inference example is an independent prompt.
function languageWorker(role, directory) {
  const python = process.env.FLIGHT_MODEL_PYTHON || path.join(__dirname, '.local/lm-venv/bin/python');
  const child = spawn(python, ['-u', 'language.py', '--role', role, '--adapters', path.join(directory, 'adapters')], {
    cwd: __dirname, stdio: ['pipe', 'pipe', 'inherit']
  });
  let pending, stopped;
  function fail(error) {
    stopped = error;
    if (pending) { pending.reject(error); pending = null; }
  }
  const ended = new Promise(resolve => {
    child.once('close', (code, signal) => {
      fail(new Error('Model worker exited: ' + (signal || code)));
      resolve();
    });
  });
  child.once('error', fail);
  child.stdin.on('error', fail);
  readline.createInterface({input: child.stdout}).on('line', line => {
    try {
      const reply = JSON.parse(line);
      assert.ok(pending, 'Received unexpected model reply');
      const {resolve, reject} = pending;
      pending = null;
      if (reply.ok) resolve(reply);
      else reject(new Error('Model worker: ' + (reply.error || JSON.stringify(reply))));
    } catch (error) { fail(error); }
  });
  return {
    request(message) {
      if (stopped) return Promise.reject(stopped);
      assert.ok(!pending, 'Only one model RPC may be in flight');
      return new Promise((resolve, reject) => {
        pending = {resolve, reject};
        child.stdin.write(JSON.stringify(message) + '\n');
      });
    },
    async close() {
      child.stdin.end();
      await ended;
    }
  };
}

function makeSegments(seed, goal, steps, width) {
  const result = [];
  for (let i = 0; i < steps.length; i += width) {
    const part = steps.slice(i, i + width);
    result.push({tripId: String(seed), goal, index: result.length, actor: 'session-' + result.length,
      entry: part[0].observation, exit: part.at(-1).after, steps: part});
  }
  return result.reverse();
}

// Keep the original pinned browser interface and read its terminal reason only
// for evaluation diagnostics. Each trip opens its own context, even in batches.
async function openScoredTrip(browser, origin, seed, mode) {
  let context;
  const trip = await openTrip({newContext: async options => {
    context = await browser.newContext(options);
    return context;
  }}, origin, seed, mode);
  const [page] = context.pages();
  return {...trip, episodeTimedOut: () => page.evaluate(() =>
    WOB_DONE_GLOBAL && WOB_REWARD_REASON === 'timed out')};
}

async function rolloutBatch(browser, origin, worker, adapter, seeds, mode, width) {
  const live = [];
  try {
    // Open after model loading, including a warm-up forward pass, so setup time
    // does not use the original benchmark's 60-second episode timer.
    const opened = await Promise.allSettled(seeds.map(seed => openScoredTrip(browser, origin, seed, mode)));
    for (const [i, result] of opened.entries()) {
      if (result.status === 'fulfilled') {
        live.push({trip: result.value, seed: seeds[i], goal: result.value.goal, steps: [], decisions: [],
          rawReward: null, end: null, repeated: 0, started: Date.now()});
      }
    }
    for (const result of opened) if (result.status === 'rejected') throw result.reason;

    for (let i = 0; i < actionBudget; i++) {
      const active = live.filter(x => !x.end);
      if (!active.length) break;
      const examples = await Promise.all(active.map(async row => {
        const observation = await row.trip.observe();
        if (row.steps.length) {
          assert.deepEqual(observation, row.steps.at(-1).after, 'Visible state changed before next decision');
        }
        const offset = Math.floor(row.steps.length / width) * width;
        return {goal: row.goal, observation, history: row.steps.slice(offset).map(step => step.action)};
      }));
      const inferenceStart = performance.now();
      const result = await worker.request({op: 'infer', adapter, temperature: 0, seed: 413, examples});
      const batchInferenceMs = performance.now() - inferenceStart;
      assert.equal(result.actions?.length, active.length, 'One action per open trip required');
      await Promise.all(active.map(async (row, idx) => {
        const action = result.actions[idx];
        const {observation, history} = examples[idx];
        row.decisions.push({action, observation, history, session: Math.floor(row.steps.length / width),
          batchInferenceMs, batchSize: active.length});
        row.rawReward = await row.trip.score();
        if (row.rawReward !== null) { row.end = 'environment-ended-during-decision'; return; }
        if (!actions.has(action)) { row.end = 'invalid-action'; return; }
        try {
          await row.trip.act(action);
        } catch (error) {
          // A disabled or unavailable control can time out. Infrastructure and
          // programming errors still fail the run and leave prior batches intact.
          if (error.name !== 'TimeoutError') throw error;
          row.rawReward = await row.trip.score();
          row.end = 'ui-action-timeout';
          row.actionError = String(error.message).split('\n')[0];
          return;
        }
        row.rawReward = await row.trip.score();
        const after = action === 'submit' ? null : await row.trip.observe();
        row.steps.push({observation, action, after});
        if (action === 'submit') {
          assert.notEqual(row.rawReward, null, 'Submitted request has no original grade');
          row.end = 'submitted';
        } else if (row.rawReward !== null) {
          row.end = 'environment-ended-during-action';
        } else {
          const prior = row.steps.at(-2);
          const unchanged = isDeepStrictEqual(observation, after);
          row.repeated = unchanged && prior?.action === action ? row.repeated + 1 : Number(unchanged);
          if (row.repeated >= 3) row.end = 'repeated-no-op';
        }
        if (!row.end && row.steps.length === actionBudget) row.end = 'action-budget';
      }));
      await Promise.all(active.filter(row => row.end).map(async row => {
        row.finished = Date.now();
        row.episodeTimedOut = row.rawReward !== null && await row.trip.episodeTimedOut();
      }));
    }
    return live.map(({seed, goal, steps, decisions, rawReward, end, started, finished, actionError, episodeTimedOut}) => {
      assert.ok(end, 'Missing termination reason');
      const segments = makeSegments(seed, goal, steps, width);
      // Validate before admitting any labels to training. A rejected first
      // action has a decision log but correctly yields zero training examples.
      if (segments.length) reconstruct(segments);
      return {seed, goal, segments, decisions, rawReward, end, actionError, episodeTimedOut, wallMs: finished - started};
    });
  } finally { await Promise.all(live.map(row => row.trip.close())); }
}

function hash(value) { return createHash('sha256').update(value).digest('hex'); }
function keyFor(goal) { return JSON.stringify(Object.entries(goal).sort(([a], [b]) => a.localeCompare(b))); }

async function collectPhase({directory, browser, origin, worker, phase, adapter, start, count, width, mode}) {
  const rows = [];
  let missing = [];
  async function runMissing() {
    const done = await rolloutBatch(browser, origin, worker, adapter, missing, mode, width);
    for (const row of done) {
      await save(path.join(directory, phase, String(row.seed) + '.json'), row);
      rows.push(row);
    }
    missing = [];
    console.error(phase + ': ' + rows.length + '/' + count + ' trips saved');
  }
  for (let seed = start; seed < start + count; seed++) {
    const cached = await readIfPresent(path.join(directory, phase, seed + '.json'));
    if (cached) { assert.equal(cached.seed, seed); rows.push(cached); }
    else missing.push(seed);
    if (missing.length === parallelTrips) await runMissing();
  }
  if (missing.length) await runMissing();
  return rows.sort((a, b) => a.seed - b.seed);
}

function exampleRows(trial) {
  if (trial.segments.length === 0) return [];
  const {goal, steps} = reconstruct(trial.segments);
  const history = [];
  return steps.map(({observation, action}, i) => {
    const result = {rank: hash(trial.seed + '/' + i), example: {goal, observation, history: [...history], action}};
    history.push(action);
    return result;
  });
}

async function replayTrip(browser, origin, row) {
  const trip = await openTrip(browser, origin, row.seed, 'train');
  try {
    assert.deepEqual(trip.goal, row.goal, 'Replay did not receive the original seeded request');
    const steps = row.segments.length ? reconstruct(row.segments).steps : [];
    let count = 0, divergence = null;
    for (const step of steps) {
      if (!isDeepStrictEqual(await trip.observe(), step.observation)) { divergence = 'before'; break; }
      try { await trip.act(step.action); }
      catch (error) {
        if (error.name !== 'TimeoutError') throw error;
        divergence = 'action-timeout';
        break;
      }
      const after = step.action === 'submit' ? null : await trip.observe();
      if (!isDeepStrictEqual(after, step.after)) { divergence = 'after'; break; }
      count++;
    }
    const originalSubmitted = row.end === 'submitted';
    const rawReward = await trip.score();
    if (!divergence && originalSubmitted && rawReward !== row.rawReward) divergence = 'grade';
    return {seed: row.seed, count, divergence, originalSubmitted, rawReward, exactReplay:
      originalSubmitted && row.rawReward === 1 && rawReward === 1 && divergence === null};
  } finally { await trip.close(); }
}

async function replayPhase(directory, arm, browser, origin, rows) {
  const audits = [];
  for (let i = 0; i < rows.length; i += parallelTrips) {
    const batch = await Promise.all(rows.slice(i, i + parallelTrips).map(async row => {
      const file = path.join(directory, 'replay-' + arm, row.seed + '.json');
      const cached = await readIfPresent(file);
      if (cached) { assert.equal(cached.seed, row.seed); return cached; }
      const audit = await replayTrip(browser, origin, row);
      await save(file, audit);
      return audit;
    }));
    audits.push(...batch);
  }
  return {attempts: rows.length, actionsReproduced: audits.reduce((n, audit) => n + audit.count, 0),
    divergences: audits.filter(audit => audit.divergence !== null).length,
    exactReplays: audits.filter(audit => audit.exactReplay).length};
}

// Equal counts within each matched goal. Rank by (seed, step) independently of
// actions and rewards. Retain full prior joined history even if a label is skipped.
function balance(solo, stitched) {
  const output = {solo: [], stitched: [], perTrip: []};
  assert.equal(solo.length, stitched.length);
  for (let i = 0; i < solo.length; i++) {
    assert.equal(solo[i].seed, stitched[i].seed);
    assert.deepEqual(solo[i].goal, stitched[i].goal);
    const from = {solo: exampleRows(solo[i]), stitched: exampleRows(stitched[i])};
    const keep = Math.min(from.solo.length, from.stitched.length);
    for (const [arm, rows] of Object.entries(from)) {
      const selected = rows.sort((a, b) => a.rank.localeCompare(b.rank)).slice(0, keep);
      output[arm].push(...selected.map(row => row.example));
    }
    output.perTrip.push({seed: solo[i].seed, solo: from.solo.length, stitched: from.stitched.length, kept: keep});
  }
  return output;
}

function describe(rows) {
  const ends = {};
  let decisions = 0, actions = 0, handoffs = 0, exact = 0, submitted = 0, graded = 0, sumReward = 0;
  let inferenceMs = 0, sessions = 0;
  for (const row of rows) {
    decisions += row.decisions.length;
    sessions += new Set(row.decisions.map(decision => decision.session)).size;
    inferenceMs += row.decisions.reduce((sum, decision) => sum + decision.batchInferenceMs / decision.batchSize, 0);
    actions += row.segments.reduce((n, segment) => n + segment.steps.length, 0);
    handoffs += Math.max(0, row.segments.length - 1);
    ends[row.end] = (ends[row.end] || 0) + 1;
    exact += Number(row.rawReward === 1);
    submitted += Number(row.end === 'submitted');
    graded += Number(row.rawReward !== null);
    sumReward += row.rawReward ?? -1;
  }
  return {attempts: rows.length, decisions, sessions, recordedActions: actions, handoffs, submitted, graded, exact,
    inferenceSecondsProratedAcrossBatch: inferenceMs / 1000,
    meanRewardWithUnfinishedMinusOne: sumReward / rows.length, exactPer100Decisions: decisions ? 100 * exact / decisions : 0, ends};
}

async function warmup(worker, adapter) {
  const example = {goal: {'Ticket Type': 'One-way', 'Departure City': 'Austin', 'Destination City': 'Flagstaff',
    'Departure Day': 8, Passengers: 2, 'Seat type': 'Coach'}, observation: {
    oneWay: false, from: '', to: '', departure: '', returning: '', passengers: 1, first: false
  }, history: []};
  await worker.request({op: 'infer', adapter, temperature: 0, seed: 413, examples: [example]});
}

function pairedResults(whole, relay) {
  assert.equal(whole.length, relay.length);
  const counts = {both: 0, soloOnly: 0, stitchedOnly: 0, neither: 0};
  for (let i = 0; i < whole.length; i++) {
    assert.equal(whole[i].seed, relay[i].seed);
    const a = whole[i].rawReward === 1, b = relay[i].rawReward === 1;
    counts[a ? (b ? 'both' : 'soloOnly') : (b ? 'stitchedOnly' : 'neither')]++;
  }
  return counts;
}

async function fit(worker, directory, adapter, seed, examples) {
  const target = path.join(directory, 'adapters', adapter);
  let metrics = await readIfPresent(path.join(target, 'training.json'));
  if (!metrics) {
    console.error('Fitting ' + adapter + ' on ' + examples.length + ' matched actions');
    metrics = await worker.request({op: 'train', adapter, examples, seed, ...training});
  }
  // The worker atomically publishes the complete directory. The training
  // metadata survives an interruption just after the worker finishes fitting.
  await fs.access(path.join(target, 'adapters.safetensors'));
  await fs.access(path.join(target, 'adapter_config.json'));
  assert.equal(metrics.seed, seed);
  assert.equal(metrics.examples, examples.length);
  return metrics;
}

async function run(name) {
  const design = designs[name];
  const sources = await Promise.all(['model-study.cjs', 'browser.cjs', 'stitch.cjs', 'language.py'].map(async file =>
    [file, hash(await fs.readFile(path.join(__dirname, file)))]));
  const fingerprint = hash(JSON.stringify(sources)).slice(0, 12);
  const directory = path.join(__dirname, '.local', 'model-study', name + '-' + fingerprint);
  const spec = {name, design, sourceHashes: Object.fromEntries(sources), actionBudget, segmentSize, parallelTrips, training,
    trainingSelection: 'Equal number of executed action labels per paired trip; include incomplete trips, hash-subsample by seed and step.',
    evaluation: 'Paired full-request exact success; illustrative 10 percentage point noninferiority margin.'};
  await save(path.join(directory, 'design.json'), spec);
  console.error('Local study directory: ' + directory);
  const server = benchmarkServer();
  const origin = 'http://127.0.0.1:' + await listen(server);
  let browser, worker;
  try {
    browser = await launchChromium();
    worker = languageWorker('teacher', directory);
    const teacher = await worker.request({op: 'ping'});
    await warmup(worker, 'base');
    const common = {directory, browser, origin};
    const trainArgs = {...common, worker, mode: 'train', start: design.trainStart, count: design.trainCount, adapter: 'base'};
    const solo = await collectPhase({...trainArgs, phase: 'collect-solo', width: actionBudget});
    const stitched = await collectPhase({...trainArgs, phase: 'collect-stitched', width: segmentSize});
    const balanced = balance(solo, stitched);
    assert.ok(balanced.solo.length > 0, 'Neither arm has usable matched training labels');
    const goals = new Set(solo.map(row => keyFor(row.goal)));
    assert.equal(goals.size, solo.length, 'duplicate training goal');
    await save(path.join(directory, 'training-labels.json'), balanced);
    await worker.close();
    worker = null;
    const replay = {};
    for (const [arm, rows] of Object.entries({solo, stitched})) {
      replay[arm] = await replayPhase(directory, arm, browser, origin, rows);
      console.error('Replayed ' + rows.length + ' ' + arm + ' recordings in fresh browsers');
    }
    worker = languageWorker('student', directory);
    const student = await worker.request({op: 'ping'});
    const fits = {}, evaluation = {}, paired = {};
    async function evaluate(adapter) {
      await warmup(worker, adapter);
      evaluation[adapter] = await collectPhase({...common, worker, mode: 'test', phase: 'evaluate-' + adapter, adapter,
        start: design.testStart, count: design.testCount, width: actionBudget});
      const keys = evaluation[adapter].map(row => keyFor(row.goal));
      assert.equal(new Set(keys).size, keys.length, 'duplicate evaluation goal');
      assert.ok(keys.every(key => !goals.has(key)), 'train/evaluation goals overlap');
      assert.deepEqual(keys, evaluation.base.map(row => keyFor(row.goal)), 'unmatched evaluation goals');
    }
    await evaluate('base');
    for (const seed of design.fitSeeds) {
      for (const arm of ['solo', 'stitched']) {
        const adapter = arm + '-' + seed;
        fits[adapter] = await fit(worker, directory, adapter, seed, balanced[arm]);
        await evaluate(adapter);
      }
      const left = fits['solo-' + seed], right = fits['stitched-' + seed];
      assert.equal(left.updates, right.updates, 'unmatched optimizer steps');
      assert.equal(left.examples_seen, right.examples_seen, 'unmatched training exposure');
      paired[seed] = pairedResults(evaluation['solo-' + seed], evaluation['stitched-' + seed]);
    }
    const report = {spec, teacher, student, training: {solo: describe(solo), stitched: describe(stitched), replay,
      matchedLabelsPerArm: balanced.solo.length, tripsWithMatchedLabels: balanced.perTrip.filter(row => row.kept).length, fits},
      evaluation: Object.fromEntries(Object.entries(evaluation).map(([arm, rows]) => [arm, describe(rows)])), paired};
    await save(path.join(directory, 'summary.json'), report);
    process.stdout.write(JSON.stringify(report, null, 2) + '\n');
  } finally {
    if (worker) await worker.close();
    try { if (browser) await browser.close(); } finally { await closeServer(server); }
  }
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length && !(args.length === 1 && args[0] === '--dev')) throw new Error('Usage: node model-study.cjs [--dev]');
  run(args.length ? 'development' : 'main').catch(error => { console.error(error); process.exitCode = 1; });
}
module.exports = {makeSegments, balance, describe, collectPhase, keyFor, languageWorker, warmup, fit, save};
