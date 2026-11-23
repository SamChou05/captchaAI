'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const {listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');
const {benchmarkServer, launchChromium, openTrip} = require('./browser.cjs');
const {balance, collectPhase, fit, keyFor, languageWorker, save, warmup} = require('./model-study.cjs');
const {reconstruct} = require('./stitch.cjs');

const results = path.join(__dirname, 'results/qwen-flight');
const lockFile = path.join(__dirname, 'history-ablation.lock.json');
const sourceDirectory = path.resolve(process.env.FLIGHT_ARCHIVED_STUDY ||
  path.join(__dirname, '.local/model-study/main-da6b7d422e97'));
const seeds = [7, 17, 27];
const tripSeeds = Array.from({length: 72}, (_, i) => 61001 + i);
const hash = data => createHash('sha256').update(data).digest('hex');
const readJson = async file => JSON.parse(await fs.readFile(file, 'utf8'));
const lines = text => text.trimEnd().split('\n').map(line => JSON.parse(line));

function localLabels(demonstrations, publishedLabels) {
  const arm = name => demonstrations.filter(d => d.arm === name).map(d => ({...d, seed: d.trip}));
  const whole = arm('solo'), relay = arm('stitched');
  const matched = balance(whole, relay);
  const byGoal = new Map();
  for (const trip of relay) {
    assert.equal(trip.replay.divergence, null);
    const {goal, steps} = reconstruct(trip.segments);
    assert.deepEqual(trip.goal, goal);
    assert.equal(steps.length, trip.replay.count);
    assert.ok(!byGoal.has(keyFor(goal)), 'Duplicate collector goal');
    const timeline = [];
    for (const segment of [...trip.segments].sort((a, b) => a.index - b.index)) {
      assert.equal(segment.tripId, String(trip.trip));
      assert.ok(segment.steps.length <= 2);
      const history = [];
      for (const step of segment.steps) {
        timeline.push({step, history: [...history]});
        history.push(step.action);
      }
    }
    byGoal.set(keyFor(goal), timeline);
  }
  const selected = publishedLabels.filter(row => row.arm === 'stitched').map(({arm, ...label}) => label);
  // Check every row in the exact published training order, including steps
  // omitted by the original per-trip matching rule and any repeated actions.
  assert.deepEqual(matched.stitched, selected, 'Original relay training membership or order differs');
  const local = selected.map(label => {
    const timeline = byGoal.get(keyFor(label.goal));
    const index = label.history.length;
    const {step, history} = timeline[index];
    assert.deepEqual(timeline.slice(0, index).map(row => row.step.action), label.history);
    assert.deepEqual(step.observation, label.observation);
    assert.equal(step.action, label.action);
    return {...label, history};
  });
  return {local, selected, changedHistories: local.filter((l, i) => l.history.length !== selected[i].history.length).length};
}

function conditions() {
  const all = [{policy: 'base', adapter: 'base', history: 'full', width: 12}];
  for (const seed of seeds) {
    for (const arm of ['solo', 'stitched', 'local']) {
      for (const history of arm === 'solo' ? ['full'] : ['full', 'local']) {
        const adapter = arm + '-' + seed;
        all.push({policy: history === 'full' ? adapter : adapter + '-local-history', adapter, history,
          width: history === 'full' ? 12 : 2});
      }
    }
  }
  return all;
}

async function goalHashes(browser, origin, start, count, mode) {
  const pairs = [];
  for (let first = start; first < start + count; first += 4) {
    const ids = Array.from({length: Math.min(4, start + count - first)}, (_, i) => first + i);
    pairs.push(...await Promise.all(ids.map(async id => {
      const trip = await openTrip(browser, origin, id, mode);
      try { return [id, hash(keyFor(trip.goal))]; }
      finally { await trip.close(); }
    })));
  }
  return pairs;
}

async function loadInputs() {
  const inputs = {};
  const sourceFiles = ['history-ablation.cjs', 'history-design.md', 'analyze-history.py', 'browser.cjs', 'model-study.cjs',
    'stitch.cjs', 'language.py', 'language-requirements.txt', 'package-lock.json', '../paired_inference.py',
    '../../relay/tests/browser_fixture.cjs'];
  for (const file of sourceFiles) inputs[file] = hash(await fs.readFile(path.join(__dirname, file)));
  const publicFiles = ['training-labels.jsonl.gz', 'demonstrations.jsonl.gz', 'evaluation.jsonl', 'summary.json'];
  const contents = {};
  for (const file of publicFiles) {
    contents[file] = await fs.readFile(path.join(results, file));
    inputs['published/' + file] = hash(contents[file]);
  }
  const demonstrations = lines(gunzipSync(contents['demonstrations.jsonl.gz']).toString());
  const dataset = localLabels(demonstrations, lines(gunzipSync(contents['training-labels.jsonl.gz']).toString()));
  assert.equal(dataset.local.length, 318);
  const original = JSON.parse(contents['summary.json']);
  const priorGoals = new Set(demonstrations.map(r => hash(keyFor(r.goal))));
  assert.equal(priorGoals.size, 48);
  for (const r of lines(contents['evaluation.jsonl'].toString())) priorGoals.add(hash(keyFor(r.goal)));
  assert.equal(priorGoals.size, 120);
  for (const seed of seeds) {
    for (const arm of ['solo', 'stitched']) {
      const name = arm + '-' + seed;
      const dir = path.join(sourceDirectory, 'adapters', name);
      const metrics = await readJson(path.join(dir, 'training.json'));
      const archived = original.training.fits[name];
      for (const k of ['seed', 'examples', 'examples_seen', 'updates', 'model_revision', 'trainable_parameters']) {
        assert.equal(metrics[k], archived[k]);
      }
      for (const file of ['adapters.safetensors', 'adapter_config.json']) {
        inputs[name + '/' + file] = hash(await fs.readFile(path.join(dir, file)));
      }
    }
  }
  return {inputs, dataset, priorGoals, original};
}

async function makeLock(browser, origin, loaded) {
  const {inputs, dataset, priorGoals, original} = loaded;
  const previous = new Set(priorGoals);
  // Also account for the original model development trips and scripted pilot.
  for (const [start, n, mode] of [[42001, 2, 'train'], [52001, 2, 'test'], [101, 32, 'train'],
    [23001, 48, 'test'], [7010, 4, 'train'], [9010, 4, 'test']]) {
    for (const [, digest] of await goalHashes(browser, origin, start, n, mode)) previous.add(digest);
  }
  const goals = await goalHashes(browser, origin, tripSeeds[0], tripSeeds.length, 'test');
  assert.equal(new Set(goals.map(([, digest]) => digest)).size, tripSeeds.length, 'Duplicate follow-up goal');
  assert.ok(goals.every(([, digest]) => !previous.has(digest)), 'A previous goal recurs in the follow-up');
  return {study: 'flight-relay-history-v1', benchmarkRevision: 'bed526657a62a64a163f80deb4a8627cb63871a3',
    studentRevision: original.student.revision, fitSeeds: seeds, epochs: 3, batchSize: 4, updates: 240,
    exposures: 954, actionsPerFit: dataset.local.length, historiesChanged: dataset.changedHistories,
    selectedLocalLabelsSha256: hash(JSON.stringify(dataset.local)), actionBudget: 12, episodeTimeoutSeconds: 60,
    primary: 'Exact native submitted trips, stitched minus local training when both act with full history. Bootstrap paired goals after averaging the three fixed training seeds. Decision criterion: lower 95% interval above zero.',
    secondary: 'Exact completion at matched local history, local/local versus stitched/full, history-by-interface interaction, whole and base controls, explicit native timeouts, other termination reasons. All attempts count.',
    conditions: conditions(), priorUniqueGoalsAudited: previous.size, goalsSha256ByTrip: goals, inputs};
}

async function safeLock(design) {
  const bytes = JSON.stringify(design, null, 2) + '\n';
  try { await fs.writeFile(lockFile, bytes, {flag: 'wx'}); }
  catch (error) {
    if (error.code !== 'EEXIST') throw error;
    assert.equal(await fs.readFile(lockFile, 'utf8'), bytes, 'Existing lock differs; inspect before starting another study');
  }
}

async function run(lockOnly) {
  const loaded = await loadInputs();
  const server = benchmarkServer();
  const origin = 'http://127.0.0.1:' + await listen(server);
  let worker, browser;
  try {
    browser = await launchChromium();
    if (lockOnly) {
      const design = await makeLock(browser, origin, loaded);
      await safeLock(design);
      console.log('Frozen ' + design.goalsSha256ByTrip.length + ' goals and ' + design.actionsPerFit +
        ' labels (' + design.historiesChanged + ' changed histories). ' + lockFile);
      return;
    }
    const design = await readJson(lockFile);
    assert.deepEqual(design.inputs, loaded.inputs, 'Source, published data, or archived control adapters differ from the lock');
    assert.equal(design.selectedLocalLabelsSha256, hash(JSON.stringify(loaded.dataset.local)));
    assert.deepEqual(design.conditions, conditions());
    const fingerprint = hash(JSON.stringify(design)).slice(0, 16);
    const directory = path.join(__dirname, '.local', 'history-ablation-' + fingerprint);
    await save(path.join(directory, 'design.json'), design);
    console.error('Flight history ablation ' + directory);
    await fs.mkdir(path.join(directory, 'adapters'), {recursive: true});
    for (const seed of seeds) {
      for (const arm of ['solo', 'stitched']) {
        const name = arm + '-' + seed;
        const from = path.join(sourceDirectory, 'adapters', name);
        const to = path.join(directory, 'adapters', name);
        try { await fs.symlink(from, to, 'dir'); }
        catch (error) { if (error.code !== 'EEXIST') throw error; }
        assert.equal(await fs.realpath(to), await fs.realpath(from));
      }
    }
    worker = languageWorker('student', directory);
    assert.equal((await worker.request({op: 'ping'})).revision, design.studentRevision);
    const fits = {};
    for (const seed of seeds) {
      const name = 'local-' + seed;
      fits[name] = await fit(worker, directory, name, seed, loaded.dataset.local);
      assert.equal(fits[name].updates, design.updates);
      assert.equal(fits[name].examples_seen, design.exposures);
      assert.equal(fits[name].trainable_parameters, loaded.original.training.fits['stitched-' + seed].trainable_parameters);
    }
    const expected = new Map(design.goalsSha256ByTrip);
    const scores = [];
    for (const condition of conditions()) {
      const {adapter, policy, width} = condition;
      await warmup(worker, adapter);
      const rows = await collectPhase({directory, browser, origin, worker, phase: 'evaluate-' + policy,
        adapter, start: tripSeeds[0], count: tripSeeds.length, width, mode: 'test'});
      assert.deepEqual(rows.map(r => r.seed), tripSeeds);
      for (const row of rows) {
        assert.equal(hash(keyFor(row.goal)), expected.get(row.seed));
        scores.push(compactScore(policy, width, row));
      }
    }
    await save(path.join(directory, 'fits.json'), fits);
    await save(path.join(directory, 'scores.json'), scores);
    execFileSync('python3', [path.join(__dirname, 'analyze-history.py'), directory,
      path.join(__dirname, 'results/qwen-flight-history')], {stdio: 'inherit'});
  } finally {
    try { if (worker) await worker.close(); }
    finally { try { if (browser) await browser.close(); } finally { await closeServer(server); } }
  }
}

function compactScore(policy, width, row) {
  assert.equal(typeof row.episodeTimedOut, 'boolean', 'Missing native timeout flag');
  for (const [i, decision] of row.decisions.entries()) {
    const start = Math.floor(i / width) * width;
    assert.deepEqual(decision.history, row.decisions.slice(start, i).map(d => d.action));
  }
  return {policy, trip: row.seed, exact: row.end === 'submitted' && !row.episodeTimedOut && row.rawReward === 1,
    rawReward: row.rawReward, end: row.end, episodeTimedOut: row.episodeTimedOut, actions: row.decisions.length};
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length && !(args.length === 1 && args[0] === '--lock')) throw new Error('Use --lock before running');
  run(args[0] === '--lock').catch(error => { console.error(error); process.exitCode = 1; });
}
module.exports = {localLabels, conditions, compactScore};
