'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const {playwright, listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');
const {benchmarkServer, openTrip} = require('./browser.cjs');
const {makeTeacher, trainPolicy} = require('./policy.cjs');
const {reconstruct} = require('./stitch.cjs');

// Development runs use a separate set of requests. Fix the main run before
// inspecting its scores. Each arm receives identical seeds within each split.
const designs = {
  development: {trainStart: 7010, trainCount: 4, testStart: 9010, testCount: 4},
  main: {trainStart: 101, trainCount: 32, testStart: 23001, testCount: 48}
};
const segmentLength = 2;
const actionBudget = 20;
const parallelBrowsers = 4;

function seeds(start, count) {
  return Array.from({length: count}, (_, n) => start + n);
}

function goalKey(goal) {
  return JSON.stringify(Object.entries(goal).sort(([a], [b]) => a.localeCompare(b)));
}

async function mapLimited(items, run) {
  const results = new Array(items.length);
  let next = 0;
  async function worker() {
    while (next < items.length) {
      const index = next++;
      results[index] = await run(items[index]);
    }
  }
  await Promise.all(Array.from({length: Math.min(parallelBrowsers, items.length)}, worker));
  return results;
}

async function collect(browser, origin, seed, arm) {
  const trip = await openTrip(browser, origin, seed, 'train');
  try {
    const tripId = arm + '-' + seed;
    const segments = [];
    let total = 0;
    let rawReward = null;
    while (total < actionBudget && rawReward === null) {
      const index = segments.length;
      const style = (seed + index) % 3;
      const teacher = makeTeacher(style);
      const actor = tripId + '-actor-' + index;
      const entry = await trip.observe();
      const steps = [];
      const history = [];
      let observation = entry;
      const length = arm === 'solo' ? actionBudget : segmentLength;
      while (steps.length < length && total < actionBudget && rawReward === null) {
        const action = teacher(trip.goal, observation, history);
        await trip.act(action, trip.goal);
        rawReward = await trip.score();
        const after = rawReward === null ? await trip.observe() : null;
        steps.push({observation, action, after});
        history.push(action);
        observation = after;
        total++;
      }
      segments.push({tripId, goal: trip.goal, index, actor, style, entry, exit: observation, steps});
    }
    // Treat returns as out-of-order uploads. Recheck the recorded boundaries
    // before exposing the examples to the learner.
    segments.reverse();
    const episode = reconstruct(segments);
    return {seed, goal: trip.goal, segments, episode, rawReward};
  } finally {
    await trip.close();
  }
}

async function evaluate(browser, origin, seed, policy) {
  const trip = await openTrip(browser, origin, seed, 'test');
  try {
    const history = [];
    let rawReward = null;
    while (history.length < actionBudget && rawReward === null) {
      const observation = await trip.observe();
      const action = policy(trip.goal, observation, history);
      await trip.act(action, trip.goal);
      history.push(action);
      rawReward = await trip.score();
    }
    return {seed, goal: trip.goal, history, rawReward, exact: rawReward === 1};
  } finally {
    await trip.close();
  }
}

function scores(rows) {
  const count = rows.length;
  const exact = rows.filter(row => row.rawReward === 1).length;
  const budgetFailures = rows.filter(row => row.rawReward === null).length;
  const meanReward = rows.reduce((sum, row) => sum + (row.rawReward ?? -1), 0) / count;
  return {count, exact, budgetFailures, meanReward};
}

function trainingSummary(rows) {
  const segments = rows.flatMap(row => row.segments);
  return {...scores(rows), segments: segments.length, handoffs: segments.length - rows.length,
    actions: segments.reduce((sum, s) => sum + s.steps.length, 0)};
}

function paired(left, right) {
  const counts = {bothPass: 0, leftOnly: 0, rightOnly: 0, bothFail: 0};
  for (let i = 0; i < left.length; i++) {
    assert.equal(left[i].seed, right[i].seed);
    assert.deepEqual(left[i].goal, right[i].goal);
    const a = left[i].exact, b = right[i].exact;
    if (a && b) counts.bothPass++;
    else if (a) counts.leftOnly++;
    else if (b) counts.rightOnly++;
    else counts.bothFail++;
  }
  return counts;
}

async function run(designName) {
  const design = designs[designName];
  const training = seeds(design.trainStart, design.trainCount);
  const testing = seeds(design.testStart, design.testCount);
  const server = benchmarkServer();
  const origin = 'http://127.0.0.1:' + await listen(server);
  let browser;
  try {
    browser = await playwright().chromium.launch({executablePath: process.env.CHROMIUM_EXECUTABLE});
    const collections = {};
    for (const arm of ['solo', 'relay']) {
      collections[arm] = await mapLimited(training, seed => collect(browser, origin, seed, arm));
      console.error('Collected ' + collections[arm].length + ' synthetic ' + arm + ' trips.');
    }
    const {solo, relay} = collections;
    assert.deepEqual(solo.map(row => row.goal), relay.map(row => row.goal));
    const seen = new Set(solo.map(row => goalKey(row.goal)));
    assert.equal(seen.size, training.length, 'duplicate training trip');

    // Keep every attempt, including partial rewards and budget failures.
    const segments = relay.flatMap(row => row.segments.map(({goal, steps}) => ({goal, steps})));
    const policies = {
      noData: trainPolicy([]),
      solo: trainPolicy(solo.map(row => row.episode)),
      relayJoined: trainPolicy(relay.map(row => row.episode)),
      relaySeparate: trainPolicy(segments)
    };
    const evaluation = {};
    for (const [name, policy] of Object.entries(policies)) {
      evaluation[name] = await mapLimited(testing, seed => evaluate(browser, origin, seed, policy));
      const keys = evaluation[name].map(row => goalKey(row.goal));
      assert.equal(new Set(keys).size, testing.length, 'duplicate evaluation trip');
      assert.ok(keys.every(key => !seen.has(key)), 'training and evaluation goals overlap');
      console.error('Evaluated ' + name + ' on ' + keys.length + ' unseen trips.');
    }
    const summary = {
      source: 'Scripted contributors on the pinned flight.Alaska-auto browser task',
      design: {...design, segmentLength, actionBudget},
      collection: {solo: trainingSummary(solo), relay: trainingSummary(relay)},
      evaluation: Object.fromEntries(Object.entries(evaluation).map(([name, rows]) => [name, scores(rows)])),
      pairedExactSuccess: {
        soloVsJoined: paired(evaluation.solo, evaluation.relayJoined),
        joinedVsSeparate: paired(evaluation.relayJoined, evaluation.relaySeparate)
      }
    };
    const destination = path.join(__dirname, '.local', 'simulation-' + designName);
    await fs.mkdir(destination, {recursive: true});
    const rawSegments = Object.fromEntries(Object.entries(collections).map(([arm, rows]) => [
      arm, rows.map(({seed, segments, rawReward}) => ({seed, segments, rawReward}))
    ]));
    await fs.writeFile(path.join(destination, 'traces.json'), JSON.stringify(rawSegments));
    await fs.writeFile(path.join(destination, 'evaluation.json'), JSON.stringify(evaluation, null, 2));
    const report = JSON.stringify(summary, null, 2) + '\n';
    await fs.writeFile(path.join(destination, 'summary.json'), report);
    process.stdout.write(report);
  } finally {
    try {
      if (browser) await browser.close();
    } finally {
      await closeServer(server);
    }
  }
}

const args = process.argv.slice(2);
if (args.length && !(args.length === 1 && args[0] === '--dev')) {
  throw new Error('Usage: node simulate.cjs [--dev]');
}
run(args.length ? 'development' : 'main').catch(error => { console.error(error); process.exitCode = 1; });
