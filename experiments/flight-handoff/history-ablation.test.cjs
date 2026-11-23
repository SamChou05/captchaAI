'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {gunzipSync} = require('node:zlib');
const {listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');
const {benchmarkServer, launchChromium} = require('./browser.cjs');
const {balance, collectPhase, makeSegments} = require('./model-study.cjs');
const {localLabels, conditions, compactScore} = require('./history-ablation.cjs');

test('a fragment receives exactly its own actions, including a skipped earlier label inside the segment', () => {
  const goal = {case: 'A'};
  const steps = Array.from({length: 5}, (_, i) => ({action: 'value-' + i, observation: {i}, after: {i: i + 1}}));
  // Deliberately choose irregular boundaries. The ablation must follow the
  // recorded segment ownership, even if its first segment contains one action.
  const segments = [[0], [1, 2], [3, 4]].map((indices, index) => {
    const part = indices.map(i => steps[i]);
    return {index, actor: 'session-' + index, tripId: '3', goal, steps: part, entry: part[0].observation, exit: part.at(-1).after};
  }).reverse();
  const relay = {arm: 'stitched', trip: 3, seed: 3, goal, replay: {divergence: null, count: 5}, segments};
  const whole = {...relay, arm: 'solo', segments: makeSegments(3, goal, steps.slice(0, 3), 12)};
  const selected = balance([whole], [relay]).stitched.map(label => ({arm: 'stitched', ...label}));
  const {local} = localLabels([whole, relay], selected);
  for (const [index, row] of local.entries()) {
    const original = selected[index];
    const n = original.history.length;
    assert.deepEqual(row.history, [2, 4].includes(n) ? ['value-' + (n - 1)] : []);
    assert.deepEqual(row.observation, original.observation);
    assert.deepEqual(row.goal, original.goal);
    assert.equal(row.action, original.action);
  }
  assert.ok(local.some(row => row.action === 'value-4' && row.history[0] === 'value-3'));
  assert.ok(!local.some(row => row.action === 'value-3'));
  assert.throws(() => localLabels([whole, relay], selected.slice(1)), /membership/);
  const wrong = structuredClone(selected);
  wrong[0].observation = {};
  assert.throws(() => localLabels([whole, relay], wrong), /membership/);
});

test('published matched labels preserve every goal, observation, action and training index', async () => {
  async function data(name) {
    const bytes = await fs.readFile(path.join(__dirname, 'results/qwen-flight', name + '.jsonl.gz'));
    return gunzipSync(bytes).toString().trimEnd().split('\n').map(line => JSON.parse(line));
  }
  const {local, selected, changedHistories} = localLabels(await data('demonstrations'), await data('training-labels'));
  assert.equal(selected.length, 318);
  assert.ok(changedHistories > 0);
  assert.ok(local.every(row => row.history.length <= 1));
  for (const [i, row] of local.entries()) {
    assert.deepEqual({...row, history: selected[i].history}, selected[i]);
  }
  const schedule = conditions();
  assert.equal(schedule.length, 16);
  assert.equal(new Set(schedule.map(c => c.policy)).size, 16);
  for (const seed of [7, 17, 27]) {
    for (const arm of ['local', 'stitched']) {
      assert.deepEqual(schedule.filter(c => c.adapter === arm + '-' + seed).map(c => c.width), [12, 2]);
    }
  }
});

test('crossed readout rejects a full-history evaluation mislabeled as local', () => {
  const row = {seed: 1, episodeTimedOut: false, end: 'submitted', rawReward: 1, decisions: [
    {action: 'from', history: []}, {action: 'to', history: ['from']}, {action: 'submit', history: ['from', 'to']}
  ]};
  assert.equal(compactScore('example', 12, row).exact, true);
  assert.throws(() => compactScore('example', 2, row));
  row.decisions[2].history = [];
  assert.equal(compactScore('example', 2, row).exact, true);
  assert.throws(() => compactScore('example', 12, row));
});

test('native episode timeout is distinct from action timeout and stays a scored failure', async () => {
  const server = benchmarkServer();
  const origin = 'http://127.0.0.1:' + await listen(server);
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'history-timeout-'));
  let browser;
  try {
    browser = await launchChromium();
    const worker = {request: async () => {
      const [context] = browser.contexts();
      const [page] = context.pages();
      // Trigger exactly the same upstream reason used by its real 60s timer.
      await page.evaluate(() => core.endEpisode(-1, false, 'timed out'));
      return {actions: ['submit']};
    }};
    const [row] = await collectPhase({directory, browser, origin, worker, phase: 'check', adapter: 'test',
      start: 52001, count: 1, width: 12, mode: 'test'});
    assert.equal(row.end, 'environment-ended-during-decision');
    assert.equal(row.rawReward, -1);
    assert.equal(row.episodeTimedOut, true);
    assert.equal(compactScore('check', 12, row).exact, false);
  } finally {
    try { if (browser) await browser.close(); } finally { await closeServer(server); }
    await fs.rm(directory, {recursive: true, force: true});
  }
});
