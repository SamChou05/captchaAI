'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {makeSegments, balance, describe} = require('./model-study.cjs');

function trace(seed, count, width) {
  const goal = {seed};
  const steps = Array.from({length: count}, (_, i) => ({
    observation: {field: i}, action: 'step-' + i, after: {field: i + 1}
  }));
  return {seed, goal, segments: makeSegments(seed, goal, steps, width)};
}

test('matched training counts apply independently for each goal and retain joined action histories', () => {
  const solo = [trace(1, 3, 12), trace(2, 5, 12)];
  const relay = [trace(1, 5, 2), trace(2, 3, 2)];
  const data = balance(solo, relay);
  assert.equal(data.solo.length, 6);
  assert.equal(data.stitched.length, 6);
  assert.deepEqual(data.perTrip.map(row => row.kept), [3, 3]);
  for (const example of [...data.solo, ...data.stitched]) {
    const stepNumber = Number(example.action.split('-')[1]);
    assert.deepEqual(example.history, Array.from({length: stepNumber}, (_, i) => 'step-' + i));
  }
  assert.deepEqual(data, balance(solo, relay), 'selection must be deterministic');
});

test('an arm with no executable actions cannot contribute any labels for that pair', () => {
  const data = balance([trace(1, 4, 12)], [trace(1, 0, 2)]);
  assert.deepEqual(data.perTrip, [{seed: 1, solo: 4, stitched: 0, kept: 0}]);
  assert.equal(data.solo.length + data.stitched.length, 0);
});

test('original grades, no submit, handoffs and action usage have separate counters', () => {
  const success = {...trace(1, 3, 2), rawReward: 1, end: 'submitted'};
  const failed = {...trace(2, 2, 2), rawReward: null, end: 'action-budget'};
  for (const row of [success, failed]) {
    row.decisions = row.segments.flatMap(segment =>
      segment.steps.map(() => ({session: segment.index, batchInferenceMs: 100, batchSize: 2})));
  }
  const result = describe([success, failed]);
  assert.equal(result.attempts, 2);
  assert.equal(result.graded, 1);
  assert.equal(result.submitted, 1);
  assert.equal(result.exact, 1);
  assert.equal(result.handoffs, 1);
  assert.equal(result.sessions, 3);
  assert.equal(result.decisions, 5);
  assert.equal(result.meanRewardWithUnfinishedMinusOne, 0);
  assert.equal(result.inferenceSecondsProratedAcrossBatch, 0.25);
});
