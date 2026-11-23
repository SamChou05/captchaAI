'use strict';

const assert = require('node:assert/strict');

function isRecord(value) {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

// A final non-null state represents an interrupted episode. Keeping its
// recorded prefix lets both training arms account for unfinished attempts.
function reconstruct(segments) {
  assert.ok(Array.isArray(segments) && segments.length, 'Expected at least one segment');
  for (const segment of segments) {
    assert.ok(isRecord(segment) && Number.isSafeInteger(segment.index) && segment.index >= 0,
      'Expected a nonnegative segment index');
  }
  const ordered = [...segments].sort((a, b) => a.index - b.index);
  const {tripId, goal} = ordered[0];
  assert.ok(typeof tripId === 'string' && tripId.length > 0, 'Missing trip ID');
  assert.ok(isRecord(goal), 'Missing trip goal');

  let lastState = ordered[0].entry;
  const steps = [];
  for (const [index, segment] of ordered.entries()) {
    assert.equal(segment.index, index, 'Missing or duplicate segment index');
    assert.equal(segment.tripId, tripId, 'Mixed trip IDs');
    assert.deepEqual(segment.goal, goal, 'Mixed trip goals');
    assert.ok(typeof segment.actor === 'string' && segment.actor.length > 0, 'Missing actor');
    assert.ok(Array.isArray(segment.steps) && segment.steps.length, 'Empty segment');
    assert.ok(isRecord(segment.entry), 'Missing entry state');
    assert.deepEqual(segment.entry, lastState, 'Handoff does not resume previous state');
    for (const [position, step] of segment.steps.entries()) {
      assert.ok(isRecord(step) && isRecord(step.observation), 'Missing step observation');
      assert.deepEqual(step.observation, lastState, 'Unexpected pre-action state');
      assert.ok(typeof step.action === 'string' && step.action.length > 0, 'Missing action');
      if (step.action === 'submit') {
        assert.ok(index === ordered.length - 1 && position === segment.steps.length - 1,
          'Only the final step can submit');
        assert.equal(step.after, null, 'Submission must end the episode');
      } else {
        assert.ok(isRecord(step.after), 'Missing post-action state');
      }
      lastState = step.after;
      steps.push(step);
    }
    assert.deepEqual(segment.exit, lastState, 'Unexpected exit state');
  }
  return {goal, steps};
}

module.exports = {reconstruct};
