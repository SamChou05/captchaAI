'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {reconstruct} = require('./stitch.cjs');

function example() {
  const goal = {'Departure City': 'Portland', 'Destination City': 'Seattle'};
  const start = {from: '', to: ''};
  const originSet = {from: 'Portland', to: ''};
  const filled = {from: 'Portland', to: 'Seattle'};
  return structuredClone([
    {tripId: 'trip-7', goal, index: 0, actor: 'one', entry: start, exit: originSet,
      steps: [{observation: start, action: 'from', after: originSet}]},
    {tripId: 'trip-7', goal, index: 1, actor: 'two', entry: originSet, exit: null,
      steps: [
        {observation: originSet, action: 'to', after: filled},
        {observation: filled, action: 'submit', after: null}
      ]}
  ]);
}

function trainingRows(episodes) {
  return episodes.flatMap(({goal, steps}) => steps.map(({observation, action}) => ({goal, observation, action})));
}

test('reversing arrival preserves the exact supervised examples in the segmented control', () => {
  const segments = example();
  const arrival = [...segments].reverse();
  const joined = reconstruct(arrival);
  assert.deepEqual(joined.steps.map(step => step.action), ['from', 'to', 'submit']);
  assert.deepEqual(trainingRows([joined]), trainingRows(segments));
  assert.equal(arrival[0].index, 1);
});

test('an episode that exhausts its budget can retain its nonterminal prefix', () => {
  const [first] = example();
  assert.deepEqual(reconstruct([first]), {goal: first.goal, steps: first.steps});
});

test('rejects missing, duplicate and invalid segment indices', () => {
  const [first, second] = example();
  for (const segments of [[], [second], [first, first, second], [first, {...second, index: -1}]]) {
    assert.throws(() => reconstruct(segments), /segment index|one segment/);
  }
});

test('rejects a different trip, changed goal and empty segment', () => {
  const [first, second] = example();
  for (const [other, error] of [
    [{...second, tripId: 'another'}, /trip IDs/],
    [{...second, goal: {...second.goal, 'Departure City': 'Denver'}}, /trip goals/],
    [{...second, steps: []}, /Empty segment/]
  ]) assert.throws(() => reconstruct([first, other]), error);
});

test('checks every entry, intermediate state and exit', () => {
  const [first, second] = example();
  const invalid = {from: 'Denver', to: ''};
  assert.throws(() => reconstruct([first, {...second, entry: invalid}]), /Handoff/);
  assert.throws(() => reconstruct([{...first, entry: invalid}, second]), /pre-action/);
  const changedSteps = [second.steps[0], {...second.steps[1], observation: invalid}];
  assert.throws(() => reconstruct([first, {...second, steps: changedSteps}]), /pre-action/);
  assert.throws(() => reconstruct([{...first, exit: invalid}, second]), /exit state/);
});

test('only the final submit can produce a null state', () => {
  const [first, second] = example();
  const modifyFirstStep = change => ({...first, steps: [{...first.steps[0], ...change}]});
  assert.throws(() => reconstruct([modifyFirstStep({action: 'submit', after: null}), second]), /final step/);
  assert.throws(() => reconstruct([modifyFirstStep({after: null}), second]), /post-action/);
  const steps = [second.steps[0], {...second.steps[1], after: second.steps[1].observation}];
  assert.throws(() => reconstruct([first, {...second, steps}]), /end the episode/);
});
