'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {makeTeacher, trainPolicy} = require('./policy.cjs');

const goal = {
  'Ticket Type': 'Return flight', 'Departure City': 'Austin', 'Destination City': 'Denver',
  'Departure Day': 5, 'Returning Day': 11, Passengers: 3, 'Seat type': 'First'
};
const blank = {oneWay: false, from: '', to: '', departure: '', returning: '', passengers: 1, first: false};

test('no demonstrations immediately submits', () => {
  assert.equal(trainPolicy([])(goal, blank, []), 'submit');
});

test('different contributors can finish the same in-progress trip from its visible state', () => {
  const teachers = [0, 1, 2].map(makeTeacher);
  assert.deepEqual(teachers.map(next => next(goal, blank)), ['from', 'morePassengers', 'first']);
  const partial = {...blank, from: 'Austin', to: 'Denver', departure: '5', returning: '11', first: true};
  assert.equal(teachers[0](goal, partial), 'morePassengers');
  assert.equal(teachers[1](goal, {...partial, passengers: 2}), 'morePassengers');
  assert.equal(teachers[2](goal, {...partial, passengers: 3}), 'submit');
});

test('a history-dependent action sequence is learnable only when its preceding actions are retained', () => {
  // Deliberately identical observations make history the only distinguishing input.
  const steps = ['from', 'to', 'submit'].map(action => ({observation: blank, action}));
  const joined = [{goal, steps}];
  const split = steps.map(step => ({goal, steps: [step]}));
  function predictions(policy) {
    return [[], ['from'], ['from', 'to']].map(history => policy(goal, blank, history));
  }
  assert.deepEqual(predictions(trainPolicy(joined)), ['from', 'to', 'submit']);
  assert.deepEqual(predictions(trainPolicy(split)), ['from', 'from', 'from']);
  assert.deepEqual(predictions(trainPolicy(joined, {history: false})), predictions(trainPolicy(split)));
});
