'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {balanced, joined} = require('./study.cjs');
const {diagnostics, prepareArm, pruneApplicant} = require('./followup.cjs');

function trajectory(caseId, changes, splitAt = 0) {
  const initial = ['', ''];
  let state = initial;
  const steps = changes.map(([field, value, accepted = true]) => {
    const action = {field, value}, before = state;
    if (accepted && field !== '$submit') {
      state = [...state];
      state[field === 'x' ? 0 : 1] = value;
    }
    return {action, before, after: state, accepted};
  });
  const pieces = splitAt ? [steps.slice(0, splitAt), steps.slice(splitAt)] : [steps];
  const segments = pieces.map((decisions, index) => ({
    caseId, index, entry: decisions[0].before, exit: decisions.at(-1).after, decisions
  })).reverse();
  return {caseId, document: 'applicant ' + caseId, initial, final: state, segments,
    schema: ['x', 'pet_details'].map(name => ({name, type:'text', label:name, options:[]}))};
}

function originalExamples(row) {
  return balanced([row], [row]).whole;
}

test('remove repeated selected no-ops across contributor boundaries and reset at real changes', () => {
  const row = trajectory(7, [
    ['x','A'], ['x','A'], ['pet_details',''], ['x','A'], ['pet_details',''],
    ['x','B'], ['x','B'], ['x','A'], ['x','A'], ['x','A'], ['$submit','']
  ], 3);
  const selected = originalExamples(row);
  const {examples, audit} = pruneApplicant(row, selected);
  const positions = examples.map(e => e.history.length);
  assert.deepEqual([...new Set(positions)].sort((a,b)=>a-b), [0,1,2,5,6,7,8,10]);
  assert.deepEqual(audit, {caseId:7, rawTargets:11, retainedTargets:8,
    removedRepeatNoOps:3, resampledTargets:3, minCopies:1, maxCopies:2});
  assert.equal(examples.length, selected.length);
  assert.ok(examples.every(e => selected.includes(e)));
  assert.deepEqual(examples.find(e => e.action.field === '$submit').history, joined(row).slice(0,-1).map(s=>s.action));
  const unpruned = selected.filter(e => ![3,4,9].includes(e.history.length));
  for (const example of unpruned) assert.equal(examples[selected.indexOf(example)], example);
  assert.deepEqual(pruneApplicant(row, selected), {examples, audit}, 'Resampling is deterministic');
  assert.deepEqual(diagnostics(row), {noChangeProposals:7, petNoChangeProposals:2});
});

test('retain first selected no-op, unique rejected values and no-ops after an unselected edit', () => {
  const row = trajectory(11, [
    ['x','bad',false], ['x','bad',false], ['x','another',false], ['x','bad',false],
    ['x','A'], ['x','bad',false], ['x','bad',false], ['$submit','']
  ]);
  const selected = originalExamples(row).filter(e => ![0,4].includes(e.history.length));
  const {examples, audit} = pruneApplicant(row, selected);
  assert.deepEqual([...new Set(examples.map(e=>e.history.length))].sort((a,b)=>a-b), [1,2,5,7]);
  assert.equal(audit.removedRepeatNoOps, 2);
  assert.equal(examples.length, 6);
  assert.ok(examples.find(e => e.history.length === 5).history.some(a => a.value === 'A'));
});

test('match original counts even for stalled applicants with no successful edits', () => {
  const stalled = trajectory(1, Array.from({length: 18}, () => ['pet_details','no',false]), 2);
  const done = trajectory(2, [['x','changed'], ['$submit','']]);
  const rows = [stalled, done];
  const controls = balanced(rows, rows);
  const result = prepareArm('relay', rows, controls);
  assert.deepEqual(result.selection.map(a=>[a.caseId,a.rawTargets,a.retainedTargets,a.minCopies,a.maxCopies]),
    [[1,18,1,18,18],[2,2,2,1,1]]);
  assert.equal(result.examples.filter(e=>e.goal==='applicant 1').length, 18);
  assert.deepEqual(result.examples.slice(-2), controls.relay.slice(-2));
  assert.throws(() => pruneApplicant(stalled, [controls.relay[0],controls.relay[0]]), /unique/);
});

test('balanced resampling differs by at most one copy even when most slots are replaced', () => {
  const row = trajectory(1, [...Array.from({length:22}, () => ['x','',false]), ['pet_details','other',false],
    ['pet_details',''], ['$submit','']]);
  const {examples, audit} = pruneApplicant(row, originalExamples(row));
  const counts = new Map();
  for (const example of examples) counts.set(example, (counts.get(example) ?? 0)+1);
  assert.deepEqual([...counts.values()].sort((a,b)=>a-b), [6,6,6,7]);
  assert.equal(audit.rawTargets, 25);
});
