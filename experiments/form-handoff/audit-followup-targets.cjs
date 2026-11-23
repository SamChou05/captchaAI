'use strict';

const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs');
const path = require('node:path');
const {isDeepStrictEqual} = require('node:util');
const {balanced, joined} = require('./study.cjs');
const {prepareArm} = require('./followup.cjs');

const sha = bytes => createHash('sha256').update(bytes).digest('hex');

function summarize(slots) {
  const positions = slots.map(r => r.position).sort((a,b) => a-b);
  const count = pred => slots.filter(pred).length;
  const round = n => Math.round(n * 1000) / 1000;
  const left = Math.floor((positions.length - 1) / 2), right = Math.floor(positions.length / 2);
  return {
    targets: slots.length,
    submit: count(r => r.kind === 'submit'),
    effectiveEdit: count(r => r.kind === 'effectiveEdit'),
    noChange: count(r => r.kind === 'noChange'),
    petDetailsNoChange: count(r => r.kind === 'noChange' && r.field === 'pet_details'),
    first10: count(r => r.position <= 10),
    from11To20: count(r => r.position > 10 && r.position <= 20),
    after20: count(r => r.position > 20),
    after20EffectiveEdits: count(r => r.position > 20 && r.kind === 'effectiveEdit'),
    after20Submits: count(r => r.position > 20 && r.kind === 'submit'),
    firstThird: count(r => 3 * r.position <= r.trajectoryLength),
    middleThird: count(r => 3 * r.position > r.trajectoryLength && 3 * r.position <= 2 * r.trajectoryLength),
    lastThird: count(r => 3 * r.position > 2 * r.trajectoryLength),
    meanPosition: round(positions.reduce((a,b) => a+b, 0) / positions.length),
    medianPosition: (positions[left] + positions[right]) / 2
  };
}

// The original match concatenates applicants in collection order. Resampling
// preserves those boundaries while replacing individual targets within a case.
function auditArm(arm, rows, matched, design) {
  const pruned = prepareArm(arm, rows, matched).examples;
  assert.equal(sha(JSON.stringify(pruned)), design.cleanedHashes[arm], 'Pruned labels differ from the frozen design');
  const groups = {raw: [], retained: [], resampled: []};
  let offset = 0;
  for (const [i, row] of rows.entries()) {
    const {kept, caseId} = matched.perCase[i];
    assert.equal(caseId, row.caseId);
    const steps = joined(row);
    const originals = matched[arm].slice(offset, offset + kept);
    const occurrences = pruned.slice(offset, offset + kept);
    const byIndex = new Map();
    for (const example of originals) {
      const at = example.history.length;
      const step = steps[at];
      assert.equal(example.goal, row.document);
      assert.deepEqual(example.action, step.action);
      assert.deepEqual(example.history, steps.slice(0, at).map(s => s.action));
      assert.deepEqual(example.observation.fields.map(f => f.value), step.before);
      const changed = !isDeepStrictEqual(step.before, step.after);
      const kind = step.action.field === '$submit' ? 'submit' : changed ? 'effectiveEdit' : 'noChange';
      byIndex.set(at, {position: at + 1, trajectoryLength: steps.length, kind, field: step.action.field});
    }
    assert.equal(byIndex.size, kept);
    const weighted = occurrences.map(example => byIndex.get(example.history.length));
    assert.ok(weighted.every(Boolean));
    groups.raw.push(...byIndex.values());
    groups.retained.push(...new Set(weighted));
    groups.resampled.push(...weighted);
    offset += kept;
  }
  assert.equal(offset, matched[arm].length);
  assert.equal(offset, pruned.length);
  return Object.fromEntries(Object.entries(groups).map(([k,v]) => [k, summarize(v)]));
}

function main() {
  const design = JSON.parse(fs.readFileSync(path.join(__dirname, 'results/qwen-pruned/design.json')));
  const source = process.argv[2] || path.join(__dirname, '.local/studies/main-' + design.originalHash);
  const records = {};
  for (const arm of ['whole','relay']) {
    records[arm] = design.split.train.map(id => {
      const bytes = fs.readFileSync(path.join(source, 'collect-' + arm, id + '.json'));
      assert.equal(sha(bytes), design.traceHashes[arm][id], 'Teacher trajectory differs from the frozen design');
      return JSON.parse(bytes);
    });
  }
  const matched = balanced(records.whole, records.relay);
  const bytes = fs.readFileSync(path.join(source, 'training-labels.json'));
  assert.equal(sha(bytes), design.labelHash);
  assert.deepEqual(matched, JSON.parse(bytes));
  const arms = Object.fromEntries(Object.entries(records).map(([arm, rows]) => [arm, auditArm(arm, rows, matched, design)]));
  const report = {
    designHash: sha(JSON.stringify(design)).slice(0,16),
    population: 'Original 23 paired training applicants. All counts are per epoch. Each fit used three epochs.',
    stages: 'Raw counts every matched target once. Retained counts distinct surviving (applicant, decision index) pairs. Resampled counts their actual slots after reweighting.',
    position: 'One-based index of the decision in the original joined episode, including any explicit submit. Thirds use position divided by the observed trajectory length.',
    effectiveEdit: 'A change in recorded visible form values, irrespective of correctness.',
    arms
  };
  process.stdout.write(JSON.stringify(report, null, 2) + '\n');
}

if (require.main === module) main();
