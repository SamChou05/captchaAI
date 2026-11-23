'use strict';

const assert = require('node:assert/strict');

// Whitelist the public B12 schema. Applicant text and generated/reference
// values must never enter a report, including as arbitrary object keys.
const fields = [
  'Full Name', 'Email Address', 'Phone Number', 'Date of Birth', 'Street Address',
  'City', 'State', 'ZIP Code', 'Current Employer', 'Job Title', 'Monthly Income (USD)',
  'Length of Employment', 'Preferred Move-in Date', 'Preferred Lease Term',
  'Maximum Monthly Rent (USD)', 'Preferred Area', 'Do you have any pets?',
  'If yes, please describe your pets', 'Additional Comments'
];
const caseIds = Array.from({length: 24}, (_, i) => i + 1001);
const interventions = ['domLearned', 'learnedOracle', 'domOracle'];
const endpoints = ['exactFields', 'nativeValidSubmit', 'fullSuccess'];
const counts = ['decisions', 'fieldProposals', 'rejected', 'changedEdits'];
const booleans = ['modelSubmitted', 'nativeSubmitted', 'fullSuccess'];
const denominator = metric => caseIds.length * (metric === 'exactFields' ? fields.length : 1);

function project(row) {
  assert.ok(caseIds.includes(row.caseId), 'Unexpected applicant ID');
  assert.equal(row.fields, fields.length);
  assert.deepEqual(Object.keys(row.fieldScores).sort(), [...fields].sort(), 'Unexpected field schema');
  const correctByField = Object.fromEntries(fields.map(label => {
    const exact = row.fieldScores[label].exact;
    assert.equal(typeof exact, 'boolean', 'Expected Boolean field grade');
    return [label, exact];
  }));
  const exactFields = Object.values(correctByField).filter(Boolean).length;
  assert.equal(row.exactFields, exactFields, 'Inconsistent exact field count');
  const compact = {caseId: row.caseId, correctByField, exactFields};
  for (const key of booleans) {
    assert.equal(typeof row[key], 'boolean', 'Missing ' + key);
    compact[key] = row[key];
  }
  compact.nativeValidSubmit = row.modelSubmitted && row.nativeSubmitted;
  assert.equal(row.fullSuccess, compact.nativeValidSubmit && exactFields === fields.length);
  for (const key of counts) {
    assert.ok(Number.isSafeInteger(row[key]) && row[key] >= 0, 'Invalid ' + key);
    compact[key] = row[key];
  }
  const labels = row.attemptedFieldLabels ?? row.extra?.attemptedFieldLabels;
  if (labels !== undefined) {
    assert.ok(Array.isArray(labels) && labels.every(label => fields.includes(label)), 'Unknown attempted field');
    const attempted = new Set(labels);
    assert.equal(attempted.size, labels.length, 'Duplicate attempted field');
    assert.ok(attempted.size <= row.fieldProposals, 'More distinct fields than proposals');
    compact.attemptedFieldLabels = fields.filter(label => attempted.has(label));
  }
  return compact;
}

function summarize(raw) {
  assert.ok(Array.isArray(raw) && raw.length === caseIds.length, 'Expected 24 matched applicants');
  const cases = raw.map(project).sort((a,b) => a.caseId-b.caseId);
  assert.deepEqual(cases.map(r => r.caseId), caseIds, 'Missing or duplicate applicant');
  const totals = {applicants: cases.length, fields: cases.length * fields.length};
  for (const key of ['exactFields', ...booleans, 'nativeValidSubmit', ...counts]) {
    totals[key] = cases.reduce((n,row) => n + Number(row[key]), 0);
  }
  totals.automaticNativeSubmit = totals.nativeSubmitted - totals.nativeValidSubmit;
  const byField = Object.fromEntries(fields.map(label => [label, cases.filter(r => r.correctByField[label]).length]));
  return {totals, byField, cases};
}

function coverage(cases) {
  const out = {casesWithAttemptLabels: 0, attemptedCorrect: 0, attemptedIncorrect: 0,
    omittedCorrect: 0, omittedIncorrect: 0};
  for (const row of cases) {
    if (!row.attemptedFieldLabels) continue;
    out.casesWithAttemptLabels++;
    const attempted = new Set(row.attemptedFieldLabels);
    for (const label of fields) {
      const key = (attempted.has(label) ? 'attempted' : 'omitted') + (row.correctByField[label] ? 'Correct' : 'Incorrect');
      out[key]++;
    }
  }
  return out;
}

function pairedChange(before, after) {
  const result = {};
  for (const metric of endpoints) {
    let gained = 0, lost = 0;
    for (let i = 0; i < before.cases.length; i++) {
      const a = before.cases[i], b = after.cases[i];
      if (metric === 'exactFields') {
        for (const label of fields) {
          const delta = Number(b.correctByField[label]) - Number(a.correctByField[label]);
          gained += Number(delta > 0);
          lost += Number(delta < 0);
        }
      } else {
        gained += Number(b[metric] && !a[metric]);
        lost += Number(a[metric] && !b[metric]);
      }
    }
    const difference = gained - lost;
    assert.equal(difference, after.totals[metric] - before.totals[metric]);
    result[metric] = {gained, lost, difference, rateDifference: difference / denominator(metric)};
  }
  return result;
}

function compile({group, manifestHash, byAdapter, ceiling}) {
  assert.ok(typeof group === 'string' && group.length && typeof manifestHash === 'string' && manifestHash.length,
    'Expected group and manifest hash strings');
  const domOracle = summarize(ceiling);
  const names = Object.keys(byAdapter).sort();
  assert.ok(names.length > 0, 'No adapters to compare');
  const adapters = Object.fromEntries(names.map(name => {
    const raw = byAdapter[name];
    const conditions = Object.fromEntries(['freeFree', 'domLearned', 'learnedOracle'].map(key => [key, summarize(raw[key])]));
    const paired = Object.fromEntries(interventions.map(key =>
      [key, pairedChange(conditions.freeFree, key === 'domOracle' ? domOracle : conditions[key])]));
    paired.interaction = Object.fromEntries(endpoints.map(metric => {
      const difference = paired.domOracle[metric].difference -
        paired.domLearned[metric].difference - paired.learnedOracle[metric].difference;
      return [metric, {difference, rateDifference: difference / denominator(metric)}];
    }));
    return [name, {conditions, paired, attemptCoverage: coverage(conditions.freeFree.cases)}];
  }));
  // Each arm's rate weights the fitted adapters equally. All fits reuse
  // these same 24 applicants, and the environment ceiling is measured once.
  const groupMeanRates = Object.fromEntries(['freeFree', ...interventions].map(key =>
    [key, Object.fromEntries(endpoints.map(metric => {
      const sum = names.reduce((total,name) => total + (key === 'domOracle' ?
        domOracle : adapters[name].conditions[key]).totals[metric], 0);
      return [metric, sum/(denominator(metric)*names.length)];
    }))]));
  return {group, manifestHash, caseCount: caseIds.length, fieldCount: fields.length,
    domOracle, adapters, groupMeanRates};
}

module.exports = {compile};
