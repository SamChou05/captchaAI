'use strict';

const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const test = require('node:test');
const {launchChromium} = require('../flight-handoff/browser.cjs');
const {gradeSubmissions, loadEnvironment, revision} = require('./environment.cjs');

// Case 1 is reserved for development. Its upstream answer only enters the
// positive-control test below, outside any collector, learner or held-out run.
test('pinned rental form and per-case grader cover all original target fields', async () => {
  const env = await loadEnvironment();
  assert.deepEqual(env.caseIds, Array.from({length:50}, (_, i) => i+1));
  const browser = await launchChromium();
  try {
    const blank = await env.open(browser, 1);
    const state = await blank.observe();
    assert.equal(state.length, 19);
    assert.equal(new Set(state.map(field=>field.id)).size, 19);
    const base = await blank.submit();
    assert.equal(base.nativeSubmit, true);
    assert.deepEqual(base.invalid, []);
    assert.deepEqual(await blank.observe(), state);
    await assert.rejects(blank.act('full_name','Test'), /already been submitted/);
    await assert.rejects(blank.submit(), /already been submitted/);
    await blank.close();
    const [baseline] = await gradeSubmissions([{caseId:1,predictions:base.predictions}]);
    assert.equal(baseline.fields, 19);
    assert.equal(baseline.exact, false);
    assert.equal(baseline.exactFields, 1); // The form defaults the pets select to No.

    const answersFile = path.join(__dirname,'.local','formfactory',revision,
      'data','data1','real_estate_rental_applications.json');
    const oracle = JSON.parse(await fs.readFile(answersFile,'utf8'))[0];
    const trip = await env.open(browser, 1);
    assert.match(trip.document, /Amy Soto/);
    assert.deepEqual(new Set(state.map(field=>field.label)), new Set(Object.keys(oracle)));
    assert.equal(await trip.act('date_of_birth','1999-02-31'), false);
    assert.equal(await trip.act('monthly_income','Infinity'), false);
    assert.equal(await trip.act('lease_term','absent option'), false);
    assert.equal(await trip.act('references','a reference'), false);
    assert.deepEqual(await trip.observe(), state);
    for (const field of state) {
      assert.equal(await trip.act(field.id,String(oracle[field.label])), true, field.label);
    }
    const entered = await trip.submit();
    assert.equal(entered.nativeSubmit, true);
    assert.deepEqual(entered.invalid, []);
    await trip.close();

    const wrong = {...entered.predictions,'ZIP Code':'99999'};
    const [perfect, corrupt, otherApplicant] = await gradeSubmissions([
      {caseId:1,predictions:entered.predictions}, {caseId:1,predictions:wrong},
      {caseId:2,predictions:entered.predictions}
    ]);
    assert.equal(perfect.fields, 19);
    assert.equal(perfect.exactFields, 19);
    assert.equal(perfect.exact, true);
    assert.equal(perfect.fuzzyF1, 1);
    assert.ok(perfect.rawFuzzyF1 < 1); // Raw HTML dates use dashes and lease options submit numbers.
    assert.equal(corrupt.exact, false);
    assert.equal(corrupt.exactFields, 18);
    assert.ok(corrupt.fuzzyF1 < 1);
    assert.equal(otherApplicant.exact, false);
    assert.equal(otherApplicant.fieldScores['Full Name'].exact, false);
  } finally {
    await browser.close();
  }
});

test('invalid email retains native validation and a budget-end snapshot', async () => {
  const env = await loadEnvironment();
  const browser = await launchChromium();
  try {
    const trip = await env.open(browser, 2);
    assert.ok(await trip.act('email','invalid'));
    const result = await trip.submit();
    assert.deepEqual(result.invalid, ['email']);
    assert.equal(result.nativeSubmit, false);
    assert.equal(result.predictions['Email Address'], 'invalid');
    await trip.close();
  } finally {
    await browser.close();
  }
});
