'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {launchChromium} = require('../flight-handoff/browser.cjs');
const {loadEnvironment} = require('./environment.cjs');
const {getFollowupCases, getFollowupReferences} = require('./followup-cases.cjs');
const {loadFollowupEnvironment, gradeFollowupSubmissions} = require('./followup-environment.cjs');

test('fresh applicants use the published blank B12 form, native controls and per-case scoring', async () => {
  const [original, fresh] = await Promise.all([loadEnvironment(), loadFollowupEnvironment()]);
  assert.deepEqual(fresh.caseIds, [991, 992, ...Array.from({length: 24}, (_, i) => 1001 + i)]);
  const browser = await launchChromium();
  try {
    for (const id of [1, '991']) await assert.rejects(fresh.open(browser, id), /Unknown follow-up/);
    const upstream = await original.open(browser, 1);
    const blank = await upstream.observe();
    await upstream.close();

    // Only reserved development fixtures enter oracle rollouts.
    const oracle = getFollowupReferences().get(991);
    const narrative = getFollowupCases().find(item => item.id === 991).document;
    assert.deepEqual(new Set(Object.keys(oracle)), new Set(blank.map(field => field.label)));
    const actions = blank.map(field => [field.id, String(oracle[field.label])]);
    async function capture() {
      const episode = await fresh.open(browser, 991);
      try {
        assert.deepEqual(Object.keys(episode).sort(), Object.keys(upstream).sort());
        assert.equal(episode.document, narrative);
        assert.notEqual(episode.document, upstream.document);
        assert.deepEqual(await episode.observe(), blank);
        for (const [id, value] of actions) assert.equal(await episode.act(id, value), true, id);
        return await episode.submit();
      } finally { await episode.close(); }
    }
    const entered = await capture();
    assert.equal(entered.nativeSubmit, true);
    assert.deepEqual(entered.invalid, []);
    assert.deepEqual(await capture(), entered);

    const invalid = await fresh.open(browser, 992);
    assert.equal(await invalid.act('email', 'invalid'), true);
    const blocked = await invalid.submit();
    assert.equal(blocked.nativeSubmit, false);
    assert.deepEqual(blocked.invalid, ['email']);
    await invalid.close();

    const wrong = {...entered.predictions, 'ZIP Code': '99999'};
    const [perfect, other, corrupted] = await gradeFollowupSubmissions([
      {caseId: 991, predictions: entered.predictions}, {caseId: 992, predictions: entered.predictions},
      {caseId: 991, predictions: wrong}
    ]);
    assert.deepEqual([perfect, other, corrupted].map(row => row.caseId), [991, 992, 991]);
    assert.equal(perfect.exact, true);
    assert.equal(perfect.exactFields, 19);
    assert.equal(perfect.fields, 19);
    assert.equal(perfect.fuzzyF1, 1);
    assert.ok(perfect.rawFuzzyF1 < 1);
    assert.equal(other.fieldScores['Full Name'].exact, false);
    assert.equal(corrupted.exact, false);
    assert.equal(corrupted.exactFields, 18);
    assert.equal(corrupted.fieldScores['ZIP Code'].exact, false);
    await assert.rejects(gradeFollowupSubmissions([{caseId: 1, predictions: wrong}]), /Unknown follow-up/);
    assert.deepEqual(await gradeFollowupSubmissions([]), []);
  } finally { await browser.close(); }
});
