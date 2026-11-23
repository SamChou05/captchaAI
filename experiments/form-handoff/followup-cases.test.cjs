'use strict';

const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const test = require('node:test');
const {launchChromium} = require('../flight-handoff/browser.cjs');
const {gradeSubmissions, loadEnvironment, parseDocuments, revision} = require('./environment.cjs');
const {getFollowupCases, getFollowupReferences} = require('./followup-cases.cjs');

const expectedDigest = 'fd6c4f98a19535b43480e1f89bc96401c80ba34d03fdf738c54b68379ccf1646';
const baseline = path.join(__dirname, '.local', 'formfactory', revision);

test('the frozen follow-up has balanced novel formats, explicit values, and separate grader rows', () => {
  const cases = getFollowupCases();
  const gold = getFollowupReferences();
  assert.deepEqual(cases.map(c => c.id), [991, 992, ...Array.from({length: 24}, (_, i) => 1001 + i)]);
  assert.deepEqual([...gold.keys()], cases.map(c => c.id));
  const digest = createHash('sha256').update(JSON.stringify([cases, [...gold]])).digest('hex');
  assert.equal(digest, expectedDigest);
  const heldOut = cases.filter(c => c.id >= 1001);
  const formats = new Set(heldOut.map(c => c.template));
  assert.equal(formats.size, 4);
  for (const template of formats) {
    const group = heldOut.filter(c => c.template === template);
    assert.equal(group.length, 6);
    const refs = group.map(c => gold.get(c.id));
    assert.equal(refs.filter(r => r['Do you have any pets?'] === 'Yes').length, 3);
    for (const term of ['6 months', '12 months', '24 months']) {
      assert.equal(refs.filter(r => r['Preferred Lease Term'] === term).length, 2);
    }
  }
  assert.equal(new Set(cases.map(c => c.document)).size, 26);
  assert.equal(new Set([...gold.values()].map(r => r['Full Name'])).size, 26);
  for (const c of cases) {
    assert.deepEqual(Object.keys(c).sort(), ['document', 'id', 'template']);
    const r = gold.get(c.id);
    assert.match(r['Email Address'], /^[a-z]+\.[a-z]+@example\.com$/);
    assert.match(r['Phone Number'], /^202-555-01\d\d$/);
    assert.match(r['ZIP Code'], /^\d{5}$/);
    assert.equal(Object.keys(r).length, 19);
    const text = c.document.toLowerCase();
    for (const [key, value] of Object.entries(r)) {
      // The description explicitly establishes the pet flag, and a spoken
      // "12-month lease" is another natural realization of the lease length.
      if (key === 'Do you have any pets?') {
        assert.equal(r['If yes, please describe your pets'] === 'No pets', value === 'No');
      } else if (key === 'Preferred Lease Term') {
        assert.ok(text.includes(value) || text.includes(value.split(' ')[0] + '-month lease'), c.id);
      } else {
        assert.ok(text.includes(String(value).toLowerCase()), c.id + ' missing ' + key);
      }
    }
  }
  cases[0].document = 'changed';
  gold.get(991)['Full Name'] = 'changed';
  assert.notEqual(getFollowupCases()[0].document, 'changed');
  assert.notEqual(getFollowupReferences().get(991)['Full Name'], 'changed');
});

test('no new applicant reuses a public identity or document; each oracle submits and scores 19/19', async () => {
  // Hydrate pinned, integrity-checked baseline docs, answers, and evaluator.
  const [env] = await Promise.all([loadEnvironment(), gradeSubmissions([{caseId: 1, predictions: {}}])]);
  const publicDocuments = parseDocuments(await fs.readFile(path.join(baseline, 'data/data2/real_estate_rental_applications.txt'), 'utf8'));
  const publicReferences = JSON.parse(await fs.readFile(path.join(baseline, 'data/data1/real_estate_rental_applications.json'), 'utf8'));
  assert.equal(publicDocuments.length, 50);
  assert.equal(publicReferences.length, 50);
  const cases = getFollowupCases();
  const gold = getFollowupReferences();
  const browser = await launchChromium();
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'rental-followup-test-'));
  try {
    const predictions = [];
    for (const [index, entry] of cases.entries()) {
      const row = gold.get(entry.id);
      assert.ok(!publicDocuments.includes(entry.document));
      for (const key of ['Full Name', 'Email Address', 'Phone Number', 'Street Address']) {
        assert.ok(!publicReferences.some(r => r[key].toLowerCase() === row[key].toLowerCase()), key);
        assert.ok(!publicDocuments.some(doc => doc.toLowerCase().includes(row[key].toLowerCase())), key);
      }
      const form = await env.open(browser, 1);
      try {
        const fields = await form.observe();
        assert.deepEqual(new Set(Object.keys(row)), new Set(fields.map(f => f.label)));
        for (const field of fields) {
          assert.ok(await form.act(field.id, String(row[field.label])), entry.id + ' ' + field.label);
        }
        const submitted = await form.submit();
        assert.ok(submitted.nativeSubmit, entry.id);
        assert.deepEqual(submitted.invalid, []);
        // The pinned grader's CLI indexes the local answers array starting at one.
        predictions.push({caseId: index + 1, predictions: submitted.predictions});
      } finally {
        await form.close();
      }
    }
    const answersFile = path.join(dir, 'answers.json');
    await fs.writeFile(answersFile, JSON.stringify(cases.map(c => gold.get(c.id))));
    const proc = spawnSync(process.env.FORMFACTORY_PYTHON || 'python3', [
      path.join(__dirname, 'grade.py'), answersFile, path.join(baseline, 'eval/evaluator.py')
    ], {encoding: 'utf8', input: JSON.stringify(predictions)});
    assert.equal(proc.status, 0, proc.stderr);
    const results = JSON.parse(proc.stdout);
    assert.equal(results.length, 26);
    for (const result of results) {
      assert.equal(result.fields, 19);
      assert.equal(result.exactFields, 19);
      assert.equal(result.fuzzyF1, 1);
    }
  } finally {
    await browser.close();
    await fs.rm(dir, {recursive: true, force: true});
  }
});
