'use strict';

const assert = require('node:assert/strict');
const {spawnSync} = require('node:child_process');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const {loadEnvironment, gradeSubmissions, revision} = require('./environment.cjs');
const {getFollowupCases, getFollowupReferences} = require('./followup-cases.cjs');

async function loadFollowupEnvironment() {
  const base = await loadEnvironment();
  const cases = getFollowupCases();
  const documents = new Map(cases.map(item => [item.id, item.document]));
  assert.equal(documents.size, cases.length, 'Duplicate follow-up case ID');
  return {
    caseIds: [...documents.keys()],
    async open(browser, caseId) {
      assert.ok(documents.has(caseId), 'Unknown follow-up case ID');
      // Every published applicant gets the same blank form. The narrative is
      // the only applicant-specific member returned by the browser adapter.
      const episode = await base.open(browser, 1);
      return {...episode, document: documents.get(caseId)};
    }
  };
}

async function gradeFollowupSubmissions(rows) {
  if (!rows.length) return [];
  const references = getFollowupReferences();
  const answers = rows.map(({caseId}) => {
    assert.ok(references.has(caseId), 'Unknown follow-up case ID');
    return references.get(caseId);
  });
  // The frozen adapter pins and authenticates the published evaluator. Its
  // empty batch grades no applicants. The real batch uses only new references.
  await gradeSubmissions([]);
  const directory = await fs.mkdtemp(path.join(os.tmpdir(), 'formfactory-followup-'));
  try {
    const keyFile = path.join(directory, 'references.json');
    await fs.writeFile(keyFile, JSON.stringify(answers), {mode: 0o600});
    const evaluator = path.join(__dirname, '.local', 'formfactory', revision, 'eval', 'evaluator.py');
    const args = [path.join(__dirname, 'grade.py'), keyFile, evaluator];
    // grade.py indexes a reference JSON array by its one-based position.
    const input = rows.map(({predictions}, i) => ({caseId: i + 1, predictions}));
    const result = spawnSync(process.env.FORMFACTORY_PYTHON || 'python3', args, {
      input: JSON.stringify(input), encoding: 'utf8', maxBuffer: 4 * 1024 * 1024
    });
    if (result.error) throw result.error;
    if (result.status !== 0) throw new Error('Follow-up grading failed: ' + result.stderr);
    const scores = JSON.parse(result.stdout);
    assert.equal(scores.length, rows.length);
    return scores.map((score, i) => {
      assert.equal(score.caseId, i + 1);
      return {...score, caseId: rows[i].caseId};
    });
  } finally {
    await fs.rm(directory, {recursive: true, force: true});
  }
}

module.exports = {loadFollowupEnvironment, gradeFollowupSubmissions};
