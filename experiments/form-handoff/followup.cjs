'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {isDeepStrictEqual} = require('node:util');
const {launchChromium} = require('../flight-handoff/browser.cjs');
const {balanced, collect, fit, joined, save, score, statistics, workerFor} = require('./study.cjs');
const {getFollowupCases, getFollowupReferences} = require('./followup-cases.cjs');
const {loadFollowupEnvironment, gradeFollowupSubmissions} = require('./followup-environment.cjs');

const arms = ['whole', 'relay'];
const seeds = [7, 17, 27];
const originalHash = '06b452c018a75fcd';
const publishedCommit = '55d769d374318fb4cdbb3411a2e3a6dcc99caca1';
const originalDir = path.join(__dirname, '.local/studies/main-' + originalHash);
const labelHash = 'f039db54c5d622f2d8f46e064c39325be4cf7a3d19a75c22f87cce455d0b71d9';
const configHash = 'c772f8a8ecf35fc00611640eede9b308fc17d0f5ee6aad0738de0f99474b1a50';
// These are the actual six control weights used by the published study.
// Original public results also independently record fit losses and update counts.
const originalWeights = {
  'whole-7': 'd7a9ba95315eb8706500f210530b78be8c660b69f3d49b15b7f83f792f6e9c44',
  'relay-7': '20951297cabf0f3fd656290758ae34a778a6d9c341be6b8e3ed6f63c43bcaacf',
  'whole-17': 'fc8de3b42900324991e448cc19d3b301631705fd2d8ec3de92b351ede30602c6',
  'relay-17': '4583acbeb9fc41a1eacc16723864e46509f32e7b1fbfc85292ecac69f0d88243',
  'whole-27': '1c026b577793bfca56c7142bacb28aac762eb6dda2284eaa3e60dc8eaa7d8ddf',
  'relay-27': '374ccb1fe88caef6e34771a07e19a47da1b11cbaef228d00746d61b1f3b507f1'
};

const sha = value => createHash('sha256').update(value).digest('hex');
const read = file => fs.readFile(path.join(__dirname, file));
const json = async file => JSON.parse(await fs.readFile(file, 'utf8'));
const idRange = (from, size) => Array.from({length: size}, (_, i) => from + i);

function publicBytes(file) {
  const gitPath = path.posix.normalize('experiments/form-handoff/' + file);
  return execFileSync('git', ['show', publishedCommit + ':' + gitPath], {cwd: __dirname});
}

// Positions index the real joined trajectory, including actions excluded by
// the original matching rule. A real edit always starts a new no-change spell.
function pruneApplicant(row, selected) {
  const steps = joined(row);
  const positions = selected.map(example => example.history.length);
  const candidates = new Set(positions);
  assert.equal(candidates.size, selected.length, 'Original target positions must be unique');
  const seen = new Set();
  const repeats = new Set();
  for (const [i, step] of steps.entries()) {
    if (!isDeepStrictEqual(step.before, step.after)) {
      seen.clear();
      continue;
    }
    if (!candidates.has(i) || step.action.field === '$submit') continue;
    const key = JSON.stringify([step.action.field, step.action.value]);
    if (seen.has(key)) repeats.add(i);
    seen.add(key);
  }
  for (const [i, example] of selected.entries()) {
    const at = positions[i];
    assert.deepEqual(example.action, steps[at].action);
    assert.deepEqual(example.history, steps.slice(0, at).map(step => step.action));
    assert.deepEqual(example.observation.fields.map(field => field.value), steps[at].before);
    assert.equal(example.goal, row.document);
  }
  const kept = positions.filter(at => !repeats.has(at));
  // Keep each surviving example in its existing slot. Fill removed slots with
  // even repeats in a fixed, outcome-independent order shared by both arms and seeds.
  const rank = at => sha('formfactory-resample-v1/' + row.caseId + '/' + at);
  const order = kept.map(at => [rank(at), at]).sort().map(pair => pair[1]);
  const byPosition = new Map(positions.map((at, i) => [at, selected[i]]));
  const copies = new Map(kept.map(at => [at, 0]));
  let cursor = 0;
  const examples = positions.map(at => {
    const use = repeats.has(at) ? order[cursor++ % order.length] : at;
    assert.ok(copies.has(use), 'Missing surviving target');
    copies.set(use, copies.get(use) + 1);
    return byPosition.get(use);
  });
  const counts = [...copies.values()];
  return {examples, audit: {
    caseId: row.caseId, rawTargets: positions.length, retainedTargets: kept.length,
    removedRepeatNoOps: repeats.size, resampledTargets: cursor,
    minCopies: counts.length ? Math.min(...counts) : 0, maxCopies: counts.length ? Math.max(...counts) : 0
  }};
}

function prepareArm(arm, rows, matched) {
  let offset = 0;
  const examples = [], selection = [];
  for (const [i, row] of rows.entries()) {
    const {caseId, kept} = matched.perCase[i];
    assert.equal(caseId, row.caseId);
    const result = pruneApplicant(row, matched[arm].slice(offset, offset + kept));
    examples.push(...result.examples);
    selection.push(result.audit);
    offset += kept;
  }
  assert.equal(offset, matched[arm].length);
  assert.equal(examples.length, offset);
  return {examples, selection};
}

function validateFit(metrics, seed, modelRevision) {
  assert.equal(metrics.seed, seed);
  assert.equal(metrics.model_revision, modelRevision);
  assert.equal(metrics.examples, 583);
  assert.equal(metrics.batch_size, 4);
  assert.equal(metrics.examples_seen, 1749);
  assert.equal(metrics.updates, 438);
  assert.equal(metrics.trainable_parameters, 90112);
}

async function prepare(development) {
  const published = JSON.parse(publicBytes('results/qwen-rental/summary.json'));
  const originalDesign = await json(path.join(originalDir, 'design.json'));
  assert.equal(sha(JSON.stringify(originalDesign)).slice(0, 16), originalHash);
  assert.deepEqual(originalDesign, published.design);
  assert.equal(published.designHash, originalHash);
  assert.deepEqual(originalDesign.split.seeds, seeds);
  const sources = {};
  for (const [file, digest] of Object.entries(originalDesign.sources)) {
    assert.equal(sha(publicBytes(file)), digest, 'Frozen prior source differs: ' + file);
    sources[file] = sha(await read(file));
    if (file !== 'study.cjs') assert.equal(sources[file], digest, 'Changed original execution dependency: ' + file);
  }
  for (const file of ['followup.cjs', 'followup-environment.cjs', 'followup-cases.cjs', 'followup-design.md',
    '../flight-handoff/language-requirements.txt', '../flight-handoff/package-lock.json']) sources[file] = sha(await read(file));

  const train = {}, traceHashes = {}, fits = {};
  for (const arm of arms) {
    train[arm] = [];
    traceHashes[arm] = {};
    for (const id of originalDesign.split.train) {
      const bytes = await fs.readFile(path.join(originalDir, 'collect-' + arm, id + '.json'));
      const row = JSON.parse(bytes);
      assert.equal(row.caseId, id);
      train[arm].push(row);
      traceHashes[arm][id] = sha(bytes);
    }
    for (const seed of seeds) {
      const name = arm + '-' + seed;
      const dir = path.join(originalDir, 'adapters', name);
      const metrics = await json(path.join(dir, 'training.json'));
      validateFit(metrics, seed, published.student.revision);
      assert.deepEqual({...metrics, ok: true}, published.fits[name]);
      assert.equal(sha(await fs.readFile(path.join(dir, 'adapters.safetensors'))), originalWeights[name], name + ' weights changed');
      assert.equal(sha(await fs.readFile(path.join(dir, 'adapter_config.json'))), configHash, name + ' config changed');
      fits[name] = metrics;
    }
  }
  const matched = balanced(train.whole, train.relay);
  const archived = await fs.readFile(path.join(originalDir, 'training-labels.json'));
  assert.equal(sha(archived), labelHash);
  assert.deepEqual(matched, JSON.parse(archived), 'Reconstructed raw labels differ from the fitted control data');
  assert.deepEqual(matched.perCase, published.matchedCounts);
  const cleaned = {}, selection = {}, cleanedHashes = {};
  for (const arm of arms) {
    assert.equal(matched[arm].length, 583);
    const result = prepareArm(arm, train[arm], matched);
    cleaned[arm] = result.examples;
    selection[arm] = result.selection;
    cleanedHashes[arm] = sha(JSON.stringify(result.examples));
  }
  const cases = getFollowupCases();
  const ids = development ? [991, 992] : idRange(1001, 24);
  assert.deepEqual(cases.map(row => row.id).sort((a,b) => a-b), [991, 992, ...idRange(1001, 24)]);
  const normalized = s => s.normalize('NFKC').toLowerCase().replace(/\s+/g, ' ').trim();
  const docs = [...cases.map(row => row.document), ...train.whole.map(row => row.document)];
  assert.equal(new Set(docs.map(normalized)).size, docs.length, 'Duplicate applicant narrative');
  const references = getFollowupReferences();
  const cohort = ids.map(id => {
    const row = cases.find(r => r.id === id);
    assert.ok(references.has(id), 'No grading reference');
    return {caseId: id, template: row.template, documentHash: sha(row.document), referenceHash: sha(JSON.stringify(references.get(id)))};
  });
  const policies = development ? ['base'] : ['base', ...seeds.flatMap(s => arms.map(a => a + '-' + s)),
    ...seeds.flatMap(s => arms.map(a => 'pruned-' + a + '-' + s))];
  const design = {
    development, originalHash, publishedCommit, sources, revision: originalDesign.revision,
    split: {train: originalDesign.split.train, test: ids, seeds: development ? [] : seeds}, cohort, policies,
    fitConfig: originalDesign.fitConfig, maxProposals: originalDesign.maxProposals, batch: originalDesign.batch,
    teacher: published.teacher, student: published.student, originalWeights, configHash, labelHash, traceHashes, cleanedHashes,
    matchedLabelsPerArm: 583, updatesPerFit: 438, exposuresPerFit: 1749,
    primary: originalDesign.primary
  };
  const designHash = sha(JSON.stringify(design)).slice(0, 16);
  const directory = path.join(__dirname, '.local/followups', (development ? 'dev-' : 'main-') + designHash);
  return {designHash, design, directory, cleaned, selection, fits};
}

function diagnostics(row) {
  const noChange = joined(row).filter(step => step.action.field !== '$submit' && isDeepStrictEqual(step.before, step.after));
  return {noChangeProposals: noChange.length, petNoChangeProposals: noChange.filter(step => step.action.field === 'pet_details').length};
}

async function run({development = false, lockOnly = false} = {}) {
  const {designHash, design, directory, cleaned, selection, fits: archivedFits} = await prepare(development);
  await save(path.join(directory, 'design.json'), design);
  await save(path.join(directory, 'selection.json'), selection);
  console.error('Frozen follow-up ' + designHash + ' at ' + directory);
  if (lockOnly) { console.log(JSON.stringify({designHash, design}, null, 2)); return; }

  const runtime = await loadFollowupEnvironment();
  const browser = await launchChromium();
  const cases = new Map(getFollowupCases().map(row => [row.id, row]));
  const perCaseEvaluation = {}, evaluation = {}, fits = {};
  let worker, student;
  try {
    async function evaluate(name) {
      const rows = await collect({directory, phase: 'eval-' + name, ids: design.split.test, runtime, browser, worker, adapter: name});
      const grades = await score(rows, gradeFollowupSubmissions);
      const scores = grades.map((row, i) => {
        const input = cases.get(row.caseId);
        assert.equal(rows[i].document, input.document, 'Cached evaluation narrative differs');
        assert.equal(row.handoffs, 0);
        assert.equal(row.fields, 19);
        assert.ok(row.fieldProposals <= design.maxProposals);
        return {...row, template: input.template, ...diagnostics(rows[i])};
      });
      perCaseEvaluation[name] = scores;
      evaluation[name] = statistics(scores);
      await save(path.join(directory, 'scores-' + name + '.json'), scores);
    }

    worker = workerFor('student', originalDir);
    student = await worker.request({op: 'ping'});
    for (const key of ['model', 'revision', 'max_value_tokens']) assert.equal(student[key], design.student[key]);
    for (const name of design.policies.filter(n => !n.startsWith('pruned-'))) {
      if (name !== 'base') fits[name] = archivedFits[name];
      await evaluate(name);
    }
    if (!development) {
      await worker.close();
      worker = workerFor('student', directory);
      const newModel = await worker.request({op:'ping'});
      assert.deepEqual(newModel, student);
      for (const seed of seeds) {
        for (const arm of arms) {
          const name = 'pruned-' + arm + '-' + seed;
          const metrics = await fit(worker, directory, name, seed, cleaned[arm]);
          validateFit(metrics, seed, student.revision);
          const folder = path.join(directory, 'adapters', name);
          assert.equal(sha(await fs.readFile(path.join(folder, 'adapter_config.json'))), configHash);
          fits[name] = {...metrics, weightsSha256: sha(await fs.readFile(path.join(folder, 'adapters.safetensors')))};
          await evaluate(name);
        }
      }
    }
    assert.deepEqual(Object.keys(evaluation), design.policies);
    await save(path.join(directory, 'summary.json'), {designHash, design, student, fits, selection, evaluation, perCaseEvaluation});
    console.log(JSON.stringify({designHash, directory, evaluation}, null, 2));
  } finally {
    try { if (worker) await worker.close(); } finally { await browser.close(); }
  }
}

if (require.main === module) {
  const args = process.argv.slice(2);
  if (args.length > 1 || args.length && !['--lock', '--dev'].includes(args[0])) throw new Error('Usage: node followup.cjs [--lock | --dev]');
  run({development: args[0] === '--dev', lockOnly: args[0] === '--lock'}).catch(error => {console.error(error); process.exitCode = 1;});
}

module.exports = {pruneApplicant, prepareArm, diagnostics, prepare};
