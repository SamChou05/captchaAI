'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {launchChromium} = require('../../flight-handoff/browser.cjs');
const {loadEnvironment, gradeSubmissions, revision} = require('../environment.cjs');
const {getFollowupCases} = require('../followup-cases.cjs');
const {loadFollowupEnvironment, gradeFollowupSubmissions} = require('../followup-environment.cjs');
const {balanced, collect, fieldSchema, fit, joined, save, score, statistics, values, workerFor} = require('../study.cjs');

const dir = path.resolve(__dirname, '..');
const sha = value => createHash('sha256').update(value).digest('hex');
const readJson = async file => JSON.parse(await fs.readFile(file));
const goldBlob = 'e3a5d8fec79ed3eede487b56a2496db46b0d6160';
const cohortHash = '54f34227fb682f1b';
const seeds = [7, 17, 27];

function displayTarget(field, gold) {
  assert.ok(Object.hasOwn(gold, field.label), 'Missing published field: ' + field.label);
  const text = String(gold[field.label]);
  if (field.options.length) {
    const match = field.options.find(o => o.toLowerCase() === text.trim().toLowerCase());
    return match ?? null;
  }
  if (field.type === 'date' && text) {
    const m = /^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$/.exec(text);
    if (!m) return null;
    const value = [m[1], m[2].padStart(2,'0'), m[3].padStart(2,'0')].join('-');
    const parsed = new Date(value + 'T00:00:00Z');
    return Number.isFinite(parsed.getTime()) && parsed.toISOString().slice(0,10) === value ? value : null;
  }
  if (field.type === 'number' && text) {
    const value = text.replaceAll(',', '').trim();
    return /^-?(?:\d+|\d*\.\d+)(?:e[+-]?\d+)?$/i.test(value) && Number.isFinite(Number(value)) ? value : null;
  }
  return text;
}

function expertAction(example, gold) {
  const attempted = new Set(example.history.map(a => a.field));
  for (const field of example.observation.fields) {
    const value = displayTarget(field, gold);
    if (value !== null && value !== field.value && !attempted.has(field.name)) return {field:field.name, value};
  }
  return {field:'$submit', value:''};
}

function allocate(counts) {
  assert.equal(new Set(counts.map(c => c.caseId)).size, counts.length);
  const slots = counts.map(c => ({...c, slots:Math.max(c.unique, c.original)}));
  let over = slots.reduce((n,c) => n + c.slots - c.original, 0);
  const bySurplus = (a,b) => (b.slots-b.unique) - (a.slots-a.unique) || a.caseId-b.caseId;
  while (over > 0) {
    const donor = [...slots].sort(bySurplus)[0];
    assert.ok(donor.slots > donor.unique, 'Too many unique expert actions for the training budget');
    donor.slots--;
    over--;
  }
  return slots;
}

function labelsFor(rows, allowance) {
  // The original helper constructs full, actual pre-action histories and ranks
  // targets independently of their values and outcome. Matching a row to itself
  // retains all of its representable action targets.
  const data = balanced(rows, rows);
  const allocation = allocate(data.perCase.map((r,i) => {
    assert.equal(allowance[i].caseId, r.caseId);
    assert.equal(r.kept, joined(rows[i]).length);
    return {caseId:r.caseId, unique:r.kept, original:allowance[i].kept};
  }));
  let offset = 0;
  const labels = [];
  for (const record of allocation) {
    const examples = data.whole.slice(offset, offset + record.unique);
    assert.ok(examples.length && examples.some(e => e.action.field === '$submit'));
    for (let i=0; i<record.slots; i++) labels.push(examples[i % examples.length]);
    const copies = examples.map((e,i) => Math.floor(record.slots/examples.length) + Number(i < record.slots % examples.length));
    record.minCopies = Math.min(...copies);
    record.maxCopies = Math.max(...copies);
    record.submitSlots = copies[examples.findIndex(e => e.action.field === '$submit')];
    offset += examples.length;
  }
  return {labels, allocation};
}

async function frozen() {
  const prior = await readJson(path.join(dir, 'results/qwen-rental/summary.json'));
  const shared = await readJson(path.join(dir, 'results/qwen-pruned/design.json'));
  assert.equal(sha(JSON.stringify(shared)).slice(0,16), cohortHash);
  assert.deepEqual(shared.split.train, prior.design.split.train);
  assert.deepEqual(shared.split.seeds, seeds);
  assert.equal(shared.originalHash, prior.designHash);
  const sources = {};
  for (const name of ['expert-control/control.cjs', 'expert-control/coverage.py', 'expert-control/design.md',
    'study.cjs', 'environment.cjs', 'grade.py', 'narrative_coverage.py', 'model.py', 'followup-environment.cjs',
    'followup-cases.cjs', '../flight-handoff/browser.cjs', '../flight-handoff/language.py',
    '../flight-handoff/language-requirements.txt', '../flight-handoff/package-lock.json']) {
    sources[name] = sha(await fs.readFile(path.join(dir,name)));
    if (shared.sources[name]) assert.equal(sources[name], shared.sources[name], 'Shared study dependency changed: ' + name);
  }
  const design = {originalStudy:prior.designHash, sharedCohortStudy:cohortHash, revision, goldBlob,
    train:shared.split.train, cohort:shared.cohort, seeds, originalAllowances:prior.matchedCounts.map(({caseId,kept})=>({caseId,kept})),
    student:shared.student, fitConfig:shared.fitConfig, maxProposals:shared.maxProposals, batch:shared.batch,
    matchedLabels:583, updatesPerFit:438, exposuresPerFit:1749, sources, primary:shared.primary};
  const designHash = sha(JSON.stringify(design)).slice(0,16);
  return {designHash, design};
}

async function collectTeacher(directory, design, browser) {
  const runtime = await loadEnvironment();
  // The published adapter authenticates its answer file before any privileged
  // use. Only training-ID rows are retained by this teacher. The model worker
  // is a separate process and receives label examples or its evaluation inputs.
  await gradeSubmissions([]);
  const bytes = await fs.readFile(path.join(dir,'.local/formfactory',revision,'data/data1/real_estate_rental_applications.json'));
  assert.equal(createHash('sha1').update('blob ' + bytes.length + '\0').update(bytes).digest('hex'), goldBlob);
  const all = JSON.parse(bytes);
  const byId = new Map(design.train.map(id=>[id,all[id-1]]));
  const byDocument = new Map();
  for (const id of design.train) {
    const form = await runtime.open(browser, id);
    try { byDocument.set(form.document, byId.get(id)); } finally { await form.close(); }
  }
  assert.equal(byDocument.size, design.train.length);
  const worker = {async request({examples, op}) {
    assert.equal(op, 'infer');
    return {actions:examples.map(e => {
      assert.ok(byDocument.has(e.goal), 'Only training applicants may enter the expert controller');
      return expertAction(e, byDocument.get(e.goal));
    })};
  }};
  const rows = await collect({directory, phase:'collect-expert', ids:design.train, runtime, browser, worker, adapter:'expert'});
  const scores = await score(rows);
  for (const [i,row] of rows.entries()) {
    const gold = byId.get(row.caseId);
    assert.ok(byDocument.has(row.document));
    assert.deepEqual(new Set(Object.keys(gold)), new Set(row.schema.map(f=>f.label)));
    const form = await runtime.open(browser, row.caseId);
    try {
      assert.equal(form.document, row.document);
      const blank = await form.observe();
      assert.deepEqual(fieldSchema(blank), row.schema);
      assert.deepEqual(values(blank), row.initial);
      const history = [];
      for (const step of joined(row)) {
        const current = await form.observe();
        assert.deepEqual(values(current), step.before);
        const example = {history, observation:{fields:fieldSchema(current).map((f,i)=>({...f,value:step.before[i]}))}};
        assert.deepEqual(expertAction(example, gold), step.action, 'Cached expert action differs from deterministic teacher');
        if (step.action.field !== '$submit') assert.equal(await form.act(step.action.field, step.action.value), step.accepted);
        assert.deepEqual(values(await form.observe()), step.after);
        history.push(step.action);
      }
      assert.equal(history.at(-1).field, '$submit');
      assert.deepEqual(await form.submit(), row.snapshot);
      scores[i].unrepresentable = row.schema.filter(f=>displayTarget(f,gold)===null).map(f=>f.name);
    } finally { await form.close(); }
  }
  const {labels, allocation} = labelsFor(rows, design.originalAllowances);
  assert.equal(labels.length, design.matchedLabels);
  const labelHash = sha(JSON.stringify(labels));
  const coverage = JSON.parse(execFileSync(process.env.FORMFACTORY_PYTHON || 'python3', [path.join(__dirname,'coverage.py')],
    {input:JSON.stringify(design.train)}));
  await save(path.join(directory,'training-labels.json'), labels);
  const report = {labelHash, allocation, coverage, totals:statistics(scores), perCase:scores};
  await save(path.join(directory,'teacher.json'), report);
  return report;
}

async function evaluateStudents(directory, design, browser) {
  const teacher = await readJson(path.join(directory,'teacher.json'));
  const examples = await readJson(path.join(directory,'training-labels.json'));
  assert.equal(sha(JSON.stringify(examples)), teacher.labelHash);
  assert.equal(examples.length, design.matchedLabels);
  const runtime = await loadFollowupEnvironment();
  const heldOut = new Map(getFollowupCases().map(r=>[r.id,r]));
  const trainingDocs = new Set(examples.map(e=>e.goal));
  assert.equal(trainingDocs.size, design.train.length);
  const ids = design.cohort.map(r => r.caseId);
  for (const {caseId, documentHash} of design.cohort) {
    const doc = heldOut.get(caseId).document;
    assert.equal(sha(doc), documentHash);
    assert.ok(!trainingDocs.has(doc));
  }
  const worker = workerFor('student', directory);
  const fits = {}, perCase = {}, evaluation = {};
  try {
    const student = await worker.request({op:'ping'});
    for (const k of ['model','revision','max_value_tokens']) assert.equal(student[k], design.student[k]);
    for (const seed of [null, ...seeds]) {
      const name = seed === null ? 'base' : 'expert-' + seed;
      if (seed !== null) {
        const metrics = await fit(worker, directory, name, seed, examples);
        assert.equal(metrics.examples_seen, design.exposuresPerFit);
        assert.equal(metrics.updates, design.updatesPerFit);
        assert.equal(metrics.model_revision, student.revision);
        const weight = path.join(directory,'adapters',name,'adapters.safetensors');
        fits[name] = {...metrics, weightsSha256:sha(await fs.readFile(weight))};
      }
      const rows = await collect({directory, phase:'eval-' + name, ids, runtime, browser, worker, adapter:name});
      const scores = await score(rows, gradeFollowupSubmissions);
      for (const [i,row] of rows.entries()) {
        assert.equal(row.document, heldOut.get(row.caseId).document);
        assert.equal(scores[i].fields,19);
        assert.equal(scores[i].handoffs,0);
        assert.ok(scores[i].fieldProposals <= design.maxProposals);
        scores[i].template=heldOut.get(row.caseId).template;
      }
      perCase[name] = scores;
      evaluation[name] = statistics(scores);
      await save(path.join(directory,'scores-' + name + '.json'), scores);
    }
    return {teacher, student, fits, perCase, evaluation};
  } finally { await worker.close(); }
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length !== 1 || !['--lock','--collect','--students'].includes(args[0])) throw new Error('Use --lock, --collect or --students');
  const record = await frozen();
  if (args[0] === '--lock') { console.log(JSON.stringify(record, null, 2)); return; }
  assert.deepEqual(record, await readJson(path.join(__dirname,'design.json')), 'Code or configuration differs from the frozen design');
  const {designHash, design} = record;
  const directory = path.join(dir, '.local/expert-control', designHash);
  await save(path.join(directory,'design.json'), design);
  console.error('Frozen expert control ' + designHash + ' at ' + directory);
  const browser = await launchChromium();
  try {
    if (args[0] === '--collect') {
      const teacher = await collectTeacher(directory, design, browser);
      console.log(JSON.stringify({designHash, labelHash:teacher.labelHash, totals:teacher.totals},null,2));
    } else {
      const summary = await evaluateStudents(directory, design, browser);
      await save(path.join(directory,'summary.json'), {designHash, ...summary});
      console.log(JSON.stringify({designHash, evaluation:summary.evaluation}, null, 2));
    }
  } finally { await browser.close(); }
}

if (require.main === module) main().catch(error=>{console.error(error);process.exitCode=1});
module.exports = {displayTarget, expertAction, allocate, labelsFor, frozen};
