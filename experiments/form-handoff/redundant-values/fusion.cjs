'use strict';

const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {isDeepStrictEqual} = require('node:util');
const {gunzipSync} = require('node:zlib');
const {loadEnvironment, gradeSubmissions} = require('../environment.cjs');
const {joined, values, fieldSchema} = require('../study.cjs');
const {launchChromium} = require('../../flight-handoff/browser.cjs');

const form = path.resolve(__dirname, '..');
const protocol = 'b6d20e043feca05b78b03144740e3f897d65068bbb9ac06f0ef24f73df22b610';
const original = '06b452c018a75fcd';
const assigned = '3efb562e6fb5fdf7';
const priority = ['assigned', 'relay', 'whole'];
const rules = {vote: priority, withoutWhole: ['assigned','relay'],
  withoutRelay: ['assigned','whole'], withoutAssigned: ['relay','whole']};
const patterns = ['none','one','twoAgree','twoDisagree','threeUnanimous','threeMajority','threeDifferent'];
const read = async file => JSON.parse(await fs.readFile(file, 'utf8'));
const sha = bytes => crypto.createHash('sha256').update(bytes).digest('hex');
const sum = (rows, fn) => rows.reduce((n, r) => n + Number(fn(r)), 0);

function ballotsFor(row, steps) {
  const accepted = new Set(steps.filter(s => s.accepted).map(s => s.action.field));
  return Object.fromEntries(row.schema.map(f => {
    const raw = row.snapshot.predictions[f.label];
    assert.equal(typeof raw, 'string');
    return [f.label, accepted.has(f.name) && raw.trim() !== '' ? raw : null];
  }));
}

function vote(ballots, initial) {
  const offered = ballots.filter(v => v !== null);
  const counts = new Map();
  for (const value of offered) counts.set(value, (counts.get(value) || 0) + 1);
  const plurality = Math.max(0, ...counts.values());
  const choice = offered.find(value => counts.get(value) === plurality);
  let pattern = offered.length === 0 ? 'none' : 'one';
  if (offered.length === 2) pattern = plurality === 2 ? 'twoAgree' : 'twoDisagree';
  if (offered.length === 3) pattern = ['threeDifferent','threeMajority','threeUnanimous'][plurality - 1];
  return {value: choice ?? initial, pattern};
}

async function capture(runtime, browser, parent, selected) {
  const page = await runtime.open(browser, parent.caseId);
  try {
    const fields = await page.observe();
    assert.ok(isDeepStrictEqual(fieldSchema(fields), parent.schema), 'Native schema changed');
    assert.ok(isDeepStrictEqual(values(fields), parent.initial), 'Native defaults changed');
    for (const f of fields) {
      if (f.value !== selected[f.label]) {
        assert.ok(await page.act(f.id, selected[f.label]), 'Archived value could not be replayed');
      }
    }
    const snapshot = await page.submit();
    assert.ok(isDeepStrictEqual(snapshot.predictions, selected), 'Native replay changed a selected value');
    return {caseId: parent.caseId, explicit: true, ...snapshot};
  } finally { await page.close(); }
}

function totals(rows) {
  return {applicants: rows.length, fields: rows.length * 19, exactFields: sum(rows, r => r.grade.exactFields),
    explicit: sum(rows, r => r.explicit), nativeAcceptedExplicit: sum(rows, r => r.explicit && r.nativeSubmit),
    allFieldsExact: sum(rows, r => r.grade.exact), completed: sum(rows, complete)};
}
function complete(r) { return r.explicit && r.nativeSubmit && r.grade.exact; }
function paired(base, other) {
  const out = {applicants: base.length, gainedApplications: 0, lostApplications: 0,
    applicantsMoreFields: 0, applicantsFewerFields: 0, applicantsSameCount: 0, correctedFields: 0, spoiledFields: 0};
  for (let i = 0; i < base.length; i++) {
    const a = base[i], b = other[i];
    assert.equal(a.caseId, b.caseId);
    out.gainedApplications += Number(!complete(a) && complete(b));
    out.lostApplications += Number(complete(a) && !complete(b));
    const delta = b.grade.exactFields - a.grade.exactFields;
    out.applicantsMoreFields += Number(delta > 0);
    out.applicantsFewerFields += Number(delta < 0);
    out.applicantsSameCount += Number(delta === 0);
    for (const [field, old] of Object.entries(a.grade.fieldScores)) {
      const fresh = b.grade.fieldScores[field].exact;
      out.correctedFields += Number(!old.exact && fresh);
      out.spoiledFields += Number(old.exact && !fresh);
    }
  }
  return out;
}

async function attachGrades(groups) {
  const rows = Object.values(groups).flat();
  const grades = await gradeSubmissions(rows.map(({caseId, predictions}) => ({caseId, predictions})));
  assert.equal(grades.length, rows.length);
  for (const [i, row] of rows.entries()) {
    assert.equal(grades[i].caseId, row.caseId);
    assert.equal(grades[i].fields, 19);
    row.grade = grades[i];
  }
}

async function analyze() {
  assert.equal(sha(await fs.readFile(path.join(__dirname, 'design.md'))), protocol);
  const wholeDir = path.join(form, '.local/studies/main-' + original);
  const assignedDir = path.join(form, '.local/assigned-fields', assigned);
  const d = await read(path.join(wholeDir, 'design.json')), ad = await read(path.join(assignedDir, 'design.json'));
  assert.equal(sha(JSON.stringify(d)).slice(0, 16), original);
  assert.equal(sha(JSON.stringify(ad)).slice(0, 16), assigned);
  assert.deepEqual(d.split.train, ad.train);
  assert.equal(new Set(ad.train).size, 23);

  const runtime = await loadEnvironment(), browser = await launchChromium();
  const groups = Object.fromEntries([...priority, ...Object.keys(rules)].map(name => [name, []]));
  const sourceHashes = {}, sourceWork = {}, rowsByCase = [];
  for (const source of priority) {
    sourceHashes[source] = crypto.createHash('sha256');
    sourceWork[source] = {sessionsOrAssignedJobs: 0, fieldProposals: 0, modelControlDecisions: 0,
      modelValuePrompts: 0, originalSubmissionDecisions: 0, modelInputTokens: null, eligibleBallots: 0,
      abstentions: {neverProposed: 0, onlyRejected: 0, emptyAfterAccepted: 0}};
  }
  try {
    for (const caseId of ad.train) {
      const traces = {}, sourceBallots = {};
      for (const source of priority) {
        const root = source === 'assigned' ? assignedDir : wholeDir;
        const bytes = await fs.readFile(path.join(root, 'collect-' + source, caseId + '.json'));
        sourceHashes[source].update(crypto.createHash('sha256').update(bytes).digest());
        const r = JSON.parse(bytes);
        assert.equal(r.caseId, caseId);
        const steps = joined(r);
        const fields = steps.filter(step => step.action.field !== '$submit').length;
        assert.equal(fields, r.fieldProposals);
        traces[source] = r;
        sourceBallots[source] = ballotsFor(r, steps);
        const out = sourceWork[source];
        for (const f of r.schema) {
          if (sourceBallots[source][f.label] !== null) {
            out.eligibleBallots++;
          } else {
            const attempted = steps.filter(s => s.action.field === f.name);
            if (attempted.length === 0) out.abstentions.neverProposed++;
            else if (attempted.some(s => s.accepted)) out.abstentions.emptyAfterAccepted++;
            else out.abstentions.onlyRejected++;
          }
        }
        out.sessionsOrAssignedJobs += source === 'assigned' ? 10 : r.segments.length;
        out.modelValuePrompts += fields;
        out.fieldProposals += fields;
        out.originalSubmissionDecisions += steps.length - fields;
        if (source !== 'assigned') out.modelControlDecisions += steps.length;
        const explicit = steps.at(-1).action.field === '$submit';
        assert.equal(explicit, r.end === 'explicit-submit');
        groups[source].push({caseId, explicit, ...r.snapshot});
      }
      const a = traces.assigned;
      for (const name of ['whole', 'relay']) {
        assert.ok(traces[name].document === a.document && isDeepStrictEqual(traces[name].schema, a.schema));
      }
      const blank = await runtime.open(browser, caseId);
      let defaults;
      try { defaults = Object.fromEntries((await blank.observe()).map(f => [f.label, f.value])); }
      finally { await blank.close(); }
      const joint = {};
      for (const [rule, sources] of Object.entries(rules)) {
        const selected = {};
        for (const {label} of a.schema) {
          const ballots = sources.map(name => sourceBallots[name][label]);
          const result = vote(ballots, defaults[label]);
          selected[label] = result.value;
          if (rule === 'vote') joint[label] = result;
        }
        groups[rule].push(await capture(runtime, browser, a, selected));
      }
      rowsByCase.push({parent: a, sourceBallots, joint});
    }

    // Every unprivileged selection and native submit is now closed.
    await attachGrades(groups);
    const historical = (gunzipSync(await fs.readFile(path.join(form, 'results/qwen-rental/scores.jsonl.gz')))
      .toString().trim().split('\n').map(s => JSON.parse(s))).filter(r => r.phase === 'collection');
    const receipt = await read(path.join(assignedDir, 'collection.json'));
    const publicAssigned = await read(path.join(form, 'assigned-fields/results/collection.json'));
    const oldSummary = await read(path.join(form, 'results/qwen-rental/summary.json'));
    assert.equal(oldSummary.teacher.revision, ad.teacher.revision);
    assert.equal(oldSummary.teacher.model, ad.teacher.model);
    for (const source of priority) {
      const reference = source === 'assigned' ? receipt.perCase : historical.filter(r => r.policy === source);
      assert.equal(reference.length, 23);
      for (const r of groups[source]) {
        const ref = reference.find(o => o.caseId === r.caseId);
        assert.ok(ref && ref.modelSubmitted === r.explicit && ref.nativeSubmitted === r.nativeSubmit);
        assert.equal(r.grade.exactFields, ref.exactFields);
        assert.equal(complete(r), ref.fullSuccess);
        for (const [label, score] of Object.entries(r.grade.fieldScores)) assert.equal(score.exact, ref.fieldScores[label].exact);
        const published = publicAssigned.perApplicant.find(o => o.caseId === r.caseId)[source];
        assert.equal(published.fullSuccess, complete(r));
        assert.equal(published.exactFields, r.grade.exactFields);
        assert.equal(published.nativeSubmit, r.explicit && r.nativeSubmit);
      }
    }
    for (const f of rowsByCase[0].parent.schema) {
      assert.equal(sum(groups.assigned, r => r.grade.fieldScores[f.label].exact),
        publicAssigned.byField[f.name].exactAfterAssembly);
    }

    const agreement = Object.fromEntries(patterns.map(p => [p, {cells: 0, fusedCorrect: 0, corrected: 0, spoiled: 0}]));
    const availability = {cellsByCountOfCorrectSourceSnapshots: [0,0,0,0], correctFallbackOnly: 0,
      cellsWithCorrectEligibleBallot: 0, allThreeSuppliedWrongNonempty: 0, applicantsWithAll19Available: 0};
    groups.oracle = [];
    for (const [i, {parent, joint, sourceBallots}] of rowsByCase.entries()) {
      const selected = {};
      let available = 0;
      for (const [label, pick] of Object.entries(joint)) {
        const correct = name => groups[name][i].grade.fieldScores[label].exact;
        const correctSources = priority.filter(correct);
        const a = agreement[pick.pattern];
        ++a.cells;
        a.fusedCorrect += Number(correct('vote'));
        a.corrected += Number(correct('vote') && !correct('assigned'));
        a.spoiled += Number(!correct('vote') && correct('assigned'));
        availability.cellsByCountOfCorrectSourceSnapshots[correctSources.length]++;
        availability.allThreeSuppliedWrongNonempty += Number(correctSources.length === 0 && priority.every(s => sourceBallots[s][label] !== null));
        availability.cellsWithCorrectEligibleBallot += Number(correctSources.some(s => sourceBallots[s][label] !== null));
        const fallbackIsNew = correctSources.length === 0 && pick.pattern === 'none' && correct('vote');
        availability.correctFallbackOnly += Number(fallbackIsNew);
        available += Number(correctSources.length > 0 || fallbackIsNew);
        selected[label] = correctSources.length ? groups[correctSources[0]][i].predictions[label] : pick.value;
      }
      availability.applicantsWithAll19Available += Number(available === 19);
      const result = await capture(runtime, browser, parent, selected);
      result.available = available;
      groups.oracle.push(result);
    }
    await attachGrades({oracle: groups.oracle});
    for (const r of groups.oracle) assert.equal(r.grade.exactFields, r.available);
    assert.equal(sum(Object.values(agreement), v => v.cells), 437);
    for (const row of Object.values(agreement)) row.fusedWrong = row.cells - row.fusedCorrect;
    for (const w of Object.values(sourceWork)) assert.equal(w.eligibleBallots + sum(Object.values(w.abstentions), n => n), 437);
    assert.equal(sum(Object.values(agreement), v => v.fusedCorrect), totals(groups.vote).exactFields);

    const work = receipt.work;
    assert.equal(work.assignments, sourceWork.assigned.sessionsOrAssignedJobs);
    assert.equal(work.valuePrompts, sourceWork.assigned.modelValuePrompts);
    sourceWork.assigned.modelInputTokens = work.fullValuePromptTokens;
    for (const item of Object.values(sourceWork)) item.modelPrompts = item.modelControlDecisions + item.modelValuePrompts;
    const combined = {};
    for (const key of ['sessionsOrAssignedJobs','fieldProposals','modelControlDecisions','modelValuePrompts','modelPrompts','originalSubmissionDecisions']) {
      combined[key] = sum(Object.values(sourceWork), w => w[key]);
    }
    return {protocolSha256: protocol, originalStudy: original, assignedStudy: assigned, benchmarkRevision: d.revision,
      teacher: {model: ad.teacher.model, revision: ad.teacher.revision}, tracesSha256BySource:
        Object.fromEntries(priority.map(s => [s, sourceHashes[s].digest('hex')])),
      outcomes: Object.fromEntries(Object.entries(groups).map(([name, rows]) => [name, totals(rows)])),
      versusAssigned: Object.fromEntries([...Object.keys(rules), 'oracle'].map(name => [name, paired(groups.assigned, groups[name])])),
      agreement, availability, sourceWork, combinedWork: combined};
  } finally { await browser.close(); }
}

if (require.main === module) {
  analyze().then(out => process.stdout.write(JSON.stringify(out, null, 2) + '\n'))
    .catch(e => { console.error(e); process.exitCode = 1; });
}

module.exports = {ballotsFor, vote};
