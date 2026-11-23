'use strict';
// Independent CPU audit. Regrade every unique raw capture, then replay all
// decisions on each prose layout's first applicant for every condition/fit.
const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {isDeepStrictEqual} = require('node:util');
const {getFollowupReferences} = require('../../followup-cases.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions} = require('../../followup-environment.cjs');
const {displayTarget} = require('../../expert-control/control.cjs');
const {fieldSchema,values} = require('../../study.cjs');
const {launchChromium} = require('../../../flight-handoff/browser.cjs');

const read = async file => JSON.parse(await fs.readFile(file,'utf8'));
const sha = x => createHash('sha256').update(x).digest('hex');
const form = path.resolve(__dirname,'../..');
const local = path.join(form,'.local');
const auditRoot = path.join(local,'component-diagnostic');
const ids = Array.from({length:24},(_,i)=>1001+i);
const groupRoot = {expert:'expert-control',assigned:'assigned-fields'};

async function nativeReplay(runtime,browser,row) {
  const live = await runtime.open(browser,row.caseId);
  try {
    assert.equal(live.document,row.document);
    const controls = await live.observe();
    assert.deepEqual(fieldSchema(controls),row.schema);
    assert.deepEqual(values(controls),row.initial);
    for (const step of row.segments[0].decisions) {
      if (step.action.field !== '$submit') assert.equal(await live.act(step.action.field,step.action.value),step.accepted);
      assert.deepEqual(values(await live.observe()),step.after);
    }
    assert.deepEqual(await live.submit(),row.snapshot);
  } finally {await live.close();}
}

async function audit(directory,kind,lock,reported,runtime,browser) {
  const refs = getFollowupReferences();
  const rows = await Promise.all(ids.map(i=>read(path.join(directory,i+'.json'))));
  const scores = await gradeFollowupSubmissions(rows.map(r=>({caseId:r.caseId,predictions:r.snapshot.predictions})));
  const replayIds = new Map();
  for (const c of lock.design.cohort) if (!replayIds.has(c.template)) replayIds.set(c.template,c.caseId);
  assert.equal(replayIds.size,4);
  const counts = {applicants:0,fields:0,exactFields:0,modelSubmitted:0,nativeSubmitted:0,nativeValidSubmit:0,
    automaticNativeSubmit:0,fullSuccess:0,decisions:0,fieldProposals:0,rejected:0,changedEdits:0};
  const byField={};
  for (const [i,row] of rows.entries()) {
    const reference = refs.get(row.caseId);
    assert.equal(row.caseId,ids[i]);assert.equal(scores[i].caseId,row.caseId);
    assert.equal(row.segments.length,1);assert.equal(row.schema.length,19);
    assert.equal(sha(row.document),lock.design.cohort[i].documentHash);
    assert.equal(sha(JSON.stringify(reference)),lock.design.cohort[i].referenceHash);
    const steps=row.segments[0].decisions;
    let state=row.initial;
    const edits=[];
    let explicit=false,changes=0,rejected=0;
    for (const [j,s] of steps.entries()) {
      assert.equal(explicit,false);
      assert.deepEqual(s.before,state);state=s.after;
      if (s.action.field==='$submit') {explicit=true;assert.equal(s.accepted,true);assert.deepEqual(s.before,s.after);continue;}
      edits.push(s);
      if (!s.accepted) {assert.deepEqual(s.before,s.after);rejected++;}
      if (!isDeepStrictEqual(s.before,s.after)) changes++;
      const f=row.schema.find(f=>f.name===s.action.field);
      assert.ok(f);
      if(kind==='domOracle'||kind==='domLearned') assert.equal(f.name,row.schema[j].name);
      if(kind==='domOracle'||kind==='learnedOracle') assert.equal(s.action.value,displayTarget(f,reference)??String(reference[f.label]));
    }
    assert.deepEqual(state,row.final);
    if(kind==='domOracle'||kind==='domLearned') {assert.equal(edits.length,19);assert.ok(explicit);}
    assert.equal(explicit,row.end==='explicit-submit');
    assert.equal(edits.length,row.fieldProposals);assert.ok(edits.length<=30);
    if(!explicit) assert.equal(edits.length,30);
    assert.equal(row.snapshot.invalid.length===0,row.snapshot.nativeSubmit);
    const native=Boolean(explicit && row.snapshot.nativeSubmit),grade=scores[i];
    const correctByField=Object.fromEntries(Object.entries(grade.fieldScores).map(([k,v])=>[k,v.exact]));
    assert.equal(Object.keys(correctByField).length,19);
    const exact=Object.values(correctByField).filter(Boolean).length;
    assert.equal(exact,grade.exactFields);
    const expectedOriginal=reported.cases[i];
    assert.equal(expectedOriginal.caseId,row.caseId);
    assert.deepEqual(correctByField,expectedOriginal.correctByField);
    assert.equal(expectedOriginal.fullSuccess,native && exact===19);
    assert.equal(expectedOriginal.nativeValidSubmit,native);
    const stats={exactFields:exact,modelSubmitted:explicit,nativeSubmitted:row.snapshot.nativeSubmit,nativeValidSubmit:native,
      fullSuccess:native&&exact===19,decisions:steps.length,fieldProposals:edits.length,rejected,changedEdits:changes};
    for (const [k,v] of Object.entries(stats)) {assert.equal(v,expectedOriginal[k]);counts[k]+=Number(v);}
    for (const [label,hit] of Object.entries(correctByField)) byField[label]=(byField[label]??0)+Number(hit);
    counts.applicants++;counts.fields+=19;counts.automaticNativeSubmit+=Number(!explicit&&row.snapshot.nativeSubmit);
    if ([...replayIds.values()].includes(row.caseId)) await nativeReplay(runtime,browser,row);
  }
  assert.deepEqual(counts,reported.totals);assert.deepEqual(byField,reported.byField);
  return {regraded:rows.length,replayed:replayIds.size};
}

async function main() {
  const groups=process.argv.slice(2);
  assert.ok(groups.length>0 && groups.every(k=>Object.hasOwn(groupRoot,k)));
  const browser=await launchChromium();
  try {
    const runtime=await loadFollowupEnvironment();
    let ceiling,fullGrades=0,realReplays=0;
    for (const group of groups) {
      const lock=await read(path.join(__dirname,'../lock-'+group+'.json'));
      const report=await read(path.join(__dirname,group+'.json'));
      assert.equal(report.manifestHash,lock.hash);
      const archive=path.join(local,groupRoot[group],lock.design.sourceStudy);
      const out=path.join(auditRoot,lock.hash);
      const common='ceiling-'+sha(JSON.stringify([lock.design.cohort,lock.design.core,
        ...['study.cjs','environment.cjs','followup-environment.cjs','expert-control/control.cjs'].map(k=>lock.design.sourceHashes[k])])).slice(0,16);
      if (ceiling) assert.deepEqual(report.domOracle,ceiling);
      else {
        const n=await audit(path.join(auditRoot,common,'ceiling-fixed'),'domOracle',lock,report.domOracle,runtime,browser);
        fullGrades+=n.regraded;realReplays+=n.replayed;ceiling=report.domOracle;
      }
      for(const seed of [7,17,27]){
        const policy=group+'-'+seed;
        const {conditions,paired}=report.adapters[policy];
        for(const [key,arm] of Object.entries(conditions)){
          const dir=key==='freeFree'?path.join(archive,'eval-'+policy):path.join(out,key+'-'+policy);
          const n=await audit(dir,key,lock,arm,runtime,browser);
          fullGrades+=n.regraded;realReplays+=n.replayed;
        }
        for(const metric of ['fullSuccess','nativeValidSubmit','exactFields']){
          const base=conditions.freeFree.totals[metric];
          const deltas=[conditions.domLearned,conditions.learnedOracle,ceiling].map(c=>c.totals[metric]-base);
          assert.equal(paired.interaction[metric].difference,deltas[2]-deltas[0]-deltas[1]);
        }
      }
    }
    console.log(JSON.stringify({groups,officiallyRegraded:fullGrades,freshNativeReplays:realReplays}));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
