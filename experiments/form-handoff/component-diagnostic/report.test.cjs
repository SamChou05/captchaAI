'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {compile} = require('./report.cjs');
const {getFollowupReferences} = require('../followup-cases.cjs');

// Only schema labels enter these fixtures. No held-out predictions or native
// episodes are read, and all outcome/coverage patterns below are fabricated.
const labels = Object.keys(getFollowupReferences().get(991));
function arm(correct, explicit=true, deniedFirst=false) {
  return Array.from({length:24}, (_, index) => {
    const allowed = !(deniedFirst && index === 0);
    return {caseId:1001+index, fields:19, exactFields:correct.length,
      fieldScores:Object.fromEntries(labels.map((label,i)=>[label,{exact:correct.includes(i),value:'private marker'}])),
      modelSubmitted:explicit, nativeSubmitted:allowed, fullSuccess:explicit && allowed && correct.length===19,
      decisions:explicit?20:19, fieldProposals:19, changedEdits:2, rejected:0, document:'private marker'};
  });
}
function fixture() {
  const all = labels.map((_,i)=>i);
  const freeFree = arm([0,1], false);
  for (const row of freeFree) row.attemptedFieldLabels = [labels[0],labels[2]];
  return {group:'expert', manifestHash:'synthetic',
    byAdapter:{'expert-7':{freeFree,domLearned:arm([0,2]).reverse(),learnedOracle:arm(all)}},
    ceiling:arm(all,true,true)};
}

test('case-matched contrasts count opposite field changes, native validation and the joint interaction', () => {
  const out = compile(fixture());
  const a = out.adapters['expert-7'];
  assert.equal(a.conditions.domLearned.cases[0].caseId,1001);
  assert.equal(a.conditions.freeFree.totals.automaticNativeSubmit,24);
  assert.equal(a.conditions.freeFree.totals.nativeValidSubmit,0);
  assert.equal(out.domOracle.totals.exactFields,456);
  assert.equal(out.domOracle.totals.fullSuccess,23);
  assert.deepEqual(a.paired.domLearned.exactFields,{gained:24,lost:24,difference:0,rateDifference:0});
  assert.deepEqual(a.paired.learnedOracle.fullSuccess,{gained:24,lost:0,difference:24,rateDifference:1});
  assert.equal(a.paired.interaction.fullSuccess.difference,-1);
  assert.equal(a.paired.interaction.nativeValidSubmit.difference,-25);
  assert.equal(a.paired.interaction.exactFields.rateDifference,0);
  assert.deepEqual(a.attemptCoverage,{casesWithAttemptLabels:24, attemptedCorrect:24, attemptedIncorrect:24,
    omittedCorrect:24, omittedIncorrect:384});
  assert.equal(out.groupMeanRates.domOracle.fullSuccess,23/24);
  assert.equal(out.groupMeanRates.freeFree.exactFields,2/19);
  assert.ok(!JSON.stringify(out).includes('private marker'));
});

test('missing attempt information remains unknown and adapters contribute equally to means', () => {
  const args = fixture();
  const second = structuredClone(args.byAdapter['expert-7']);
  for (const row of second.freeFree) delete row.attemptedFieldLabels;
  second.freeFree[0].extra = {attemptedFieldLabels:[]};
  second.freeFree[0].modelSubmitted=true;
  args.byAdapter['expert-17']=second;
  const out=compile(args);
  assert.deepEqual(out.adapters['expert-17'].attemptCoverage,{casesWithAttemptLabels:1, attemptedCorrect:0,
    attemptedIncorrect:0, omittedCorrect:2, omittedIncorrect:17});
  assert.equal(out.groupMeanRates.freeFree.nativeValidSubmit,1/48);
  assert.equal(out.domOracle.cases.length,24);
});

test('corrupt or incomplete paired records and unknown grade labels do not produce public results', () => {
  for (const change of [
    x=>x.ceiling.pop(),
    x=>{x.ceiling[0].caseId=1002;},
    x=>{x.ceiling[0].fullSuccess=true;},
    x=>{x.ceiling[0].exactFields=4;},
    x=>{x.ceiling[0].fieldScores['private marker']={exact:true};},
    x=>{x.byAdapter['expert-7'].freeFree[0].attemptedFieldLabels.push('private marker');},
    x=>{x.ceiling[0].rejected=-1;},
  ]) {
    const args=fixture();
    change(args);
    assert.throws(()=>compile(args));
  }
});
