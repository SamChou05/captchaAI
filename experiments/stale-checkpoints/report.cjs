'use strict';

const assert = require('node:assert/strict');

function totals(objects, keys) {
  return Object.fromEntries(keys.map(k => [k,objects.reduce((n,o)=>n+Number(o[k]??0),0)]));
}

function categories(objects) {
  const keys=[...new Set(objects.flatMap(o=>Object.keys(o)))].sort();
  return totals(objects,keys);
}

function histogram(values) {
  const bins={};
  for (const value of values) bins[String(value)]=(bins[String(value)]??0)+1;
  return bins;
}

function terminal(rows, pick) {
  const all=rows.map(pick);
  const submitted=rows.filter(r=>r.originalEnd==='submitted').map(pick);
  return {trips:rows.length,
    ...totals(all,['submitted','stateExact','terminalMatch','positive','originalReproduced']),
    originalSubmissions:submitted.length,
    comparableGrades:submitted.filter(m=>m.submitted && m.reward!==null).length,
    matchingOriginalSubmittedGrades:submitted.filter(m=>m.submitted && m.gradeMatch).length,
    rewardTransitions:histogram(rows.map((r,i)=>String(r.originalReward)+' → '+String(all[i].reward))),
    endStatus:histogram(all.map(m=>m.endStatus))};
}

function schedule(rows,name) {
  const branches=rows.map(r=>r.comparisons[name].branch);
  const merges=rows.map(r=>r.comparisons[name].merge);
  const keys=[...new Set(branches.flatMap(b=>Object.keys(b.byAction)))].sort();
  const byAction=Object.fromEntries(keys.map(k=>[k,categories(branches.map(b=>b.byAction[k]??{}))]));
  const allSame=branches.filter(b=>b.segments>0&&b.effectExact===b.segments).length;
  return {
    branches:{...totals(branches,['segments','restored','entryExact','effectExact','staleEntrySameEffect']),
      casesWithAllEffectsExact:allSame,actions:categories(branches.map(b=>b.actions)),byAction},
    merge:{...terminal(rows,r=>r.comparisons[name].merge),
      ...totals(merges,['patches','writes','targetAlreadyPresent','conflictingOverwrites','failedWrites',
        'materializationDivergences','actionTimeouts','episodeTimeouts','missingActions']),
      failures:categories(merges.map(r=>r.failures))}
  };
}

function parallel(rows,k) {
  const valid=rows.filter(r=>r[k]!==null);
  const fragments=valid.reduce((s,r)=>s+r.fragments,0);
  const waves=valid.reduce((s,r)=>s+r[k].waves,0);
  return {trips:rows.length,admissibleCompleteSchedules:valid.length,fragmentsOnAdmissibleTrips:fragments,
    minimumWavesOnAdmissibleTrips:waves,idealizedRatio:waves?fragments/waves:null,
    casesWithFewerWavesThanFragments:valid.filter(r=>r[k].waves<r.fragments).length,
    minimumWaveCount:histogram(valid.map(r=>r[k].waves)), widestAdmissibleWave:histogram(valid.map(r=>r[k].maximumWidth))};
}

function report(record,rows) {
  assert.deepEqual(rows.map(r=>r.trip),record.design.tripIds);
  const branches=rows.flatMap(r=>r.branches);
  const schedules=Object.fromEntries(record.design.schedules.map(name=>[name,schedule(rows,name)]));
  const allBranchOutcomes=branches.flatMap(b=>b.steps);
  return {designHash:record.designHash,trips:rows.length,originalEnd:histogram(rows.map(r=>r.originalEnd)),
    originalReward:histogram(rows.map(r=>r.originalReward)),
    observedBranches:branches.length,allBranchesRestore:histogram(branches.map(b=>b.restore)),
    allBranchAttemptStatus:histogram(allBranchOutcomes.map(s=>s.status)),
    serialIntentReplay:{...terminal(rows,r=>r.control),allEdgesExact:rows.filter(r=>r.control.edgeMatch).length},
    schedules,parallel:{strict:parallel(rows,'strict'),equalEffect:parallel(rows,'equalEffect')},
    perTrip:rows.map(r=>({trip:r.trip,originalEnd:r.originalEnd,originalReward:r.originalReward,fragments:r.fragments,
      control:r.control,strict:r.strict,equalEffect:r.equalEffect,
      schedules:Object.fromEntries(record.design.schedules.map(k=>[k,{
        entryExact:r.comparisons[k].branch.entryExact,effectExact:r.comparisons[k].branch.effectExact,...r.comparisons[k].merge
      }]))}))};
}

module.exports={report};
