'use strict';

const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const fs=require('node:fs/promises');
const path=require('node:path');
const {isDeepStrictEqual:same}=require('node:util');
const {openTrip}=require('../browser.cjs');
const {collectPhase,describe,keyFor,save}=require('../model-study.cjs');
const {reconstruct}=require('../stitch.cjs');

const maxSteps=12, relayWidth=2, parallel=4;
const sha=data=>createHash('sha256').update(data).digest('hex');
const goalHash=goal=>sha(keyFor(goal));
const expectedStops=new Set(['submitted','ui-action-timeout','invalid-action','environment-ended-during-decision',
  'environment-ended-during-action','repeated-no-op','action-budget']);

function batches(trips) {
  const chunks=[];
  const seen=new Set();
  for (const [seed,hash] of trips) {
    assert.ok(Number.isSafeInteger(seed)&&/^[a-f0-9]{64}$/.test(hash),'Invalid trip manifest entry');
    assert.ok(!seen.has(hash),'Duplicate goal in cohort');seen.add(hash);
    const last=chunks.at(-1), previous=last?.at(-1)?.[0];
    if (previous!==undefined) assert.ok(seed>previous,'Cohort seeds must increase strictly');
    if (!last||last.length===parallel||seed!==previous+1) chunks.push([]);
    chunks.at(-1).push([seed,hash]);
  }
  assert.ok(chunks.length,'Empty cohort');
  return chunks;
}

function validate(row,width,expectedGoal) {
  assert.equal(goalHash(row.goal),expectedGoal,'Native goal differs from frozen cohort manifest');
  assert.ok(expectedStops.has(row.end),'Unknown native collection stop');
  const ordered=[...row.segments].sort((a,b)=>a.index-b.index);
  const steps=ordered.length?reconstruct(ordered).steps:[];
  if (ordered.length) {
    assert.equal(ordered[0].tripId,String(row.seed));assert.deepEqual(row.goal,ordered[0].goal);
  }
  assert.ok(steps.length<=maxSteps);
  for(const [i,s] of ordered.entries()){
    assert.equal(s.steps.length,Math.min(width,steps.length-i*width));
    assert.equal(s.index,i);
  }
  assert.ok(row.decisions.length>=steps.length && row.decisions.length<=steps.length+1);
  for(const [i,d] of row.decisions.entries()){
    const lo=Math.floor(i/width)*width;
    assert.equal(d.session,Math.floor(i/width));
    assert.deepEqual(d.history,steps.slice(lo,i).map(s=>s.action),'Model received history beyond its session');
    assert.ok(d.batchSize>=1&&d.batchSize<=parallel);
    assert.ok(Number.isFinite(d.batchInferenceMs)&&d.batchInferenceMs>=0);
    if(i<steps.length){
      assert.equal(d.action,steps[i].action);assert.deepEqual(d.observation,steps[i].observation);
    }else if(i){assert.deepEqual(d.observation,steps[i-1].after);}
  }
  switch(row.end){
    case 'submitted':
      assert.equal(steps.at(-1)?.action,'submit');assert.notEqual(row.rawReward,null);
      assert.equal(row.decisions.length,steps.length);break;
    case 'action-budget': assert.equal(steps.length,maxSteps);break;
    case 'repeated-no-op': {
      const tail=steps.slice(-3);assert.equal(tail.length,3);
      assert.ok(tail.every(s=>s.action===tail[0].action&&same(s.observation,s.after)));break;
    }
    case 'ui-action-timeout':
    case 'invalid-action':
    case 'environment-ended-during-decision': assert.equal(row.decisions.length,steps.length+1);break;
  }
  if(row.episodeTimedOut) assert.equal(row.rawReward,-1,'Unexpected reward for native 60-second expiry');
  return ordered;
}

async function read(file){
  try{return JSON.parse(await fs.readFile(file,'utf8'));}
  catch(error){if(error.code==='ENOENT') return null;throw error;}
}

async function replay(browser,origin,row,width,expectedGoal){
  const ordered=validate(row,width,expectedGoal);
  let context;
  const trip=await openTrip({newContext:async options=>(context=await browser.newContext(options))},
    origin,row.seed,'train');
  try{
    const [page]=context.pages();
    const native=()=>page.evaluate(()=>({budgetMs:core.EPISODE_MAX_TIME,done:WOB_DONE_GLOBAL,
      timedOut:WOB_DONE_GLOBAL&&WOB_REWARD_REASON==='timed out',elapsedMs:Date.now()-core.ept0}));
    const initial=await native();
    assert.equal(initial.budgetMs,60000);
    assert.deepEqual(trip.goal,row.goal);
    let checkpoints=0,actions=0,divergence=null;
    for(const [j,segment] of ordered.entries()){
      if(!same(await trip.observe(),segment.entry)){divergence='checkpoint-entry';break;}
      checkpoints++;
      for(const step of segment.steps){
        if(!same(await trip.observe(),step.observation)){divergence='before';break;}
        if(await trip.score()!==null){divergence='premature-native-end';break;}
        try{await trip.act(step.action);}
        catch(error){if(error.name!=='TimeoutError')throw error;divergence='action-timeout';break;}
        const after=step.action==='submit'?null:await trip.observe();
        if(!same(after,step.after)){divergence='after';break;}
        actions++;
      }
      if(divergence) break;
      if(segment.exit!==null && !same(await trip.observe(),segment.exit)){divergence='checkpoint-exit';break;}
      assert.ok(segment.exit!==null||j===ordered.length-1);
    }
    // An empty training prefix may still contain a real first proposed action.
    // Its observation is independently verifiable, even when its selector failed.
    const pending=row.decisions.at(-1);
    if (!divergence && row.decisions.length>actions && !same(await trip.observe(),pending.observation))
      divergence='pending-action-observation';
    const status=await native(),reward=await trip.score();
    let check='unsubmitted-prefix';
    if (row.episodeTimedOut||row.end.startsWith('environment-ended-')) {
      check='prefix-only-native-clock-end';
      // Replaying without inference does not reproduce spent decision time.
    } else if (row.end==='submitted') {
      check='submitted-reward';
      if(!divergence && (!status.done||status.timedOut||reward!==row.rawReward)) divergence='terminal-grade';
    } else if (!divergence && (status.done||reward!==null)) divergence='unexpected-prefix-grade';
    return {seed:row.seed,traceSha256:sha(JSON.stringify(row)),actionsReplayed:actions,checkpointsVerified:checkpoints,
      comparison:check,rawReward:reward,nativeTimedOut:status.timedOut,elapsedMs:status.elapsedMs,nativeBudgetMs:status.budgetMs,
      divergence,verified:divergence===null};
  } finally{await trip.close();}
}

function histogram(values){
  const out={};
  for(const value of values) out[value]=(out[value]??0)+1;
  return out;
}

async function collectAndReplay({browser,origin,worker,directory,cohort,arm,trips}){
  assert.ok(['whole','relay'].includes(arm));
  assert.ok(typeof cohort==='string' && /^[a-zA-Z0-9_-]+$/.test(cohort));
  const width=arm==='relay'?relayWidth:maxSteps;
  const chunks=batches(trips);
  const folder=path.join(directory,'collection',cohort,arm);
  const rows=[],audits=[];
  for(const chunk of chunks){
    const allowed=new Set(chunk.map(e=>e[1]));
    // Keep the original unmodified rollout: a native 60s clock in one browser
    // per case. Stateless prompt payloads are the only handoff intervention.
    const checkedWorker={request:async payload=>{
      assert.equal(payload.op,'infer');assert.equal(payload.adapter,'base');
      assert.equal(payload.seed,413);assert.equal(payload.temperature,0);
      for(const e of payload.examples){
        assert.deepEqual(Object.keys(e).sort(),['goal','history','observation']);
        assert.ok(allowed.has(goalHash(e.goal)));
        assert.ok(e.history.length<width);
      }
      return worker.request(payload);
    }};
    const collected=await collectPhase({directory:folder,phase:'traces',browser,origin,worker:checkedWorker,adapter:'base',
      start:chunk[0][0],count:chunk.length,width,mode:'train'});
    // New in-memory rows can contain optional undefined properties absent on
    // disk. Audit and return the exact persisted representation on every run.
    const persisted=await Promise.all(collected.map(row=>read(path.join(folder,'traces',row.seed+'.json'))));
    const checked=await Promise.all(persisted.map(async(row,i)=>{
      const [seed,expected]=chunk[i];
      assert.equal(row.seed,seed);validate(row,width,expected);
      const file=path.join(folder,'replay',seed+'.json');
      const digest=sha(JSON.stringify(row));
      let audit=await read(file);
      if(!audit || audit.traceSha256!==digest){
        audit=await replay(browser,origin,row,width,expected);
        await save(file,audit);
      }
      assert.equal(audit.seed,seed);assert.equal(audit.nativeBudgetMs,60000);
      return audit;
    }));
    rows.push(...persisted);audits.push(...checked);
  }
  const baseline=describe(rows);
  const metrics={...baseline,nativeBudgetMsPerTrip:60000,selectorTimeoutMs:6000,proposalBudget:maxSteps,
    sessionWidth:width,oneContinuousNativeBrowserPerCollectionTrip:true,
    plannedBatchWidths:chunks.map(c=>c.length),
    initialBatchSizeByTrip:histogram(rows.map(r=>r.decisions[0]?.batchSize??0)),
    nativeDeadlineExpiries:rows.filter(r=>r.episodeTimedOut).length,
    nativeSelectorTimeouts:rows.filter(r=>r.end==='ui-action-timeout').length,
    summedEpisodeWallSeconds:rows.reduce((n,r)=>n+r.wallMs,0)/1000,
    summedEpisodeWallTimeDefinition:'From original rollout readiness through termination per trip; concurrent trips overlap.',
    replay:{attempts:audits.length,verified:audits.filter(a=>a.verified).length,
      diverged:audits.filter(a=>!a.verified).length,comparison:histogram(audits.map(a=>a.comparison)),
      divergences:histogram(audits.filter(a=>!a.verified).map(a=>a.divergence)),
      nativeDeadlineExpiries:audits.filter(a=>a.nativeTimedOut).length,
      actionsReplayed:audits.reduce((n,a)=>n+a.actionsReplayed,0),checkpointsVerified:audits.reduce((n,a)=>n+a.checkpointsVerified,0),
      summedNativeSeconds:audits.reduce((n,a)=>n+a.elapsedMs,0)/1000}};
  return {rows:rows.map((r,i)=>({...r,replay:audits[i]})),metrics};
}

module.exports={collectAndReplay,batches,validate};
