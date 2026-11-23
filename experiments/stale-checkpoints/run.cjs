'use strict';

const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {gunzipSync} = require('node:zlib');
const {isDeepStrictEqual: same} = require('node:util');
const {listen, closeServer} = require('../../relay/tests/browser_fixture.cjs');
const {launchChromium, benchmarkServer, openTrip} = require('../flight-handoff/browser.cjs');
const {reconstruct} = require('../flight-handoff/stitch.cjs');
const {report} = require('./report.cjs');

const sha = bytes => createHash('sha256').update(bytes).digest('hex');
const dataFile = '../flight-handoff/results/qwen-flight/demonstrations.jsonl.gz';
const fields = ['oneWay', 'from', 'to', 'departure', 'returning', 'passengers', 'first'];
const schedules = {exact: i=>i, oneBehind: i=>Math.max(0,i-1), twoBehind: i=>Math.max(0,i-2), initial: ()=>0};
const dataHash = 'fe69c898e49193005a39e44859638337215f2c7880b0eb5ebecd3f70b02e5d20';

function changed(before, after) {
  assert.deepEqual(Object.keys(before).sort(), [...fields].sort());
  assert.deepEqual(Object.keys(after).sort(), [...fields].sort());
  return Object.fromEntries(fields.filter(k=>before[k] !== after[k]).map(k=>[k,[before[k],after[k]]]));
}

function classify(original, executed, originalReward) {
  if (!executed || executed.status !== 'ok') return {kind:'unavailable', equal:false};
  if (original.action === 'submit') {
    const state = same(original.observation, executed.before);
    const grade = originalReward !== null && originalReward === executed.reward;
    return {kind:'submit', equal:state && grade, state, grade};
  }
  const expected = changed(original.observation, original.after);
  const actual = changed(executed.before, executed.after);
  if (same(expected, actual)) return {kind:Object.keys(actual).length ? 'sameChange':'sameNoOp', equal:true};
  if (!Object.keys(actual).length) return {kind:'lostChange',equal:false};
  if (!Object.keys(expected).length) return {kind:'unexpectedChange',equal:false};
  return {kind:'differentChange',equal:false};
}

async function open(browser, origin, row) {
  let context;
  const trip = await openTrip({newContext:async opts=>(context=await browser.newContext(opts))}, origin, row.trip, 'train');
  assert.deepEqual(trip.goal,row.goal);
  const [page] = context.pages();
  return {...trip, expired:()=>page.evaluate(()=>WOB_DONE_GLOBAL && WOB_REWARD_REASON === 'timed out')};
}

async function act(trip, name, instruction) {
  if (await trip.score() !== null) return {status:await trip.expired()?'episodeTimeout':'alreadyTerminal'};
  const before = await trip.observe();
  try { await trip.act(name, instruction); }
  catch (error) {
    if (error.name !== 'TimeoutError') throw error;
    return {status:await trip.expired()?'episodeTimeout':'actionTimeout',before};
  }
  const reward = await trip.score();
  if (await trip.expired()) return {status:'episodeTimeout', before};
  if (name === 'submit') {
    assert.notEqual(reward,null);
    return {status:'ok', before, after:null, reward};
  }
  if (reward !== null) return {status:'unexpectedTerminal',before,reward};
  return {status:'ok',before,after:await trip.observe()};
}

async function branch(browser, origin, row, j, i) {
  const trip = await open(browser, origin, row);
  const result = {j,i,restore:null,entryEqual:false,steps:[]};
  try {
    for (const segment of row.segments.slice(0,j)) {
      for (const step of segment.steps) {
        const executed = await act(trip, step.action);
        if (executed.status !== 'ok') { result.restore=executed.status; return result; }
        if (!same(executed.before,step.observation) || !same(executed.after,step.after)) {
          result.restore='diverged'; return result;
        }
      }
    }
    const entry=await trip.observe();
    if (!same(entry,row.segments[j].entry)) { result.restore='diverged'; return result; }
    result.restore='ok';
    result.entryEqual=same(entry,row.segments[i].entry);
    for (const step of row.segments[i].steps) {
      const executed=await act(trip,step.action);
      const effect=classify(step,executed,row.rawReward);
      result.steps.push({name:step.action,...executed,effect});
      if (executed.status !== 'ok') break;
    }
    return result;
  } finally { await trip.close(); }
}

function waves(segments, branches, strict) {
  const n=segments.length;
  if (!n) return null;
  const byKey=new Map(branches.map(b=>[b.j+'/'+b.i,b]));
  const best=Array(n+1).fill(null);
  best[0]=[];
  let maximumWidth=0;
  for (let j=0;j<n;j++) {
    for (let i=j;i<n;i++) {
      const b=byKey.get(j+'/'+i);
      if (!b || b.restore!=='ok' || (strict && !b.entryEqual) || b.steps.length!==segments[i].steps.length ||
        !b.steps.every(s=>s.effect.equal)) break;
      maximumWidth=Math.max(maximumWidth,i-j+1);
      if (best[j] && (!best[i+1] || best[j].length+1<best[i+1].length)) best[i+1]=[...best[j],i-j+1];
    }
  }
  return best[n] && {waves:best[n].length,widths:best[n],maximumWidth};
}

async function writeField(trip, field, target) {
  const before = await trip.observe();
  if (before[field] === target) return 'ok';
  const macro = {oneWay:target?'oneWay':'roundTrip',first:target?'first':'coach',
    from:'from',to:'to',departure:'departure',returning:'returning'};
  if (field === 'passengers') {
    const step = before.passengers < target ? 1 : -1;
    for (let current=before.passengers; current!==target; current+=step) {
      const result=await act(trip,step===1?'morePassengers':'fewerPassengers');
      if (result.status!=='ok') return result.status;
      if (result.after.passengers!==current+step) return 'unmaterializable';
    }
  } else {
    if (target==='') return 'unmaterializable';
    const goalKey={from:'Departure City',to:'Destination City',departure:'Departure Day',returning:'Returning Day'};
    const instruction=goalKey[field] ? {...trip.goal,[goalKey[field]]:target} : trip.goal;
    const result=await act(trip,macro[field],instruction);
    if (result.status!=='ok') return result.status;
  }
  return (await trip.observe())[field]===target ? 'ok':'unmaterializable';
}

function comparison(row, state, submit, reward, endStatus) {
  const last=row.segments.at(-1)?.steps.at(-1);
  const expected=last?.action==='submit' ? last.observation : last?.after;
  const originallySubmitted=row.end==='submitted';
  const stateExact=expected!=null && state!=null && same(expected,state);
  const terminalMatch=submit===originallySubmitted;
  const gradeMatch=reward===row.rawReward;
  return {stateExact,submitted:submit,reward,positive:submit && reward===1,terminalMatch,gradeMatch,
    originalReproduced:stateExact && terminalMatch && gradeMatch && endStatus==='ok',endStatus};
}

async function serial(browser, origin, row) {
  const trip=await open(browser,origin,row);
  try {
    let state=await trip.observe(), submitted=false, reward=null, status='ok', edgeMatch=true;
    for (const orig of row.segments.flatMap(s=>s.steps)) {
      const s=await act(trip,orig.action);
      if (s.status!=='ok') { status=s.status; edgeMatch=false; break; }
      edgeMatch &&= same(s.before,orig.observation) && same(s.after,orig.after);
      submitted=orig.action==='submit';
      state=submitted?s.before:s.after;
      reward=s.reward ?? null;
    }
    return {...comparison(row,state,submitted,reward,status),edgeMatch};
  } finally { await trip.close(); }
}

async function merge(browser, origin, row, selected) {
  const trip=await open(browser,origin,row);
  const counters={patches:0, writes:0, targetAlreadyPresent:0, conflictingOverwrites:0, failedWrites:0,
    materializationDivergences:0, actionTimeouts:0, episodeTimeouts:0, missingActions:0};
  const failures={};
  try {
    let state=await trip.observe(), submitted=false, reward=null, halted=false;
    for (const [i,b] of selected.entries()) {
      for (const [k,original] of row.segments[i].steps.entries()) {
        const s=b.steps[k];
        if (!s || s.status!=='ok' || halted) { counters.missingActions++; continue; }
        if (original.action==='submit') {
          const term=await act(trip,'submit');
          if (term.status==='ok') { state=term.before; submitted=true; reward=term.reward; }
          else { failures[term.status]=(failures[term.status]??0)+1; counters.missingActions++; }
          halted=true;
          continue;
        }
        const patch=changed(s.before,s.after);
        const expected={...state};
        counters.patches++;
        for (const field of fields.filter(k=>Object.hasOwn(patch,k))) {
          const [from,to]=patch[field];
          if (state[field]!==from) {
            if (state[field]===to) counters.targetAlreadyPresent++;
            else counters.conflictingOverwrites++;
          }
          expected[field]=to;
          counters.writes++;
          const status=await writeField(trip,field,to);
          if (status!=='ok') {
            failures[status]=(failures[status]??0)+1;
            counters.failedWrites++;
            if (status==='episodeTimeout' || status==='alreadyTerminal' || status==='unexpectedTerminal') { halted=true; break; }
          }
        }
        if (halted) { state=null; continue; }
        state=await trip.observe();
        if (!same(state,expected)) counters.materializationDivergences++;
      }
    }
    const end=Object.keys(failures).length ? 'nativePatchOrSubmitFailure' : counters.missingActions ? 'missingActions' : 'ok';
    counters.actionTimeouts=failures.actionTimeout??0;
    counters.episodeTimeouts=failures.episodeTimeout??0;
    return {...comparison(row,state,submitted,reward,end),...counters,failures};
  } finally { await trip.close(); }
}

function summarizeBranches(row, selected) {
  const result={segments:row.segments.length,restored:0,entryExact:0,effectExact:0,staleEntrySameEffect:0,actions:{},byAction:{}};
  for (const [i,b] of selected.entries()) {
    if (b.restore==='ok') result.restored++;
    if (b.entryEqual) result.entryExact++;
    const all=b.restore==='ok' && b.steps.length===row.segments[i].steps.length && b.steps.every(s=>s.effect.equal);
    if (all) {result.effectExact++; if(!b.entryEqual) result.staleEntrySameEffect++;}
    for (const [k, original] of row.segments[i].steps.entries()) {
      const s=b.steps[k], status=s?.status ?? (b.restore==='ok'?'missing':'restore-'+b.restore);
      const tags=['planned',status,s?.effect.kind??'unavailable'];
      if (s?.effect.equal) tags.push('effectEqual');
      if (s?.effect.kind==='submit') {
        tags.push('submitObserved');
        if(s.effect.state) tags.push('submitStateExact');
        if(s.effect.grade) tags.push('submitGradeExact');
        if(s.reward===1) tags.push('submitPositive');
      }
      const agg=result.byAction[original.action]??={};
      for (const tag of tags) {
        result.actions[tag]=(result.actions[tag]??0)+1;
        agg[tag]=(agg[tag]??0)+1;
      }
    }
  }
  return result;
}

async function runCase(browser,origin,row) {
  const n=row.segments.length;
  const control=await serial(browser,origin,row);
  const branches=[];
  for (let j=0;j<n;j++) for (let i=j;i<n;i++) branches.push(await branch(browser,origin,row,j,i));
  const byKey=new Map(branches.map(b=>[b.j+'/'+b.i,b]));
  const comparisons={};
  for (const [name,at] of Object.entries(schedules)) {
    const selected=row.segments.map((_,i)=>byKey.get(at(i)+'/'+i));
    comparisons[name]={branch:summarizeBranches(row,selected),merge:await merge(browser,origin,row,selected)};
  }
  return {trip:row.trip,originalEnd:row.end,originalReward:row.rawReward,fragments:n,control,
    strict:waves(row.segments,branches,true),equalEffect:waves(row.segments,branches,false),comparisons,branches};
}

async function frozen() {
  const deps=['design.md','run.cjs','report.cjs','../flight-handoff/browser.cjs','../flight-handoff/stitch.cjs',
    '../flight-handoff/package-lock.json','../../relay/tests/browser_fixture.cjs'];
  const sources={};
  for (const file of deps) sources[file]=sha(await fs.readFile(path.resolve(__dirname,file)));
  const bytes=await fs.readFile(path.resolve(__dirname,dataFile));
  assert.equal(sha(bytes),dataHash);
  const rows=gunzipSync(bytes).toString().trim().split('\n').map(l=>JSON.parse(l)).filter(r=>r.arm==='stitched');
  assert.equal(rows.length,48);
  assert.equal(new Set(rows.map(r=>r.trip)).size,48);
  for (const row of rows) {
    row.segments.sort((a,b)=>a.index-b.index);
    if (row.segments.length) reconstruct(row.segments);
    assert.ok(row.segments.every(s=>s.steps.length<=2));
  }
  const design={sources,dataFile,dataHash,tripIds:rows.map(r=>r.trip),schedules:Object.keys(schedules),concurrency:3};
  return {record:{designHash:sha(JSON.stringify(design)).slice(0,16),design},rows};
}

async function main() {
  const {record,rows}=await frozen();
  const args=process.argv.slice(2);
  if (args.length!==1 || !['--lock','--run'].includes(args[0])) throw new Error('Use --lock or --run');
  if (args[0]==='--lock') { console.log(JSON.stringify(record,null,2)); return; }
  assert.deepEqual(record,JSON.parse(await fs.readFile(path.join(__dirname,'lock.json'))));
  const dir=path.join(__dirname,'.local',record.designHash);
  await fs.mkdir(dir,{recursive:true});
  const browser=await launchChromium();
  const server=benchmarkServer();
  const origin='http://127.0.0.1:'+await listen(server);
  const results=[];
  try {
    for (let i=0;i<rows.length;i+=record.design.concurrency) {
      const batch=await Promise.all(rows.slice(i,i+record.design.concurrency).map(async row=>{
        const file=path.join(dir,row.trip+'.json');
        try { const cached=JSON.parse(await fs.readFile(file)); assert.equal(cached.trip,row.trip); return cached; }
        catch(error) {if(error.code!=='ENOENT') throw error;}
        const result=await runCase(browser,origin,row);
        const temp=file+'.'+process.pid+'.tmp';
        await fs.writeFile(temp,JSON.stringify(result)+'\n');
        await fs.rename(temp,file);
        return result;
      }));
      results.push(...batch);
      console.error('Stale checkpoint replays '+results.length+'/'+rows.length);
    }
  } finally { try { await browser.close(); } finally { await closeServer(server); } }
  await fs.writeFile(path.join(__dirname,'results.json'),JSON.stringify(report(record,results),null,2)+'\n');
}

if (require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={changed,classify,waves,comparison,summarizeBranches,writeField};
