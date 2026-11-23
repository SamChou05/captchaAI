'use strict';

const assert = require('node:assert/strict');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {isDeepStrictEqual:same} = require('node:util');
const {launchChromium} = require('../../flight-handoff/browser.cjs');
const {loadEnvironment,gradeSubmissions} = require('../../form-handoff/environment.cjs');
const {joined,fieldSchema,values} = require('../../form-handoff/study.cjs');

const sha = bytes=>createHash('sha256').update(bytes).digest('hex');
const formDir=path.resolve(__dirname,'../../form-handoff');
const prior='06b452c018a75fcd';

function effect(before,after) {
  assert.equal(before.length,after.length);
  return before.flatMap((v,i)=>v===after[i]?[]:[[i,v,after[i]]]);
}

function compareAction(original,observed,originalSnap,originalGrade) {
  if (!observed || observed.status!=='ok') return {kind:'unavailable',equal:false};
  if (original.action.field==='$submit') {
    const state=same(original.before,observed.before);
    const native=originalSnap.nativeSubmit===observed.snapshot.nativeSubmit;
    const grade=same(originalGrade,observed.grade);
    return {kind:'submit',equal:state&&native&&grade,state,native,grade};
  }
  const a=effect(original.before,original.after), b=effect(observed.before,observed.after);
  const acceptance=original.accepted===observed.accepted;
  let kind='differentChange';
  if(same(a,b)) kind=a.length?'sameChange':'sameNoOp';
  else if(!b.length) kind='lostChange';
  else if(!a.length) kind='unexpectedChange';
  return {kind,acceptance,equal:acceptance&&same(a,b)};
}

async function attempt(form,action) {
  const before=values(await form.observe());
  try {
    if(action.field==='$submit') return {status:'ok',before,snapshot:await form.submit()};
    const accepted=await form.act(action.field,action.value);
    return {status:'ok',before,after:values(await form.observe()),accepted};
  } catch(error) {
    if(error.name!=='TimeoutError') throw error;
    return {status:'actionTimeout',before};
  }
}

async function open(runtime,browser,row) {
  const f=await runtime.open(browser,row.caseId);
  assert.equal(f.document,row.document);
  const blank=await f.observe();
  assert.deepEqual(fieldSchema(blank),row.schema);
  assert.deepEqual(values(blank),row.initial);
  return f;
}

async function branch(runtime,browser,row,i,exact) {
  const f=await open(runtime,browser,row);
  const out={entry:false,restore:'ok',actions:[]};
  try {
    if (exact) {
      for(const seg of row.segments.slice(0,i)){
        for(const s of seg.decisions){
          const a=await attempt(f,s.action);
          if(a.status!=='ok') {out.restore=a.status;return out;}
          if(a.accepted!==s.accepted||!same(a.before,s.before)||!same(a.after,s.after)) {out.restore='diverged';return out;}
        }
      }
    }
    const entry=values(await f.observe());
    out.entry=same(entry,row.segments[i].entry);
    if(exact&&!out.entry) {out.restore='diverged';return out;}
    for(const s of row.segments[i].decisions){
      const a=await attempt(f,s.action);
      out.actions.push(a);
      if(a.status!=='ok') break;
    }
    return out;
  } finally {await f.close();}
}

async function assemble(runtime,browser,row,branches) {
  const f=await open(runtime,browser,row);
  const counts={writes:0,targetAlreadyPresent:0,conflictingOverwrites:0,failedWrites:0,divergedPatches:0,timeouts:0,missing:0};
  let state=row.initial,snapshot=null,submitted=false,prefixExact=true;
  try {
    for(const [i,seg] of row.segments.entries()){
      for(const [k,s] of seg.decisions.entries()){
        const b=branches?.[i].actions[k];
        if(branches&&b?.status!=='ok') {counts.missing++;continue;}
        if(!branches || s.action.field==='$submit'){
          const step=await attempt(f,s.action);
          if(step.status!=='ok') {counts.timeouts++;counts.missing++;prefixExact=false;continue;}
          if(s.action.field==='$submit'){snapshot=step.snapshot;state=step.before;submitted=true;}
          else {state=step.after;}
          if(!branches) prefixExact=prefixExact&&same(step.before,s.before)&&
            (s.action.field==='$submit'?same(snapshot,row.snapshot):s.accepted===step.accepted&&same(step.after,s.after));
          continue;
        }
        const patch=effect(b.before,b.after);
        const expected=[...state];
        for(const [index,from,to] of patch){
          counts.writes++;
          if(state[index]!==from){
            if (state[index]===to) counts.targetAlreadyPresent++;
            else counts.conflictingOverwrites++;
          }
          expected[index]=to;
          if(state[index]===to) continue;
          const wrote=await attempt(f,{field:row.schema[index].name,value:to});
          if(wrote.status!=='ok') counts.timeouts++;
          if(wrote.status!=='ok'||!wrote.accepted) counts.failedWrites++;
        }
        state=values(await f.observe());
        if(!same(state,expected)) counts.divergedPatches++;
      }
    }
    if(!snapshot) snapshot=await f.submit();
    return {snapshot,submitted,stateExact:same(state,row.final),prefixExact:branches?null:prefixExact,counts};
  } finally {await f.close();}
}

function add(map,name,amount=1) {map[name]=(map[name]??0)+amount;}
function summarize(row,branches,originalGrade) {
  const branchCounts={segments:branches.length,entryExact:0,allEffectsExact:0,staleEntrySameEffect:0};
  const actions={}, controls={}, kinds={}, restore={};
  for(const [i,b] of branches.entries()){
    add(restore,b.restore);
    if(b.entry) branchCounts.entryExact++;
    let equal=b.restore==='ok';
    for(const [k,s] of row.segments[i].decisions.entries()){
      const a=b.actions[k], c=compareAction(s,a,row.snapshot,originalGrade);
      const key=s.action.field;
      const type=key==='$submit'?'submit':row.schema.find(f=>f.name===key)?.type??'unknown';
      const tags=['planned',a?.status??'missing',c.kind];
      if(c.equal) tags.push('effectEqual');
      equal=equal&&c.equal;
      if(key==='$submit' && c.kind==='submit'){
        if(c.state) tags.push('submitStateExact');
        if(c.native) tags.push('submitNativeAcceptMatch');
        if(c.grade) tags.push('submitGradeExact');
        if(a.snapshot.nativeSubmit) tags.push('localNativeValid');
        if(a.snapshot.nativeSubmit&&a.grade.exact) tags.push('localFullSuccess');
      } else if(a?.status==='ok'&&key!=='$submit'){
        tags.push(a.accepted?'accepted':'rejected',c.acceptance?'acceptanceMatch':'acceptanceMismatch');
      }
      for(const tag of tags){add(actions,tag);add(controls[key]??={},tag);add(kinds[type]??={},tag);}
    }
    if(equal){branchCounts.allEffectsExact++;if(!b.entry)branchCounts.staleEntrySameEffect++;}
  }
  return {branchCounts,actions,controls,kinds,restore};
}

function final(raw,grade,original,originalGrade) {
  const explicit=original.end==='explicit-submit';
  return {stateExact:raw.stateExact,submitted:raw.submitted,nativeValidSnapshot:raw.snapshot.nativeSubmit,
    nativeValidSubmit:raw.submitted&&raw.snapshot.nativeSubmit,exactFields:grade.exactFields,fields:grade.fields,
    fullSuccess:raw.submitted&&raw.snapshot.nativeSubmit&&grade.exact,gradeMatch:same(grade,originalGrade),
    terminalMatch:raw.submitted===explicit,fieldMaskMatch:same(Object.values(grade.fieldScores).map(v=>v.exact),
      Object.values(originalGrade.fieldScores).map(v=>v.exact)),prefixExact:raw.prefixExact,operationCounts:raw.counts};
}

async function runCase(runtime,browser,row){
  const control=await assemble(runtime,browser,row,null);
  const branches={exact:[],initial:[]};
  for(let i=0;i<row.segments.length;i++){
    const exact=await branch(runtime,browser,row,i,true);
    branches.exact.push(exact);
    // At segment zero both rules specify exactly the same physical checkpoint.
    branches.initial.push(i===0?exact:await branch(runtime,browser,row,i,false));
  }
  const exact=await assemble(runtime,browser,row,branches.exact);
  const initial=await assemble(runtime,browser,row,branches.initial);
  const slots=[{snapshot:row.snapshot},control,exact,initial];
  for(const b of Object.values(branches).flat()) for(const a of b.actions) if(a.snapshot && !slots.includes(a)) slots.push(a);
  const grades=await gradeSubmissions(slots.map(s=>({caseId:row.caseId,predictions:s.snapshot.predictions})));
  slots.forEach((s,i)=>{s.grade=grades[i];});
  const original=grades[0];
  return {caseId:row.caseId,originalEnd:row.end,originalExactFields:original.exactFields,
    originalFullSuccess:row.end==='explicit-submit'&&row.snapshot.nativeSubmit&&original.exact,
    serial:final(control,control.grade,row,original),exact:final(exact,exact.grade,row,original),
    initial:final(initial,initial.grade,row,original),branches:{
      exact:summarize(row,branches.exact,original),initial:summarize(row,branches.initial,original)}};
}

function sumMaps(maps) {
  const out={};
  for(const m of maps) for(const [k,v] of Object.entries(m)) add(out,k,Number(v));
  return out;
}
function summarizeAll(rows,designHash) {
  const rollup={};
  for(const key of ['serial','exact','initial']){
    const results=rows.map(r=>r[key]);
    const numeric=results.map(({operationCounts,...rest})=>rest);
    rollup[key]={...sumMaps(numeric),operationCounts:sumMaps(results.map(r=>r.operationCounts))};
    if(key!=='serial'){
      delete rollup[key].prefixExact;
      const bs=rows.map(r=>r.branches[key]);
      rollup[key].branch={};
      for(const k of ['branchCounts','actions','restore']) rollup[key].branch[k]=sumMaps(bs.map(b=>b[k]));
      for(const k of ['controls','kinds']){
        const names=[...new Set(bs.flatMap(b=>Object.keys(b[k])))];
        rollup[key].branch[k]=Object.fromEntries(names.map(n=>[n,sumMaps(bs.map(b=>b[k][n]??{}))]));
      }
    }
  }
  return {designHash,cases:rows.length,originalEnd:sumMaps(rows.map(r=>({[r.originalEnd]:1}))),
    originalExactFields:rows.reduce((s,r)=>s+r.originalExactFields,0),
    originalFullSuccess:rows.filter(r=>r.originalFullSuccess).length,rollup,
    perCase:rows.map(({branches,...r})=>({...r,segments:branches.exact.branchCounts.segments,
      entryFromBlank:branches.initial.branchCounts.entryExact,sameEffectFromBlank:branches.initial.branchCounts.allEffectsExact}))};
}

async function freeze(){
  const publicDesign=JSON.parse(await fs.readFile(path.join(formDir,'results/qwen-pruned/design.json')));
  assert.equal(sha(JSON.stringify(publicDesign)).slice(0,16),'54f34227fb682f1b');
  assert.equal(publicDesign.originalHash,prior);
  const sources={};
  for(const f of ['design.md','run.cjs','../../form-handoff/environment.cjs','../../form-handoff/grade.py',
    '../../form-handoff/study.cjs','../../flight-handoff/browser.cjs','../../flight-handoff/package-lock.json'])
    sources[f]=sha(await fs.readFile(path.resolve(__dirname,f)));
  const caseIds=publicDesign.split.train;
  const rows=[];
  for(const id of caseIds){
    const bytes=await fs.readFile(path.join(formDir,'.local/studies/main-'+prior,'collect-relay',id+'.json'));
    assert.equal(sha(bytes),publicDesign.traceHashes.relay[id]);
    const row=JSON.parse(bytes);
    assert.equal(row.caseId,id);
    joined(row);
    row.segments.sort((a,b)=>a.index-b.index);
    rows.push(row);
  }
  const design={sources,caseIds,traceHashes:publicDesign.traceHashes.relay,originalStudy:prior,
    revision:publicDesign.revision,concurrency:3};
  return {record:{designHash:sha(JSON.stringify(design)).slice(0,16),design},rows};
}

async function main(){
  const {record,rows}=await freeze();
  const args=process.argv.slice(2);
  if(args.length!==1||!['--lock','--run'].includes(args[0])) throw new Error('Use --lock or --run');
  if(args[0]==='--lock'){console.log(JSON.stringify(record,null,2));return;}
  assert.deepEqual(record,JSON.parse(await fs.readFile(path.join(__dirname,'lock.json'))));
  const cache=path.join(__dirname,'.local',record.designHash);
  await fs.mkdir(cache,{recursive:true});
  const browser=await launchChromium();
  const runtime=await loadEnvironment();
  const done=[];
  try{
    for(let i=0;i<rows.length;i+=record.design.concurrency){
      const batch=await Promise.all(rows.slice(i,i+record.design.concurrency).map(async row=>{
        const filename=path.join(cache,row.caseId+'.json');
        try{const r=JSON.parse(await fs.readFile(filename));assert.equal(r.caseId,row.caseId);return r;}
        catch(error){if(error.code!=='ENOENT') throw error;}
        const result=await runCase(runtime,browser,row);
        const temp=filename+'.'+process.pid+'.tmp';await fs.writeFile(temp,JSON.stringify(result)+'\n');await fs.rename(temp,filename);
        return result;
      }));
      done.push(...batch);console.error('Rental stale checkpoints '+done.length+'/'+rows.length);
    }
  }finally{await browser.close();}
  await fs.writeFile(path.join(__dirname,'results.json'),JSON.stringify(summarizeAll(done,record.designHash),null,2)+'\n');
}

if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={effect,compareAction,summarizeAll};
