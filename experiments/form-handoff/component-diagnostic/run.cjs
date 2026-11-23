'use strict';

const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const {gunzipSync} = require('node:zlib');

const {collect, joined, save, score} = require('../study.cjs');
const {loadFollowupEnvironment, gradeFollowupSubmissions} = require('../followup-environment.cjs');
const {getFollowupCases, getFollowupReferences} = require('../followup-cases.cjs');
const {displayTarget} = require('../expert-control/control.cjs');
const {launchChromium} = require('../../flight-handoff/browser.cjs');

const formRoot = path.resolve(__dirname, '..');
const local = path.join(formRoot, '.local');
const groups = {
  expert: {folder:'expert-control', hash:'d95f088c9d1b0ee0'},
  assigned: {folder:'assigned-fields', hash:'3efb562e6fb5fdf7'}
};
const ids = Array.from({length:24}, (_,i) => 1001+i);
const seeds = [7,17,27];
const sha = x => createHash('sha256').update(x).digest('hex');
const read = async f => JSON.parse(await fs.readFile(f));
const fileHash = async f => sha(await fs.readFile(f));
const pathsFor = group => {
  assert.ok(Object.hasOwn(groups, group), 'Expected expert or assigned');
  const {folder,hash} = groups[group];
  return {folder:path.join(formRoot,folder), data:path.join(local,folder,hash), expectedHash:hash};
};

function cachedFieldValues(row) {
  const byField = new Map();
  for (const {action,before} of joined(row)) {
    if (action.field === '$submit') continue;
    const i = row.schema.findIndex(f => f.name === action.field);
    assert.ok(i >= 0);
    // The entire original value prompt depends on this exact schema member
    // and goal. The Python worker independently verifies template/text/token IDs.
    const cached = {goal:row.document, field:{...row.schema[i],value:before[i]}, value:action.value};
    if (!byField.has(action.field)) byField.set(action.field,cached);
    else if (byField.get(action.field)?.value !== action.value) byField.set(action.field,null);
  }
  return byField;
}

function domControl(example) {
  const {history,observation:{fields}} = example;
  assert.ok(history.length <= fields.length);
  for (const [i,a] of history.entries()) assert.equal(a.field,fields[i].name,'DOM order changed');
  return fields[history.length] ?? null;
}

function correctAction(field,reference) {
  const translated = displayTarget(field,reference);
  return {field:field.name, value:translated ?? String(reference[field.label])};
}

function makePolicy(kind,adapter,dependencies) {
  const {rpc, caseByDocument, references, cachedById, record} = dependencies;
  const stop = () => ({field:'$submit',value:''});
  return {async request({op,adapter:requested,examples,temperature,seed}) {
    assert.equal(op,'infer');
    assert.equal(requested,adapter);
    assert.equal(temperature,0);
    assert.equal(seed,413);
    assert.ok(examples.length > 0 && examples.length <= 4);
    const cases = examples.map(e => {
      assert.ok(caseByDocument.has(e.goal),'Unknown applicant narrative');
      assert.equal(e.observation.fields.length,19);
      return caseByDocument.get(e.goal);
    });
    if (kind === 'learnedOracle') {
      // Only this payload reaches the learned chooser. No reference table.
      const {fields} = await rpc.request({op:'choose',adapter,examples});
      assert.equal(fields.length,examples.length);
      const actions = fields.map((name,i) => {
        if (name === '$submit') return stop();
        const field = examples[i].observation.fields.find(f => f.name === name);
        assert.ok(field,'Chooser picked an unavailable field');
        return correctAction(field,references.get(cases[i]));
      });
      return {actions};
    }
    const requestedFields = examples.map(domControl);
    if (kind === 'ceiling') {
      return {actions:requestedFields.map((field,i) => field ? correctAction(field,references.get(cases[i])) : stop())};
    }
    assert.equal(kind,'domLearned');
    const actions = requestedFields.map(stop);
    const pending = [];
    for (const [i,field] of requestedFields.entries()) {
      if (!field) continue;
      const cached = cachedById.get(cases[i]).get(field.name);
      const item = {goal:examples[i].goal,field};
      if (cached) item.cached = cached;
      pending.push({i,item});
    }
    if (pending.length) {
      const {values} = await rpc.request({op:'value',adapter,items:pending.map(p=>p.item)});
      assert.equal(values.length,pending.length);
      for (const [j,{i,item}] of pending.entries()) {
        const v = values[j];
        assert.equal(v.source,item.cached ? 'cache' : 'generated');
        assert.match(v.promptSha256,/^[a-f0-9]{64}$/);
        assert.equal(typeof v.value,'string');
        if (item.cached) assert.equal(v.value,item.cached.value);
        actions[i] = {field:item.field.name,value:v.value};
        await record(cases[i], item.field.name, {source:v.source,promptSha256:v.promptSha256,valueSha256:sha(v.value)});
      }
    }
    return {actions};
  }};
}

function workerFor(adapters) {
  const python = process.env.FORM_MODEL_PYTHON || path.join(formRoot,'../flight-handoff/.local/lm-venv/bin/python');
  const child = spawn(python,['-u',path.join(__dirname,'worker.py'),'--adapters',adapters],{stdio:['pipe','pipe','inherit']});
  let failed;
  child.on('error',err => {failed=err;});
  child.stdin.on('error',err => {failed=err;});
  const end = new Promise(resolve => child.once('close',resolve));
  const lines = readline.createInterface({input:child.stdout})[Symbol.asyncIterator]();
  return {
    async request(message) {
      if (failed) throw failed;
      child.stdin.write(JSON.stringify(message)+'\n');
      const line = await lines.next();
      if (line.done) throw failed || new Error('Component worker exited');
      const reply = JSON.parse(line.value);
      assert.ok(reply.ok,reply.error);
      return reply;
    },
    async close() {child.stdin.end();await end;}
  };
}

async function manifest(group) {
  const g = pathsFor(group);
  const study = await read(path.join(g.folder,'design.json'));
  assert.equal(study.designHash,g.expectedHash);
  assert.equal(sha(JSON.stringify(study.design)).slice(0,16),g.expectedHash);
  assert.deepEqual(study.design.cohort.map(c=>c.caseId),ids);
  assert.deepEqual(study.design.seeds,seeds);
  assert.equal(study.design.maxProposals,30);
  const expertDesign = await read(path.join(formRoot,'expert-control/design.json'));
  assert.deepEqual(study.design.cohort,expertDesign.design.cohort);
  assert.deepEqual(study.design.student,expertDesign.design.student);
  for (const [file,expected] of Object.entries(study.design.sources)) {
    assert.equal(await fileHash(path.join(formRoot,file)),expected,file);
  }
  const core = {};
  for (const f of ['design.md','run.cjs','worker.py','report.cjs']) core[f]=await fileHash(path.join(__dirname,f));
  core['assigned-fields/worker.py']=await fileHash(path.join(formRoot,'assigned-fields/worker.py'));
  const modelFiles = {};
  const modelDir = path.join(formRoot,'../flight-handoff/.local/language-models',study.design.student.revision);
  for (const f of (await fs.readdir(modelDir)).sort()) {
    if (f.endsWith('.json') || f.endsWith('.safetensors') || f==='merges.txt') modelFiles[f]=await fileHash(path.join(modelDir,f));
  }
  assert.ok(modelFiles['model.safetensors'] && modelFiles['tokenizer.json']);
  const release = path.join(g.folder,'results');
  const publicSummary = await read(path.join(release,'summary.json'));
  const localSummary = await read(path.join(g.data,'summary.json'));
  assert.equal(publicSummary.designHash,g.expectedHash);
  assert.equal(localSummary.designHash,g.expectedHash);
  assert.deepEqual(localSummary.student,study.design.student);
  const publicHashes = {};
  for (const f of ['design.json','results/summary.json','results/scores.jsonl.gz']) publicHashes[f]=await fileHash(path.join(g.folder,f));
  const original = {};
  for (const seed of seeds) {
    const name = group+'-'+seed;
    const fit = publicSummary.fits[name];
    assert.deepEqual(localSummary.fits[name],fit);
    assert.equal(fit.seed,seed);
    assert.equal(fit.updates,438);
    assert.equal(fit.model_revision,study.design.student.revision);
    const files = {};
    for (const f of ['adapters.safetensors','adapter_config.json','training.json']) files[f]=await fileHash(path.join(g.data,'adapters',name,f));
    assert.equal(files['adapters.safetensors'],fit.weightsSha256);
    const traces = {};
    for (const id of ids) traces[id]=await fileHash(path.join(g.data,'eval-'+name,id+'.json'));
    original[name]={files,traces,scoreSha256:await fileHash(path.join(g.data,'scores-'+name+'.json'))};
  }
  const design = {group,sourceStudy:g.expectedHash,cohort:study.design.cohort,seeds,student:study.design.student,core,
    sourceHashes:study.design.sources,modelFiles,publicHashes,original};
  return {hash:sha(JSON.stringify(design)).slice(0,16),design};
}

function addAttempts(scores,rows) {
  return scores.map((r,i)=>{
    assert.equal(r.caseId,rows[i].caseId);
    const labels = new Map(rows[i].schema.map(f=>[f.name,f.label]));
    return {...r,attemptedFieldLabels:[...new Set(joined(rows[i]).filter(s=>s.action.field!=='$submit').map(s=>labels.get(s.action.field)))]};
  });
}

async function baseline(group,lock) {
  const g = pathsFor(group);
  const packed = gunzipSync(await fs.readFile(path.join(g.folder,'results/scores.jsonl.gz'))).toString().trim().split('\n').map(JSON.parse);
  const result = {};
  for (const seed of seeds) {
    const name=group+'-'+seed;
    const stored=await read(path.join(g.data,'scores-'+name+'.json'));
    assert.deepEqual(stored.map(r=>r.caseId),ids);
    const publicRows=packed.filter(r=>r.policy===name).sort((a,b)=>a.caseId-b.caseId);
    assert.deepEqual(publicRows.map(r=>r.caseId),ids);
    const docs=new Map(lock.design.cohort.map(c=>[c.caseId,c.documentHash]));
    const rows=await Promise.all(ids.map(id=>read(path.join(g.data,'eval-'+name,id+'.json'))));
    const regraded=await score(rows,gradeFollowupSubmissions);
    for (const [i,r] of rows.entries()) {
      assert.equal(r.caseId,ids[i]);
      assert.equal(sha(r.document),docs.get(r.caseId));
      assert.equal(r.segments.length,1);
      const s=regraded[i], p=publicRows[i];
      const {template,...storedScore}=stored[i];
      assert.deepEqual(s,storedScore,'Archived free/free replay or grade mismatch');
      for (const k of ['caseId','modelSubmitted','fullSuccess','fieldProposals','changedEdits','rejected','exactFields']) assert.equal(s[k],p[k],k);
      assert.equal(Boolean(s.modelSubmitted && s.nativeSubmitted),p.nativeValidSubmit);
      assert.deepEqual(Object.fromEntries(Object.entries(s.fieldScores).map(([name,v])=>[name,Number(v.exact)])),p.correctByField);
      assert.equal(template,p.template);
    }
    result[name]={scores:addAttempts(regraded,rows),cachedById:new Map(rows.map(r=>[r.caseId,cachedFieldValues(r)]))};
  }
  return result;
}

async function main() {
  const [command,group,...extra]=process.argv.slice(2);
  assert.ok(['--lock','--check','--run'].includes(command) && !extra.length,'Use --lock|--check|--run expert|assigned');
  const lock=await manifest(group);
  if (command==='--lock') {process.stdout.write(JSON.stringify(lock,null,2)+'\n');return;}
  const expected=await read(path.join(__dirname,'lock-'+group+'.json'));
  assert.deepEqual(expected,lock,'Source, data, model or released score bytes changed');
  const prior=await baseline(group,lock);
  const cacheInfo={};
  for (const [name,{cachedById}] of Object.entries(prior)) {
    const available=[...cachedById.values()].flatMap(m=>[...m.values()]).filter(Boolean).length;
    cacheInfo[name]={available,needsGeneration:19*ids.length-available};
  }
  if (command==='--check') {console.log(JSON.stringify({hash:lock.hash,cacheInfo},null,2));return;}
  const docs=getFollowupCases().filter(c=>ids.includes(c.id));
  const references=getFollowupReferences();
  const caseByDocument=new Map(docs.map(c=>[c.document,c.id]));
  assert.equal(caseByDocument.size,ids.length);
  for (const c of lock.design.cohort) {
    assert.equal(sha(docs.find(d=>d.id===c.caseId).document),c.documentHash);
    assert.equal(sha(JSON.stringify(references.get(c.caseId))),c.referenceHash);
  }
  const directory=path.join(local,'component-diagnostic',lock.hash);
  const common=path.join(local,'component-diagnostic','ceiling-'+sha(JSON.stringify([lock.design.cohort,lock.design.core,lock.design.sourceHashes['study.cjs'],lock.design.sourceHashes['environment.cjs'],lock.design.sourceHashes['followup-environment.cjs'],lock.design.sourceHashes['expert-control/control.cjs']])).slice(0,16));
  const runtime=await loadFollowupEnvironment();
  const browser=await launchChromium();
  let rpc;
  try {
    async function runOne(kind,adapter,root,dependencies) {
      const worker=makePolicy(kind,adapter,{caseByDocument,...dependencies});
      const rows=await collect({directory:root,phase:kind+'-'+adapter,ids,runtime,browser,worker,adapter});
      if (kind!=='learnedOracle') for (const r of rows) {
        assert.equal(r.end,'explicit-submit');
        assert.deepEqual(joined(r).map(s=>s.action.field),[...r.schema.map(f=>f.name),'$submit']);
      }
      for (const [i,r] of rows.entries()) {
        assert.equal(r.caseId,ids[i]);assert.equal(sha(r.document),lock.design.cohort[i].documentHash);
        assert.equal(r.segments.length,1);assert.ok(r.fieldProposals<=30);
      }
      const scored=addAttempts(await score(rows,gradeFollowupSubmissions),rows);
      const unrepresentable={};
      if (kind!=='domLearned') for (const r of rows) {
        unrepresentable[r.caseId]=r.schema.filter(f=>displayTarget(f,references.get(r.caseId))===null).map(f=>f.label);
      }
      return {rows,scored,unrepresentable};
    }
    const ceiling=await runOne('ceiling','fixed',common,{references});
    rpc=workerFor(path.join(pathsFor(group).data,'adapters'));
    const ping=await rpc.request({op:'ping'});
    for (const k of ['model','revision','max_value_tokens']) assert.equal(ping[k],lock.design.student[k]);
    const byAdapter={},receipts={};
    for (const seed of seeds) {
      const name=group+'-'+seed;
      const receiptPath=(id,field)=>path.join(directory,'receipts-'+name,String(id),sha(field)+'.json');
      const fixed=await runOne('domLearned',name,directory,{rpc,cachedById:prior[name].cachedById,
        record:(id,field,r)=>save(receiptPath(id,field),r)});
      const counts={cache:0,generated:0};
      for (const r of fixed.rows) for (const {action} of joined(r)) {
        if (action.field==='$submit') continue;
        const v=await read(receiptPath(r.caseId,action.field));
        assert.equal(v.valueSha256,sha(action.value));
        assert.match(v.promptSha256,/^[a-f0-9]{64}$/);
        assert.equal(v.source,prior[name].cachedById.get(r.caseId).get(action.field)?'cache':'generated');
        counts[v.source]++;
      }
      assert.equal(counts.cache,cacheInfo[name].available);
      assert.equal(counts.generated,cacheInfo[name].needsGeneration);
      const adaptive=await runOne('learnedOracle',name,directory,{rpc,references});
      receipts[name]=counts;
      byAdapter[name]={freeFree:prior[name].scores,domLearned:fixed.scored,learnedOracle:adaptive.scored};
    }
    const {compile}=require('./report.cjs');
    const report=compile({group,manifestHash:lock.hash,byAdapter,ceiling:ceiling.scored});
    report.valueSources=receipts;
    report.unrepresentableByCase=ceiling.unrepresentable;
    await fs.mkdir(path.join(__dirname,'results'),{recursive:true});
    const dest=path.join(__dirname,'results',group+'.json');
    const temp=dest+'.'+process.pid+'.tmp';
    await fs.writeFile(temp,JSON.stringify(report,null,2)+'\n');await fs.rename(temp,dest);
    console.log(JSON.stringify({group,hash:lock.hash,result:dest,valueSources:receipts},null,2));
  } finally {if (rpc) await rpc.close();await browser.close();}
}

if (require.main===module) main().catch(err=>{console.error(err);process.exitCode=1;});

module.exports={cachedFieldValues,domControl,correctAction,makePolicy,addAttempts};
