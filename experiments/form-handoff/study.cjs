'use strict';

const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const readline = require('node:readline');
const {isDeepStrictEqual} = require('node:util');
const {launchChromium} = require('../flight-handoff/browser.cjs');
const {loadEnvironment, gradeSubmissions, revision} = require('./environment.cjs');

const batch = 4;
const maxProposals = 30;
const proposalsPerSession = 2;
const fitConfig = {epochs: 3, batch_size: 4};
const sha = value => createHash('sha256').update(value).digest('hex');

function splitCases(ids, development) {
  assert.deepEqual([...ids].sort((a,b) => a-b), Array.from({length:50}, (_,i) => i+1));
  if (development) return {train:[1,2], test:[3,4], seeds:[7]};
  const shuffled = ids.filter(id => id > 4).map(id => [sha('formfactory-rental-v1/' + id), id]).sort();
  return {train:shuffled.slice(0,23).map(pair => pair[1]), test:shuffled.slice(23).map(pair => pair[1]), seeds:[7,17,27]};
}

async function cached(file) {
  try { return JSON.parse(await fs.readFile(file, 'utf8')); }
  catch (error) { if (error.code === 'ENOENT') return null; throw error; }
}

async function save(file, value) {
  await fs.mkdir(path.dirname(file), {recursive:true});
  const temp = file + '.' + process.pid + '.tmp';
  await fs.writeFile(temp, JSON.stringify(value) + '\n');
  await fs.rename(temp,file);
}

function workerFor(role, directory) {
  const python = process.env.FORM_MODEL_PYTHON || path.join(__dirname, '../flight-handoff/.local/lm-venv/bin/python');
  const child = spawn(python, ['-u','model.py','--role',role,'--adapters',path.join(directory,'adapters')], {
    cwd:__dirname, stdio:['pipe','pipe','inherit']
  });
  let failure;
  child.on('error', error => { failure=error; });
  child.stdin.on('error', error => { failure=error; });
  const ended = new Promise(resolve => child.once('close',resolve));
  const lines = readline.createInterface({input:child.stdout})[Symbol.asyncIterator]();
  return {
    async request(message) {
      if (failure) throw failure;
      child.stdin.write(JSON.stringify(message)+'\n');
      const line = await lines.next();
      if (line.done) throw failure || new Error('Model worker exited before responding');
      const reply = JSON.parse(line.value);
      if (!reply.ok) throw new Error('Model worker: '+reply.error);
      return reply;
    },
    async close() { child.stdin.end(); await ended; }
  };
}

// Strip only static schema repetition on disk; every state is read from the
// original DOM. Empty selections remain blank even when the UI shows a placeholder.
function fieldSchema(fields) {
  return fields.map(({id,label,type,options}) => ({name:id,label,type,
    options:options.filter(option => option.value !== '').map(option => option.label)}));
}
function values(fields) {
  return fields.map(f => f.value && f.options.length
    ? (f.options.find(o => o.value === f.value)?.label ?? f.value) : f.value);
}
function observed(schema, state) {
  return {fields:schema.map((field,i) => ({...field,value:state[i]}))};
}

function joined(row) {
  const segments = [...row.segments].sort((a,b) => a.index-b.index);
  assert.ok(segments.length);
  let at = row.initial;
  const all = [];
  for (const [index,s] of segments.entries()) {
    assert.equal(s.caseId,row.caseId);
    assert.equal(s.index,index);
    assert.ok(s.decisions.length > 0,'Empty submitted session');
    assert.deepEqual(s.entry,at,'Checkpoint entry mismatch');
    for (const step of s.decisions) {
      assert.deepEqual(step.before,at,'Broken sequence');
      if (!step.accepted || step.action.field === '$submit') assert.deepEqual(step.after,at);
      if (all.at(-1)?.action.field === '$submit') throw new Error('Action after submit');
      all.push(step);
      at = step.after;
    }
    assert.deepEqual(s.exit,at,'Checkpoint exit mismatch');
  }
  assert.deepEqual(at,row.final);
  return all;
}

async function restore(runtime, browser, row, prior) {
  const form = await runtime.open(browser,row.caseId);
  try {
    assert.equal(form.document,row.document);
    const fields = await form.observe();
    assert.deepEqual(fieldSchema(fields),row.schema);
    assert.deepEqual(values(fields),row.initial);
    for (const step of prior) {
      if (step.accepted && step.action.field !== '$submit') {
        assert.ok(await form.act(step.action.field,step.action.value),'Native edit failed on restore');
      }
    }
    assert.deepEqual(values(await form.observe()),prior.at(-1)?.after ?? row.initial,'Native DOM restoration diverged');
    return form;
  } catch (error) { await form.close(); throw error; }
}

function allSteps(row) { return row.segments.flatMap(s => s.decisions); }

async function rollout(runtime, browser, worker, adapter, ids, relay) {
  const rows = [];
  try {
    for (const caseId of ids) {
      const form = await runtime.open(browser,caseId);
      const fields = await form.observe();
      const initial = values(fields);
      rows.push({caseId,form,document:form.document,schema:fieldSchema(fields),initial,final:initial,
        segments:[{caseId,index:0,entry:initial,exit:initial,decisions:[]}], fieldProposals:0, end:null});
    }
    while (rows.some(row => !row.end)) {
      const active = rows.filter(row => !row.end);
      const examples = await Promise.all(active.map(async row => {
        let session = row.segments.at(-1);
        if (relay && session.decisions.length === proposalsPerSession) {
          // A genuinely fresh browser context is rehydrated from accepted UI
          // edits; the new model prompt only gets this session's decisions.
          const restored = await restore(runtime,browser,row,allSteps(row));
          await row.form.close();
          row.form = restored;
          session = {caseId:row.caseId,index:row.segments.length,entry:row.final,exit:row.final,decisions:[]};
          row.segments.push(session);
        }
        return {goal:row.document,observation:observed(row.schema,row.final),
          history:session.decisions.map(step => step.action)};
      }));
      const start=performance.now();
      const result = await worker.request({op:'infer',adapter,temperature:0,seed:413,examples});
      assert.equal(result.actions.length, active.length);
      const inferenceMs = (performance.now()-start)/active.length;
      await Promise.all(active.map(async (row,i) => {
        const action=result.actions[i];
        assert.ok(action && typeof action.field === 'string' && typeof action.value === 'string', 'Malformed model action');
        const before=row.final;
        const session=row.segments.at(-1);
        let after=before, accepted=false;
        if (action.field === '$submit') {
          row.end='explicit-submit';
          accepted=true;
        } else {
          row.fieldProposals++;
          accepted=await row.form.act(action.field,action.value);
          after=values(await row.form.observe());
          if (row.fieldProposals === maxProposals) row.end='field-budget';
        }
        session.decisions.push({action,before,after,accepted,inferenceMs});
        session.exit=after;
        row.final=after;
        if (row.end) row.snapshot=await row.form.submit();
      }));
    }
    return rows.map(({form,...row}) => {
      row.segments.reverse(); // Simulate out-of-order independent session uploads.
      joined(row);
      return row;
    });
  } finally { await Promise.all(rows.map(row => row.form.close())); }
}

async function collect({directory,phase,ids,runtime,browser,worker,adapter,relay=false}) {
  const byId = new Map();
  const missing=[];
  for (const id of ids) {
    const item = await cached(path.join(directory,phase,id+'.json'));
    if (item) { assert.equal(item.caseId,id); joined(item); byId.set(id,item); }
    else missing.push(id);
  }
  for (let i=0; i<missing.length; i+=batch) {
    const rows=await rollout(runtime,browser,worker,adapter,missing.slice(i,i+batch),relay);
    for (const row of rows) {
      byId.set(row.caseId,row);
      await save(path.join(directory,phase,row.caseId+'.json'),row);
    }
    console.error(phase+' '+byId.size+'/'+ids.length+' saved');
  }
  return ids.map(id => byId.get(id));
}

async function replay(runtime,browser,rows) {
  for (let i=0; i<rows.length; i+=batch) {
    await Promise.all(rows.slice(i,i+batch).map(async row => {
      const form=await restore(runtime,browser,row,joined(row));
      try {
        assert.deepEqual(await form.submit(),row.snapshot,'Fresh browser submission capture differs on case '+row.caseId);
      } finally { await form.close(); }
    }));
  }
}

function examplesFor(row) {
  const history=[], result=[];
  const fieldNames=new Set(row.schema.map(field => field.name));
  for (const [i,step] of joined(row).entries()) {
    // Preserve failed native validation, no-ops and partial-episode labels.
    // An out-of-vocabulary field cannot be encoded by the student action head.
    if (fieldNames.has(step.action.field) || step.action.field === '$submit') {
      result.push({rank:sha('formfactory-action/'+row.caseId+'/'+i),
        example:{goal:row.document,observation:observed(row.schema,step.before),history:[...history],action:step.action}});
    }
    history.push(step.action);
  }
  return result;
}
function balanced(whole,relay) {
  const result={whole:[],relay:[],perCase:[]};
  assert.equal(whole.length,relay.length);
  for (let i=0;i<whole.length;i++) {
    assert.equal(whole[i].caseId,relay[i].caseId);
    assert.equal(whole[i].document,relay[i].document);
    const pair={whole:examplesFor(whole[i]),relay:examplesFor(relay[i])};
    const keep=Math.min(pair.whole.length,pair.relay.length);
    for (const [arm,rows] of Object.entries(pair)) {
      const selected=rows.sort((a,b) => a.rank.localeCompare(b.rank)).slice(0,keep);
      result[arm].push(...selected.map(row => row.example));
    }
    result.perCase.push({caseId:whole[i].caseId,whole:pair.whole.length,relay:pair.relay.length,kept:keep});
  }
  return result;
}

async function score(rows, grade=gradeSubmissions) {
  const scores=await grade(rows.map(row => ({caseId:row.caseId,predictions:row.snapshot.predictions})));
  assert.deepEqual(scores.map(x => x.caseId),rows.map(x => x.caseId));
  return scores.map((g,i) => {
    const row=rows[i];
    const modelSubmitted=row.end==='explicit-submit';
    const steps=joined(row);
    const edits=steps.filter(step => !isDeepStrictEqual(step.before,step.after));
    const nonemptyEdits=edits.filter(step => step.after[row.schema.findIndex(f=>f.name===step.action.field)] !== '');
    return {caseId:row.caseId,fields:g.fields,exactFields:g.exactFields,allFieldsExact:g.exact,
      fuzzyF1:g.fuzzyF1,rawFuzzyF1:g.rawFuzzyF1,fieldScores:g.fieldScores,modelSubmitted,nativeValid:row.snapshot.invalid.length===0,
      nativeSubmitted:row.snapshot.nativeSubmit,fullSuccess:modelSubmitted && row.snapshot.nativeSubmit && g.exact,
      decisions:steps.length,fieldProposals:row.fieldProposals,
      rejected:steps.filter(s=>!s.accepted).length, changedEdits:edits.length, nonemptyEdits:nonemptyEdits.length,
      distinctEdited:new Set(edits.map(s=>s.action.field)).size, finalNonempty:row.final.filter(Boolean).length,
      handoffs:row.segments.length-1, inferenceSeconds:steps.reduce((n,s)=>n+s.inferenceMs,0)/1000};
  });
}

function statistics(rows) {
  const sum=fn => rows.reduce((n,row)=>n+fn(row),0);
  const n=rows.length;
  const totals={};
  for (const key of ['modelSubmitted','allFieldsExact','fullSuccess','decisions','fieldProposals','rejected','changedEdits',
    'nonemptyEdits','distinctEdited','finalNonempty','handoffs','fields','exactFields','inferenceSeconds']) {
    totals[key]=sum(row=>Number(row[key]));
  }
  return {attempts:n,...totals,forcedFinalSnapshots:n-totals.modelSubmitted,nativeValidSubmissions:sum(r=>Number(r.modelSubmitted && r.nativeSubmitted)),
    completePer100Decisions:100*totals.fullSuccess/totals.decisions,meanExactFieldFraction:sum(r=>r.exactFields/r.fields)/n,
    meanFuzzyF1:totals.fields?sum(r=>r.fuzzyF1)/n:0, meanRawFuzzyF1:sum(r=>r.rawFuzzyF1)/n};
}

function match(whole,relay) {
  const counts={both:0,wholeOnly:0,relayOnly:0,neither:0};
  for (let i=0;i<whole.length;i++) {
    assert.equal(whole[i].caseId,relay[i].caseId);
    const a=whole[i].fullSuccess,b=relay[i].fullSuccess;
    counts[a?(b?'both':'wholeOnly'):(b?'relayOnly':'neither')]++;
  }
  return counts;
}

async function fit(worker,dir,name,seed,examples) {
  const folder=path.join(dir,'adapters',name);
  let metrics=await cached(path.join(folder,'training.json'));
  if (!metrics) {
    console.error('Fitting '+name+' on '+examples.length+' matched action examples');
    metrics=await worker.request({op:'train',adapter:name,seed,examples,...fitConfig});
  }
  assert.equal(metrics.seed,seed);
  assert.equal(metrics.examples,examples.length);
  await fs.access(path.join(folder,'adapters.safetensors'));
  await fs.access(path.join(folder,'adapter_config.json'));
  return metrics;
}

async function run(development, lockOnly=false) {
  const runtime=await loadEnvironment();
  const split=splitCases(runtime.caseIds,development);
  const sources={};
  for (const file of ['study.cjs','environment.cjs','grade.py','model.py','../flight-handoff/language.py','../flight-handoff/browser.cjs']) {
    sources[file]=sha(await fs.readFile(path.join(__dirname,file)));
  }
  const design={revision,split,development,batch,maxProposals,proposalsPerSession,fitConfig,sources,
    treatment:'Whole history or new independent session with restored browser after two proposed field edits.',
    primary:'Explicit submission accepted by native validation with all published scored fields matching.',
    secondary:['per-applicant fraction of exact fields','upstream evaluator similarity','attempted edits, actual edits and yield']};
  const hash=sha(JSON.stringify(design)).slice(0,16);
  const directory=path.join(__dirname,'.local','studies',(development?'dev-':'main-')+hash);
  await save(path.join(directory,'design.json'),design);
  console.error('Frozen study '+hash+' at '+directory);
  if (lockOnly) {
    console.log(JSON.stringify({designHash:hash,design},null,2));
    return;
  }
  const browser=await launchChromium();
  let worker;
  try {
    worker=workerFor('teacher',directory);
    const teacher=await worker.request({op:'ping'});
    const train={},trainingScores={};
    for (const arm of ['whole','relay']) {
      train[arm]=await collect({directory,phase:'collect-'+arm,ids:split.train,runtime,browser,worker,adapter:'base',relay:arm==='relay'});
      await replay(runtime,browser,train[arm]);
      trainingScores[arm]=await score(train[arm]);
    }
    const matched=balanced(train.whole,train.relay);
    assert.ok(matched.whole.length>0,'No matched action labels');
    await save(path.join(directory,'training-labels.json'),matched);
    await worker.close();
    worker=null;
    worker=workerFor('student',directory);
    const student=await worker.request({op:'ping'});
    const evalScores={}, fits={}, paired={};
    const docKey=s=>sha(s.normalize('NFKC').toLowerCase().replace(/\s+/g,' ').trim());
    const seen=new Set(train.whole.map(t=>docKey(t.document)));
    assert.equal(seen.size,split.train.length,'Repeated training document');
    async function evaluate(adapter) {
      const rows=await collect({directory,phase:'eval-'+adapter,ids:split.test,runtime,browser,worker,adapter});
      const keys=rows.map(row=>docKey(row.document));
      assert.equal(new Set(keys).size,split.test.length,'Repeated evaluation document');
      assert.ok(keys.every(k=>!seen.has(k)),'A held-out narrative also appears in training');
      evalScores[adapter]=await score(rows);
      await save(path.join(directory,'scores-'+adapter+'.json'),evalScores[adapter]);
    }
    await evaluate('base');
    for (const seed of split.seeds) {
      for (const arm of ['whole','relay']) {
        const name=arm+'-'+seed;
        fits[name]=await fit(worker,directory,name,seed,matched[arm]);
        await evaluate(name);
      }
      assert.equal(fits['whole-'+seed].updates,fits['relay-'+seed].updates,'Unequal optimizer updates');
      assert.equal(fits['whole-'+seed].examples_seen,fits['relay-'+seed].examples_seen,'Unequal action exposures');
      paired[seed]=match(evalScores['whole-'+seed],evalScores['relay-'+seed]);
    }
    const summary={designHash:hash,design,teacher,student,fits,
      training:Object.fromEntries(Object.entries(trainingScores).map(([arm,v])=>[arm,statistics(v)])),
      perCaseTraining:trainingScores,matchedCounts:matched.perCase,labelsPerArm:matched.whole.length,
      evaluation:Object.fromEntries(Object.entries(evalScores).map(([name,v])=>[name,statistics(v)])),
      perCaseEvaluation:evalScores,paired};
    await save(path.join(directory,'summary.json'),summary);
    console.log(JSON.stringify({designHash:hash,training:summary.training,labelsPerArm:summary.labelsPerArm,evaluation:summary.evaluation,paired},null,2));
  } finally { try { if(worker) await worker.close(); } finally { await browser.close(); } }
}
if (require.main===module) {
  const args=process.argv.slice(2);
  if (args.length && !(args.length===1 && ['--dev','--lock'].includes(args[0]))) {
    throw new Error('Usage: node study.cjs [--dev | --lock]');
  }
  run(args[0]==='--dev',args[0]==='--lock').catch(error=>{console.error(error);process.exitCode=1;});
}
module.exports={splitCases,joined,balanced,statistics,match,fieldSchema,values,collect,workerFor,fit,score,save};
