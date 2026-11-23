'use strict';

const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const {createHash}=require('node:crypto');
const fs=require('node:fs/promises');
const path=require('node:path');
const {launchChromium}=require('../../flight-handoff/browser.cjs');
const {loadEnvironment}=require('../environment.cjs');
const {getFollowupCases}=require('../followup-cases.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions}=require('../followup-environment.cjs');
const {fieldSchema,values,joined,score,statistics,collect,fit,workerFor,save}=require('../study.cjs');
const {labelsFor}=require('../expert-control/control.cjs');

const base=path.resolve(__dirname,'..');
const sha=x=>createHash('sha256').update(x).digest('hex');
const read=async p=>JSON.parse(await fs.readFile(p));
const batchAssignments=3;
const orderKey=job=>sha('rental-assigned-fields-v1/'+job.jobId);

function makeJob(caseId,pair,document,blank){
  const fields=fieldSchema(blank), state=values(blank);
  assert.equal(fields.length,19);
  assert.ok(Number.isInteger(pair)&&pair>=0&&pair<10);
  return {jobId:caseId+'/'+pair,goal:document,
    fields:fields.slice(pair*2,pair*2+2).map((f,i)=>({...f,value:state[2*pair+i]}))};
}

function visibleWordCounts(job){
  const words=s=>(s.match(/\S+/gu)??[]).length;
  const documentWords=words(job.goal);
  const controlWords=job.fields.reduce((n,f)=>n+words(f.label)+f.options.reduce((k,o)=>k+words(o),0),0);
  return {documentWords,controlWords,visibleJobWords:documentWords+controlWords};
}

async function frozen(){
  const shared=await read(path.join(base,'results/qwen-pruned/design.json'));
  assert.equal(sha(JSON.stringify(shared)).slice(0,16),'54f34227fb682f1b');
  const expert=await read(path.join(base,'expert-control/design.json'));
  assert.equal(sha(JSON.stringify(expert.design)).slice(0,16),expert.designHash);
  assert.equal(expert.designHash,'d95f088c9d1b0ee0');
  const sources={};
  for(const f of ['assigned-fields/design.md','assigned-fields/run.cjs','assigned-fields/worker.py','expert-control/control.cjs',
    'study.cjs','environment.cjs','grade.py','model.py','followup-cases.cjs','followup-environment.cjs',
    '../flight-handoff/browser.cjs','../flight-handoff/language.py','../flight-handoff/language-requirements.txt',
    '../flight-handoff/package-lock.json']){
    sources[f]=sha(await fs.readFile(path.join(base,f)));
    if(shared.sources[f]) assert.equal(sources[f],shared.sources[f]);
    if(expert.design.sources[f]) assert.equal(sources[f],expert.design.sources[f]);
  }
  const design={originalStudy:shared.originalHash,comparisonStudy:expert.design.sharedCohortStudy,
    expertStudy:expert.designHash,revision:shared.revision,sources,train:shared.split.train,cohort:shared.cohort,seeds:shared.split.seeds,
    originalAllowances:expert.design.originalAllowances,teacher:shared.teacher,student:shared.student,batchAssignments,
    matchedLabels:583,exposuresPerFit:1749,updatesPerFit:438,fitConfig:shared.fitConfig,maxProposals:shared.maxProposals};
  return {designHash:sha(JSON.stringify(design)).slice(0,16),design};
}

async function dispatch(runtime,browser,ids){
  const jobs=[];
  for(const caseId of ids){
    for(let pair=0;pair<10;pair++){
      const form=await runtime.open(browser,caseId);
      try{jobs.push(makeJob(caseId,pair,form.document,await form.observe()));}finally{await form.close();}
    }
  }
  return jobs.sort((a,b)=>orderKey(a).localeCompare(orderKey(b)));
}

async function generate(directory){
  const python=process.env.FORM_MODEL_PYTHON||path.join(base,'../flight-handoff/.local/lm-venv/bin/python');
  await new Promise((resolve,reject)=>{
    const child=spawn(python,[path.join(__dirname,'worker.py'),directory],{stdio:'inherit'});
    child.once('error',reject);
    child.once('exit',(code,signal)=>code===0?resolve():reject(new Error('Assigned worker exit '+(signal??code))));
  });
}

async function enter(form,action){
  const before=values(await form.observe());
  const accepted=await form.act(action.field,action.value);
  const after=values(await form.observe());
  return {action,before,after,accepted,inferenceMs:0};
}

async function reconstructOne(runtime,browser,id,jobs,answers){
  const proposals=[], burden=[];
  for(let pair=0;pair<10;pair++){
    const job=jobs.get(id+'/'+pair), answer=answers.get(job.jobId);
    const actor=await runtime.open(browser,id);
    try{
      assert.deepEqual(makeJob(id,pair,actor.document,await actor.observe()),job);
      assert.deepEqual(answer.outputs.map(a=>a.field),job.fields.map(f=>f.name));
      const decisions=[];
      for(const out of answer.outputs){
        const action={field:out.field,value:out.value};
        proposals.push(action);
        const local=await enter(actor,action);
        decisions.push({field:out.field,promptTokens:out.promptTokens,promptTokensSha256:out.promptTokensSha256,
          blank:out.value==='',accepted:local.accepted,changed:local.before.some((val,i)=>val!==local.after[i])});
      }
      burden.push({jobId:job.jobId,narrativeTokens:answer.narrativeTokens,...visibleWordCounts(job),decisions});
    }finally{await actor.close();}
  }
  const f=await runtime.open(browser,id);
  try{
    const blank=await f.observe(), schema=fieldSchema(blank), initial=values(blank), decisions=[];
    assert.deepEqual(proposals.map(a=>a.field),schema.map(field=>field.name));
    for(const action of proposals) decisions.push(await enter(f,action));
    const final=values(await f.observe());
    const snapshot=await f.submit();
    decisions.push({action:{field:'$submit',value:''},before:final,after:final,accepted:true,inferenceMs:0});
    const row={caseId:id,document:f.document,schema,initial,final,end:'explicit-submit',fieldProposals:proposals.length,snapshot,
      segments:[{caseId:id,index:0,entry:initial,exit:final,decisions}]};
    joined(row);
    return {row,burden};
  }finally{await f.close();}
}

async function collectAssigned(directory,design,browser){
  const runtime=await loadEnvironment();
  const jobs=await dispatch(runtime,browser,design.train);
  assert.equal(jobs.length,230);
  assert.equal(jobs.reduce((s,j)=>s+j.fields.length,0),437);
  await save(path.join(directory,'jobs.json'),jobs);
  await generate(directory);
  const output=await read(path.join(directory,'outputs.json'));
  for(const k of ['model','revision','max_value_tokens']) assert.equal(output.model[k],design.teacher[k]);
  const answers=output.batches.flatMap(b=>b.jobs);
  assert.deepEqual(answers.map(a=>a.jobId),jobs.map(j=>j.jobId));
  const all=new Map(jobs.map(j=>[j.jobId,j])), byId=new Map(answers.map(a=>[a.jobId,a]));
  const rows=[],burden=[];
  for(const id of design.train){
    const r=await reconstructOne(runtime,browser,id,all,byId);
    rows.push(r.row);
    burden.push(...r.burden);
    await save(path.join(directory,'collect-assigned',id+'.json'),r.row);
  }
  const {labels,allocation}=labelsFor(rows,design.originalAllowances);
  assert.equal(labels.length,design.matchedLabels);
  assert.equal(allocation.reduce((s,r)=>s+r.unique,0),460);
  // All proposals and assembled snapshots now exist. This is the first grade.
  const perCase=await score(rows);
  await save(path.join(directory,'training-labels.json'),labels);
  let promptTokens=0, repeatedNarrativeTokens=0, narrativeTokensPerAssignment=0, blanks=0, localRejected=0, localChanged=0;
  for(const j of burden){
    narrativeTokensPerAssignment+=j.narrativeTokens;
    for(const d of j.decisions){
      promptTokens+=d.promptTokens;
      repeatedNarrativeTokens+=j.narrativeTokens;
      blanks+=Number(d.blank);
      localRejected+=Number(!d.accepted);
      localChanged+=Number(d.changed);
    }
  }
  const visibleWords=burden.map(b=>b.visibleJobWords).sort((a,b)=>a-b);
  const studentSubmitSlots=allocation.reduce((n,r)=>n+r.submitSlots,0);
  const receipt={teacher:output.model,labelHash:sha(JSON.stringify(labels)),dispatchHash:sha(JSON.stringify(jobs)),
    outputsHash:sha(JSON.stringify(answers)),jobs:burden,allocation,perCase,totals:statistics(perCase),
    work:{assignments:230,valuePrompts:437,uniqueAssembledDecisions:460,schedulerFieldSelections:437,
      schedulerSubmits:23,modelValueTargets:437,schedulerFieldSelectionSlots:labels.length-studentSubmitSlots,
      schedulerSubmitSlots:studentSubmitSlots,modelValueSlots:labels.length-studentSubmitSlots,
      fullValuePromptTokens:promptTokens,narrativeTokensSummedAcrossValuePrompts:repeatedNarrativeTokens,
      narrativeTokensSummedOncePerAssignment:narrativeTokensPerAssignment,
      visibleWordsAcrossAllAssignments:visibleWords.reduce((a,b)=>a+b,0),minimumVisibleJobWords:visibleWords[0],
      medianVisibleJobWords:(visibleWords[114]+visibleWords[115])/2,p90VisibleJobWords:visibleWords[Math.ceil(.9*visibleWords.length)-1],
      maximumVisibleJobWords:visibleWords.at(-1),wordCountRule:'Whitespace-separated words in the full narrative, assigned labels and visible options once per job.',
      blankOutputs:blanks,localRejected,localChanged,
      valueGenerationSeconds:output.batches.reduce((n,b)=>n+b.generationSeconds,0)}};
  await save(path.join(directory,'collection.json'),receipt);
  return receipt.work;
}

async function students(directory,design,browser){
  const record=await read(path.join(directory,'collection.json'));
  const examples=await read(path.join(directory,'training-labels.json'));
  assert.equal(sha(JSON.stringify(examples)),record.labelHash);
  assert.equal(examples.length,design.matchedLabels);
  const docs=new Set(examples.map(e=>e.goal));
  assert.equal(docs.size,design.train.length);
  const runtime=await loadFollowupEnvironment(),cases=new Map(getFollowupCases().map(c=>[c.id,c]));
  for(const c of design.cohort){
    const doc=cases.get(c.caseId).document;
    assert.equal(sha(doc),c.documentHash);assert.ok(!docs.has(doc));
  }
  const worker=workerFor('student',directory), fits={},perCase={},evaluation={};
  try{
    const student=await worker.request({op:'ping'});
    for(const k of ['model','revision','max_value_tokens']) assert.equal(student[k],design.student[k]);
    for(const seed of design.seeds){
      const name='assigned-'+seed;
      const fitData=await fit(worker,directory,name,seed,examples);
      assert.equal(fitData.updates,design.updatesPerFit);
      assert.equal(fitData.examples_seen,design.exposuresPerFit);
      assert.equal(fitData.model_revision,student.revision);
      fits[name]={...fitData,weightsSha256:sha(await fs.readFile(path.join(directory,'adapters',name,'adapters.safetensors')))};
      const rows=await collect({directory,phase:'eval-'+name,ids:design.cohort.map(c=>c.caseId),runtime,browser,worker,adapter:name});
      const scores=await score(rows,gradeFollowupSubmissions);
      for(const [i,r] of rows.entries()){
        assert.equal(r.document,cases.get(r.caseId).document);
        assert.equal(scores[i].fields,19);assert.equal(scores[i].handoffs,0);
        assert.ok(scores[i].fieldProposals<=design.maxProposals);
        scores[i].template=cases.get(r.caseId).template;
      }
      perCase[name]=scores;evaluation[name]=statistics(scores);
      await save(path.join(directory,'scores-'+name+'.json'),scores);
    }
    await save(path.join(directory,'summary.json'),{designHash:sha(JSON.stringify(design)).slice(0,16),student,fits,perCase,evaluation});
    return evaluation;
  }finally{await worker.close();}
}

async function main(){
  const args=process.argv.slice(2);
  if(args.length!==1 || !['--lock','--collect','--students'].includes(args[0])) throw new Error('Use --lock, --collect or --students');
  const lock=await frozen();
  if(args[0]==='--lock'){console.log(JSON.stringify(lock,null,2));return;}
  assert.deepEqual(lock,await read(path.join(__dirname,'design.json')));
  const directory=path.join(base,'.local/assigned-fields',lock.designHash);
  await save(path.join(directory,'design.json'),lock.design);
  const browser=await launchChromium();
  try{
    const result=args[0]==='--collect'?await collectAssigned(directory,lock.design,browser):await students(directory,lock.design,browser);
    console.log(JSON.stringify(result,null,2));
  }finally{await browser.close();}
}
if(require.main===module) main().catch(e=>{console.error(e);process.exitCode=1;});
module.exports={makeJob,orderKey,visibleWordCounts,reconstructOne,frozen};
