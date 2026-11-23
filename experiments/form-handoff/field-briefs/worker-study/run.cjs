'use strict';
const assert=require('node:assert/strict');
const {createHash}=require('node:crypto');
const {spawn,execFileSync}=require('node:child_process');
const {createReadStream}=require('node:fs');
const fs=require('node:fs/promises');
const path=require('node:path');

const {launchChromium}=require('../../../flight-handoff/browser.cjs');
const {loadEnvironment,gradeSubmissions}=require('../../environment.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions}=require('../../followup-environment.cjs');
const {fieldSchema,values,save}=require('../../study.cjs');
const {makeJob,visibleWordCounts}=require('../../assigned-fields/run.cjs');

const here=__dirname,form=path.resolve(here,'../..');
const cpu=path.join(form,'../human-action-history/.local/venv/bin/python');
const mlx=path.join(form,'../flight-handoff/.local/lm-venv/bin/python');
const arms=['full','brief'];
const read=async f=>JSON.parse(await fs.readFile(f,'utf8'));
const sha=text=>createHash('sha256').update(text).digest('hex');
const hashJSON=obj=>sha(JSON.stringify(obj));
const local=path.join(form,'.local','brief-worker-study');
const runJSON=(cmd,args)=>JSON.parse(execFileSync(cmd,args,{encoding:'utf8',maxBuffer:24*1024*1024}));
const fileHash=async file=>{
  const hash=createHash('sha256');
  for await (const chunk of createReadStream(file)) hash.update(chunk);
  return hash.digest('hex');
};

function buildJobs(routed,blank) {
  const jobs={full:[],brief:[]};
  for (const c of routed) {
    assert.equal(c.assignments.length,10);
    for(const [pair,brief] of c.assignments.entries()){
      const full=makeJob(c.caseId,pair,c.document,blank);
      const short={...full,goal:brief.text};
      assert.equal(visibleWordCounts(short).documentWords,brief.sourceWords+brief.ranges.length-1);
      assert.ok(brief.sourceWords<=30 && brief.ranges.length>=1 && brief.ranges.length<=2);
      jobs.full.push(full);jobs.brief.push(short);
    }
  }
  const key=j=>sha('rental-brief-worker-v1/'+j.jobId);
  for(const arm of arms)jobs[arm].sort((a,b)=>key(a).localeCompare(key(b)));
  assert.deepEqual(jobs.full.map(x=>x.jobId),jobs.brief.map(x=>x.jobId));
  assert.equal(new Set(jobs.full.map(x=>x.jobId)).size,jobs.full.length);
  return jobs;
}

async function prepare(browser) {
  const lexical=await read(path.join(here,'../lock.json'));
  assert.equal(lexical.designHash,'84a149c4c9fcf5fb');
  const assigned=await read(path.join(form,'assigned-fields/design.json'));
  assert.equal(assigned.designHash,'3efb562e6fb5fdf7');
  assert.equal(hashJSON(assigned.design).slice(0,16),assigned.designHash);
  const immutable={...assigned.design.sources,...lexical.design.sourceHashes};
  for(const [f,s] of Object.entries(immutable))assert.equal(await fileHash(path.join(form,f)),s,f);
  const routes=runJSON(cpu,[path.join(here,'briefs.py'),'route']);
  assert.deepEqual(routes.filter(x=>x.cohort==='public').map(x=>x.caseId),lexical.design.publicHeldOut);
  assert.deepEqual(routes.filter(x=>x.cohort==='synthetic').map(x=>x.caseId),lexical.design.syntheticHeldOut.map(x=>x.caseId));
  assert.equal(new Set(routes.map(x=>x.caseId)).size,47);
  // The single blank native B12 schema is independent of applicant. Verify it
  // again on every scored applicant in each arm during native reconstruction.
  const original=await loadEnvironment();
  const episode=await original.open(browser,1);
  let controls;
  try{controls=await episode.observe();}finally{await episode.close();}
  const jobs=buildJobs(routes,controls);
  const files={};
  for(const file of ['design.md','briefs.py','worker.py','run.cjs','report.py','flight_gate.py',
    '../lock.json','../results.json','../../assigned-fields/design.json','../../../flight-handoff/multi-collection/verify.py']){
    files[file]=await fileHash(path.join(here,file));
  }
  const weights={};
  const model=path.join(form,'../flight-handoff/.local/language-models',assigned.design.teacher.revision);
  for(const f of (await fs.readdir(model)).sort())if(!f.startsWith('.'))weights[f]=await fileHash(path.join(model,f));
  assert.ok(weights['model.safetensors'] && weights['chat_template.jinja']);
  const design={protocol:'rental-brief-worker-v1',lexicalHash:lexical.designHash,assignedHash:assigned.designHash,
    teacher:assigned.design.teacher,train:lexical.design.train,primary:lexical.design.publicHeldOut,synthetic:lexical.design.syntheticHeldOut,
    budget:30,batchAssignments:3,temperature:0,seed:413,weights,files,dependencies:immutable,
    jobsSha256:hashJSON(jobs),routesSha256:hashJSON(routes),fieldSchemaSha256:hashJSON(fieldSchema(controls)),
    jobsPerArm:jobs.full.length,decisionsPerArm:jobs.full.reduce((n,j)=>n+j.fields.length,0)};
  assert.equal(design.jobsPerArm,470);assert.equal(design.decisionsPerArm,893);
  const lock={hash:hashJSON(design).slice(0,16),...design};
  const dir=path.join(local,lock.hash);
  await save(path.join(dir,'routes.json'),routes);
  await save(path.join(dir,'jobs.json'),{lock:lock.hash,jobs});
  return {lock,dir,jobs,routes};
}

async function capture(runtime,browser,c,jobMap,answers,arm) {
  const episode=await runtime.open(browser,c.caseId);
  try {
    assert.equal(episode.document,c.document);
    const blank=await episode.observe();
    const schema=fieldSchema(blank);
    const acceptedByField=[],outputs=[],sourceWords=[],visibleWords=[],promptTokens=[];
    const steps=[];
    for (let pair=0;pair<10;pair++) {
      const sourceJob=makeJob(c.caseId,pair,c.document,blank);
      const job=jobMap.get(sourceJob.jobId);
      const out=answers.get(sourceJob.jobId);
      assert.deepEqual(job.fields,sourceJob.fields);
      assert.equal(job.goal,arm==='full'?c.document:c.assignments[pair].text);
      assert.deepEqual(out.outputs.map(o=>o.field),job.fields.map(f=>f.name));
      const burden=visibleWordCounts(job);
      sourceWords.push(arm==='full'?burden.documentWords:c.assignments[pair].sourceWords);
      visibleWords.push(burden.visibleJobWords);
      for(const o of out.outputs) {
        const before=values(await episode.observe());
        const accepted=await episode.act(o.field,o.value);
        const after=values(await episode.observe());
        if(!accepted) assert.deepEqual(after,before);
        steps.push({field:o.field,value:o.value,accepted,before,after});
        outputs.push(o.field);
        acceptedByField.push(accepted);
        promptTokens.push(o.promptTokens);
      }
    }
    assert.deepEqual(outputs,schema.map(f=>f.name));
    const snapshot=await episode.submit();
    return {caseId:c.caseId,arm,schema,steps,snapshot,acceptedByField,sourceWords,visibleWords,promptTokens};
  }finally{await episode.close();}
}

async function worker(dir) {
  await new Promise((resolve,reject)=>{
    const child=spawn(mlx,['-u',path.join(here,'worker.py'),dir],{stdio:'inherit'});
    child.on('error',reject);
    child.once('close',(code,signal)=>code===0?resolve():reject(Error('Worker exit '+(signal??code))));
  });
}

async function evaluate(browser,prepared,flightProof) {
  const {lock,dir,jobs,routes}=prepared;
  const generated=await read(path.join(dir,'outputs.json'));
  assert.equal(generated.lock,lock.hash);
  assert.equal(generated.batches.length,314);
  const support=runJSON(cpu,[path.join(here,'briefs.py'),'support',path.join(dir,'routes.json')]);
  const runtimes={public:await loadEnvironment(),synthetic:await loadFollowupEnvironment()};
  const grades={public:gradeSubmissions,synthetic:gradeFollowupSubmissions};
  const rows=routes.map(c=>({caseId:c.caseId,cohort:c.cohort,template:c.template,arms:{}}));
  const cost={};
  for(const arm of arms){
    const batches=generated.batches.filter(b=>b.arm===arm);
    assert.deepEqual(batches.map(b=>b.batch),Array.from({length:157},(_,i)=>i));
    const ans=new Map(batches.flatMap(b=>b.jobs).map(j=>[j.jobId,j]));
    const jm=new Map(jobs[arm].map(j=>[j.jobId,j]));
    assert.deepEqual([...ans.keys()],[...jm.keys()]);
    const cohortCost={};
    for(const cohort of ['public','synthetic']){
      const captured=[];
      const cases=routes.filter(c=>c.cohort===cohort);
      for(const c of cases){
        const raw=await capture(runtimes[cohort],browser,c,jm,ans,arm);
        await save(path.join(dir,'native',arm,c.caseId+'.json'),raw);
        captured.push(raw);
      }
      const scores=await grades[cohort](captured.map(r=>({caseId:r.caseId,predictions:r.snapshot.predictions})));
      assert.deepEqual(scores.map(s=>s.caseId),cases.map(c=>c.caseId));
      for(const [i,s] of scores.entries()){
        const r=captured[i];
        assert.equal(s.fields,19);
        const exactByField=r.schema.map(f=>s.fieldScores[f.label].exact);
        assert.equal(exactByField.filter(Boolean).length,s.exactFields);
        assert.equal(r.snapshot.nativeSubmit,r.snapshot.invalid.length===0);
        rows.find(c=>c.caseId===r.caseId).arms[arm]={nativeSubmit:r.snapshot.nativeSubmit,explicitSubmit:true,
          exactByField,acceptedByField:r.acceptedByField,sourceWords:r.sourceWords,visibleWords:r.visibleWords,
          supportByField:support[r.caseId][arm]};
      }
      const promptTokens=captured.flatMap(c=>c.promptTokens);
      cohortCost[cohort]={prompts:promptTokens.length,promptTokens:promptTokens.reduce((a,b)=>a+b,0)};
    }
    cost[arm]={generationSeconds:batches.reduce((n,b)=>n+b.generationSeconds,0),cohorts:cohortCost};
  }
  const dest=path.join(dir,'grades.json');
  await save(dest,rows);
  const exportPath=path.join(dir,'aggregate.json');
  execFileSync('python3',[path.join(here,'report.py'),dest,exportPath],{stdio:'inherit'});
  const report=await read(exportPath);
  report.hash=lock.hash;report.teacher=lock.teacher;report.inference=cost;report.flightReleaseSha256=flightProof.summarySha256;
  const output=path.join(here,'results','summary.json');
  await fs.mkdir(path.dirname(output),{recursive:true});
  const tmp=output+'.'+process.pid+'.tmp';
  await fs.writeFile(tmp,JSON.stringify(report,null,2)+'\n');await fs.rename(tmp,output);
  console.log(JSON.stringify({hash:lock.hash,output,inference:cost}));
}

async function main(command) {
  assert.ok(['--lock','--check','--run'].includes(command),'Use --lock|--check|--run');
  let flightProof;
  if(command==='--run')flightProof=runJSON('python3',[path.join(here,'flight_gate.py'),'--check']);
  const browser=await launchChromium();
  try {
    const prepared=await prepare(browser);
    if(command==='--lock'){console.log(JSON.stringify(prepared.lock,null,2));return;}
    assert.deepEqual(prepared.lock,await read(path.join(here,'lock.json')),'Frozen evidence or input payloads changed');
    if(command==='--check'){console.log(JSON.stringify({hash:prepared.lock.hash,jobsPerArm:470,fieldsPerArm:893}));return;}
    await worker(prepared.dir);
    await evaluate(browser,prepared,flightProof);
  }finally{await browser.close();}
}

if(require.main===module)main(process.argv[2]).catch(e=>{console.error(e);process.exitCode=1;});
module.exports={buildJobs,capture};
