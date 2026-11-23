'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const {fieldSchema,values}=require('../../../study.cjs');
const {loadEnvironment,gradeSubmissions}=require('../../../environment.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions}=require('../../../followup-environment.cjs');
const {launchChromium}=require('../../../../flight-handoff/browser.cjs');

const read=async p=>JSON.parse(await fs.readFile(p));
async function main(){
  const dir=path.resolve(process.argv[2]);
  const {jobs}=await read(path.join(dir,'jobs.json'));
  const outputs=await read(path.join(dir,'outputs.json'));
  const compact=await read(path.join(dir,'grades.json'));
  const runtime={public:await loadEnvironment(),synthetic:await loadFollowupEnvironment()};
  const grade={public:gradeSubmissions,synthetic:gradeFollowupSubmissions};
  const browser=await launchChromium();
  const rows=[];
  try{
    for(const arm of ['full','brief']){
      const answers=new Map(outputs.batches.filter(b=>b.arm===arm).flatMap(b=>b.jobs).map(j=>[j.jobId,j]));
      const jobsById=new Map(jobs[arm].map(j=>[j.jobId,j]));
      for(const cohort of ['public','synthetic']){
        const outcomes=[];
        for(const c of compact.filter(r=>r.cohort===cohort)){
          const raw=await read(path.join(dir,'native',arm,c.caseId+'.json'));
          const form=await runtime[cohort].open(browser,c.caseId);
          try{
            const schema=fieldSchema(await form.observe());
            assert.equal(schema.length,19);assert.deepEqual(schema,raw.schema);
            let n=0;
            for(let j=0;j<10;j++){
              const key=c.caseId+'/'+j;
              const item=jobsById.get(key);
              const answered=answers.get(key).outputs;
              if(arm==='full')assert.equal(item.goal,form.document);
              for(const [i,out] of answered.entries()){
                const step=raw.steps[n++];
                assert.equal(out.field,item.fields[i].name);
                assert.equal(step.field,out.field);assert.equal(step.value,out.value);
                assert.deepEqual(values(await form.observe()),step.before);
                assert.equal(await form.act(out.field,out.value),step.accepted);
                assert.deepEqual(values(await form.observe()),step.after);
              }
            }
            assert.equal(n,19);
            const snapshot=await form.submit();
            assert.deepEqual(snapshot,raw.snapshot);
            assert.equal(snapshot.nativeSubmit,c.arms[arm].nativeSubmit);
            assert.deepEqual(raw.steps.map(s=>s.accepted),c.arms[arm].acceptedByField);
            outcomes.push({caseId:c.caseId,predictions:snapshot.predictions});
          } finally {await form.close();}
        }
        const scored=await grade[cohort](outcomes);
        for(const g of scored){
          const c=compact.find(c=>c.caseId===g.caseId);
          const raw=await read(path.join(dir,'native',arm,c.caseId+'.json'));
          const exact=raw.schema.map(f=>g.fieldScores[f.label].exact);
          assert.deepEqual(exact,c.arms[arm].exactByField);
          assert.equal(exact.filter(Boolean).length,g.exactFields);
          rows.push({arm,cohort,id:c.caseId,fields:g.fields,native:raw.snapshot.nativeSubmit,exact:g.exactFields});
        }
      }
    }
    assert.equal(rows.length,94);
    console.log(JSON.stringify({nativeEpisodes:rows.length,verifiedEdits:rows.reduce((n,r)=>n+r.fields,0)}));
  }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exitCode=1;});
