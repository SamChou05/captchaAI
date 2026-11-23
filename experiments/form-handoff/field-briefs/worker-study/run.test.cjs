'use strict';
const {test}=require('node:test');
const assert=require('node:assert/strict');
const {buildJobs,capture}=require('./run.cjs');
const {launchChromium}=require('../../../flight-handoff/browser.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions}=require('../../followup-environment.cjs');

test('same blank field jobs see only the arm-specific text and are reassembled on a native dev form', async()=>{
  const browser=await launchChromium();
  try{
    const runtime=await loadFollowupEnvironment();
    const e=await runtime.open(browser,991);
    let document,blank;
    try{document=e.document;blank=await e.observe();}finally{await e.close();}
    const route={caseId:991,document,assignments:Array.from({length:10},()=>({sourceWords:2,ranges:[[0,1],[2,3]],text:'one\n\n…\n\nthree'}))};
    const jobs=buildJobs([route],blank);
    assert.deepEqual(jobs.full.map(j=>j.jobId),jobs.brief.map(j=>j.jobId));
    assert.ok(jobs.full.every(j=>j.goal===document));assert.ok(jobs.brief.every(j=>j.goal!==document));
    for(const arm of ['full','brief']){
      const jm=new Map(jobs[arm].map(j=>[j.jobId,j]));
      const replies=new Map(jobs[arm].map(j=>[j.jobId,{outputs:j.fields.map(f=>({field:f.name,
        value:f.options[0]??(f.type==='email'?'invalid address':''),
        promptTokens:10,promptTokensSha256:'a'.repeat(64)}))}]));
      const r=await capture(runtime,browser,route,jm,replies,arm);
      assert.equal(r.snapshot.nativeSubmit,false);
      assert.equal(r.steps.length,19);assert.equal(r.promptTokens.length,19);
      assert.ok(r.visibleWords.every((n,i)=>n>r.sourceWords[i]));
      if(arm==='brief')assert.ok(r.sourceWords.every(n=>n===2));
      const [g]=await gradeFollowupSubmissions([{caseId:991,predictions:r.snapshot.predictions}]);
      assert.equal(g.fields,19);
    }
  }finally{await browser.close();}
});
