'use strict';

const assert=require('node:assert/strict');
const test=require('node:test');
const {makeJob,orderKey,visibleWordCounts,reconstructOne}=require('./run.cjs');

const blank=Array.from({length:19},(_,i)=>({id:'f'+i,label:'Field '+i,type:'text',value:'',options:[]}));
blank[2]={id:'f2',label:'Select one',type:'select',value:'no',options:[
  {value:'no',label:'No'},{value:'yes',label:'Yes please'}]};
function job(pair){return makeJob(7,pair,'A sample applicant',blank);}

test('assign each visible field once per applicant and give each fresh worker only its own scope',()=>{
  const jobs=Array.from({length:10},(_,i)=>job(i));
  assert.equal(jobs[9].fields.length,1);
  assert.deepEqual(jobs.flatMap(j=>j.fields.map(f=>f.name)),blank.map(f=>f.id));
  assert.deepEqual(jobs[1].fields[0].options,['No','Yes please']);
  assert.equal(jobs[1].fields[0].value,'No');
  assert.deepEqual(Object.keys(jobs[1]).sort(),['fields','goal','jobId']);
  assert.deepEqual(visibleWordCounts(jobs[1]),{documentWords:3,controlWords:7,visibleJobWords:10});
  assert.equal(new Set(jobs.map(orderKey)).size,10);
});

test('assemble native intents in fixed order, preserving real rejected edits and default-equal labels',async()=>{
  let opened=0,submitted=0;
  const runtime={open:async()=>{
    opened++;
    const fields=structuredClone(blank);
    return {document:'A sample applicant',observe:async()=>structuredClone(fields),
      act:async(name,value)=>{
        const f=fields.find(x=>x.id===name);
        if(value==='invalid') return false;
        f.value=f.type==='select'?f.options.find(o=>o.label===value).value:value;
        return true;
      },submit:async()=>{submitted++;return {invalid:[],nativeSubmit:true,predictions:{}};},close:async()=>{}};
  }};
  const jobs=Array.from({length:10},(_,i)=>job(i));
  const answers=jobs.map(j=>({jobId:j.jobId,narrativeTokens:4,outputs:j.fields.map(f=>({field:f.name,
    value:f.name==='f0'?'invalid':f.name==='f1'?'':f.name==='f2'?'No':'x',promptTokens:6,promptTokensSha256:'demo'}))}));
  const reversed=answers.slice().reverse();
  const {row,burden}=await reconstructOne(runtime,{},7,new Map(jobs.map(j=>[j.jobId,j])),new Map(reversed.map(a=>[a.jobId,a])));
  const steps=row.segments[0].decisions;
  assert.deepEqual(steps.map(s=>s.action.field),[...blank.map(f=>f.id),'$submit']);
  assert.equal(steps.length,20);assert.equal(steps[0].accepted,false);
  assert.deepEqual(steps[1].before,steps[1].after);
  assert.deepEqual(steps[2].before,steps[2].after);
  assert.equal(steps[3].after[3],'x');
  assert.equal(burden[0].decisions[0].accepted,false);
  assert.equal(burden[0].decisions[1].blank,true);
  assert.equal(opened,11);assert.equal(submitted,1);
});
