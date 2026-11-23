'use strict';
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const os = require('node:os');
const path = require('node:path');
const {makePolicy,cachedFieldValues,addAttempts} = require('./run.cjs');
const {collect,score,joined} = require('../study.cjs');
const {getFollowupCases,getFollowupReferences} = require('../followup-cases.cjs');
const {loadFollowupEnvironment,gradeFollowupSubmissions} = require('../followup-environment.cjs');
const {launchChromium} = require('../../flight-handoff/browser.cjs');

test('conflicting recorded answers require generation, repeated identical or rejected values stay reusable',()=>{
  const row={caseId:1,document:'Fictional',schema:[{name:'a'},{name:'b'}],initial:['',''],final:['',''],
    segments:[{index:0,caseId:1,entry:['',''],exit:['',''],decisions:[
      ['a','wrong'],['a','other'],['a','wrong'],['b',''],['b','']
    ].map(([field,value])=>({before:['',''],after:['',''],accepted:false,action:{field,value}}))}]};
  const vals=cachedFieldValues(row);
  assert.equal(vals.get('a'),null);
  assert.deepEqual(vals.get('b'),{goal:'Fictional',field:{name:'b',value:''},value:''});
});

test('component swaps on a reserved dev form keep real feedback, original budget behavior and submit validity',async()=>{
  const id=991;
  const runtime=await loadFollowupEnvironment();
  const browser=await launchChromium();
  const directory=await fs.mkdtemp(path.join(os.tmpdir(),'form-components-test-'));
  const references=getFollowupReferences();
  const doc=getFollowupCases().find(c=>c.id===id).document;
  const caseByDocument=new Map([[doc,id]]);
  let firstField,firstLabel,choices=0,checked=0,reused=0;
  const fake={
    async request(req) {
      assert.equal(req.adapter,'fixture');
      if (req.op==='choose') {
        const [e]=req.examples;
        assert.deepEqual(Object.keys(e).sort(),['goal','history','observation']);
        const f=e.observation.fields[0];
        if (e.history.length) {
          assert.equal(f.value,references.get(id)[f.label]);
          assert.equal(e.history.at(-1).value,f.value);
        }
        choices++;
        return {fields:[f.name]};
      }
      assert.equal(req.op,'value');
      const [it]=req.items;
      assert.equal(it.goal,doc);
      checked++;
      if (it.cached) reused++;
      return {values:[{value:it.cached?.value??(it.field.type==='email'?'invalid email':''),source:it.cached?'cache':'generated',promptSha256:'f'.repeat(64)}]};
    }
  };
  try {
    const initial=await runtime.open(browser,id);
    try {const [f]=await initial.observe();firstField=f.id;firstLabel=f.label;} finally {await initial.close();}
    const seedCache=new Map([[firstField,{field:{},goal:doc,value:'Known archived answer'}]]);
    const run=async(kind,deps)=>{
      const worker=makePolicy(kind,'fixture',{caseByDocument,...deps});
      const rows=await collect({directory,phase:kind,ids:[id],runtime,browser,worker,adapter:'fixture'});
      const grades=addAttempts(await score(rows,gradeFollowupSubmissions),rows);
      return {row:rows[0],grade:grades[0]};
    };
    const fixed=await run('domLearned',{rpc:fake,cachedById:new Map([[id,seedCache]]),record:async()=>{}});
    assert.equal(checked,19);assert.equal(reused,1);assert.equal(fixed.row.end,'explicit-submit');
    assert.equal(fixed.grade.nativeSubmitted,false);assert.equal(fixed.grade.attemptedFieldLabels.length,19);
    const adaptive=await run('learnedOracle',{rpc:fake,references});
    assert.equal(choices,30);
    assert.equal(adaptive.row.end,'field-budget');
    assert.equal(adaptive.grade.modelSubmitted,false);
    assert.equal(adaptive.grade.changedEdits,1);
    assert.deepEqual(adaptive.grade.attemptedFieldLabels,[firstLabel]);
    const ceiling=await run('ceiling',{references});
    assert.equal(ceiling.grade.modelSubmitted,true);
    assert.equal(ceiling.grade.nativeSubmitted,true);
    assert.equal(ceiling.grade.exactFields,19);
    assert.equal(joined(ceiling.row).length,20);
  } finally {await browser.close();await fs.rm(directory,{recursive:true,force:true});}
});
