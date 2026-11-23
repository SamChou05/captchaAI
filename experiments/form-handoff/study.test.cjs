'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {splitCases,joined,balanced,statistics,fieldSchema,values} = require('./study.cjs');

test('published case IDs remain paired, unique and disjoint from development', () => {
  const ids=Array.from({length:50},(_,i)=>1+i);
  const design=splitCases(ids,false);
  assert.equal(design.train.length,23);
  assert.equal(design.test.length,23);
  assert.equal(new Set([...design.train,...design.test]).size,46);
  assert.deepEqual(design,splitCases([...ids].reverse(),false));
  assert.ok([...design.train,...design.test].every(id=>id>4));
  assert.deepEqual(splitCases(ids,true),{train:[1,2],test:[3,4],seeds:[7]});
});

test('input displays visible dropdown text, exposes no blank placeholder as a value', () => {
  const items=[{id:'status',label:'Status',type:'select',value:'',options:[
    {label:'Select one',value:''},{label:'Full Time',value:'full_time'}]}];
  assert.deepEqual(fieldSchema(items)[0].options,['Full Time']);
  assert.deepEqual(values(items),['']);
  items[0].value='full_time';
  assert.deepEqual(values(items),['Full Time']);
});

function example(relay) {
  const origin=[''], written=['A'];
  const write={action:{field:'x',value:'A'},before:origin,after:written,accepted:true};
  const noop={action:{field:'x',value:'A'},before:written,after:written,accepted:true};
  const submit={action:{field:'$submit',value:''},before:written,after:written,accepted:true};
  const base={caseId:5,schema:[{name:'x',label:'X',type:'text',options:[]}],document:'example applicant',initial:origin,final:written};
  if (!relay) return {...base,segments:[{caseId:5,index:0,entry:origin,exit:written,decisions:[write,noop,submit]}]};
  return {...base,segments:[
    {caseId:5,index:1,entry:written,exit:written,decisions:[submit]},
    {caseId:5,index:0,entry:origin,exit:written,decisions:[write,noop]}
  ]};
}

test('fresh sessions rejoin by index, including a no-op at a handoff', () => {
  const data=balanced([example(false)],[example(true)]);
  assert.deepEqual(data.whole,data.relay);
  const submission=data.relay.find(row=>row.action.field==='$submit');
  assert.deepEqual(submission.history,[{field:'x',value:'A'},{field:'x',value:'A'}]);
  const bad=example(true);
  bad.segments[0].entry=['wrong'];
  assert.throws(()=>joined(bad),/entry mismatch/);
});

test('forced snapshots and browser-rejected submissions do not count as completed applications', () => {
  const base={fields:19,modelSubmitted:true,nativeSubmitted:true,allFieldsExact:true,fullSuccess:true,
    decisions:20,fieldProposals:19,rejected:0,changedEdits:19,nonemptyEdits:19,distinctEdited:19,finalNonempty:19,
    handoffs:0,exactFields:19,inferenceSeconds:1,fuzzyF1:1,rawFuzzyF1:0.9};
  const result=statistics([base,{...base,modelSubmitted:false,fullSuccess:false},{...base,nativeSubmitted:false,fullSuccess:false}]);
  assert.equal(result.fullSuccess,1);
  assert.equal(result.modelSubmitted,2);
  assert.equal(result.forcedFinalSnapshots,1);
  assert.equal(result.nativeValidSubmissions,1);
  assert.equal(result.allFieldsExact,3);
  assert.equal(result.meanExactFieldFraction,1);
});
