'use strict';
const assert=require('node:assert/strict');
const test=require('node:test');
const {effect,compareAction}=require('./run.cjs');

test('same typed value gives a different observed effect when a previous participant already filled it',()=>{
  const prior={before:['A',''],after:['A',''],action:{field:'x',value:'A'},accepted:true};
  const fromBlank={before:['',''],after:['A',''],status:'ok',accepted:true};
  assert.deepEqual(effect(fromBlank.before,fromBlank.after),[[0,'','A']]);
  assert.deepEqual(compareAction(prior,fromBlank),{kind:'unexpectedChange',equal:false,acceptance:true});
  assert.equal(compareAction({...prior,before:['','B'],after:['A','B']},fromBlank).equal,true);
});
test('native rejection and terminal grades remain distinct from matching unchanged field lists',()=>{
  const s={action:{field:'date',value:'invalid'},accepted:false,before:[''],after:['']};
  assert.deepEqual(compareAction(s,{status:'ok',before:[''],after:[''],accepted:true}),{kind:'sameNoOp',equal:false,acceptance:false});
  const submit={action:{field:'$submit',value:''},before:['A']}, snap={nativeSubmit:true}, grade={exactFields:1};
  assert.deepEqual(compareAction(submit,{status:'ok',before:['B'],snapshot:snap,grade},snap,grade),
    {kind:'submit',equal:false,state:false,native:true,grade:true});
  assert.equal(compareAction(submit,null,snap,grade).kind,'unavailable');
});
