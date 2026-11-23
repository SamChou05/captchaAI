'use strict';

const test=require('node:test');
const assert=require('node:assert/strict');
const {classify,waves,writeField,comparison,summarizeBranches}=require('./run.cjs');

const blank={oneWay:false,from:'',to:'',departure:'',returning:'',passengers:1,first:false};

test('directed effects ignore unrelated state but notice saturation, absolute counts and no-ops',()=>{
  const before={...blank,from:'A'},after={...before,passengers:2};
  const original={action:'morePassengers',observation:before,after};
  const execute=(a,b)=>({status:'ok',before:a,after:b});
  assert.equal(classify(original,execute(blank,{...blank,passengers:2})).kind,'sameChange');
  assert.equal(classify(original,execute(after,{...after,passengers:3})).kind,'differentChange');
  assert.equal(classify(original,execute(blank,blank)).kind,'lostChange');
  assert.equal(classify({...original,after:before},execute(blank,{...blank,passengers:2})).kind,'unexpectedChange');
  assert.equal(classify({...original,after:before},execute(blank,blank)).kind,'sameNoOp');
});

test('a matching coarse reward on a different pre-submit form is not a compatible terminal effect',()=>{
  const orig={action:'submit',observation:blank,after:null};
  assert.deepEqual(classify(orig,{status:'ok',before:{...blank,first:true},reward:-1},-1),
    {kind:'submit',equal:false,state:false,grade:true});
  assert.equal(classify(orig,{status:'ok',before:blank,reward:1},1).equal,true);
  const row={end:'submitted',rawReward:1,segments:[{steps:[orig]}]};
  assert.equal(comparison(row,blank,false,null,'missingActions').originalReproduced,false);
});

test('contiguous minimum-wave solution is global across all possible checkpoint boundaries',()=>{
  const segments=Array.from({length:5},()=>({steps:[{}]}));
  const branches=[];
  for(let j=0;j<5;j++) for(let i=j;i<5;i++){
    const allowed=j===i || j===0&&i<=2 || j===2;
    branches.push({j,i,restore:'ok',entryEqual:j===i,steps:[{effect:{equal:allowed}}]});
  }
  assert.deepEqual(waves(segments,branches,true),{waves:5,widths:[1,1,1,1,1],maximumWidth:1});
  assert.deepEqual(waves(segments,branches,false),{waves:2,widths:[2,3],maximumWidth:3});
  assert.equal(waves(segments,[],true),null);
});

test('observed absolute passenger writes remain absolute when applied twice',async()=>{
  let state={...blank}; const clicks=[];
  const trip={goal:{},observe:async()=>({...state}),score:async()=>null,expired:async()=>false,
    async act(action) { clicks.push(action); state.passengers+=action==='morePassengers'?1:-1; }};
  assert.equal(await writeField(trip,'passengers',2),'ok');
  assert.equal(await writeField(trip,'passengers',2),'ok');
  assert.deepEqual(clicks,['morePassengers']);
  assert.equal(await writeField(trip,'passengers',1),'ok');
  assert.equal(await writeField({...trip,observe:async()=>({...blank,to:'A'})},'to',''),'unmaterializable');
});

test('failed actions and skipped suffixes stay in planned action and fragment denominators',()=>{
  const row={segments:[{steps:[{action:'from'},{action:'submit'}]}]};
  const r=summarizeBranches(row,[{restore:'ok',entryEqual:true,steps:[{status:'actionTimeout',effect:{kind:'unavailable',equal:false}}]}]);
  assert.equal(r.actions.planned,2);assert.equal(r.actions.missing,1);assert.equal(r.actions.actionTimeout,1);
  assert.equal(r.actions.unavailable,2);assert.equal(r.effectExact,0);
});
