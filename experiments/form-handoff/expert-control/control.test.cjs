'use strict';

const assert = require('node:assert/strict');
const test = require('node:test');
const {displayTarget, expertAction, allocate, labelsFor} = require('./control.cjs');

const fields = [
  {name:'name', label:'Name', type:'text', options:[], value:''},
  {name:'birthday', label:'DOB', type:'date', options:[], value:''},
  {name:'pets', label:'Pets', type:'select', options:['No','Yes'], value:'No'},
  {name:'terms', label:'Term', type:'select', options:['6 Months','12 Months'], value:''}
];
const gold = {Name:'Fictional Example', DOB:'2001/2/8', Pets:'no', Term:'12 months'};

test('teacher resolves HTML dates and menu labels, skips correct defaults and submits after one pass', () => {
  const history = [];
  const observation = {fields:fields.map(f=>({...f}))};
  for (const action of [{field:'name',value:'Fictional Example'}, {field:'birthday',value:'2001-02-08'},
    {field:'terms',value:'12 Months'}, {field:'$submit',value:''}]) {
    assert.deepEqual(expertAction({observation,history},gold),action);
    history.push(action); // Simulate edits even if the browser rejects their values.
  }
  assert.equal(displayTarget(fields[1], {...gold, DOB:'2001/02/30'}), null);
  assert.equal(displayTarget(fields[3], {...gold, Term:'18 months'}), null);
  const numeric = {name:'rent',label:'Rent',type:'number',options:[]};
  assert.equal(displayTarget(numeric, {Rent:'1,400'}),'1400');
  assert.equal(displayTarget(numeric, {Rent:'unknown'}),null);
  assert.throws(()=>expertAction({observation,history},{}), /Missing published field/);
});

test('allocation keeps every unique action, conserves original slots and resolves donor ties by ID', () => {
  const input = [{caseId:4,unique:5,original:2},{caseId:7,unique:2,original:6},{caseId:6,unique:3,original:7}];
  const slots = allocate(input);
  assert.deepEqual(slots.map(x=>x.slots),[5,5,5]);
  assert.deepEqual(allocate(input.slice().reverse()).reverse(),slots);
  assert.throws(()=>allocate(input.map(c=>({...c,original:1}))), /Too many unique/);
});

test('even repetitions preserve all observed full prefixes including explicit submission', () => {
  const raw = [
    {field:'name', value:'A', after:['A','']}, {field:'x',value:'B',after:['A','B']}, {field:'$submit',value:'',after:['A','B']}
  ];
  let before=['',''];
  const steps=raw.map(({field,value,after})=>{
    const step={action:{field,value},before,after,accepted:true};
    before=after; return step;
  });
  const row={caseId:1,document:'train',schema:[{name:'name',label:'Name',type:'text',options:[]},{name:'x',label:'X',type:'text',options:[]}],
    initial:['',''],final:before,segments:[{caseId:1,index:0,entry:['',''],exit:before,decisions:steps}]};
  const {labels,allocation}=labelsFor([row],[{caseId:1,kept:8}]);
  const hist=labels.filter(e=>e.action.field==='$submit');
  assert.ok(hist.every(e=>e.history.length===2 && e.history[1].value==='B'));
  assert.equal(hist.length,allocation[0].submitSlots);
  assert.deepEqual([labels.length,allocation[0].unique,allocation[0].minCopies,allocation[0].maxCopies],[8,3,2,3]);
  assert.ok(labels.every(e=>e.observation.fields.map(f=>f.value).join() === steps[e.history.length].before.join()));
});
