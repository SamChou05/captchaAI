'use strict';

const test = require('node:test');
const assert = require('node:assert/strict');
const {ballotsFor, vote} = require('./fusion.cjs');

test('use plurality, skip abstentions and resolve equal counts in input priority order', () => {
  assert.deepEqual(vote([null,null,null], 'initial'), {value:'initial', pattern:'none'});
  assert.deepEqual(vote([null,'x',null], ''), {value:'x', pattern:'one'});
  assert.deepEqual(vote([null,'x','x'], ''), {value:'x', pattern:'twoAgree'});
  assert.deepEqual(vote(['A',null,'a'], ''), {value:'A', pattern:'twoDisagree'});
  assert.deepEqual(vote(['1','2','2'], ''), {value:'2', pattern:'threeMajority'});
  assert.deepEqual(vote(['1','2','3'], ''), {value:'1', pattern:'threeDifferent'});
  assert.deepEqual(vote(['x','x','x'], ''), {value:'x', pattern:'threeUnanimous'});
  assert.deepEqual(vote([null,'relay','whole'], ''), {value:'relay', pattern:'twoDisagree'});
});

test('require an accepted proposal and a nonempty captured value', () => {
  const predictions = {blank:'', whitespace:'  ', unattempted:'default', rejected:'x', confirmed:'default', final:' 2 '};
  const row = {schema:Object.keys(predictions).map(name => ({name,label:name})), snapshot:{predictions}};
  const steps = ['blank','whitespace','confirmed','final'].map(field => ({accepted:true,action:{field}}));
  steps.push({accepted:false,action:{field:'rejected'}}, {accepted:false,action:{field:'final'}});
  assert.deepEqual(ballotsFor(row, steps), {blank:null,whitespace:null,unattempted:null,rejected:null,confirmed:'default',final:' 2 '});
});
