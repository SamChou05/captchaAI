'use strict';
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const os=require('node:os');
const path=require('node:path');
const test=require('node:test');
const {benchmarkServer,launchChromium,openTrip}=require('../browser.cjs');
const {makeTeacher}=require('../policy.cjs');
const {listen,closeServer}=require('../../../relay/tests/browser_fixture.cjs');
const {sample,packets,goalSha,compact,evaluate}=require('./run.cjs');

test('seed streams reject previously used and repeated actual instructions without consulting a grade',async()=>{
  const goals=['prior','new','new','next','last'].map(x=>goalSha({from:x}));
  const seen=new Set([goals[0]]);
  const out=await sample(80,3,seen,async ids=>ids.map(id=>[id,goals[id-80]]));
  assert.deepEqual(out.chosen.map(x=>x[0]),[81,83,84]);
  assert.deepEqual(out.rejected.map(x=>x[0]),[80,82]);
  assert.equal(seen.size,4);
  assert.equal(goalSha({b:2,a:1}),goalSha({a:1,b:2}));
  assert.notEqual(goalSha({a:2}),goalSha({a:'2'}));
});

test('fixed evaluation packets never include rejected seeds or exceed four concurrent trips',()=>{
  const ids=[10,11,12,13,14,17,18,21].map(id=>[id,'x']);
  assert.deepEqual(packets(ids).map(g=>g.map(p=>p[0])),[[10,11,12,13],[14],[17,18],[21]]);
});

test('full native evaluation reuses the entire saved packet after interruption without model calls for its cases',async()=>{
  const directory=await fs.mkdtemp(path.join(os.tmpdir(),'flight-multicohort-native-'));
  const server=benchmarkServer();
  const origin='http://127.0.0.1:'+await listen(server);
  let browser;
  try {
    browser=await launchChromium();
    const trips=[];
    for (const id of [52001,52002]) {
      const trip=await openTrip(browser,origin,id,'test');
      try{trips.push([id,goalSha(trip.goal)]);}finally{await trip.close();}
    }
    const requests=[];
    const script=makeTeacher(0);
    const worker={request:async q=>{
      requests.push(q.examples.length);
      return {actions:q.examples.map(e=>script(e.goal,e.observation))};
    }};
    const first=await evaluate(directory,browser,origin,worker,'base',trips);
    assert.equal(first.length,2);
    assert.ok(first.every(r=>r.end==='submitted'&&!r.episodeTimedOut));
    assert.ok(requests.some(n=>n===2));
    requests.length=0;
    assert.deepEqual(await evaluate(directory,browser,origin,worker,'base',trips),first);
    assert.deepEqual(requests,[1]); // only the synthetic warm-up was reissued
    const file=path.join(directory,'evaluation','base','52001.json');
    const cached=JSON.parse(await fs.readFile(file,'utf8'));
    assert.throws(()=>compact('base',cached.traces[0],[trips[0][0],'different']),/request differ/);
    cached.traces[0].decisions[1].history=[];
    assert.throws(()=>compact('base',cached.traces[0],trips[0]));
  } finally {
    try{if(browser)await browser.close();}finally{await closeServer(server);}
    await fs.rm(directory,{recursive:true,force:true});
  }
});
