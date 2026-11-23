'use strict';

const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const os=require('node:os');
const path=require('node:path');
const {createHash}=require('node:crypto');
const test=require('node:test');
const {listen,closeServer}=require('../../../relay/tests/browser_fixture.cjs');
const {launchChromium,benchmarkServer,openTrip}=require('../browser.cjs');
const {keyFor,balance}=require('../model-study.cjs');
const {collectAndReplay,batches,validate}=require('./collection.cjs');
const sha=x=>createHash('sha256').update(x).digest('hex');

test('skip nonmanifest seeds and preserve original maximum batch size',()=>{
  const trips=[101,102,103,104,105,108,109].map(i=>[i,sha(String(i))]);
  assert.deepEqual(batches(trips).map(xs=>xs.map(x=>x[0])),[[101,102,103,104],[105],[108,109]]);
  assert.throws(()=>batches(trips.slice().reverse()),/increase/);
  assert.throws(()=>batches([trips[0],trips[0]]),/Duplicate/);
});

test('stateless relay requests, genuine native checkpoint replay, partial outcomes and resume',async()=>{
  const directory=await fs.mkdtemp(path.join(os.tmpdir(),'flight-multicollection-test-'));
  const server=benchmarkServer();
  const origin='http://127.0.0.1:'+await listen(server);
  const browser=await launchChromium();
  let opened=0;
  const watched={newContext:async options=>{opened++;return browser.newContext(options);}};
  try{
    const seeds=[119101,119102,119103,119104],trips=[];
    for(const seed of seeds){
      const trip=await openTrip(browser,origin,seed,'train');
      try{trips.push([seed,sha(keyFor(trip.goal))]);}finally{await trip.close();}
    }
    // Two terminated before submitting. The first explicitly invalid proposal
    // has a prompt and observation but contributes no executed native label.
    const mode=new Map(trips.map((pair,i)=>[pair[1],i]));
    const worker={request:async({examples})=>({actions:examples.map(e=>{
      const s=e.observation;
      if(mode.get(sha(keyFor(e.goal)))===0)return 'not-an-action';
      if(mode.get(sha(keyFor(e.goal)))===1)return s.oneWay?'oneWay':'roundTrip';
      if(!s.from)return 'from';
      if(!s.to)return 'to';
      if(!s.departure)return 'departure';
      return 'submit';
    })})};
    const run=arm=>collectAndReplay({browser:watched,origin,worker,directory,arm,cohort:'smoke',trips});
    const a=await run('whole'),b=await run('relay');
    assert.equal(opened,16,'Each arm has four uninterrupted native actor forms plus four fresh audit forms');
    for(const x of [a,b]){
      assert.equal(x.metrics.attempts,4);assert.equal(x.metrics.replay.verified,4);
      assert.equal(x.metrics.nativeBudgetMsPerTrip,60000);
      assert.equal(x.metrics.initialBatchSizeByTrip[4],4);
      assert.equal(x.metrics.nativeDeadlineExpiries,0);
      assert.deepEqual(x.rows.map(r=>r.end),['invalid-action','repeated-no-op','submitted','submitted']);
      assert.equal(x.rows[0].decisions.length,1);assert.equal(x.rows[0].segments.length,0);
      assert.equal(x.rows[0].replay.actionsReplayed,0);
      assert.equal(x.rows[1].replay.actionsReplayed,3);
      assert.equal(x.rows[2].replay.rawReward,x.rows[2].rawReward);
      assert.equal(x.rows[2].replay.comparison,'submitted-reward');
    }
    assert.deepEqual(a.rows[2].decisions.map(d=>d.history),[[],['from'],['from','to'],['from','to','departure']]);
    assert.deepEqual(b.rows[2].decisions.map(d=>d.history),[[],['from'],[],['departure']]);
    assert.equal(b.rows[2].replay.checkpointsVerified,2);
    assert.equal(a.rows[2].replay.checkpointsVerified,1);
    const bad=structuredClone(b.rows[2]);bad.decisions[2].history=['from','to'];
    assert.throws(()=>validate(bad,2,trips[2][1]),/history/);
    const matched=balance(a.rows,b.rows);
    assert.equal(matched.solo.length,11);assert.equal(matched.stitched.length,11);
    const again=await collectAndReplay({browser:watched,origin,worker:{request:async()=>{throw new Error('Unexpected cache miss');}},
      directory,arm:'relay',cohort:'smoke',trips});
    assert.deepEqual(again,b);assert.equal(opened,16);
  }finally{try{await browser.close();}finally{await closeServer(server);await fs.rm(directory,{force:true,recursive:true});}}
});
