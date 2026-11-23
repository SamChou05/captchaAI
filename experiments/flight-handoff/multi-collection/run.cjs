'use strict';

const assert = require('node:assert/strict');
const {execFileSync} = require('node:child_process');
const {createHash} = require('node:crypto');
const fs = require('node:fs/promises');
const path = require('node:path');
const {benchmarkServer, launchChromium, openTrip} = require('../browser.cjs');
const {balance, collectPhase, fit, keyFor, languageWorker, save, warmup} = require('../model-study.cjs');
const {listen, closeServer} = require('../../../relay/tests/browser_fixture.cjs');

const base = path.resolve(__dirname,'..');
const archive = process.env.FLIGHT_ARCHIVED_STUDY || path.join(base,'.local/model-study/main-da6b7d422e97');
const lock = path.join(__dirname,'design.lock.json');
const sha = s => createHash('sha256').update(s).digest('hex');
const goalSha = goal => sha(keyFor(goal));
const read = async filename => JSON.parse(await fs.readFile(filename,'utf8'));
const phases = {a:710001,b:720001,c:730001};
const seeds = [7,17,27];
const arms = ['whole','relay'];
const testCount = 1325;
const panelSize = 375;
const archivedName = (arm,seed) => (arm === 'whole' ? 'solo-' : 'stitched-')+seed;

async function snapshots(browser,origin,seeds,mode) {
  // Read only the generated request before closing the still-blank browser. No
  // action, model inference, or task reward enters sampling and rejection.
  return Promise.all(seeds.map(async id => {
    const trip = await openTrip(browser,origin,id,mode);
    try { return [id,goalSha(trip.goal)]; } finally { await trip.close(); }
  }));
}

async function sample(start,n,seen,get) {
  const chosen=[],rejected=[];
  let candidate=start;
  while (chosen.length<n) {
    const ids=Array.from({length:Math.min(6,n-chosen.length)},(_,i)=>candidate+i);
    const found=await get(ids);
    assert.deepEqual(found.map(pair => pair[0]),ids);
    for (const [id,h] of found) {
      assert.match(h,/^[0-9a-f]{64}$/);
      if (seen.has(h)) rejected.push([id,h]);
      else { seen.add(h); chosen.push([id,h]); }
    }
    candidate+=ids.length;
    assert.ok(candidate-start<10*n+100,'Excessive rejection; inspect the seed stream');
  }
  return {chosen,rejected};
}

function verifyCohorts(design) {
  const prior=new Set(design.priorGoalHashes);
  assert.equal(prior.size,design.priorGoalHashes.length);
  const ids=new Set();
  for (const [name,pairs] of [...Object.entries(design.training),['evaluation',design.evaluation]]) {
    assert.equal(pairs.length,name==='evaluation'?testCount:48);
    assert.ok(pairs.every(([id],i)=>Number.isSafeInteger(id)&&(!i||id>pairs[i-1][0])));
    for (const [id,h] of pairs) {
      assert.match(h,/^[0-9a-f]{64}$/);
      assert.ok(!ids.has(id) && !prior.has(h),'Repeated or previously used trip');
      ids.add(id); prior.add(h);
    }
  }
  assert.deepEqual(Object.keys(design.training),Object.keys(phases));
  assert.deepEqual(design.fitSeeds,seeds);
  assert.equal(design.panelSize,panelSize);
}

async function inputs() {
  const files=['design.md','run.cjs','collection.cjs','analyze.py','../browser.cjs','../model-study.cjs','../language.py',
    '../stitch.cjs','../language-requirements.txt','../package-lock.json','../../paired_inference.py',
    '../../../relay/tests/browser_fixture.cjs','../history-ablation.lock.json','../results/qwen-flight/summary.json'];
  const inputSha256={};
  for (const f of files) inputSha256[f]=sha(await fs.readFile(path.resolve(__dirname,f)));
  const original=await read(path.join(base,'results/qwen-flight/summary.json'));
  assert.deepEqual(original.spec.design.fitSeeds,seeds);
  assert.equal(original.spec.actionBudget,12);
  for (const arm of arms) for (const seed of seeds) {
    const n=archivedName(arm,seed), dir=path.join(archive,'adapters',n);
    const metrics=await read(path.join(dir,'training.json'));
    const previous=original.training.fits[n];
    for (const k of ['seed','model_revision','examples','updates','examples_seen','trainable_parameters']) {
      assert.equal(metrics[k],previous[k]);
    }
    for (const f of ['adapters.safetensors','adapter_config.json']) inputSha256[n+'/'+f]=sha(await fs.readFile(path.join(dir,f)));
  }
  return {original,inputSha256};
}

async function previousGoals(browser,origin) {
  const sections={};
  // Regenerate earlier model and scripted requests without loading their scores.
  for (const [name,start,n,mode] of [
    ['publishedTrain',41001,48,'train'],['publishedTest',51001,72,'test'],
    ['modelDevTrain',42001,2,'train'],['modelDevTest',52001,2,'test'],
    ['scriptedTrain',101,32,'train'],['scriptedTest',23001,48,'test'],
    ['scriptedDevTrain',7010,4,'train'],['scriptedDevTest',9010,4,'test'],
    ['nativeSmoke2026',2026,1,'test'],['nativeSmoke4',4,1,'test'],
    ['collectionHarnessDev',119101,4,'train']]) {
    const section=[];
    for (let i=0;i<n;i+=6) {
      const ids=Array.from({length:Math.min(6,n-i)},(_,j)=>start+i+j);
      section.push(...(await snapshots(browser,origin,ids,mode)).map(p=>p[1]));
    }
    sections[name]=section;
  }
  const historyLock=await read(path.join(base,'history-ablation.lock.json'));
  assert.deepEqual(historyLock.goalsSha256ByTrip.map(([id])=>id),Array.from({length:72},(_,i)=>61001+i));
  sections.previousFollowup=historyLock.goalsSha256ByTrip.map(p=>p[1]);
  const dir=path.join(base,'.local/reference');
  const examples=(await fs.readdir(dir)).filter(n=>/^flight\.Alaska-auto_\d+\.json$/.test(n)).sort();
  assert.equal(examples.length,10,'Restore the ten documented public human reference files before locking');
  sections.publicDemonstrations=[];
  for (const f of examples) sections.publicDemonstrations.push(goalSha(JSON.parse((await read(path.join(dir,f))).utterance)));
  sections.modelWarmup=[goalSha({'Ticket Type':'One-way','Departure City':'Austin','Destination City':'Flagstaff',
    'Departure Day':8,Passengers:2,'Seat type':'Coach'})];
  // Four handcrafted instruction cards from the original prompt-development
  // scratch scripts, and one fully specified scripted policy unit-test card.
  sections.handwrittenDevelopment=[
    ['Seattle','Boston',4,7,2,'First'],['Las Vegas','Baltimore',23,null,2,'Coach'],
    ['Boston','Austin',10,20,1,'Coach'],['Austin','Denver',9,null,3,'First'],
    ['Austin','Denver',5,11,3,'First'],
  ].map(([from,to,departure,returning,party,seat])=>goalSha({'Ticket Type':returning===null?'One-way':'Return flight',
    'Departure City':from,'Destination City':to,'Departure Day':departure,Passengers:party,'Seat type':seat,
    ...(returning===null?{}:{'Returning Day':returning})}));
  return sections;
}

async function makeLock(browser,origin,source) {
  const old=await previousGoals(browser,origin);
  const seen=new Set(Object.values(old).flat());
  const priorGoalHashes=[...seen].sort(),training={},rejections={};
  for (const [name,start] of Object.entries(phases)) {
    const part=await sample(start,48,seen,ids=>snapshots(browser,origin,ids,'train'));
    training[name]=part.chosen; rejections[name]=part.rejected;
  }
  const test=await sample(810001,testCount,seen,ids=>snapshots(browser,origin,ids,'test'));
  rejections.evaluation=test.rejected;
  const design={study:'multi-collection-flight-v1',sourceBenchmark:'bed526657a62a64a163f80deb4a8627cb63871a3',
    teacherRevision:source.original.teacher.revision,studentRevision:source.original.student.revision,
    actionBudget:12,segmentSize:2,nativeEpisodeSeconds:60,parallelTrips:4,fitSeeds:seeds,epochs:3,batchSize:4,
    panelSize,priorGroupSizes:Object.fromEntries(Object.entries(old).map(([k,v])=>[k,v.length])),
    priorGoalHashes,streamStarts:{...phases,evaluation:810001},rejections,training,evaluation:test.chosen,inputs:source.inputSha256};
  verifyCohorts(design);
  const data=JSON.stringify(design,null,2)+'\n';
  try { await fs.writeFile(lock,data,{flag:'wx'}); }
  catch (err) {
    if (err.code!=='EEXIST') throw err;
    assert.equal(await fs.readFile(lock,'utf8'),data,'Changes to an existing locked study require a distinct protocol');
  }
  console.log('Locked '+priorGoalHashes.length+' distinct earlier requests, 144 independent training and '+testCount+
    ' evaluation requests at '+lock+' (SHA-256 '+sha(data)+').');
}

function packets(pairs) {
  // Preserve four-way native batching inside contiguous seeded ranges. A gap
  // ends a packet; rejected cases never enter a model prompt or a denominator.
  const groups=[];
  for (const pair of pairs) {
    let g=groups.at(-1);
    if (!g||g.length===4||g.at(-1)[0]+1!==pair[0]) {g=[];groups.push(g);}
    g.push(pair);
  }
  return groups;
}

function actionCounts(actions) {
  const counts={};
  for (const action of actions) counts[action]=(counts[action]||0)+1;
  return counts;
}

function compact(policy,trace,pair) {
  assert.equal(trace.seed,pair[0]);
  assert.equal(goalSha(trace.goal),pair[1],'Screener and evaluated request differ');
  assert.equal(typeof trace.episodeTimedOut,'boolean');
  for (const [i,d] of trace.decisions.entries()) {
    assert.equal(d.session,0);
    assert.deepEqual(d.history,trace.decisions.slice(0,i).map(s=>s.action));
  }
  return {policy,trip:trace.seed,exact:trace.end==='submitted'&&!trace.episodeTimedOut&&trace.rawReward===1,
    end:trace.end,episodeTimedOut:trace.episodeTimedOut,rawReward:trace.rawReward,decisions:trace.decisions.length};
}

async function tryRead(file) {
  try {return await read(file);} catch (err) {if (err.code==='ENOENT') return null;throw err;}
}

async function evaluate(directory,browser,origin,worker,policy,trips) {
  await warmup(worker,policy);
  const result=[];
  const root=path.join(directory,'evaluation',policy);
  await fs.mkdir(root,{recursive:true});
  for (const group of packets(trips)) {
    const checkpoint=path.join(root,group[0][0]+'.json');
    let saved=await tryRead(checkpoint);
    if (!saved) {
      // Cache a complete fixed packet atomically; interruptions can replay the
      // packet at the same batch shape rather than reshuffling leftover cases.
      const tmp=await fs.mkdtemp(path.join(root,'pending-'));
      try {
        const traces=await collectPhase({directory:tmp,browser,origin,worker,phase:'raw',adapter:policy,
          start:group[0][0],count:group.length,width:12,mode:'test'});
        saved={group,traces};
        for (const [i,t] of traces.entries()) compact(policy,t,group[i]);
        await save(checkpoint,saved);
      } finally {await fs.rm(tmp,{recursive:true,force:true});}
    }
    assert.deepEqual(saved.group,group);
    assert.equal(saved.traces.length,group.length);
    result.push(...saved.traces.map((r,i)=>compact(policy,r,group[i])));
  }
  console.error(policy+' evaluated on '+result.length+' fresh trips');
  return result;
}

async function installArchived(directory) {
  const dest=path.join(directory,'adapters');
  await fs.mkdir(dest,{recursive:true});
  for (const arm of arms) for (const seed of seeds) {
    const from=path.resolve(archive,'adapters',archivedName(arm,seed));
    const to=path.join(dest,'archived-'+arm+'-'+seed);
    try {await fs.symlink(from,to,'dir');} catch (err) {if(err.code!=='EEXIST') throw err;}
    assert.equal(await fs.realpath(to),await fs.realpath(from));
  }
}

async function execute(browser,origin,source) {
  const design=await read(lock);
  verifyCohorts(design);
  assert.deepEqual(design.inputs,source.inputSha256,'Model, benchmark, runtime, or protocol source changed since locking');
  const directory=path.join(base,'.local','multi-collection-'+sha(JSON.stringify(design)).slice(0,16));
  await save(path.join(directory,'design.json'),design);
  await installArchived(directory);
  const {collectAndReplay}=require('./collection.cjs');
  const training={}, collection={};
  let worker=languageWorker('teacher',directory);
  try {
    assert.equal((await worker.request({op:'ping'})).revision,design.teacherRevision);
    await warmup(worker,'base');
    for (const [cohort,trips] of Object.entries(design.training)) {
      const pair={};
      const stats={};
      for (const arm of arms) {
        const {rows,metrics}=await collectAndReplay({directory,browser,origin,worker,cohort,arm,trips});
        assert.deepEqual(rows.map(r=>[r.seed,goalSha(r.goal)]),trips);
        assert.equal(metrics.replay.diverged,0,cohort+' '+arm+': inspect recorded replay divergence before using labels');
        assert.equal(metrics.replay.verified,trips.length);
        pair[arm]=rows;
        const allActions=rows.flatMap(row=>row.segments.flatMap(segment=>segment.steps.map(step=>step.action)));
        stats[arm]={...metrics,executedActionCounts:actionCounts(allActions),
          exactNativeReplays:rows.filter(row=>row.end==='submitted'&&!row.episodeTimedOut&&row.rawReward===1&&
            row.replay.comparison==='submitted-reward'&&row.replay.rawReward===1&&row.replay.verified).length};
      }
      const matched=balance(pair.whole,pair.relay);
      assert.equal(matched.solo.length,matched.stitched.length);
      assert.ok(matched.solo.length>0);
      training[cohort]={whole:matched.solo,relay:matched.stitched};
      collection[cohort]={...stats,matchedLabelsPerArm:matched.solo.length,
        retainedActionCounts:Object.fromEntries(arms.map(arm=>[arm,actionCounts(training[cohort][arm].map(e=>e.action))])),
        byTrip:matched.perTrip,trainingExamplesSha256:{whole:sha(JSON.stringify(matched.solo)),relay:sha(JSON.stringify(matched.stitched))}};
      await save(path.join(directory,'training-'+cohort+'.json'),training[cohort]);
    }
    await save(path.join(directory,'collection.json'),collection);
  } finally {await worker.close();}
  worker=languageWorker('student',directory);
  try {
    assert.equal((await worker.request({op:'ping'})).revision,design.studentRevision);
    const fitted={};
    for (const cohort of Object.keys(phases)) for (const seed of seeds) {
      for (const arm of arms) {
        const policy=cohort+'-'+arm+'-'+seed;
        const m=await fit(worker,directory,policy,seed,training[cohort][arm]);
        assert.equal(m.model_revision,design.studentRevision);
        assert.equal(m.updates,3*Math.ceil(training[cohort][arm].length/4));
        assert.equal(m.examples_seen,3*training[cohort][arm].length);
        fitted[policy]={...m,weightsSha256:sha(await fs.readFile(path.join(directory,'adapters',policy,'adapters.safetensors')))};
      }
    }
    await save(path.join(directory,'fits.json'),fitted);
    const policies=['base',...seeds.flatMap(s=>arms.map(arm=>'archived-'+arm+'-'+s)),...Object.keys(fitted)];
    const all=[];
    for (const policy of policies) {
      const trips=policy==='base'||policy.startsWith('archived-')?design.evaluation:design.evaluation.slice(0,panelSize);
      all.push(...await evaluate(directory,browser,origin,worker,policy,trips));
    }
    assert.equal(all.length,16025);
    await save(path.join(directory,'scores.json'),all);
    execFileSync('python3',[path.join(__dirname,'analyze.py'),directory,path.join(base,'results/qwen-flight-multi-collection')],{stdio:'inherit'});
  } finally {await worker.close();}
}

async function main(arg) {
  if (!['--lock','--run'].includes(arg)) throw new Error('Usage: node run.cjs --lock | --run');
  const source=await inputs();
  const server=benchmarkServer();
  const origin='http://127.0.0.1:'+await listen(server);
  let browser;
  try {
    browser=await launchChromium();
    if (arg==='--lock') await makeLock(browser,origin,source);
    else await execute(browser,origin,source);
  } finally {try {if(browser) await browser.close();} finally {await closeServer(server);}}
}
if (require.main===module) main(process.argv.length===3?process.argv[2]:undefined).catch(err=>{console.error(err);process.exitCode=1;});
module.exports={sample,packets,goalSha,compact,evaluate,verifyCohorts};
