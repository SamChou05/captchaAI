// Offline browser QA. Python 3 and playwright-core with chromium-headless-shell.
const {chromium}=require('playwright-core');
const {execFileSync}=require('node:child_process');
process.chdir(__dirname);
const fs=require('node:fs');
const path=require('node:path');
const assert=require('node:assert/strict');
const {pathToFileURL}=require('node:url');
const base=pathToFileURL(path.resolve('index.html')).href;
const questions=Object.fromEntries(fs.readFileSync('blind/questions.jsonl','utf8').trim().split('\n').map(JSON.parse).map(q=>[q.id,q]));
const key=JSON.parse(execFileSync('python3',['-c', "import csv,json; print(json.dumps({r['id']:r for r in csv.DictReader(open('key.csv'))}))"]));
const dir=fs.mkdtempSync(path.join(require('node:os').tmpdir(),'wait-pilot-check-'));
const tried=new Set();
let issues=[];
let globalBrowser;
async function open(viewport){
  const page=await globalBrowser.newPage({viewport,acceptDownloads:true});
  page.on('pageerror',e=>issues.push(String(e)));
  page.on('request',r=>{if(!/^(blob:|file:)/.test(r.url()))issues.push(r.url())});
  await page.goto(base);
  return page;
}
async function exportRecord(page, name) {
  const [download]=await Promise.all([page.waitForEvent('download'),page.click('#export')]);
  const target=path.resolve(dir,name+'.json');
  await download.saveAs(target);
  return JSON.parse(fs.readFileSync(target));
}
async function full(form) {
  const vp=form==0?{width:320,height:568}:{width:390,height:750};
  const page=await open(vp);
  assert.equal(await page.evaluate(()=>run),null);
  await page.evaluate(n=>{let orig=Math.random;Math.random=()=>{Math.random=orig;return n/4+.01}},form);
  await page.click('#agree');
  const expected=fs.readFileSync('blind/instructions.txt','utf8').trim();
  assert((await page.locator('body').innerText()).includes(expected));
  await page.selectOption('#experience','new');
  await page.click('#start');
  for(let k=0;k<12;k++){
    assert.equal(await page.locator('#unsure').count(),0);
    assert.equal(await page.locator('.proposal').count(),0);
    const id=await page.evaluate(()=>current.id);
    tried.add(id);
    const q=questions[id];
    assert.equal(await page.locator('.goal .value').textContent(),q.goal);
    assert.equal(await page.locator('.details').textContent(),q.context);
    await page.click('#reveal');
    assert.equal(await page.locator('.proposal .value').textContent(),q.proposal);
    const edge=await page.locator('#unsure').boundingBox();
    assert(edge.y+edge.height<=vp.height,JSON.stringify({id,edge}));
    const ans=key[id].answer;
    await page.click('#'+ans);
    if(ans==='correct') {
      const opts=await page.locator('.revision-stack button').allInnerTexts();
      assert(opts.includes(q.proposal));
      assert(opts.includes(key[id].intended_edit));
      await page.getByRole('button',{name:key[id].intended_edit,exact:true}).click();
    }
  }
  const r=await exportRecord(page,'record'+form);
  assert.equal(r.form,form);
  assert.equal(r.prior_exposure,'new');
  assert.equal(r.trials.length,12);
  assert.equal(new Set(r.trials.map(q=>key[q.id].scene)).size,12);
  assert.equal(r.trials.filter(q=>q.choice==='accept').length,6);
  r.trials.forEach((q,i)=>{
    assert.equal(q.order,i+1);
    assert.equal(q.choice,key[q.id].answer);
    if(q.choice==='correct')assert.equal(q.revision,key[q.id].intended_edit);
    assert(q.response_ms>=0&&q.response_ms<8000);
    assert(q.read_ms>=0);
    assert(q.goal_to_choice_ms>=q.response_ms);
  });
  await page.click('#erase');
  assert.equal(await page.evaluate(()=>run),null);
  assert.equal(await page.locator('#export').count(),0);
  await page.close();
}
async function failures() {
  const page=await open({width:1280,height:860});
  await page.click('#decline');
  assert.equal(await page.evaluate(()=>run),null);
  await page.reload();await page.click('#agree');await page.click('#start');
  await page.click('#reveal');
  await page.waitForSelector('#next',{timeout:12000});
  await page.click('#next');await page.click('#reveal');
  await page.evaluate(()=>{
    Object.defineProperty(document,'hidden',{configurable:true,get:()=>true});
    document.dispatchEvent(new Event('visibilitychange'));
    delete document.hidden;
  });
  await page.click('#next');await page.click('#reveal');await page.click('#unsure');
  await page.click('#reveal');await page.click('#correct');await page.click('#hold');
  for(let i=4;i<12;i++){await page.click('#reveal');await page.click('#accept');}
  const r=await exportRecord(page,'failures');
  assert.deepEqual(r.trials.slice(0,4).map(q=>q.choice),['timeout','interrupted','unsure','correct']);
  assert.equal(r.trials[0].response_ms,null);assert.equal(r.trials[1].response_ms,null);
  assert(Number.isInteger(r.trials[2].response_ms));
  assert.equal(r.trials[3].revision,null);
  await page.reload();
  assert.equal(await page.evaluate(()=>run),null);
  await page.click('#agree');await page.click('#start');await page.click('#reveal');
  await page.click('#quit');
  assert.equal(await page.evaluate(()=>run),null);
  await page.close();
}
(async()=>{
 globalBrowser=await chromium.launch({headless:true,timeout:15000});
 try {await Promise.all([full(0),full(1),full(2),full(3),failures()]);assert.equal(tried.size,48);assert.deepEqual(issues,[]);const files=fs.readdirSync(dir).map(f=>path.resolve(dir,f));
   const scores=JSON.parse(execFileSync('python3',['score.py',...files]));
   assert.equal(scores.first_time_sessions,4);
   assert.equal(scores.all_trials_of_first_time_sessions.pass_rate_all_trials,1);
   assert.equal(scores.all_trials_of_first_time_sessions.intended_final_edit_rate,1);
   assert.equal(scores.all_trials_all_sessions.responses.timeout,1);
   assert.equal(scores.all_trials_all_sessions.responses.interrupted,1);
   console.log('Verified all cases, controls and scoring with scripted choices.');}
 finally {await globalBrowser.close();fs.rmSync(dir,{recursive:true,force:true});}
})().catch(e=>{console.error(e);process.exitCode=1});
