// Recreate actual review and revision screenshots from pilot/index.html.
// Install playwright-core and its chromium-headless-shell in a temporary directory.
// Run with NODE_PATH pointing at that directory's node_modules and, if required,
// PLAYWRIGHT_BROWSERS_PATH pointing at its installed browsers.
const {chromium} = require('playwright-core');
const path = require('node:path');
const fs = require('node:fs');
const {pathToFileURL} = require('node:url');
const assert = require('node:assert/strict');
const crypto = require('node:crypto');
const dest = path.resolve(process.argv[2] || path.join(__dirname,'.work'));
const app = pathToFileURL(path.join(__dirname,'../pilot/index.html')).href;
const screen = path.join(dest,'screens');
const revise = path.join(dest,'revisions');
const records = [];
(async () => {
  fs.mkdirSync(screen,{recursive:true});
  fs.mkdirSync(revise,{recursive:true});
  const browser = await chromium.launch({headless:true, timeout:20000,
    executablePath:process.env.CHROME_EXECUTABLE || undefined});
  try {
    const page = await browser.newPage({viewport:{width:390,height:650},deviceScaleFactor:1});
    page.on('pageerror', err=>console.error(err));
    await page.goto(app);
    const all = await page.evaluate(()=>window.STUDY.questions);
    // Freeze only elapsed time, preserving actual layout, selection controls and rendering.
    await page.evaluate(()=>{Object.defineProperty(performance,'now',{value:()=>10});});
    for(const q of all) {
      await page.evaluate((id)=>{
        begin();
        run.choice_order=['accept','correct'];
        queue[0]=id;
        nextTrial();
        showProposal();
      },q.id);
      await page.waitForFunction(()=>document.querySelector('#correct')?.disabled===false);
      const visible=await page.locator('#app').innerText();
      for(const field of ['title','goal','context','proposal']) assert(visible.includes(q[field]));
      assert(visible.includes('8 s'));
      const bottom=await page.locator('#unsure').boundingBox();
      assert(bottom.y+bottom.height<=650);
      await page.screenshot({path:path.join(screen,q.id+'.png')});
    }
    console.log('48 actual review screens saved to',screen);
    for(const q of all) {
      const bit = crypto.createHash('sha256').update('revision-v1|'+q.id).digest()[0]&1;
      await page.evaluate(({id,bit})=>{
        begin();
        queue[0]=id;
        nextTrial();
        const rand=Math.random;
        Math.random=()=>bit ? .1 : .9;
        revision();
        Math.random=rand;
      },{id:q.id,bit});
      await page.waitForFunction(()=>document.querySelector('#option0')?.disabled===false);
      const options=await page.locator('.revision-stack button').allInnerTexts();
      records.push({id:q.id,options});
      await page.screenshot({path:path.join(revise,q.id+'.png')});
    }
    fs.writeFileSync(path.join(dest,'revision_options.jsonl'), records.map(r=>JSON.stringify(r)).join('\n')+'\n');
    console.log('48 actual revision screens saved to',revise);
  } finally {await browser.close();}
})().catch(e=>{console.error(e);process.exitCode=1});
