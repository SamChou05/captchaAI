// Run against the actual offline file with an installed playwright-core and Chromium.
const { chromium } = require('playwright-core');
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const {pathToFileURL} = require('node:url');
const [file, executablePath, screenshot] = process.argv.slice(2);
async function main(){
  const browser=await chromium.launch({executablePath,headless:true,args:['--disable-background-networking']});
  try {
    for (const [width,height] of [[320,568],[390,844],[844,390],[1366,800]]){
      const context=await browser.newContext({viewport:{width,height},offline:true,hasTouch:true});
      const page=await context.newPage(), errors=[];
      page.on('pageerror',e=>errors.push(String(e)));
      page.on('request',r=>{if(/^https?:/.test(r.url()))errors.push('network request')});
      await page.goto(pathToFileURL(file).href);
      const el=id=>page.locator('#'+id);
      const ready=()=>page.locator('#keep:enabled').waitFor({state:'visible'});
      for(let i=0;i<8;i++){
        await ready();
        const b=await el('photo').boundingBox(), f=await el('frame').boundingBox();
        assert(Math.abs(b.width-f.width)<1 && Math.abs(b.height-f.height)<1,'marker frame');
        assert(b.x>=0 && b.x+b.width<=width);
        const skip=await el('skip').boundingBox();
        assert(skip.y+skip.height<=height,'actions above fold');
        if(screenshot && width===390 && i===0)await page.screenshot({path:screenshot});
        assert(await el('save').isDisabled());
        if(i===1)await el('keep').tap();
        else if(i===2)await el('unsure').click();
        else if(i===3)await el('skip').click();
        else if(i===4){
          await el('photo').focus();
          await page.keyboard.press('ArrowRight');
          await page.keyboard.press('Enter');
        }else {
          await page.touchscreen.tap(b.x+b.width*.24,b.y+b.height*.61);
          assert(await el('ring').isVisible());
        }
        assert(await el('choices').isHidden());
        // A second photo tap cannot silently log a second answer.
        await page.touchscreen.tap(b.x+b.width/2,b.y+b.height/2);
        if(i!==7)await el('another').click();
      }
      assert(await el('another').isHidden());
      await page.locator('summary').click();
      assert(await el('save').isDisabled());
      await el('agree').check();
      const [download]=await Promise.all([page.waitForEvent('download'),el('save').click()]);
      const {responses}=JSON.parse(await fs.readFile(await download.path(),'utf8'));
      assert.equal(responses.length,8);
      assert.equal(new Set(responses.map(x=>x.photo)).size,8);
      assert.deepEqual(responses.slice(0,5).map(x=>x.action),['remove','keep','unsure','skip','remove']);
      assert(responses.every(x=>Number.isInteger(x.ms)&&x.ms>=0));
      assert(Math.abs(responses[0].point[0]-.24)<.02 && Math.abs(responses[0].point[1]-.61)<.02);
      assert.deepEqual(responses[4].point,[.525,.5]);
      assert.equal(responses[4].method,'keyboard');
      await el('clear').click();
      await el('agree').check();
      assert(await el('save').isDisabled());
      await page.reload();await ready();
      assert(await el('save').isDisabled());
      assert.deepEqual(errors,[]);
      console.log(width,height,'passed');
      await context.close();
    }
  } finally {await browser.close()}
}
main().catch(e=>{console.error(e);process.exitCode=1});
