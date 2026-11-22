// Exercise only the local generated HTML, in an isolated offline browser.
const fs = require('node:fs');
const { chromium } = require('playwright-core');

function snapshot(){
  const visible=[];
  const states=[];
  for (const el of document.querySelectorAll('body *')){
    const style=getComputedStyle(el);
    if(!el.getClientRects().length || style.visibility==='hidden' || style.opacity==='0')continue;
    visible.push(el.tagName);
    if ('value' in el || el.hasAttribute('aria-expanded') || el.tagName==='DETAILS') {
      states.push([el.tagName,el.value,el.checked,el.selectedIndex,el.getAttribute('aria-expanded'),el.open]);
    }
  }
  return {tree:JSON.stringify(visible), text:document.body.innerText, state:JSON.stringify(states),
          markup:document.body.innerHTML, active:document.activeElement.tagName};
}

async function trial(browser,html){
  const ctx=await browser.newContext({offline:true,acceptDownloads:false,serviceWorkers:'block',viewport:{width:1440,height:900}});
  await ctx.route('**/*',route=>route.abort());
  const page=await ctx.newPage();
  const errs=[];
  let dialog=false;
  page.on('dialog',async d=>{dialog=true;await d.dismiss()});
  page.on('pageerror',e=>errs.push(e.name));
  try{
    await page.setContent(html,{waitUntil:'domcontentloaded',timeout:2000});
    const el=page.locator('[id=interact1]').first();
    if(!(await el.count()))return {status:'missing'};
    const info=await el.evaluate(e=>({tag:e.tagName,type:e.type}));
    await el.evaluate(e=>e.scrollIntoView());
    const box=await el.boundingBox();
    if(!box)return {status:'hidden'};
    const a=await page.evaluate(snapshot);
    await page.mouse.click(box.x+box.width/2,box.y+box.height/2);
    await page.waitForTimeout(200);
    const b=await page.evaluate(snapshot);
    const native=['SELECT','INPUT','TEXTAREA'].includes(info.tag) && b.active===info.tag;
    const semantic=dialog || native || a.tree!==b.tree || a.text!==b.text || a.state!==b.state;
    return {status:'ok',native,dialog,text:a.text!==b.text,tree:a.tree!==b.tree,
            value:a.state!==b.state,markup:a.markup!==b.markup,semantic,errors:errs.length};
  } catch(e){
    return {status:'error',type:e.name};
  } finally {await ctx.close();}
}
async function main(){
  const browser=await chromium.launch({executablePath:process.env.CHART_BROWSER,headless:true});
  const tasks=[];
  for(const r of JSON.parse(fs.readFileSync('manifest.json','utf8'))){
    for(const kind of ['direct','mark']){
      const fn='data/'+r[kind][0].replace('/0_source.png','.html');
      tasks.push({id:r.id,kind,fn});
    }
  }
  const results=[];
  try{
    for(let i=0;i<tasks.length;i+=4){
      const batch=await Promise.all(tasks.slice(i,i+4).map(async({id,kind,fn})=>
        ({id,kind,...await trial(browser,fs.readFileSync(fn,'utf8'))})));
      results.push(...batch);
    }
    fs.writeFileSync('dom.json',JSON.stringify(results));
  } finally {await browser.close();}
}
main().catch(e=>{console.error(e);process.exit(1);});
