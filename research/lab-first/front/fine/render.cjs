const fs=require("fs");
const path=require("path");
const {chromium}=require("playwright-core");
const root=path.resolve(process.argv[2]);
const threePath=path.join(root,"viewer/node_modules/three");
const mode="oa";
const outputDir="ring";
const crypto=require("crypto");
const provenance=JSON.parse(fs.readFileSync(path.join(root,"provenance.json"),"utf8"));
const jobs=Object.entries(provenance).map(([code,p])=>{
 const hash=crypto.createHash("sha256").update("fine-phase-v1:"+p.uid).digest();
 return {code,id:p.uid,phase:360*hash.readUInt32BE(0)/2**32};
});
fs.writeFileSync("angles.json", JSON.stringify(Object.fromEntries(jobs.map(j=>[j.code,j.phase])),null,2));
const html=`<!doctype html><script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script><script type="module">
import * as T from 'three';
import {GLTFLoader} from '/examples/jsm/loaders/GLTFLoader.js';
const renderer=new T.WebGLRenderer({antialias:true,alpha:false,preserveDrawingBuffer:true});
renderer.setSize(384,384);
renderer.setClearColor(0xffffff);
const world=new T.Scene();
const light=new T.HemisphereLight(0xffffff,0xd5d9e0,1.65);
world.add(light);
const key=new T.DirectionalLight(0xfff8f1,1.6);
const fill=new T.DirectionalLight(0xebf3ff,0.8);
const camera=new T.OrthographicCamera(-1,1,1,-1,.01,100);
world.add(key,fill);
const loader=new GLTFLoader();
window.views=async(name,phase)=>{
 const obj=await loader.loadAsync('/geometry/'+name+'.glb');
 const oriented=new T.Group();
 oriented.add(obj.scene);
 oriented.traverse(x=>{
   if(x.isLight)x.visible=false;
   if(x.isMesh){
     for(const m of (Array.isArray(x.material)?x.material:[x.material])){
       m.side=T.DoubleSide;
       if(m.metalness!==undefined)m.metalness=Math.min(.18,m.metalness);
     }
   }
 });
 const box=new T.Box3().setFromObject(oriented,true);
 const c=box.getCenter(new T.Vector3()),size=box.getSize(new T.Vector3());
 oriented.position.sub(c);
 const holder=new T.Group();
 holder.add(oriented);
 const elev=${process.argv[3] === 'level' ? 0 : 10}*Math.PI/180;
 const range=Math.max(Math.hypot(size.z,size.x),size.y*Math.cos(elev)+Math.hypot(size.x,size.z)*Math.sin(elev));
 if(!(range>0))throw Error('empty bounds');
 holder.scale.setScalar(1.88/range);
 world.add(holder);
 camera.position.set(0,5*Math.sin(elev),5*Math.cos(elev));
 camera.lookAt(0,0,0);
 key.position.set(-2,3,3);
 fill.position.set(2,.7,2);
 const urls=[];
 for(let i=0;i<36;i++){
   holder.rotation.y=-(90+phase+10*i)*Math.PI/180;
   renderer.render(world,camera);
   urls.push(renderer.domElement.toDataURL('image/png').split(',')[1]);
 }
 world.remove(holder);
 holder.traverse(x=>{
   x.geometry?.dispose();
   for(const m of (x.material?(Array.isArray(x.material)?x.material:[x.material]):[])){
     for(const v of Object.values(m))if(v?.isTexture)v.dispose();
     m.dispose();
   }
 });
 return urls;
};
</script>`;
async function main(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.CHART_BROWSER,timeout:30000,args:['--enable-unsafe-swiftshader']});
 try{
  const page=await browser.newPage();
  await page.route('**/*',route=>{
    const url=new URL(route.request().url());
    if(url.origin!=='http://localhost')return route.abort();
    const key=url.pathname;
    if(key==='/') return route.fulfill({status:200,contentType:'text/html',body:html});
    if(key.startsWith('/geometry/')&&/^[a-f0-9]{32}\.glb$/.test(path.basename(key)))
      return route.fulfill({path:path.join(root,mode,path.basename(key)),contentType:'model/gltf-binary'});
    if((key.startsWith('/build/')||key.startsWith('/examples/'))&&key.endsWith('.js'))
      return route.fulfill({path:threePath+key,contentType:'application/javascript'});
    return route.abort();
  });
  page.on('pageerror',err=>console.error(err.message));
  await page.goto("http://localhost/");
  await page.waitForFunction(()=>window.views!==undefined);
  fs.mkdirSync(outputDir,{recursive:true});
  for(const [idx,{id,code,phase}]of jobs.entries()){
    const dest=path.join(outputDir,code);
    if(fs.existsSync(dest+'/35.png'))continue;
    try{
      const urls=await page.evaluate(([name,phase])=>window.views(name,phase),[id,phase]);
      fs.mkdirSync(dest,{recursive:true});
      urls.forEach((data,i)=>fs.writeFileSync(path.join(dest,i+'.png'),Buffer.from(data,'base64')));
      if(idx%5===0)console.log(idx);
    }catch(err){throw new Error(id+": "+err.message);}
  }
 }finally{await browser.close();}
}
main().catch(e=>{console.error(e);process.exit(1)});
