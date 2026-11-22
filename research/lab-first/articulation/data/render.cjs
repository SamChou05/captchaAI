/* Offline rendering of two plausible vertical hinges. No approved axis read. */
const fs = require('fs');
const path = require('path');
const {chromium} = require('playwright-core');
const tree = path.resolve('.work/modules/node_modules/three');
const tasks = JSON.parse(fs.readFileSync('.work/jobs.json'));
const texture = process.argv.includes('--texture');
if(texture){
  const uncued = new Set(JSON.parse(fs.readFileSync('.work/hinges.json')).filter(r=>r.cause==='default').map(r=>r.id));
  for(let i=tasks.length-1;i>=0;i--) {
    if(!uncued.has(tasks[i].id)) tasks.splice(i,1);
    else tasks[i].texture=true;
  }
}
const html = `<!doctype html>
<script type="importmap">{"imports":{"three":"/build/three.module.js"}}</script>
<script type="module">
import * as T from 'three';
import { GLTFLoader } from '/examples/jsm/loaders/GLTFLoader.js';
const renderer = new T.WebGLRenderer({antialias:true, preserveDrawingBuffer:true});
renderer.setSize(260,260);
renderer.setClearColor(0xf1f3f4);
const loader = new GLTFLoader();
window.run = async function(job) {
  const obj = await loader.loadAsync('/models/'+job.asset+'/model.glb');
  const graph = obj.parser.json.extras?.flattened_graph || {};
  const selected = new Set([job.pid]);
  for (let i=0; i<Object.keys(graph).length; i++) {
    for (const [id,node] of Object.entries(graph)) {
      if (selected.has(node.parent)) selected.add(Number(id));
    }
  }
  const scene = new T.Scene();
  scene.add(obj.scene);
  const moving = [];
  obj.scene.traverse(part => {
    if (!part.isMesh) return;
    let el=part, pid=null, label=null;
    while(el && pid==null) {
      pid = el.userData.id;
      label = el.userData.label;
      el=el.parent;
    }
    const active=selected.has(Number(pid));
    if(active) moving.push(part);
    if(job.texture){
      for(const m of (Array.isArray(part.material)?part.material:[part.material])){
        m.side=T.DoubleSide;
        if(m.metalness!==undefined)m.metalness=Math.min(.15,m.metalness);
      }
      return;
    }
    const originals = Array.isArray(part.material)?part.material:[part.material];
    for (const m of originals) {
      for (const tex of Object.values(m)) if (tex?.isTexture) tex.dispose();
      m.dispose();
    }
    const hardware=['handle','handle_mount','knob','hinge'].includes(label);
    part.material = new T.MeshStandardMaterial({color:hardware?0x4a4b4f:active?0x539eca:0xc2c0b7,side:T.DoubleSide});
  });
  if (!moving.length) throw Error('no target mesh');
  const box=new T.Box3().setFromObject(scene,true);
  const size=box.getSize(new T.Vector3());
  const center=box.getCenter(new T.Vector3());
  const extent=Math.max(size.x,size.y,size.z);
  const up = new T.Vector3(0,1,0);
  const out = new T.Vector3(...job.outward);
  const right = new T.Vector3().crossVectors(up,out);
  const key = new T.DirectionalLight(0xfff4e7,2.1);
  key.position.copy(out).addScaledVector(up,1.3).addScaledVector(right,-.75);
  const fill = new T.DirectionalLight(0xcddcff,1.2);
  fill.position.copy(out).addScaledVector(right,1.6);
  scene.add(new T.HemisphereLight(0xffffff,0xc5cbe2,1.7),key,fill);
  const group=new T.Group();
  scene.add(group);
  for (const part of moving) group.attach(part);
  function pose(candidate,t) {
    const pivot=new T.Vector3(...candidate.pivot);
    group.rotation.y=candidate.rotation*t;
    group.position.copy(pivot).sub(pivot.clone().applyAxisAngle(up,candidate.rotation*t));
    scene.updateMatrixWorld(true);
  }
  // Small rotation makes depth visible. Frame all candidates together.
  const cam = new T.OrthographicCamera(-extent,extent,extent,-extent,.001*extent,20*extent);
  cam.position.copy(center).addScaledVector(out,5*extent).addScaledVector(right,1.5*extent).addScaledVector(up,1.35*extent);
  cam.lookAt(center);
  cam.updateMatrixWorld();
  if(job.texture){
    const shots=[];
    for(let k=0;k<3;k++){
      if(k>0) obj.scene.visible=false;
      const target = k===0 ? scene : group;
      const b=new T.Box3().setFromObject(target,true);
      const c=b.getCenter(new T.Vector3()),s=b.getSize(new T.Vector3());
      const half=Math.max(s.x,s.y,s.z)*.56;
      cam.position.copy(c).addScaledVector(out,(k===2?-5:5)*extent);
      cam.lookAt(c);
      cam.left=-half;cam.right=half;cam.bottom=-half;cam.top=half;
      cam.updateProjectionMatrix();
      const neutral = k===2 ? out.clone().negate() : out;
      key.position.copy(neutral).addScaledVector(up,1.3);
      fill.position.copy(neutral);
      renderer.render(scene,cam);
      shots.push(renderer.domElement.toDataURL('image/png').split(',')[1]);
    }
    scene.traverse(el=>{el.geometry?.dispose();el.material?.dispose()});
    return [shots];
  }
  const view=new T.Box3();
  for (const p of job.poses) for(const t of [0,.5,1]){
    pose(p,t);
    scene.traverse(el=>{
      if(!el.isMesh)return;
      const mat=new T.Matrix4().multiplyMatrices(cam.matrixWorldInverse,el.matrixWorld);
      el.geometry.computeBoundingBox();
      view.union(el.geometry.boundingBox.clone().applyMatrix4(mat));
    });
  }
  const c=view.getCenter(new T.Vector3()),s=view.getSize(new T.Vector3());
  const half=Math.max(s.x,s.y)*.55;
  cam.left=c.x-half;cam.right=c.x+half;cam.top=c.y+half;cam.bottom=c.y-half;
  cam.updateProjectionMatrix();
  const frames=[];
  for (const p of job.poses){
    const sequence=[];
    for (let t=0;t<9;t++){
      pose(p,t/8);
      renderer.render(scene,cam);
      sequence.push(renderer.domElement.toDataURL('image/png').split(',')[1]);
    }
    frames.push(sequence);
  }
  scene.traverse(el=>{el.geometry?.dispose();el.material?.dispose()});
  return frames;
}
</script>`;

async function main() {
  const browser = await chromium.launch({
    executablePath: process.env.STUDY_BROWSER,
    headless:true,
    args:['--enable-unsafe-swiftshader']
  });
  try {
    const context=await browser.newContext();
    await context.route('**/*',async route=>{
      const url=new URL(route.request().url());
      if(url.protocol==='blob:')return route.continue();
      if(url.host!=='study.local')return route.abort();
      const name=url.pathname.slice(1);
      if(!name)return route.fulfill({contentType:'text/html',body:html});
      if(/^models\/A[0-9]+\/model\.glb$/.test(name))return route.fulfill({path:path.resolve('.work',name),contentType:'model/gltf-binary'});
      if(name.endsWith('.js'))return route.fulfill({path:path.join(tree,name),contentType:'text/javascript'});
      return route.abort();
    });
    const page=await context.newPage();
    await page.goto('http://study.local/');
    await page.waitForFunction(()=>window.run!==undefined);
    const errors=[];
    for (const job of tasks) {
      const dir=path.join(texture?'.work/textures':'.work/frames',job.id);
      if (fs.existsSync(path.join(dir,'1_8.png'))) continue;
      try {
        const sequences=await page.evaluate(job=>window.run(job),job);
        fs.mkdirSync(dir,{recursive:true});
        for (let j=0;j<sequences.length;j++) for(let t=0;t<sequences[j].length;t++)
          fs.writeFileSync(path.join(dir,j+'_'+t+'.png'),Buffer.from(sequences[j][t],'base64'));
        console.log(job.id);
      } catch (e) {errors.push([job.id,String(e)]);}
    }
    fs.writeFileSync('.work/render_errors.json',JSON.stringify(errors));
    if(errors.length) throw Error('Rendering failed; see .work/render_errors.json');
  } finally { await browser.close(); }
}
main().catch(e=>{console.error(e);process.exit(1)});
