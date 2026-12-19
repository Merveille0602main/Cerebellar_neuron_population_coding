// Export and verify only the generated, local Plotly charts. No remote content.
const {chromium}=require('playwright');
const fs=require('node:fs'),path=require('node:path'),{pathToFileURL}=require('node:url');
const here=__dirname;
const local=path.join(process.env.LOCALAPPDATA||here,'ms-playwright','chromium_headless_shell-1223','chrome-headless-shell-win64','chrome-headless-shell.exe');
async function render(){
 const browser=await chromium.launch({headless:true,executablePath:process.env.PLOT_BROWSER||(fs.existsSync(local)?local:undefined),
   args:['--use-angle=swiftshader','--enable-webgl','--disable-background-networking']});
 try{
 const page=await browser.newPage({viewport:{width:1536,height:1050},deviceScaleFactor:2,offline:true});
 const errors=[];
 page.on('pageerror',e=>{errors.push(String(e));console.log('error',String(e).slice(0,350))});
 page.on('console',m=>{if(m.type()==='error')console.log(m.text().slice(0,200));});
 await page.goto(pathToFileURL(path.join(here,'figure3c.html')).href+'#print',{waitUntil:'load'});
 await page.waitForFunction(()=>document.body.dataset.ready||document.body.dataset.error,{},{timeout:45000});
 const status=await page.evaluate(()=>({status:document.body.dataset.ready,problem:document.body.dataset.error,version:Plotly.version,
    panels:plots.map(p=>({n:p.data?.[0]?.x.length,mesh:p.data?.[1]?.z.length,canvases:p.querySelectorAll('canvas').length})),
    width:document.getElementById('plate').offsetWidth,height:document.getElementById('plate').offsetHeight}));
 console.log(JSON.stringify(status));
 if(status.status!=='yes'||status.panels.some(p=>p.n!==3423||p.mesh!==100||p.canvases<1))throw Error('Plotly data or WebGL failed');
 await page.evaluate(()=>document.fonts.ready);
 await page.waitForTimeout(550);
 await page.locator('#plate').screenshot({path:path.join(here,'figure3c.png'),animations:'disabled',timeout:30000});
 await page.emulateMedia({media:'screen'});
 await page.pdf({path:path.join(here,'figure3c.pdf'),width:status.width+'px',height:(status.height+1)+'px',
     margin:{top:0,bottom:0,left:0,right:0},printBackground:true,preferCSSPageSize:false});
 await page.evaluate(()=>{document.body.classList.remove('paper')});
 await page.locator('#size').click();
 await page.waitForFunction(()=>plots.every(p=>p.data[0].marker.size===3));
 await page.locator('#size').click();
 await page.waitForFunction(()=>plots.every(p=>p.data[0].marker.size===7));
 await page.locator('#toggle').click();
 await page.waitForFunction(()=>plots.every(p=>p.data[1].visible===false));
 await page.locator('#toggle').click();
 await page.waitForFunction(()=>plots.every(p=>p.data[1].visible===true));
 await page.evaluate(async()=>{const c=perspective();c.eye={x:1.5,y:.8,z:.7};await Plotly.relayout(plots[0],{'scene.camera':c});});
 await page.waitForFunction(()=>Math.abs(plots[1].layout.scene.camera.eye.x-1.5)<.0001);
 await page.locator('#reset').click();
 await page.waitForFunction(()=>plots.every(p=>Math.abs(p.layout.scene.camera.eye.x-perspective().eye.x)<.0001));
 if(errors.length)throw Error(errors.join(' / '));
 console.log('Verified both plots, surface visibility, synchronized camera, reset.');
 }finally{await browser.close();}
}
render().catch(e=>{console.error(e);process.exitCode=1});
