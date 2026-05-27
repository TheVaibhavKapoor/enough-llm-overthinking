const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:1920,height:1080}});
await p.goto('file://'+process.cwd()+'/video.html');await p.evaluate(()=>document.fonts.ready);
const N=22*30;
for(let i=0;i<N;i++){await p.evaluate(t=>renderAt(t),i/30);await p.screenshot({path:`frames/f${String(i).padStart(4,'0')}.png`});}
await b.close();console.log('frames done');})();
