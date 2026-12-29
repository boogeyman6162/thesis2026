// Teaching figure: ten example machines turned into a ROC and a Precision-Recall curve
const {chromium}=require('playwright');
const BLUE='#257de0',INK='#191919',MUT='#5f5f5f',RED='#ec4647';
const W=1400,H=980; let s='';
const T=(x,y,t,o={})=>{s+=`<text x="${x}" y="${y}" font-size="${o.z||18}" fill="${o.c||INK}" text-anchor="${o.a||'start'}" font-weight="${o.w||400}" ${o.r?`transform="rotate(${o.r} ${x} ${y})"`:''}>${t}</text>`};
T(60,52,'একই ১০টা মেশিন থেকে দুটো curve (বোঝানোর উদাহরণ)',{z:28,w:600});
T(60,88,'Model-এর risk বেশি থেকে কম সাজানো। দাগের বামের সবাই alarm পায়।',{z:19,c:MUT});
// machine strip
const m=[['A','0.95',1],['B','0.80',1],['C','0.60',0],['D','0.40',1],['E','',0],['F','',0],['G','',0],['H','',0],['I','',0],['J','',0]];
const x0=60,cw=118,cy=140;
m.forEach((v,i)=>{const x=x0+i*(cw+10);s+=`<rect x="${x}" y="${cy}" width="${cw}" height="74" rx="8" fill="${v[2]?RED:'#ececec'}"/>`;
 T(x+cw/2,cy+31,`${v[0]}${v[1]?' = '+v[1]:''}`,{a:'middle',z:19,c:v[2]?'#fff':INK,w:600});T(x+cw/2,cy+57,v[2]?'নষ্ট':'ভালো',{a:'middle',z:18,c:v[2]?'#fff':MUT});});
[[2,'0.70'],[3,'0.50'],[4,'0.30']].forEach(([k,l],i)=>{const x=x0+k*(cw+10)-5;s+=`<line x1="${x}" x2="${x}" y1="${cy-10}" y2="${cy+92}" stroke="${INK}" stroke-width="2.5"/>`;s+=`<circle cx="${x-46}" cy="${cy+110}" r="13" fill="${INK}"/>`;T(x-46,cy+116,'১২৩'[i],{a:'middle',z:16,c:'#fff',w:600});T(x-26,cy+116,`সীমা ${l}`,{z:18,w:600});});
T(x0+7*(cw+10)-5,cy+116,'এদের risk আরও কম',{a:'middle',z:17,c:MUT});
// plots
const pw=500,ph=430,py=350;
function plot(px,title,xl,yl,line,area,pts,base,auc,mine){
 const X=v=>px+v*pw,Y=v=>py+ph-v*ph;
 T(px,py-26,title,{z:23,w:600});
 for(const v of [0,.2,.4,.6,.8,1]){s+=`<line x1="${X(0)}" x2="${X(1)}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e9e9e9"/><line x1="${X(v)}" x2="${X(v)}" y1="${Y(0)}" y2="${Y(1)}" stroke="#e9e9e9"/>`;
  T(X(v),Y(0)+24,Math.round(v*100)+'%',{a:'middle',z:15,c:MUT});T(X(0)-10,Y(v)+5,Math.round(v*100)+'%',{a:'end',z:15,c:MUT});}
 s+=`<polygon points="${area.map(p=>X(p[0])+','+Y(p[1])).join(' ')}" fill="${BLUE}" opacity="0.13"/>`;
 s+=`<line x1="${X(base[0][0])}" y1="${Y(base[0][1])}" x2="${X(base[1][0])}" y2="${Y(base[1][1])}" stroke="#a0a0a0" stroke-width="2"/>`;
 T(X(base[2][0]),Y(base[2][1]),base[3],{z:16,c:MUT});
 s+=`<polyline points="${line.map(p=>X(p[0])+','+Y(p[1])).join(' ')}" fill="none" stroke="${BLUE}" stroke-width="4" stroke-linejoin="round"/>`;
 pts.forEach((p,i)=>{s+=`<circle cx="${X(p[0])}" cy="${Y(p[1])}" r="15" fill="${INK}" stroke="#fff" stroke-width="3"/>`;T(X(p[0]),Y(p[1])+6,'১২৩'[i],{a:'middle',z:17,c:'#fff',w:600});
  p[4].forEach((t,k)=>T(X(p[0])+p[2],Y(p[1])+p[3]+k*22,t,{z:16,a:p[5]||'start'}));});
 T(X(auc[0]),Y(auc[1]),auc[2],{a:'middle',z:30,w:600});T(X(auc[0]),Y(auc[1])+28,'(হালকা নীল জায়গাটা)',{a:'middle',z:16,c:MUT});
 T(X(.5),Y(0)+56,xl,{a:'middle',z:18,c:MUT});T(px-68,py+ph/2,yl,{a:'middle',z:18,c:MUT,r:-90});
 s+=`<rect x="${px}" y="${Y(0)+78}" width="${pw}" height="50" rx="8" fill="#eaf2fc"/>`;T(X(.5),Y(0)+110,mine,{a:'middle',z:20,w:600});
}
const a=1/7,t=2/3;
plot(130,'ROC curve','ভুল alarm (ভালো মেশিনের কত %)','Recall (নষ্টের কত % ধরল)',
 [[0,0],[0,t],[a,t],[a,1],[1,1]],[[0,0],[0,t],[a,t],[a,1],[1,1],[1,0]],
 [[0,t,26,44,['ধরল 67%','ভুল alarm 0%'],'start'],[a,t,26,6,['ধরল 67%, ভুল alarm 14%']],[a,1,26,30,['ধরল 100%, ভুল alarm 14%']]],
 [[0,0],[1,1],[.60,.50],'আন্দাজ (0.50)'],[.70,.28,'AUC = 0.95'],'আপনার Extra Trees: ROC-AUC = 0.971');
plot(820,'Precision-Recall curve','Recall (নষ্টের কত % ধরল)','Precision (alarm-এর কত % সত্যি)',
 [[0,1],[t,1],[t,t],[t,.75],[1,.75],[1,.3]],[[0,0],[0,1],[t,1],[t,.75],[1,.75],[1,0]],
 [[t,1,-26,32,['ধরল 67%, সত্যি 100%'],'end'],[t,t,-26,6,['ধরল 67%, সত্যি 67%'],'end'],[1,.75,-22,34,['ধরল 100%','সত্যি 75%'],'end']],
 [[0,.3],[1,.3],[.02,.32],'আন্দাজ (0.30)'],[.36,.46,'PR-AUC = 0.92'],'আপনার Extra Trees: PR-AUC = 0.884');
(async()=>{const b=await chromium.launch();const p=await b.newPage({viewport:{width:W,height:H},deviceScaleFactor:2});
await p.setContent(`<body style="margin:0;background:#fff"><svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" font-family="'Noto Sans Bengali','Lohit Bengali','Noto Sans',sans-serif">${s}</svg></body>`);await p.waitForTimeout(300);await p.screenshot({path:process.argv[2]});await b.close()})();
