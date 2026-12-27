// Draws flowchart_bangla.png and flowchart_english.png (simple flow chart of the work). Run: node make_flowchart.js
const {chromium}=require('playwright'),path=require('path');
const T={
bangla:{title:'কাজের Flow Chart',start:'শুরু',end:'শেষ',p1:'ক. প্রস্তুতি',p2:'খ. পরীক্ষা',yes:'হ্যাঁ',no:'না',
 a:['২টা dataset জোড়া দিই','মেশিন আর তারিখ অনুযায়ী সাজাই'],b:['১২০টা মেশিন ভাগ করি','শেখানোর জন্য ~৯৬টা, পরীক্ষার জন্য ~২৪টা'],c:['XGBoost-কে শেখাই','৬টা feature দিয়ে; সন্দেহ আর alarm-এর সীমাও ঠিক হয়'],
 d:['Speed আর Torque মাপি','বাকিটা মেশিনের history থেকে'],e:['XGBoost ঝুঁকি বলে'],q1:['ঝুঁকি কি','সন্দেহের সীমায় পৌঁছেছে?'],f:['বাকি ৩টা sensor মাপি','Air, Process, Tool wear'],g:['একই XGBoost আবার ঝুঁকি বলে'],q2:['ঝুঁকি কি','alarm-এর সীমার উপরে?'],
 q3:['আরও inspection','বাকি আছে?'],h:['আসল উত্তরের সাথে মিলাই','Recall, accuracy, ভুল alarm, কত sensor লাগল'],note:'* মেশিনের প্রথম inspection-এ ৫টা sensor-ই মাপি, তখন history থাকে না।'},
english:{title:'Flow Chart of the Proposed Method',start:'Start',end:'End',p1:'A. Preparation',p2:'B. Testing',yes:'Yes',no:'No',
 a:['Join the two datasets','Sort by machine and date'],b:['Split the 120 machines','About 96 for training, about 24 for testing'],c:['Train one XGBoost model','6 features; also learn suspicion and alarm limits'],
 d:['Measure speed and torque','Take the rest from machine history'],e:['XGBoost gives a risk score'],q1:['Risk at or above','the suspicion limit?'],f:['Measure the other 3 sensors','Air, process, tool wear'],g:['Same XGBoost scores again'],q2:['Risk above','the alarm limit?'],
 q3:['More inspections','left?'],h:['Compare with the true labels','Recall, accuracy, false alarms, sensors used'],note:'* At the first inspection of a machine all 5 sensors are measured, because there is no history yet.'}};
const INK='#1c2733',MUT='#4d5b69',L='#51606e',W=1000,H=1790,cx=430;
function draw(t){const o=[];
 const txt=(x,y,s,c='b',f=INK,a='middle')=>o.push(`<text x="${x}" y="${y}" class="${c}" fill="${f}" text-anchor="${a}">${s}</text>`);
 const box=(y,h,s,st,x=170,w=520)=>{o.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="#fff" stroke="${st}" stroke-width="2.5"/>`);s[1]?(txt(x+w/2,y+h/2-6,s[0]),txt(x+w/2,y+h/2+25,s[1],'s',MUT)):txt(x+w/2,y+h/2+9,s[0])};
 const end=(y,s)=>{o.push(`<rect x="${cx-95}" y="${y}" width="190" height="54" rx="27" fill="${INK}"/>`);txt(cx,y+36,s,'b','#fff')};
 const dia=(y,h,s)=>{o.push(`<path d="M${cx} ${y}L${cx+215} ${y+h/2}L${cx} ${y+h}L${cx-215} ${y+h/2}Z" fill="#fff3d6" stroke="#b57b0a" stroke-width="2.5"/>`);s.forEach((l,i)=>txt(cx,y+h/2-7+i*31,l,'d'))};
 const res=(x,y,w,h,s,c)=>{o.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="10" fill="${c}"/>`);txt(x+w/2,y+h/2+10,s,'r','#fff')};
 const arr=(...p)=>o.push(`<path d="M${p.map(q=>q.join(' ')).join('L')}" fill="none" stroke="${L}" stroke-width="2.6" marker-end="url(#a)"/>`);
 const band=(y,h,s,f,c)=>{o.push(`<rect x="30" y="${y}" width="940" height="${h}" rx="16" fill="${f}"/>`);txt(950,y+40,s,'h',c,'end')};
 const B='#2563a8',G='#1f8a7a';
 txt(W/2,58,t.title,'t'); end(86,t.start); band(166,344,t.p1,'#e9f0f9',B); band(530,1036,t.p2,'#e5f3f0',G);
 box(186,82,t.a,B);box(298,82,t.b,B);box(410,82,t.c,B);
 box(560,82,[t.d[0]+' *',t.d[1]],G);box(676,58,t.e,G);dia(768,140,t.q1);box(948,82,t.f,G);box(1064,58,t.g,G);dia(1156,140,t.q2);
 res(170,1336,520,62,'FAILURE','#b8372d');res(770,1010,180,72,'NORMAL','#3f7f4f');dia(1432,114,t.q3);
 box(1590,82,t.h,INK);end(1706,t.end);
 [[140,184],[268,296],[380,408],[492,558],[642,674],[734,766],[908,946],[1030,1062],[1122,1154],[1296,1334],[1398,1430],[1546,1588],[1672,1704]].forEach(([a,b])=>arr([cx,a],[cx,b]));
 arr([645,838],[860,838],[860,1008]); arr([645,1226],[830,1226],[830,1084]); arr([890,1082],[890,1489],[647,1489]); arr([215,1489],[95,1489],[95,601],[168,601]);
 txt(660,826,t.no,'l',INK,'start');txt(cx+14,934,t.yes,'l',INK,'start');txt(660,1214,t.no,'l',INK,'start');txt(cx+14,1322,t.yes,'l',INK,'start');txt(200,1477,t.yes,'l',INK,'end');txt(cx+14,1578,t.no,'l',INK,'start');
 return `<style>@font-face{font-family:HS;src:url(fonts/hs400.ttf);font-weight:400}@font-face{font-family:HS;src:url(fonts/hs600.ttf);font-weight:600}@font-face{font-family:HS;src:url(fonts/hs700.ttf);font-weight:700}
 body{margin:0;width:${W}px;background:#fff}svg{display:block}text{font-family:HS}.t{font-size:38px;font-weight:700}.h{font-size:27px;font-weight:700}.b{font-size:26px;font-weight:700}.d{font-size:24px;font-weight:600}.s{font-size:21px}.l{font-size:23px;font-weight:600}.r{font-size:29px;font-weight:700}p{font:400 20px/1.4 HS;color:${MUT};margin:0;padding:0 40px 30px;text-align:center}</style>
 <svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="${L}"/></marker></defs>${o.join('')}</svg><p>${t.note}</p>`}
(async()=>{const fs=require('fs'),b=await chromium.launch(),p=await b.newPage({viewport:{width:W,height:900},deviceScaleFactor:2});
 for(const k in T){const f=path.join(__dirname,`_${k}.html`);fs.writeFileSync(f,`<!DOCTYPE html><meta charset="utf-8">`+draw(T[k]));await p.goto('file://'+f);await p.evaluate(()=>document.fonts.ready);await p.screenshot({path:path.join(__dirname,`flowchart_${k}.png`),fullPage:true});fs.unlinkSync(f)}
 await b.close()})();
