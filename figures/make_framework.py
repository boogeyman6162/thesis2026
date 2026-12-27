"Draws figures/framework.svg (framework of the 6-feature two-step design)"
import os
from html import escape as X
INK,MUT,LINE='#1b2733','#4a5a68','#5b6b79'; BLUE,BL='#1f5fa8','#e8f0fa'; GRN,GL='#23744a','#e6f4ec'; RED,RL='#b3372b','#fbeae8'; AMB,AL='#8a5a00','#fdf3dc'; GR='#f4f6f8'
o=[]; W,H=1000,1450
def box(x,y,w,h,title,lines=(),st=LINE,fill='#fff',tc=INK):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{st}" stroke-width="1.8"/>')
    n=len(lines); top=y+h/2-(22+n*22)/2+17
    o.append(f'<text x="{x+w/2}" y="{top}" class="b" fill="{tc}">{X(title)}</text>')
    for i,l in enumerate(lines): o.append(f'<text x="{x+w/2}" y="{top+23+i*22}" class="s">{X(l)}</text>')
def dia(cx,cy,w,h,lines):
    o.append(f'<path d="M{cx} {cy-h/2}L{cx+w/2} {cy}L{cx} {cy+h/2}L{cx-w/2} {cy}Z" fill="{AL}" stroke="{AMB}" stroke-width="1.8"/>')
    for i,l in enumerate(lines): o.append(f'<text x="{cx}" y="{cy+6+(i-(len(lines)-1)/2)*21}" class="b" fill="{INK}">{X(l)}</text>')
def arr(*p,dash=False): o.append(f'<path d="M'+'L'.join(f'{a} {b}' for a,b in p)+f'" fill="none" stroke="{LINE}" stroke-width="2.2" marker-end="url(#a)"'+(' stroke-dasharray="7 5"' if dash else '')+'/>')
def lab(x,y,t,anchor='middle',c=INK): o.append(f'<text x="{x}" y="{y}" class="l" style="text-anchor:{anchor}" fill="{c}">{X(t)}</text>')
def panel(x,y,w,h,t,c,f): o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{f}"/><text x="{x+18}" y="{y+31}" class="h" fill="{c}">{X(t)}</text>')
o.append(f'<text x="500" y="42" class="t">Two-Step Machine Failure Detection Framework</text>')
# 1 data
panel(30,64,940,262,'1. Data preparation',INK,GR)
box(60,110,410,72,'AI4I 2020',['Five sensor values, product type']); box(530,110,410,72,'AI4I-PMDI',['Date, machine, failure type'])
box(230,222,540,82,'Join by UDI, sort by machine and date',['10,000 inspections from 120 machines','Split by machine: none is in both training and testing'])
arr((265,182),(265,202),(400,202),(400,220)); arr((735,182),(735,202),(600,202),(600,220))
# 2 training
panel(30,372,400,790,'2. Training',BLUE,BL); lab(412,403,'about 96 machines','end',MUT)
arr((330,304),(330,340),(230,340),(230,370)); arr((670,304),(670,340),(715,340),(715,370))
box(55,425,350,116,'Write each inspection twice',['Row 1: only speed + torque measured','Row 2: all 5 sensors measured','(about 16,000 rows)'],BLUE)
box(55,577,350,138,'Build 6 features',['Speed, Temp_diff, Power,','Torque_x_Wear, Type,','Temp_age (inspections since','temperature was measured)'],BLUE)
box(55,751,350,94,'Train one XGBoost model',['Target: 1 = failure, 0 = not failure','Output: risk score'],BLUE)
box(55,881,350,160,'Learn two limits',['Suspicion limit:','riskiest 10% of step-1 scores','Alarm limit:','1% false alarms on normal rows','(training machines only)'],BLUE)
arr((230,541),(230,575)); arr((230,715),(230,749)); arr((230,845),(230,879))
box(55,1077,350,62,'Trained model + two limits',[],BLUE,'#d3e3f6',BLUE); arr((230,1041),(230,1075))
# 3 testing
panel(460,372,510,1048,'3. Testing',GRN,GL); lab(952,403,'about 24 unseen machines','end',MUT)
cx=640
box(485,425,460,72,'First inspection of each machine',['Measure all 5 sensors to start the history (not scored)'],GRN)
box(485,533,310,116,'Step 1: measure 2 sensors',['Speed + torque (Control B)','From history: last temperatures,','counted tool wear'],GRN)
box(485,685,310,50,'XGBoost gives risk score',[],GRN)
dia(cx,820,300,110,['Score ≥','suspicion limit?'])
box(485,925,310,94,'Step 2: measure 3 more',['Air, process, tool wear','Save new temperatures in history'],GRN)
box(485,1055,310,50,'Same XGBoost scores again',[],GRN)
dia(cx,1186,300,110,['Score >','alarm limit?'])
box(485,1290,310,62,'FAILURE ALARM',[],RED,RL,RED); box(835,960,115,86,'NORMAL',[],GRN,'#cfe9da',GRN)
arr((cx,497),(cx,531)); arr((cx,649),(cx,683)); arr((cx,735),(cx,763)); arr((cx,875),(cx,923)); arr((cx,1019),(cx,1053)); arr((cx,1105),(cx,1129)); arr((cx,1241),(cx,1288))
arr((790,820),(892,820),(892,958)); arr((790,1186),(892,1186),(892,1048))
lab(798,808,'No (about 91%)','start'); lab(652,906,'Yes (about 9%)','start'); lab(800,1210,'No','start'); lab(652,1270,'Yes','start')
lab(715,1390,'Then repeat for the next inspection of the machine','middle',MUT)
arr((405,1108),(445,1108),(445,710),(483,710),dash=True)
# 4 evaluation
panel(30,1190,400,230,'4. Evaluation',AMB,AL)
box(55,1236,350,160,'Check every decision',['Normal or failure vs the true label','Recall, accuracy, precision,','false alarms, average sensors used','Baselines: AI4I 2020 paper,','all 5 sensors, random, rotating A/B/C'],AMB); arr((460,1316),(407,1316))
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="{LINE}"/></marker></defs>
<style>text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}.t{{font-size:28px;font-weight:700;text-anchor:middle;fill:{INK}}}.h{{font-size:21px;font-weight:700}}.b{{font-size:18px;font-weight:700;text-anchor:middle}}.s{{font-size:17px;text-anchor:middle;fill:{MUT}}}.l{{font-size:17px}}</style>
<rect width="{W}" height="{H}" fill="#fff"/>'''+'\n'.join(o)+'</svg>'
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'framework.svg'),'w').write(svg)
