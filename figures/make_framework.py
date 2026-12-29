"""Draws figures/framework.svg (framework of the 5-feature two-step design).
With the argument two: figures/framework_two_temps.svg (air and process as separate columns)"""
import os, sys
FINAL='final' in sys.argv[1:]   # figures/framework_final.svg: separate temperatures, three calculations
TWO=FINAL or 'two' in sys.argv[1:]
from html import escape as X
INK,MUT,LINE='#1b2733','#4a5a68','#5b6b79'; BLUE,BL='#1f5fa8','#e8f0fa'; GRN,GL='#23744a','#e6f4ec'; RED,RL='#b3372b','#fbeae8'; AMB,AL='#8a5a00','#fdf3dc'; GR='#f4f6f8'
o=[]; W,H=1000,1544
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
panel(30,64,940,286,'1. Data preparation',INK,GR)
box(60,110,410,94,'AI4I 2020',['Five sensor values, product type','Target: machine failure (1 or 0)']); box(530,110,410,94,'AI4I-PMDI',['Date and machine (history, splitting)','Failure type (only to find normal rows)'])
box(230,244,540,82,'Join by UDI, sort by machine and date',['10,000 inspections from 120 machines','Split by machine: none is in both training and testing'])
arr((265,204),(265,224),(400,224),(400,242)); arr((735,204),(735,224),(600,224),(600,242))
# 2 training
panel(30,396,400,860,'2. Training',BLUE,BL); lab(412,427,'about 96 machines','end',MUT)
arr((330,326),(330,364),(230,364),(230,394)); arr((670,326),(670,364),(715,364),(715,394))
box(55,449,350,116,'Write each inspection twice',['Row 1: only Speed + Torque measured','Row 2: all 5 sensors measured','(about 16,000 rows)'],BLUE)
if TWO: box(55,599,350,94,'6 features',['Type, Speed, Torque, Wear,','Air temperature, Process temperature'],BLUE)
else: box(55,599,350,94,'5 features',['Type, Speed, Torque, Wear,','Gap (process − air temperature)'],BLUE)
# the model: one pipeline, pair products are made inside it
o.append(f'<rect x="55" y="727" width="350" height="212" rx="8" fill="#fff" stroke="{BLUE}" stroke-width="1.8"/>')
o.append(f'<text x="230" y="754" class="b" fill="{INK}">Train one model</text>')
if FINAL:
    box(65,768,330,80,'3 calculations inside the model',['Process − Air,  Torque × Speed,','Torque × Wear'],BLUE,BL)
    box(75,872,310,58,'Extra Trees',['6 + 3 = 9 values, gives a risk score'],BLUE,BL); arr((230,848),(230,870))
elif TWO:
    box(67,768,157,66,'15 products',['Torque × Wear, …'],BLUE,BL); box(236,768,157,66,'15 differences',['Process − Air, …'],BLUE,BL)
    box(75,862,310,62,'Extra Trees',['6 + 15 + 15 = 36 values → risk'],BLUE,BL); arr((145,834),(145,860)); arr((315,834),(315,860))
else:
    box(75,768,310,66,'10 pairwise products',['automatic: 5 + 10 = 15 values'],BLUE,BL)
    box(75,862,310,62,'Extra Trees',['gives a risk score'],BLUE,BL); arr((230,834),(230,860))
box(55,973,350,160,'Learn two limits',['Suspicion limit:','riskiest 10% of step-1 scores','Alarm limit:','1% false alarms on normal rows','(training machines only)'],BLUE)
box(55,1167,350,62,'Trained model + two limits',[],BLUE,'#d3e3f6',BLUE)
arr((230,565),(230,597)); arr((230,693),(230,725)); arr((230,939),(230,971)); arr((230,1133),(230,1165))
# 3 testing
panel(460,396,510,1118,'3. Testing',GRN,GL); lab(952,427,'about 24 unseen machines','end',MUT)
cx=640
box(485,449,460,72,'First inspection of each machine',['Measure all 5 sensors to start the history (not scored)'],GRN)
box(485,563,310,116,'Step 1: measure 2 sensors',['Speed + Torque','From history: last Air, last Process,' if TWO else 'From history: last measured Gap,','counted tool wear'],GRN)
box(485,721,310,50,'Trained model gives risk',[],GRN)
dia(cx,868,300,110,['Risk >','suspicion limit?'])
box(485,979,310,94,'Step 2: measure 3 more',['Air, process, tool wear','Save new temperatures in history'],GRN)
box(485,1115,310,50,'Same model gives risk again',[],GRN)
dia(cx,1262,300,110,['Risk >','alarm limit?'])
box(485,1373,310,62,'FAILURE ALARM',[],RED,RL,RED); box(835,1022,115,86,'NORMAL',[],GRN,'#cfe9da',GRN)
arr((cx,521),(cx,561)); arr((cx,679),(cx,719)); arr((cx,771),(cx,811)); arr((cx,923),(cx,977)); arr((cx,1073),(cx,1113)); arr((cx,1165),(cx,1205)); arr((cx,1317),(cx,1371))
arr((790,868),(892,868),(892,1020)); arr((790,1262),(892,1262),(892,1110))
lab(798,856,'No (about 90%)','start'); lab(652,956,'Yes (about 10%)','start'); lab(800,1286,'No','start'); lab(652,1350,'Yes','start')
lab(715,1479,'Then repeat for the next inspection of the machine','middle',MUT)
arr((405,1198),(445,1198),(445,746),(483,746),dash=True)
# 4 evaluation
panel(30,1284,400,230,'4. Evaluation',AMB,AL)
box(55,1330,350,160,'Check every decision',['5 folds × 5 repeats = 25 tests','Recall, accuracy, precision, F1,','false alarms, average sensors used',*(['Compare 9 models, ROC and PR curves','Explain Extra Trees: SHAP and LIME'] if FINAL else ['Compare: all 5 sensors always,','AI4I 2020 paper (reference)'])],AMB); arr((460,1410),(407,1410))
svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto"><path d="M0 0L10 5L0 10Z" fill="{LINE}"/></marker></defs>
<style>text{{font-family:"Liberation Sans",Arial,Helvetica,sans-serif}}.t{{font-size:28px;font-weight:700;text-anchor:middle;fill:{INK}}}.h{{font-size:21px;font-weight:700}}.b{{font-size:18px;font-weight:700;text-anchor:middle}}.s{{font-size:17px;text-anchor:middle;fill:{MUT}}}.l{{font-size:17px}}</style>
<rect width="{W}" height="{H}" fill="#fff"/>'''+'\n'.join(o)+'</svg>'
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'framework_final.svg' if FINAL else 'framework_two_temps.svg' if TWO else 'framework.svg'),'w').write(svg)
