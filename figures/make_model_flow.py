"""Draws figures/model_flow.svg: only how one inspection passes through the model."""
import os
I,M,L='#1b2733','#4a5a68','#5b6b79'; o=[]
def box(x,y,w,h,t,s=(),st='#23744a',f='#e6f4ec',c=I):
    o.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{f}" stroke="{st}" stroke-width="2"/>')
    y0=y+h/2-len(s)*13+8
    o.append(f'<text x="{x+w/2}" y="{y0}" class="b" fill="{c}">{t}</text>')
    for i,q in enumerate(s): o.append(f'<text x="{x+w/2}" y="{y0+27*(i+1)}" class="s">{q}</text>')
def dia(cy,a,b):
    o.append(f'<path d="M300 {cy-62}L470 {cy}L300 {cy+62}L130 {cy}Z" fill="#fdf3dc" stroke="#8a5a00" stroke-width="2"/><text x="300" y="{cy-5}" class="b">{a}</text><text x="300" y="{cy+20}" class="b">{b}</text>')
def arr(d): o.append(f'<path d="{d}" fill="none" stroke="{L}" stroke-width="2.5" marker-end="url(#a)"/>')
def lab(x,y,t): o.append(f'<text x="{x}" y="{y}" class="l">{t}</text>')
B=('#1f5fa8','#d3e3f6')
box(100,30,400,96,'Step 1: measure 2 sensors',['Speed, Torque'])
box(100,176,400,96,'Extra Trees model',['gives a risk score'],*B)
dia(384,'Risk above','suspicion limit?')
box(100,506,400,96,'Step 2: measure 3 more sensors',['Air, Process, Tool wear'])
box(100,652,400,96,'Same Extra Trees model',['all 5 sensors, new risk score'],*B)
dia(860,'Risk above','alarm limit?')
box(100,982,400,76,'FAILURE ALARM',(),'#b3372b','#fbeae8','#b3372b')
box(620,584,180,76,'NORMAL',(),'#23744a','#cfe9da','#23744a')
for a,b in [(126,174),(272,320),(446,504),(602,650),(748,796),(922,980)]: arr(f'M300 {a}V{b}')
arr('M470 384H710V582'); arr('M470 860H710V662')
lab(488,372,'No (about 90%)'); lab(314,482,'Yes (about 10%)'); lab(488,848,'No'); lab(314,958,'Yes')
open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'model_flow.svg'),'w').write(f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 1090" width="840" height="1090"><defs><marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10Z" fill="{L}"/></marker></defs><style>text{{font-family:"Liberation Sans",Arial,sans-serif}}.b{{font-size:21px;font-weight:700;text-anchor:middle}}.s{{font-size:19px;text-anchor:middle;fill:{M}}}.l{{font-size:19px;fill:{I}}}</style><rect width="840" height="1090" fill="#fff"/>{"".join(o)}</svg>''')
