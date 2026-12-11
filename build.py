import json
from pptx import Presentation
from pptx.util import Inches
r=json.load(open("results.json"));M=r["models"];R,L=M["RNN"],M["LSTM"];S=r["study"]
rows=[["Model","Test MAE","Test RMSE","Parameters","Seconds"]]+[[k,f"{m['mae']:.2f}",f"{m['rmse']:.2f}",m["params"],f"{m['seconds']:.0f}"] for k,m in M.items()]+[["Naive (same as last month)",f"{r['naive'][0]:.2f}",f"{r['naive'][1]:.2f}","–","–"]]
study=[["Window","RNN MAE","LSTM MAE"]]+[[w+" months"]+[f"{S[k][w][0]:.2f} ± {S[k][w][1]:.2f}" for k in ("RNN","LSTM")] for w in ("12","24","48")]
T=lambda x:"<div class=s><table>"+"".join("<tr>"+"".join(f"<td>{c}</td>" for c in y)+"</tr>" for y in x)+"</table></div>"
best=min(M,key=lambda k:M[k]["mae"])
verdict=f"In the main run the {best} had the lower test error ({M[best]['mae']:.2f} MAE, naive baseline {r['naive'][0]:.2f})."
wins=", ".join(f"{w} months: {min(S,key=lambda k:S[k][w][0])}" for w in ("12","24","48"))
verdict+=f" Lower mean error over 3 seeds by window: {wins}."
data="Monthly mean sunspot numbers, 1749–1983 (jbrownlee/Datasets on GitHub). Chronological 70/15/15 split, min-max scaling fitted on the training part. The past 24 months predict the next month."
model="SimpleRNN(32) → Dense(1) versus LSTM(32) → Dense(1). Adam (0.001), MSE loss, batch 64, up to 60 epochs with early stopping."
css="<meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><style>body{font:17px/1.6 system-ui;max-width:900px;margin:auto;padding:24px 16px;background:#0f1633;color:#eef0ff}h1,h2{line-height:1.2}h2{margin-top:40px;color:#ffc857}a{color:#8fd3ff}img{max-width:100%;border-radius:8px}.s{overflow-x:auto}table{border-collapse:collapse;width:100%}td{border:1px solid #38437a;padding:6px 10px}button,select{font:inherit;padding:6px 14px}.o{display:flex;gap:32px;font-size:1.6rem;flex-wrap:wrap}</style>"
imgs="".join(f"<p><img src='assets/{n}.png' alt='{n.replace('_',' ')}'>" for n in ("predictions","loss_curves","window_study"))
body=f"<h2>Results (test set)</h2>{T(rows)}<h2>Window-length study (mean ± std, 3 seeds)</h2>{T(study)}{imgs}<h2>Dataset and code</h2><p>{data}</p><p>{model}</p>"
open("report.html","w").write(f"<!doctype html><title>Report</title>{css}<h1>RNN vs LSTM: forecasting monthly sunspots</h1><h2>Problem</h2><p>Predict next month’s sunspot number from past months, and compare a basic RNN with an LSTM.</p>{body}<h2>Conclusion</h2><p>{verdict}</p><h2>Limitations</h2><p>One dataset, one-step forecasts only, and small hyperparameter coverage.</p>")
demo="""<h2>Live demo</h2><p>Both networks run in your browser using the trained weights. Pick a held-out month, or edit the 24 values, then predict.</p>
<p><select id=m aria-label="Test month"></select> <button id=go>Predict next month</button><p><textarea id=v rows=4 style="width:100%" aria-label="24 input values"></textarea><div class=o><span>Actual <b id=act>–</b></span><span>RNN <b id=RNN>–</b></span><span>LSTM <b id=LSTM>–</b></span></div>
<script>
const $=i=>document.getElementById(i),get=u=>fetch(u).then(r=>r.json());
Promise.all(['results.json','rnn.json','lstm.json'].map(get)).then(([r,a,b])=>{
const n=r.test.length-24;for(let i=0;i<n;i++)$('m').add(new Option('Test month '+(i+1),i));
let edited=false;const fill=()=>{const i=+$('m').value;$('v').value=r.test.slice(i,i+24).join(', ');edited=false;$('act').textContent=r.test[i+24]};
$('m').onchange=fill;$('v').oninput=()=>{edited=true;$('act').textContent='–'};fill();
const dot=(x,W,j)=>x.reduce((s,q,i)=>s+q*W[i][j],0),sg=x=>1/(1+Math.exp(-x));
$('go').onclick=()=>{const x=$('v').value.split(',').map(Number);if(x.length!=24||x.some(isNaN)){alert('Enter 24 numbers separated by commas.');return}
for(const[k,[K,U,B,D,d]]of[['RNN',a],['LSTM',b]]){let h=Array(32).fill(0),c=[...h];
for(const q of x){const t=(q-r.lo)/(r.hi-r.lo),z=B.map((bb,j)=>t*K[0][j]+dot(h,U,j)+bb);
if(k=='RNN')h=z.map(Math.tanh);else{c=c.map((o,j)=>sg(z[32+j])*o+sg(z[j])*Math.tanh(z[64+j]));h=c.map((o,j)=>sg(z[96+j])*Math.tanh(o))}}
$(k).textContent=((dot(h,D,0)+d[0])*(r.hi-r.lo)+r.lo).toFixed(1)}}});
</script>"""
links="""<h2>Links</h2><ul><li><a href=report.html>Project report</a><li><a href=slides.pptx>Presentation slides</a><li>Weights: <a href=rnn.keras>rnn.keras</a>, <a href=lstm.keras>lstm.keras</a>, <a href=rnn.json>rnn.json</a>, <a href=lstm.json>lstm.json</a><li><a href=monthly-sunspots.csv>Dataset</a>, <a href=train.py>training code</a><li id=mine>GitHub, YouTube and LinkedIn links: add yours here</ul>"""
open("index.html","w").write(f"<!doctype html><title>RNN vs LSTM: sunspot forecasting</title>{css}<h1>RNN vs LSTM: forecasting monthly sunspots</h1><p>Deep Learning, Assignment 3, Project Part B</p>{demo}{body}{links}")
slides=[("RNN vs LSTM: sunspot forecasting","Deep Learning, Assignment 3, Part B","Hello. This project compares a basic RNN and an LSTM at forecasting monthly sunspot numbers.",None),
("Problem and dataset",data,data,None),("Models and training",model,model,None),
("Results","\n".join(f"{k}: MAE {m['mae']:.2f}, RMSE {m['rmse']:.2f}" for k,m in M.items())+f"\nNaive: MAE {r['naive'][0]:.2f}",verdict,None),
("Predictions","","This chart shows actual values and both models' predictions on the test months.","predictions"),
("Window study","","This chart shows test error for windows of 12, 24 and 48 months, averaged over three seeds.","window_study"),
("Conclusion",verdict,verdict+" Thank you for watching.",None)]
d=Presentation()
for i,(t,b,note,img) in enumerate(slides):
    s=d.slides.add_slide(d.slide_layouts[0 if i==0 else 5 if img else 1]);s.shapes.title.text=t
    if img:s.shapes.add_picture(f"assets/{img}.png",Inches(.25),Inches(2),width=Inches(9.5))
    else:s.placeholders[1].text=b
    s.notes_slide.notes_text_frame.text=note
d.save("slides.pptx")
open("VOICEOVER.md","w").write("\n\n".join(f"## Slide {i+1}: {x[0]}\n{x[2]}" for i,x in enumerate(slides)))
open("LINKEDIN.md","w").write(f"I compared a basic RNN and an LSTM on monthly sunspot forecasting.\n{verdict}\nDemo: <VERCEL LINK>\nCode: <GITHUB LINK>\nVideo: <YOUTUBE LINK>\n#DeepLearning #LSTM #RNN\n")
open("README.md","w").write("# RNN vs LSTM sunspot forecasting\n\nRetrain: `pip install tensorflow matplotlib python-pptx`, `python train.py`, `python build.py` (delete runs.json first for a fresh run).\n\nDeploy: upload this folder to a public GitHub repo, import it in Vercel (Framework: Other), Deploy.\n")
