import json, os, random, time, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, tensorflow as tf
from tensorflow import keras
v=np.loadtxt("monthly-sunspots.csv",delimiter=",",skiprows=1,usecols=1,dtype="float32")
n=len(v);a,b=int(.7*n),int(.85*n);lo,hi=float(v[:a].min()),float(v[:a].max());s=(v-lo)/(hi-lo)
def split(w,i,j): return np.array([s[t-w:t] for t in range(max(i,w),j)])[...,None], s[max(i,w):j]
def fit(kind,w,seed):
    keras.utils.set_random_seed(seed)
    cell=keras.layers.LSTM if kind=="LSTM" else keras.layers.SimpleRNN
    m=keras.Sequential([keras.Input((w,1)),cell(32),keras.layers.Dense(1)]);m.compile(keras.optimizers.Adam(1e-3),"mse")
    t=time.time()
    h=m.fit(*split(w,0,a),validation_data=split(w,a,b),epochs=60,batch_size=64,verbose=0,
      callbacks=[keras.callbacks.EarlyStopping(patience=8,restore_best_weights=True)])
    p=m.predict(split(w,b,n)[0],verbose=0).ravel()*(hi-lo)+lo;e=p-v[b:]
    return m,{"mae":float(abs(e).mean()),"rmse":float(np.sqrt((e**2).mean())),"seconds":time.time()-t,"params":m.count_params(),
      "loss":h.history["loss"],"val":h.history["val_loss"],"pred":p.tolist()}
cache=json.load(open("runs.json")) if os.path.exists("runs.json") else {}
for w in (24,12,48):
  for seed in (42,1,2):
    for k in ("RNN","LSTM"):
        key=f"{k}-{w}-{seed}"
        if key in cache: continue
        m,cache[key]=fit(k,w,seed);print(key,round(cache[key]["mae"],2),flush=True)
        if w==24 and seed==42:
            m.save(f"{k.lower()}.keras");json.dump([x.tolist() for x in m.get_weights()],open(f"{k.lower()}.json","w"))
        json.dump(cache,open("runs.json","w"))
M={k:cache[f"{k}-24-42"] for k in ("RNN","LSTM")};naive=v[b-1:-1]-v[b:]
study={k:{w:[float(np.mean([cache[f"{k}-{w}-{x}"]["mae"] for x in (42,1,2)])),float(np.std([cache[f"{k}-{w}-{x}"]["mae"] for x in (42,1,2)]))] for w in (12,24,48)} for k in M}
res={"lo":lo,"hi":hi,"test":v[b-24:].tolist(),"naive":[float(abs(naive).mean()),float(np.sqrt((naive**2).mean()))],"study":study,
 "models":{k:{x:M[k][x] for x in ("mae","rmse","seconds","params")} for k in M}}
json.dump(res,open("results.json","w"))
def save(name): plt.legend();plt.tight_layout();plt.savefig(f"assets/{name}.png",dpi=130);plt.close()
plt.figure(figsize=(10,4));plt.plot(v[b:],label="Actual")
for k in M: plt.plot(M[k]["pred"],label=k)
plt.xlabel("Test month");plt.ylabel("Sunspot number");save("predictions")
plt.figure(figsize=(10,4))
for k in M: plt.plot(M[k]["loss"],label=k+" train");plt.plot(M[k]["val"],"--",label=k+" validation")
plt.yscale("log");plt.xlabel("Epoch");plt.ylabel("MSE");save("loss_curves")
plt.figure(figsize=(10,4))
for k in M: plt.errorbar([12,24,48],[study[k][w][0] for w in study[k]],[study[k][w][1] for w in study[k]],label=k,marker="o")
plt.xlabel("Window (months)");plt.ylabel("Test MAE");save("window_study")
