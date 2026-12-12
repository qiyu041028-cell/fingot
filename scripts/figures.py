"""Render the frozen v16_r2 figures and monthly table without training."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

run = Path("artifacts/r2/rolling/v16_r2")
out = Path("results/figures")
out.mkdir(parents=True, exist_ok=True)
ink, teal, blue, red = "#152B45", "#087569", "#355DB2", "#AE452F"
plt.rcParams.update({"text.color":ink, "axes.labelcolor":ink, "axes.edgecolor":"#DFE5EB",
                     "axes.spines.top":False, "axes.spines.right":False, "axes.titleweight":"bold",
                     "xtick.color":ink, "ytick.color":ink, "font.size":10})

def save(fig, name):
    fig.savefig(out / (name+".png"), dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5.2))
ax.axis("off")
ax.set(xlim=(0,12), ylim=(0,5.2))
ax.text(.06,4.82,"FinGOT   /   Repaired R2", size=19, weight="bold")
ax.text(11.95,4.83,"v16_r2    •    453,906 parameters", ha="right",size=11)
def box(x,y,title,line1,line2,c):
    ax.add_patch(FancyBboxPatch((x,y),3.54,1.47,boxstyle="round,pad=.04,rounding_size=.10",
                               linewidth=1,edgecolor=c,facecolor=c+"0C"))
    for dy,label,sz in [(1.08,title,12),(.65,line1,10),(.30,line2,10)]:
        ax.text(x+.16,y+dy,label,fontsize=sz,weight="bold" if sz==12 else "normal",color=c if sz==12 else ink)

box(.08,2.8,"01   Market state","24 × 5 min local history","RVQ 32 + 16 codes and residual",ink)
box(4.23,2.8,"02   Operator Tokenization","LLM-guided joint operators","4 node + 4 relation channels",teal)
box(8.38,2.8,"03   Dynamic Transformer","GRU and attention width 112","2 layers × 2 iterations • state 16",teal)
box(8.38,.76,"04   Prediction","Gated prior + learned residual","4 / 12 / 24 / 72 h and funding",blue)
box(4.23,.76,"05   Decision learning","24 h price less funding cost","SPO+ and constrained LP",blue)
box(.08,.76,"06   Continuous account","60 bp penalty • 30% active cap","12 bp simulated execution cost",ink)
for a,b in [((3.68,3.53),(4.17,3.53)),((7.83,3.53),(8.32,3.53)),((10.15,2.75),(10.15,2.28)),
            ((8.32,1.49),(7.83,1.49)),((4.17,1.49),(3.68,1.49))]:
    ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="-|>",color=ink,lw=1.6))
ax.text(.08,.16,"Training    /    Prediction then economic fine-tuning    •    23 weekly warm starts    •    159 daily decisions",size=11)
save(fig,"architecture")

d = pd.read_parquet(run/"continuous_ledger.parquet")
curve = np.r_[1., d.equity/100000]
dates = pd.DatetimeIndex([d.entry_timestamp.iloc[0], *(d.entry_timestamp + pd.Timedelta(days=1))])
fig, ax = plt.subplots(2,1,figsize=(10,5),height_ratios=[2,1],sharex=True,layout="constrained")
for panel, y, c, title in zip(ax, [curve-1,curve/np.maximum.accumulate(curve)-1], [teal,red],
                               ["Cumulative net return","Drawdown"]):
    panel.plot(dates,y*100,color=c,lw=1.8)
    panel.fill_between(dates,y*100,0,color=c,alpha=.09)
    panel.axhline(0,color=ink,lw=.6)
    panel.set_title(title+" (%)",loc="left")
    panel.grid(axis="y",alpha=.18)
ax[-1].set_xlabel("Settlement date • UTC")
save(fig,"account")

d["cost"] = (d.fee+d.spread+d.impact)*d.previous_equity
d["price"] = d.price_return*d.previous_equity
d["funding"] = d.funding_return*d.previous_equity
g = d.groupby(d.anchor_timestamp.dt.strftime("%Y-%m"))
m = g.agg(days=("turnover","size"),net=("net_return",lambda x:(1+x).prod()-1),
          price=("price","sum"),funding=("funding","sum"),cost=("cost","sum"),turnover=("turnover","mean"))
m.to_csv("results/monthly.csv",index_label="signal_month")
fig, axes = plt.subplots(1,2,figsize=(11,3.3),layout="constrained")
axes[0].bar(["Jul","Aug","Sep","Oct","Nov","Dec*"],m.net*100,color=[teal if x>=0 else red for x in m.net])
axes[0].set(title="Monthly net return (%)",xlabel="Signal month 2026   •   *6 days in December")
amounts = [d.price.sum(),d.funding.sum(), *[-d.previous_equity @ d[k] for k in ["fee","spread","impact"]],d.equity.iloc[-1]-100000]
axes[1].barh(["Price","Funding","Fees","Spread","Impact","Net"],amounts,color=[teal]+[red]*4+[blue])
axes[1].invert_yaxis()
axes[1].set(title="Account attribution (USDT)", xlim=(-14000,40500))
for i,x in enumerate(amounts):
    axes[1].text(x+(700 if x>0 else -700),i,f"{x:+,.0f}",ha="left" if x>0 else "right",va="center")
save(fig,"attribution")
h = pd.read_csv(run/"initial_model/training_history.csv")
fig, axes = plt.subplots(1,3,figsize=(11,3),layout="constrained")
for ax,(name,part) in zip(axes,h.groupby("stage",sort=False)):
    ax.plot(part.stage_epoch,part.train_loss,"o-",color=teal,ms=3)
    ax.set(title=name.replace("_"," ").capitalize(),xlabel="Initial epoch",ylabel="Training loss")
weekly = [pd.read_csv(p) for p in sorted(run.glob("update_*/training_history.csv"))]
axes[2].plot(range(1,24),[w.spo_loss.iloc[-1] for w in weekly],"o-",color=blue,ms=3)
axes[2].set(title="Weekly fine-tuning",xlabel="Update",ylabel="Last weighted SPO+ loss")
save(fig,"training")
