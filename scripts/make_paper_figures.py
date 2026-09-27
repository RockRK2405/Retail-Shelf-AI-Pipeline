import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

S1,S2,S3 = "#2a78d6","#eb6834","#1baf7a"
INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e3e2df", "#fcfcfb"
plt.rcParams.update({
    "font.family":"DejaVu Sans","font.size":9,
    "axes.edgecolor":GRID,"axes.linewidth":0.8,"axes.labelcolor":MUTED,
    "xtick.color":MUTED,"ytick.color":MUTED,"text.color":INK,
    "figure.facecolor":SURF,"axes.facecolor":SURF,"savefig.facecolor":SURF,
})
def tidy(ax, ylabel=None):
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
    if ylabel: ax.set_ylabel(ylabel, fontsize=8.5)

# ---- Fig 1: detector comparison -------------------------------------------
imgs=["01\ndiapers","02\ndiapers","03\nadult care","04\nbeverages","05\ndressings"]
coco=[9,2,1,1,95]; ours=[47,36,46,51,197]
x=np.arange(len(imgs)); w=0.36
fig,ax=plt.subplots(figsize=(7.0,3.1))
b1=ax.bar(x-w/2,coco,w,label="COCO-pretrained YOLO11n",color=S2,zorder=3)
b2=ax.bar(x+w/2,ours,w,label="YOLOE + retail refinement (ours)",color=S1,zorder=3)
for bars in (b1,b2):
    for b in bars:
        ax.annotate(f"{int(b.get_height())}",(b.get_x()+b.get_width()/2,b.get_height()),
                    ha="center",va="bottom",fontsize=8,color=INK,xytext=(0,2),textcoords="offset points")
ax.set_xticks(x); ax.set_xticklabels(imgs,fontsize=8)
tidy(ax,"Product facings detected"); ax.set_ylim(0,225)
ax.legend(frameon=False,fontsize=8.5,loc="upper left")
ax.set_title("Detector selection: facings recovered per shelf image",fontsize=10,color=INK,pad=8,loc="left")
fig.tight_layout(); fig.savefig("/tmp/figs/fig1_detector.png",dpi=200); plt.close(fig)

# ---- Fig 2: SKU-110K ablation ---------------------------------------------
cfgs=["Full\npost-processing\n(committed)","Raw detector\n(none)","Area filter only\n(no containment)","Containment only\n(no area filter)"]
mAP=[0.394,0.438,0.472,0.011]; prec=[0.627,0.490,0.558,0.307]; rec=[0.493,0.634,0.627,0.029]
x=np.arange(len(cfgs)); w=0.26
fig,ax=plt.subplots(figsize=(7.0,3.3))
for off,vals,c,lab in [(-w,mAP,S1,"mAP@0.50"),(0,prec,S2,"Precision@0.50"),(w,rec,S3,"Recall@0.50")]:
    bars=ax.bar(x+off,vals,w,color=c,label=lab,zorder=3)
    for b in bars:
        ax.annotate(f"{b.get_height():.3f}",(b.get_x()+b.get_width()/2,b.get_height()),
                    ha="center",va="bottom",fontsize=7.2,color=INK,xytext=(0,2),textcoords="offset points")
ax.set_xticks(x); ax.set_xticklabels(cfgs,fontsize=7.8)
tidy(ax,"Score"); ax.set_ylim(0,0.78)
ax.legend(frameon=False,fontsize=8.5,ncol=3,loc="upper center",bbox_to_anchor=(0.5,1.02))
ax.set_title("Post-processing ablation, SKU-110K test (200 images, 28,068 annotated facings)",
             fontsize=10,color=INK,pad=18,loc="left")
fig.tight_layout(); fig.savefig("/tmp/figs/fig2_ablation.png",dpi=200); plt.close(fig)

# ---- Fig 3: latency optimisation ------------------------------------------
steps=["Baseline\n(OCR every crop)","Two-pass OCR\n(representatives)","Engine tuning\n(320px, no cls)","Reader pool\n(1 thread / core)"]
ms=[9037,3451,2600,1694]
fig,ax=plt.subplots(figsize=(7.0,2.9))
bars=ax.bar(steps,ms,0.55,color=[S2,S1,S1,S3],zorder=3)
for b,v in zip(bars,ms):
    ax.annotate(f"{v:,} ms",(b.get_x()+b.get_width()/2,v),ha="center",va="bottom",
                fontsize=8.5,color=INK,xytext=(0,2),textcoords="offset points")
ax.set_xticklabels(steps,fontsize=8)
tidy(ax,"Grouping stage latency (ms)"); ax.set_ylim(0,10200)
ax.annotate("5.3x reduction",xy=(3,1694),xytext=(2.15,6400),fontsize=9,color=INK,
            arrowprops=dict(arrowstyle="->",color=MUTED,lw=1.0))
ax.set_title("Grouping-stage latency, cumulative optimisations (47-facing shelf, 4 CPU cores)",
             fontsize=10,color=INK,pad=8,loc="left")
fig.tight_layout(); fig.savefig("/tmp/figs/fig3_latency.png",dpi=200); plt.close(fig)

# ---- Fig 4: latency vs density (real measured points) ----------------------
s=json.load(open("results/summary.json"))["results"]
d=json.load(open("results/drive_eval/summary.json"))["results"]
xs=[r["detections"] for r in s]+[r["detections"] for r in d if r.get("status")=="success"]
ys=[r["total_ms"] for r in s]+[r.get("processing_time_ms") or 0 for r in d if r.get("status")=="success"]
fig,ax=plt.subplots(figsize=(7.0,3.0))
ax.scatter(xs,ys,s=26,color=S1,alpha=0.75,edgecolor=SURF,linewidth=0.8,zorder=3)
z=np.polyfit(xs,ys,1); xf=np.linspace(min(xs),max(xs),50)
ax.plot(xf,np.polyval(z,xf),color=S2,lw=2,zorder=4)
ax.annotate(f"slope ≈ {z[0]:.1f} ms per additional facing",xy=(0.97,0.06),xycoords="axes fraction",
            ha="right",fontsize=8.5,color=MUTED)
tidy(ax,"End-to-end latency (ms)"); ax.set_xlabel("Product facings in image",fontsize=8.5)
ax.set_title(f"Latency scaling with shelf density ({len(xs)} images, 13–287 facings)",
             fontsize=10,color=INK,pad=8,loc="left")
fig.tight_layout(); fig.savefig("/tmp/figs/fig4_scaling.png",dpi=200); plt.close(fig)
print("figures written:")
for p in sorted(Path("/tmp/figs").glob("*.png")): print(f"  {p.name}  {p.stat().st_size//1024} KB")
print(f"scatter points: {len(xs)}  slope={z[0]:.2f} ms/facing  intercept={z[1]:.0f}")
