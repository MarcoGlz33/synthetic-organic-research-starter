"""Draw the two study questions from audited summary values only."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]/"results"
BLUE, TEAL, INK, GREY = "#375CA7", "#007866", "#162B40", "#53667B"


def draw(report):
    cells = report["conditions"]
    plt.rcParams.update({"font.size":11,"text.color":INK,"axes.labelcolor":GREY,
                         "xtick.color":GREY,"ytick.color":GREY})
    fig,(a,b) = plt.subplots(1,2,figsize=(12.8,5.7))
    fig.subplots_adjust(left=.09,right=.95,top=.70,bottom=.25,wspace=.55)
    fig.text(.045,.906,"How much does a learned prior help?",size=22,weight="bold")
    fig.text(.045,.842,"Synthetic validation   /   18 targets in six groups   /   same targets across conditions",color=GREY,size=12)
    for ax,title in [(a,"Forecast gain by first input strength"),(b,"Membrane time interval coverage")]:
        ax.set_title(title,loc="left",weight="bold",fontsize=14,pad=18,color=INK)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.set_axisbelow(True)
    main = ["quarter","half","three_quarters","continuous"]
    for k,name,col,marker in [("1","One sweep",TEAL,"o"),("2","Two sweeps",BLUE,"s")]:
        v = [cells[c]["budgets"][k]["flex"]["S"]["ratio_gain"] for c in main]
        a.plot([25,50,75,100],v,lw=2.5,color=col,marker=marker,ms=8,label=name)
    a.set_xticks([25,50,75,100],["25%","50%","75%","100%"])
    a.set_yticks([0,.03,.06,.09,.12,.15])
    a.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    a.set_ylabel("Reduction in mean count CRPS")
    a.grid(axis="y",color="#E1E7EB")
    a.axhline(0,color=GREY,lw=1)
    a.margins(x=.08,y=.12)
    items = [("continuous","Single"),("mixture","Fixed mixture"),("offgrid","Off-grid mixture"),
             ("random_mix","Random mixture"),("switching","Fixed switching"),
             ("variable_switch","Variable switching"),("correlated","Correlated recording")]
    y = np.arange(len(items))
    for dy,model,label,col,marker in [(.12,"adaptive","v1.5",BLUE,"s"),(-.12,"flex","v1.6",TEAL,"o")]:
        values = [cells[c]["budgets"]["2"][model]["W"]["recovery"] for c,_ in items]
        b.scatter([r["tau_m_ms"]["inside90"] if r["valid"]==18 else np.nan for r in values],
                  y+dy,s=60,color=col,label=label,marker=marker,zorder=3)
    b.set_yticks(y,[name for _,name in items])
    b.invert_yaxis()
    b.set_xlim(-.5,18.5)
    b.set_xticks(np.arange(0,19,3))
    b.grid(axis="x",color="#E1E7EB")
    b.axvline(.9*18,color=GREY,ls="--",lw=1)
    for ax in (a,b):
        ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,-.16),ncol=2)
    fig.text(.045,.042,"Left shows the learned prior versus the weak prior. Right counts targets inside 90% intervals after two sweeps with the weak prior.",color=GREY,fontsize=10)
    fig.savefig(ROOT/"e0b_v16_validation.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    draw(json.loads((ROOT/"e0b_v16_summary.json").read_text(encoding="utf8")))
