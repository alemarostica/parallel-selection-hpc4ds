#!/usr/bin/env python3

"""Plot benchmark logs. Usage: python3 plot_res.py [results_directory]"""
import glob
import os
import re
import sys
from statistics import median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else "bash-scripts/v2/results"
OUT = os.path.join(RES,"plots")
MODES = ["mom","rand","fr","frR"]
def parse(name):
    """One dict per run: label, mode, time, rounds, sizes (N after each round).
    Reads all the jobs <name>_j*.txt together."""
    stem = os.path.join(RES, name.removesuffix(".txt"))
    files = [p for p in sorted(glob.glob(stem + "_j*.txt")) if not p.endswith("_err.txt")]
    assert files, f"no logs {stem}_j*.txt"
    runs = []
    for path in files:
        run = None
        with open(path, errors="replace") as f:
            for line in f:
                if line.startswith("###"):
                    m = re.match(r"### (.*?) \| (?:pivot=(\S+) \| )?rep=",line)
                    run = {"label": m[1], "mode": m[2], "sizes" : []}
                elif run is None:
                    continue
                elif m:= re.match(r"\s+round\s+\d+: N=(\d+) .*-> N=(\d+)",line):
                    if not run["sizes"]:
                        run["sizes"].append(int(m[1]))
                    run["sizes"].append(int(m[2]))
                elif m:= re.search(r"\((\d+) rounds.*, ([\d.]+) s\)",line):
                    run["rounds"],run["time"] = int(m[1]), float(m[2])
                    runs.append(run)
    return runs

def stats(runs, mode=None, label=None):
    """(median, below, above) of the selected runs, for error bars"""
    t = [r["time"] for r in runs if(mode is None or r["mode"] == mode) and (label is None or r["label"] == label)]
    assert t, f"no runs for mode={mode} label={label}"
    m = median(t)
    return m,m-min(t),max(t)-m
    


def save(fig,name):
    fig.tight_layout()
    for ext in ("png","pdf"):
        fig.savefig(os.path.join(OUT,f"{name}.{ext}"),dpi=150)
    plt.close(fig)

def bars(name,title,groups,series,log=False,refs={}):
    """groups: x labels. series: {legend: [(median,below,above),...]}."""
    fig,ax = plt.subplots(figsize=(9,4.5))
    w = 0.8/len(series)
    for i, (leg,vals) in enumerate(series.items()):
        x = [g + (i- (len(series) -1) / 2)*w for g in range(len(groups))]
        ax.bar(x,[v[0] for v in vals],w,label=leg,capsize=2,yerr=[[v[1] for v in vals],[v[2] for v in vals]])
    for i, (leg,val) in enumerate(refs.items()):
        ax.axhline(val,ls="--",color=f"C{len(series)+i}",label=leg)
    ax.set_xticks(range(len(groups)), groups)
    ax.set(ylabel="selection time [s]",title=title)
    if log:
        ax.set_yscale("log")
    ax.legend()
    save(fig,name)

def lines(name, title, xs, series, xlabel,ideal=None):
    fig,ax = plt.subplots(figsize=(7,4.5))
    for leg,vals in series.items():
        ax.errorbar(xs,[v[0] for v in vals],marker="o",capsize=3,label=leg,yerr=[[v[1] for v in vals],[v[2] for v in vals]])

    if ideal:  # "strong": time ~ 1/x, "weak": constant time
        for vals in series.values():
            ax.plot(xs,[vals[0][0] * (xs[0] / x if ideal == "strong" else 1) for x in xs],"k:",lw=0.8)
        ax.plot([],[],"k:",label="ideal")
    ax.set(xlabel=xlabel,ylabel="selection time [s]",title=title,xscale="log",yscale="log")
    if ideal:
        ax.set_xticks(xs,[str(x) for x in xs])
        ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.legend()
    save(fig,name)

def by_label(name,title,filename,labels,ticks,log=True):
    runs=parse(filename)
    bars(name,title,ticks,{m:[stats(runs,m,l) for l in labels] for m in MODES},log)

os.makedirs(OUT,exist_ok=True)

# 1. remaining elements per round (first run of each mode)

strong=parse("cfg_strong.txt")
fig,ax= plt.subplots(figsize=(7,4.5))
for mode in MODES[:3]:
    s = next(r for r in strong if r["mode"] == mode and r["label"] == "hybrid cores=64")["sizes"]
    ax.plot(range(len(s)), s, marker="o",label=mode)
ax.set(xlabel="round",ylabel="elements still alive",yscale="log",title="Shrinking of the problem (N=1e10, 16 ranks x 4 threads)")
ax.legend()
save(fig,"1_rounds")

# 2. time against N (16 ranks x 4 threads)

size = parse("cfg_size.txt")
lines("2_size", "Time against N (16 ranks x 4 threads)", [2e8,2e9,2e10,2e11],{m: [stats(size,m,f"N={n}") for n in ("2e8","2e9","2e10","2e11")] for m in MODES}, "N")

# 3. strong scaling

for kind, cores, what in (("threads",[1,2,4,8,16],"1 rank, t threads"),
                          ("mpi",[1,2,4,8,16],"MPI only, one node"),
                          ("hybrid",[32,64,128],"4 threads per rank")):
    lines(f"3_strong_{kind}",f"Strong scaling, N=1e10, {what}",cores,{m: [stats(strong,m,f"{kind} cores={c}") for c in cores] for m in MODES},"cores",ideal="strong")

# 4. effect of k, 5. input distributions

by_label("4_k","Effect of k (N=2e10)","cfg_k.txt",["k=0","k=N/100","k=N/10","k=N-1"],["0","N/100","N/10","N-1"])
dist= ["sorted","reverse","sorted+rebalance","dup-1e6","dup-10"]
by_label("5_distributions","Input distributions (N=2e10)","cfg_dist.txt",dist,dist)

# 6. sample size

runs= parse("cfg_sample.txt")
labels = ["250000", "500000", "1000000", "2000000", "default","4000000", "8000000"]
ticks = [f"{l}\n({next(r for r in runs if r['label'] == f'sample={l}')['rounds']} rounds)" for l in labels]
bars("6_sample", "FR sample size (N=2e10)", ticks, {m: [stats(runs, m, f"sample={l}") for l in labels] for m in ("fr","frR")},
     log=True, refs={m: stats(runs, m, "sample=-")[0] for m in ("mom","rand")})

# 7. ranks x threads

layouts = ["16x1","8x2","4x4","2x8"]
by_label("7_layout", "Ranks x threads per node (N=2.4e11, 16 nodes)", "cfg_layout.txt", [f"layout={x}" for x in layouts], layouts)

# 8. switch size

by_label("8_switch", "Switch size -s (N=1e10, 64 ranks x 2 threads)", "cfg_switch.txt",
         [f"s={x}" for x in (500000,4000000,16000000,64000000)], ["500k", "4M", "16M", "64M"])

# 9. weak scaling

weak = parse("cfg_weak.txt")
nodes = [1,2,4,8,16]
lines("9_weak", "Weak scaling, 1.5e10 elements per node", nodes, {m: [stats(weak,m,f"nodes={n}") for n in nodes] for m in MODES}, "nodes", ideal="weak")

print("plots written to", OUT)

# 10. weak scaling of frR: default sample vs -f 250000 (same job, same nodes)

weakf = parse("cfg_weakf.txt")
lines("10_weak_sample", "Weak scaling of frR, effect of the sample size", nodes,
      {leg: [stats(weakf,"frR",f"nodes={n} f={f}") for n in nodes] for leg,f in (("default sample","default"),("-f 250000","250000"))},
      "nodes", ideal="weak")