"""Run the paired 2x2x2 experiment. Requires only the standard library."""
import argparse
import csv
import hashlib
import json
import math
import platform
import random
import statistics as stats
import time
from collections import defaultdict
from pathlib import Path
from core import Index, draft, validate, overlap, support, BASE
from questions import bank

QS=bank()
CONFIGS=[(m,b,r) for m in ("fixed","event") for b in (False,True) for r in (False,True)]
def name(mode,mmr,rerank):
    return mode[0].upper()+("M" if mmr else "S")+("+" if rerank else "-")

def score(ix,item,ctx):
    gold=set(item["gold"])
    got=set(ctx["ids"])
    hits=len(gold & got)
    space=sum(overlap(ix.spans[i],span) for i in gold for span in ctx["spans"])
    out=validate(draft(item["q"],ctx),ctx)["claims"]
    checks=[b for c in out for b in support(c,ctx["ids"])]
    return dict(qid=item["qid"],kind=item["kind"],group=item["group"],
                hit=int(hits>0),full=int(gold<=got and bool(gold)),purity=space/ctx["chars"],
                cost=ctx["cost"],unique=ctx["chars"],answered=int(bool(out)),
                exact=int({c["cite"] for c in out}==gold and all(checks)),
                supported=sum(checks),atoms=len(checks),ids=" ".join(ctx["ids"]),
                blocks=" ".join(map(str,ctx["blocks"])),cited=" ".join(x["cite"] for x in out))

def experiment(ix,mmr=False,rerank=False,lam=.65,k=3,fetch=12,qs=QS):
    return [score(ix,x,ix.run(x["q"],mmr,rerank,lam,k,fetch)) for x in qs]

def summary(rows):
    inside=[x for x in rows if x["kind"]!="outside"]
    outside=[x for x in rows if x["kind"]=="outside"]
    count=lambda k:sum(x[k] for x in inside)
    out={k:count(k) for k in ["hit","full","answered","exact","supported","atoms"]}
    out.update(n=len(inside),neg=len(outside),rejected=sum(x["exact"] for x in outside))
    for k in ("purity","cost","unique"):
        out[k]=round(stats.mean(x[k] for x in inside),6)
    for kind in ["literal","paraphrase","pair"]:
        part=[x for x in inside if x["kind"]==kind]
        out[kind]={k:sum(x[k] for x in part) for k in ("hit","full","exact")}
    return out

def compare(a,b,key="full",n=10000):
    groups=defaultdict(list)
    for x,y in zip(a,b,strict=True):
        assert x["qid"]==y["qid"]
        if x["kind"]!="outside":
            groups[x["group"]].append(y[key]-x[key])
    delta=[sum(v) for v in groups.values()]
    size=sum(map(len,groups.values()))
    rng=random.Random(262)
    samples=sorted(100*sum(rng.choices(delta,k=len(delta)))/size for _ in range(n))
    return dict(groups=len(delta),gain=sum(v==1 for g in groups.values() for v in g),
                loss=sum(v==-1 for g in groups.values() for v in g),
                pp=round(100*sum(delta)/size,3),low=round(samples[int(n*.025)],3),
                high=round(samples[int(n*.975)-1],3))

def timing(ix,reps):
    # Alternate execution order across repetitions; time retrieval only, no disk or generator.
    qs=[x["q"] for x in QS if x["gold"]]
    rng=random.Random(262)
    samples=defaultdict(list)
    for q in qs[:16]:
        ix.run(q)
    for t in range(reps):
        rng.shuffle(qs)
        for j,q in enumerate(qs):
            variants=CONFIGS[4:]
            if (t+j)%2:
                variants=variants[::-1]
            for m,b,r in variants:
                start=time.perf_counter_ns()
                ix.run(q,mmr=b,rerank=r)
                dt=(time.perf_counter_ns()-start)/1e6
                samples[name(m,b,r)].append(dt)
    return {k:[round(stats.median(v),5),round(sorted(v)[math.ceil(.95*len(v))-1],5)]
            for k,v in sorted(samples.items())}

def dump(p,obj):
    p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=BASE/"runs")
    ap.add_argument("--reps",type=int,default=5)
    ap.add_argument("--check",action="store_true")
    args=ap.parse_args()
    folder=args.out
    folder.mkdir(parents=True,exist_ok=True)
    idx={m:Index(m) for m in ("fixed","event")}
    data={name(m,b,r):experiment(idx[m],b,r) for m,b,r in CONFIGS}
    metrics={k:summary(v) for k,v in data.items()}
    for k,v in metrics.items():
        print(k,*[v[i] for i in ("hit","full","exact","answered","purity","rejected")],
              *[v[i]["full"] for i in ("literal","paraphrase","pair")],flush=True)
    pairs=[("FS-","ES-"),("FS+","ES+"),("ES-","EM-"),("ES+","EM+"),("ES-","ES+"),("EM-","EM+")]
    diffs={a+" to "+b:{k:compare(data[a],data[b],k) for k in ("full","exact")} for a,b in pairs}
    dump(folder/"questions.json",QS)
    with (folder/"traces.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=["config",*data["FS-"][0]],lineterminator="\n")
        w.writeheader()
        for key,items in data.items():
            for x in items:
                w.writerow(dict(config=key,**x))
    sensitivity={}
    def add(k,rows):
        v=summary(rows)
        sensitivity[k]=[v[i] for i in ("full","exact","cost","purity")]+[v["pair"]["full"]]
    for lam in [.35,.5,.65,.8,.95,1.]:
        add(f"lambda={lam}",experiment(idx["event"],True,True,lam=lam))
    for width,ov in [(80,16),(100,0),(100,20),(120,24),(160,32),(100,50)]:
        add(f"window={width}/{ov}",experiment(Index("fixed",width,ov),False,True))
    for k in [1,2,3,4,5,8,12]:
        for m in ("fixed","event"):
            add(f"{m} k={k}",experiment(idx[m],False,True,k=k))
    for seed in range(10):
        add(f"order={seed}",experiment(Index("fixed",seed=seed),False,True))
    report=dict(metrics=metrics,paired=diffs,sensitivity=sensitivity,
                corpus_sha256=hashlib.sha256(idx["event"].text.encode()).hexdigest())
    dump(folder/"report.json",report)
    if args.check:
        assert json.loads((BASE/"reference/report.json").read_text(encoding="utf8"))==report
        print("All deterministic metrics reproduced")
    if args.reps:
        bench={"python":platform.python_version(),"os":platform.system(),"repeats":args.reps,
               "ms_p50_p95":timing(idx["event"],args.reps)}
        print(bench)
        dump(folder/"latency.json",bench)
if __name__=="__main__":
    main()

