"""Exploratory input controls. Never use hidden state labels in the main benchmark."""
from core import Index, CASES, STATES, OPS, draft
from questions import bank
from pathlib import Path
import json

def select(ix,q,state=None,decompose=False):
    if state is not None and state not in STATES:
        raise ValueError("Unknown state")
    parts=q.split("。比较 ",1)
    if decompose and len(parts)==2:
        commands=parts[1].split(" 各自")[0].split(" 和 ")
        if len(commands)==2:
            return [i for cmd in commands for i in select(ix,parts[0]+"。"+cmd,state)]
    pool=ix.pool(q,len(ix.chunks))
    if state is not None:
        pool=[(i,v) for i,v in pool if CASES[ix.members[i][0]]["state"]==state]
    chosen=ix.select(q,pool[:12],rerank=True)
    ctx=ix.context(chosen)
    ctx["max_score"]=pool[0][1]
    return [x["cite"] for x in draft(q,ctx)["claims"]]

def run():
    ix=Index()
    result={}
    for state_mode in ["unconfirmed","correct","wrong"]:
        for dec in [False,True]:
            counts=dict(literal=0,paraphrase=0,pair=0)
            for item in bank():
                if not item["gold"]:
                    continue
                st=CASES[item["gold"][0]]["state"]
                state={"unconfirmed":None,"correct":st,"wrong":"S"+str((int(st[1])+1)%6)}[state_mode]
                answer=select(ix,item["q"],state,dec)
                counts[item["kind"]]+=int(set(answer)==set(item["gold"]))
            result[state_mode+(" split" if dec else " joint")]=dict(counts,total=sum(counts.values()))
    return result

if __name__=="__main__":
    data=run()
    print(json.dumps(data,indent=2))
    Path("runs").mkdir(exist_ok=True)
    Path("runs/intervention.json").write_text(json.dumps(data,indent=2)+"\n",encoding="utf8")

