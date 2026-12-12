"""Partial recording and equal-character budget controls; these are post hoc."""
from core import Index, CASES, overlap, record
from questions import bank
import json
from pathlib import Path

def calculate():
    variants={}
    for m in ("fixed","event"):
        ix=Index(m)
        for policy in ("3","300 chars"):
            result=dict(touch=0,half=0,core=0,full=0,cost=0,n=0)
            for q in bank():
                if not q["gold"]:
                    continue
                indices=ix.select(q["q"],ix.pool(q["q"]),rerank=True,k=12)
                picked=[]
                for i in indices:
                    if len(picked)==3 and policy=="3":
                        break
                    if policy=="300 chars" and sum(len(ix.chunks[j].text) for j in picked+[i])>300:
                        break
                    picked.append(i)
                ctx=ix.context(picked)
                spans=ctx["spans"]
                fracs=[]
                basic=[]
                for key in q["gold"]:
                    a,b=ix.spans[key]
                    txt=record(CASES[key])
                    target=[(a+txt.index("初态"),a+txt.index("）")),(a+txt.index("git "),b-1)]
                    basic.append(all(any(l<=start and r>=end for l,r in spans) for start,end in target))
                    fracs.append(sum(overlap((a,b),s) for s in spans)/(b-a))
                result["n"]+=1
                result["cost"]+=ctx["cost"]
                result["touch"]+=int(min(fracs)>0)
                result["half"]+=int(min(fracs)>=0.5)
                result["core"]+=int(all(basic))
                result["full"]+=int(min(fracs)==1)
            result["cost"]=round(result["cost"]/result["n"],3)
            variants[m+" "+policy]=result
    return variants

if __name__=="__main__":
    result=calculate()
    print(json.dumps(result,indent=2))
    Path("runs").mkdir(exist_ok=True)
    Path("runs/control.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

