"""A small, optional CPU check of constrained evidence selection; never executes model output."""
import json
import itertools
import random
from pathlib import Path
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda
from lc_app import build, retrieve
from core import CASES,record,validate
from questions import bank

MODEL="Qwen/Qwen2.5-0.5B-Instruct"
prompt=PromptTemplate.from_template("""你负责根据实验回答 Git 问题。请选出初始条件和操作都与问题匹配的记录。若证据不足请选择 D。只输出一个大写字母。
问题：{question}
{evidence}
{options}
答案：""")

def sample():
    qs=bank()
    rng=random.Random(262)
    # Two single-command questions of each type and two comparisons per state.
    groups=[rng.sample(qs[base+a:base+b],2) for base in range(0,240,40)
            for a,b in ((0,16),(16,32),(32,40))]
    return list(itertools.chain.from_iterable(groups))+rng.sample(qs[240:],6)

def reader(revision):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    torch.set_num_threads(3)
    tok=AutoTokenizer.from_pretrained(MODEL,revision=revision)
    model=AutoModelForCausalLM.from_pretrained(MODEL,revision=revision,torch_dtype=torch.float32,
                                               use_safetensors=True).eval()
    labels="ABCD"
    ids=[tok.encode(c,add_special_tokens=False) for c in labels]
    assert all(len(i)==1 for i in ids)
    choices=[]
    @torch.inference_mode()
    def predict(p):
        msg=[{"role":"user","content":p.to_string()}]
        x=tok.apply_chat_template(msg,add_generation_prompt=True,return_tensors="pt")
        scores=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[0,-1,[i[0] for i in ids]]
        # Same prompt and forward pass: also inspect a post hoc A-C-only decoder.
        choices.append(labels[int(scores[:3].argmax())])
        return labels[int(scores.argmax())]
    return prompt | RunnableLambda(predict) | StrOutputParser(),choices

def run(chain,forced):
    ret=build()
    result=[]
    for q in sample():
        ids=retrieve(ret,q["q"])["ids"]
        assert len(ids)==3
        row={"id":q["qid"],"kind":q["kind"],"gold":q["gold"],"ids":ids}
        is_pair="比较" in q["q"]
        options="A. 1与2  B. 1与3  C. 2与3  D. 证据不足" if is_pair else "A. 1  B. 2  C. 3  D. 证据不足"
        for variant,order in [("rank",ids),("reverse",ids[::-1])]:
            choices=list(itertools.combinations(order,2 if is_pair else 1))+[()]
            context="\n".join(f"记录{j+1}：{record(CASES[key])}" for j,key in enumerate(order))
            pred=chain.invoke({"question":q["q"],"evidence":context,"options":options})
            picks=choices["ABCD".index(pred)]
            validate({"claims":[dict(cite=i,after=CASES[i]["after"],ok=not CASES[i]["code"])
                                for i in picks]}, {"ids":ids})
            row[variant]=pred
            row[variant+"_ids"]=list(picks)
            row[variant+"_abc"]=list(choices["ABCD".index(forced[-1])])
        result.append(row)
        print("MODEL_ROW",json.dumps(row),flush=True)
    return result

def summarize(rows):
    pos=[r for r in rows if r["gold"]]
    neg=[r for r in rows if not r["gold"]]
    out={"n":len(pos),"outside":len(neg),
         "available":sum(set(r["gold"])<=set(r["ids"]) for r in pos),
         "rank_reader":sum(set(r["gold"])==set(r["ids"][:len(r["gold"])]) for r in pos),
         "changed":sum(set(r["rank_ids"])!=set(r["reverse_ids"]) for r in pos)}
    for mode in ("rank","reverse"):
        out[mode]=dict(correct=sum(set(r[mode+"_ids"])==set(r["gold"]) for r in pos),
                       outside_rejected=sum(not r[mode+"_ids"] for r in neg),
                       abstain=sum(not r[mode+"_ids"] for r in pos))
        out[mode]["abc_correct"]=sum(set(r[mode+"_abc"])==set(r["gold"]) for r in pos)
    out["abc_changed"]=sum(set(r["rank_abc"])!=set(r["reverse_abc"]) for r in pos)
    return out

if __name__=="__main__":
    import argparse
    from huggingface_hub import model_info
    ap=argparse.ArgumentParser()
    ap.add_argument("--revision",default="7ae557604adf67be50417f59c2c2f167def9a775")
    args=ap.parse_args()
    revision=args.revision or model_info(MODEL).sha
    print("MODEL_REVISION",revision,flush=True)
    rows=run(*reader(revision))
    result=dict(model=MODEL,revision=revision,metrics=summarize(rows),rows=rows)
    print("MODEL_SUMMARY",json.dumps(result["metrics"]),flush=True)
    Path("runs").mkdir(exist_ok=True)
    Path("runs/lm.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")

