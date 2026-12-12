"""Build a standalone, offline viewer for the measured runs. Does not run Git."""
import csv
import json
from pathlib import Path
from core import CASES,STATES,OPS,Index,BASE
from questions import bank
from evaluate import CONFIGS, name

def export(source=BASE/"runs"):
    report=json.loads((source/"report.json").read_text(encoding="utf8"))["metrics"]
    traces={key:{} for key in report}
    with (source/"traces.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            traces[r["config"]][r["qid"]]=[r[k].split() for k in ("blocks","ids","cited")]
    assert all(len(v)==264 for v in traces.values())
    blocks={m[0].upper():[c.text for c in Index(m).chunks] for m in ("event","fixed")}
    data=dict(cases=CASES,states=STATES,ops=OPS,questions=bank(),traces=traces,metrics=report,blocks=blocks)
    html=(BASE/"viewer.html.in").read_text(encoding="utf8")
    out=source/"Git-RAG-Explorer.html"
    out.write_text(html.replace("%%DATA%%",json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")),encoding="utf8")
    print(out)
if __name__=="__main__":
    export()

