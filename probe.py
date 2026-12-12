"""Replay 96 isolated Git cases. No command is accepted from an end user."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import tempfile

BASE = Path(__file__).resolve().parent
# Setup and command lists are closed and independent of the question set.
STATES = {
    "S0": ("工作区干净，文件与暂存区都和当前提交一致", "BBB"),
    "S1": ("只修改工作区，编辑过文件但还没有暂存", "BBD"),
    "S2": ("修改已全部暂存，执行 add 后没有继续编辑", "BCC"),
    "S3": ("先暂存一次，随后又改了同一个文件，存在两层修改", "BCD"),
    "S4": ("工作区文件已删除，还没有暂存这次删除", "BB-"),
    "S5": ("删除已暂存，文件从索引和工作区一起移除", "B--"),
}
OPS = {
    "T01": ("restore -- f", "从暂存区还原工作区文件"),
    "T02": ("restore --staged -- f", "用默认来源取消暂存"),
    "T03": ("restore --staged --worktree -- f", "以默认源同时恢复暂存区与工作区"),
    "T04": ("restore --source=HEAD~1 -- f", "用父提交恢复工作区"),
    "T05": ("restore --source=HEAD~1 --staged -- f", "用父提交恢复暂存区"),
    "T06": ("restore --source=HEAD~1 --staged --worktree -- f", "用父提交同时恢复两处"),
    "T07": ("reset --soft HEAD~1", "软重置到上一提交"),
    "T08": ("reset --mixed HEAD~1", "混合重置到上一提交"),
    "T09": ("reset --hard HEAD~1", "硬重置到上一提交"),
    "T10": ("reset --keep HEAD~1", "保留本地改动的重置尝试"),
    "T11": ("reset --merge HEAD~1", "合并模式重置到上一提交"),
    "T12": ("reset HEAD~1 -- f", "按路径把索引重置到父提交"),
    "T13": ("checkout -- f", "从索引检出单个文件"),
    "T14": ("checkout HEAD~1 -- f", "从父提交检出单个文件"),
    "T15": ("revert --no-edit HEAD", "反做最近提交，不改提交说明"),
    "T16": ("reset HEAD -- f", "以当前提交按路径取消暂存"),
}

def env():
    e = {k:v for k,v in os.environ.items() if not k.upper().startswith("GIT_")}
    e.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull,
             GIT_TERMINAL_PROMPT="0", GIT_AUTHOR_NAME="Probe", GIT_COMMITTER_NAME="Probe",
             GIT_AUTHOR_EMAIL="probe@example.invalid", GIT_COMMITTER_EMAIL="probe@example.invalid",
             GIT_AUTHOR_DATE="2025-01-01T12:00:00Z",GIT_COMMITTER_DATE="2025-01-01T12:00:00Z",
             LC_ALL="C")
    return e

def run_case(st, op):
    with tempfile.TemporaryDirectory(prefix="git-undo-probe-") as tmp:
        root = Path(tmp).resolve()
        f = root / "f"
        def git(args, check=True):
            p = subprocess.run(["git","-c","core.autocrlf=false","-c","commit.gpgsign=false",
                                *args.split()], cwd=root, env=env(), capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=20)
            if check and p.returncode:
                raise RuntimeError((st, op, args, p.stderr))
            return p
        git("init -q -b main --template=")
        if Path(git("rev-parse --show-toplevel").stdout.strip()).resolve() != root:
            raise RuntimeError("Repository isolation failed")
        for content in "AB":
            f.write_bytes((content+"\n").encode())
            git("add -- f")
            git("commit -q -m "+content)
        a, b = git("rev-parse HEAD~1 HEAD").stdout.splitlines()
        if st in ("S2","S3"):
            f.write_bytes(b"C\n")
            git("add -- f")
        if st in ("S1","S3"):
            f.write_bytes(b"D\n")
        if st=="S4":
            f.unlink()
        if st=="S5":
            git("rm -q -- f")
        def read_state():
            ref = git("rev-parse HEAD").stdout.strip()
            head = {a:"A", b:"B"}.get(ref,"N")
            idx = git("show :f",False)
            disk = f.read_bytes().decode().strip() if f.exists() else "-"
            return head+(idx.stdout.strip() if idx.returncode==0 else "-")+disk
        initial = read_state()
        if initial != STATES[st][1]:
            raise AssertionError((st,op,initial))
        p = git(OPS[op][0],False)
        final = read_state()
        head_blob = git("show HEAD:f").stdout.strip()
        count = int(git("rev-list --count HEAD").stdout)
        if len(final)!=3 or (final[0]=="N" and (head_blob!="A" or count!=3)):
            raise AssertionError((st,op,final,head_blob,count))
        return dict(id=st+op,state=st,operation=op,command="git "+OPS[op][0],
                    before=initial,after=final,code=p.returncode,head_blob=head_blob,
                    commits=count,err=p.stderr.strip().splitlines()[:1])

def replay():
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(run_case,s,t) for s in STATES for t in OPS]
        rows = [j.result() for j in jobs]
    return {"git":subprocess.check_output(["git","--version"],text=True).strip(),"cases":rows}

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--save",type=Path,help="Save a new snapshot. Defaults to verification.")
    args=parser.parse_args()
    data=replay()
    print(data["git"],len(data["cases"]),"cases")
    if args.save:
        with args.save.open("x",encoding="utf8") as f:
            json.dump(data,f,ensure_ascii=False,indent=2)
            f.write("\n")
    else:
        baseline=json.loads((BASE/"snapshot.json").read_text(encoding="utf8"))
        def projection(d):
            return {r["id"]:(r["before"],r["after"],r["code"]==0,r["head_blob"],r["commits"])
                    for r in d["cases"]}
        assert projection(data)==projection(baseline), "Git state changed; save a separate snapshot to inspect"
        print("All state transitions match.")

