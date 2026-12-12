"""Designed questions, not traffic logs. Labels refer to cases, never to chunks."""
from probe import OPS

LEADS = [
    ["仓库很干净，暂存区和工作区都没动过", "磁盘和索引都与 HEAD 一致", "当前没有任何本地修改", "文件已提交，工作区干净", "文件的三个版本相同", "工作区、暂存区均干净"],
    ["只改了工作区，还没暂存", "在磁盘上编辑过，没有 add", "只有未暂存的内容变更", "改了文件，索引仍和提交一致", "文件有新内容但没放进暂存区", "工作区有修改，尚未执行 add"],
    ["修改已经全部暂存，此后没动过", "编辑后执行了 add，再没改", "工作区与索引一样，已有暂存的修改", "新版本已经加入索引，磁盘没再变", "所有内容修改都已暂存", "只有暂存的改动，文件还在"],
    ["先暂存了修改，随后又编辑了一次", "同一文件既有暂存又有未暂存的修改", "我 add 后又改了文件", "文件改了两次，中间暂存过", "暂存区有一版，工作区另有新改动", "同一文件有两层修改，先 add 再编辑"],
    ["工作区文件已删除，删除还没暂存", "只在磁盘上删了文件，索引未动", "文件被删但没有执行 add 或 rm", "删除操作仍未暂存", "暂存区还保留原文件，本地把它删掉了", "直接删除工作区文件，没记入索引"],
    ["已经暂存删除，磁盘上也没文件", "用 git rm 同时移除了索引和工作区里的文件", "文件没了，删除也已加入暂存区", "删除已暂存，工作区为空", "索引与磁盘都不再有该路径", "暂存区和工作区都已移除这个文件"],
]
PARAPHRASE = [
    "restore 不加选项，从索引取回 f", "只给 restore 加 --staged，撤销 f 的暂存",
    "restore 同时选 --staged 和 --worktree，来源用默认值", "restore 指定父提交为来源，只写工作区",
    "restore 从上一个提交仅回填索引", "restore 从父提交回填暂存区和工作区",
    "reset 软退一版", "用 reset 的默认混合模式退回父提交",
    "向前一版做 reset 硬重置", "reset 带 --keep 回到上一次提交",
    "用 reset 的 --merge 模式回退一级", "把 reset 的目标写成父提交，限定文件 f",
    "checkout 单个路径 f，不指定版本", "checkout 指定上一个提交并只检出 f",
    "执行 revert 反做最新提交并接受默认说明", "对 f 做路径级 reset，来源为当前 HEAD",
]
PAIRS = [(1,2),(2,3),(4,6),(5,12),(7,8),(9,10),(10,11),(15,9)]
OUTSIDE = [
    "仓库干净时 git stash pop 会带回哪些文件？","分支已经推送后，git revert 一个合并提交应选哪个父节点？",
    "如何恢复已经被垃圾回收的提交？","文件已删除而且没暂存，git clean -fd 会恢复它吗？",
    "用 git reset --hard HEAD~5 能回到第五个祖先吗？","先暂存再编辑后，如何只还原第三行？",
    "执行 git restore --staged -- f 对符号链接权限有什么影响？","改完文件后，git restore --ours -- f 如何处理冲突？",
    "仓库干净，git checkout HEAD~1 -- f 对子模块会做什么？","只改工作区还没暂存，git reset --hard HEAD~1 会清除未跟踪目录吗？",
    "git restore --source=HEAD~1 -- f 会绕过稀疏检出吗？","暂存删除后 git reset HEAD -- f 能否还原换行符属性？",
    "刚刚 git add 一个从未提交的新文件，如何取消暂存？","暂存区干净，撤销远端标签的推送要怎么办？",
    "把 git reset --soft HEAD~1 放到浅克隆的边界会怎样？","同一个文件有两层修改，git restore --patch -- f 怎么选块？",
    "有两个文件时 git restore --staged -- f 是否会改变第二个文件？","工作区干净，reset --merge HEAD~1 会改 reflog 过期时间吗？",
    "如何配置 Git 的用户名？","怎样修改最近一次提交的作者邮箱？","磁盘损坏后如何找回没提交的图片？",
    "怎样批量压缩仓库中的历史对象？","git bisect 怎么跳过坏掉的构建？","如何为 tag 添加签名？",
]

def bank():
    rows=[]
    def add(kind,q,s,*ops):
        rows.append(dict(qid=f"Q{len(rows)+1:03}",kind=kind,q=q,
                         gold=[f"S{s}T{o:02}" for o in ops],group=kind+":"+str(ops)))
    def cmd(t):
        return "git "+OPS[f"T{t:02}"][0]
    for s,leads in enumerate(LEADS):
        for t in range(1,17):
            add("literal",f"{leads[(s+t)%6]}。执行 {cmd(t)} 后，命令成败和三处状态如何？",s,t)
        for t in range(1,17):
            add("paraphrase",f"{leads[(s+t+2)%6]}。若{PARAPHRASE[t-1]}，最终三处是什么状态，能成功吗？",s,t)
        for j,(a,b) in enumerate(PAIRS):
            add("pair",f"{leads[(s+j+1)%6]}。比较 {cmd(a)} 和 {cmd(b)} 各自的成败及最终状态。",s,a,b)
    for q in OUTSIDE:
        add("outside",q,-1)
    return rows

