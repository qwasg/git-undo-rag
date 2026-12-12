# Git 撤销操作问答 · 证据与评估

[![Git and LangChain checks](https://github.com/qwasg/git-undo-rag/actions/workflows/check.yml/badge.svg)](https://github.com/qwasg/git-undo-rag/actions/workflows/check.yml)
[![Reader check](https://github.com/qwasg/git-undo-rag/actions/workflows/reader.yml/badge.svg)](https://github.com/qwasg/git-undo-rag/actions/workflows/reader.yml)

同一文件先暂存、再编辑。此时撤销暂存和同时恢复两处，分别会留下什么？用真实临时仓库记录结果，再检查中文检索系统是否选对初态和命令。

| 初态 | 记录 | 实测操作 | 终态 |
|---|---|---|---|
| BCD | S3T01 | `git restore -- f` | BCC |
| BCD | S3T02 | `git restore --staged -- f` | BBD |
| BCD | S3T03 | `git restore --staged --worktree -- f` | BBB |

三位依次表示 HEAD、索引与工作区。A 为父提交，B 为当前提交，C 为新暂存内容，D 为工作区修改，N 为新的反做提交，横杠表示文件不存在。命令表只描述本实验中的单文件快照。不要在自己的仓库中照抄可能覆盖数据的命令。

## 直接运行

主实验和回放只需要 Python 3.12，读取已保存的快照。无需模型、网络或密钥。

```sh
python core.py "同一文件有两层修改，先 add 再编辑。比较 git restore --staged -- f 和 git restore --staged --worktree -- f 各自的成败及最终状态。"
python evaluate.py --check
python demo.py
```

打开 `runs/Git-RAG-Explorer.html` 即可离线回放。先比较两个操作，再看 Q075 的错误引用、Q154 的正确配对、Q257 的越界误答。页面是实验回放，不会执行 Git。`runs/traces.csv` 含 2,112 组逐题结果，`runs/questions.json` 含完整问题和标签。`runs/report.json` 中的差值为百分点，相关性为比例，延时单独记录。

## 复现结果

240 道库内题由 96 道完整命令题、96 道改写题、48 道比较题组成。另有 24 道越界题。均为设计题，不能用来估计真实学生问答的正确率。每次以相同 TF-IDF 词表检索 12 个候选并保留 3 块。F 为 100 字符窗口、20 字符重叠，E 为完整事件，S 为相似度，M 为 λ = 0.65 的 MMR，+ 为规则重排。

| 配置 | 至少命中一条 / 240 | 证据齐全 / 240 | 严格正确 / 240 | 越界拒答 / 24 |
|---|---:|---:|---:|---:|
| FS- |54|41|33|23|
| FM- |24|18|17|22|
| FS+ |60|47|31|22|
| FM+ |47|39|32|23|
| ES- |131|114|64|22|
| EM- |114|94|56|22|
| ES+ |171|158|118|22|
| EM+ |154|139|105|22|

主实验按排名取回一条或两条完整记录，再直接读取三个状态位和成败。ES+ 的 1,152 个断言均能在引用中找到，仍有 122 题未答对。逐字段忠实度不衡量是否选中了问题要问的操作。Q075 所需的两个操作分别排在第一、第三位，直接取前两位就会出错。

- [主实验数据与配对区间](reference/report.json) · [本地延时](reference/latency.json) · [所有 Git 状态](snapshot.json)
- `python probe.py` 在独立临时目录内重跑 96 个案例，需要 Git。主快照为 Git 2.55.0.windows.2。脚本不使用传入问题构造命令。用 `python probe.py --save runs/new.json` 可另存新快照，目标文件必须尚不存在。
- `python sensitivity.py` 检查不同证据完整性准则与统一 300 字符上限。对照 [control.json](reference/control.json)。
- `python intervene.py` 模拟提供正确或错误初态及拆分比较题。正确初态来自标签，199/240 是额外输入已知条件下的结果，[不能与自动问答直接比较](reference/intervention.json)。
- `python -m unittest -v` 检查重叠片段、状态转移、题库唯一性和 480 个被人为改坏的回答。未安装 LangChain 时仅跳过接口一致性测试。
- `python evaluate.py --check --reps 7` 重算主结果和 10,000 次分组重采样，核对可确定的统计量。耗时会随机器变化。计时仅覆盖 Python 检索核心，包括向量化和上下文拼接，不含建库、模型和网络。

## LangChain 与小模型实验

建议在独立环境中安装 `requirements.txt`。`lc_app.py` 组合 BaseLoader、TextSplitter、Embeddings、InMemoryVectorStore、BaseRetriever、PromptTemplate 与 PydanticOutputParser。

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python lc_app.py "只改了工作区，还没暂存。执行 git reset --keep HEAD~1 后，命令成败和三处状态如何？"
```

默认使用确定性读出器。可另装 `langchain-ollama` 并通过 `--model` 指定本机已有模型。该自由生成接口未纳入论文分数。接口测试比较了两种分块下全部 528 份有序前三名及 10 条解析路径。[跨平台验证记录](https://github.com/qwasg/git-undo-rag/actions/runs/48979273573)。

要重跑独立语言模型选证实验，在已装好依赖的 Python 3.12 CPU 环境中执行以下命令。首次运行需下载模型权重。

```sh
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==4.57.6
python lm_probe.py
```

使用 [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) 的固定修订版。按初态分层抽取 36 道库内题和 6 道越界题。对原序与逆序证据分别做一次前向计算，比较下一个标记 A/B/C/D 的分数，D 是拒答。原序下模型在 36 道库内题全部拒答。事后只比较 A/B/C 三项时，两种顺序均总选 A，答对数从 18 降至 3。这个诊断没有改变提示，不能推广到其他语言模型或开放式回答。见 [逐题读出结果](reference/lm.json) 和 [运行日志](https://github.com/qwasg/git-undo-rag/actions/runs/48979832349)。

## 边界与资料

仅涉及两次连续提交、单文件、无合并冲突的仓库。没有针对真实项目恢复数据的保证。资料来自本项目生成的实验记录，解释参考 [git-restore](https://git-scm.com/docs/git-restore)、[git-reset](https://git-scm.com/docs/git-reset)、[git-checkout](https://git-scm.com/docs/git-checkout)、[git-revert](https://git-scm.com/docs/git-revert) 和 [LangChain Retrieval](https://docs.langchain.com/oss/python/langchain/retrieval)。

