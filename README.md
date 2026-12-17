# 知识表示与推理 · 实验六：检索增强生成（RAG）

基于 LangChain、FAISS 和本地预训练模型构建一个英文知识库问答系统，完成示例系统、自建知识库、参数对比以及 stuff / refine 问答链对比实验。

## 1. 项目结构

```text
.
├── RAG.py                         # 示例系统及公共 RAG 函数
├── task1_custom_rag.py             # 自建计算机网络知识库问答
├── task2_experiments.py            # 分块、提示模板和检索参数对比
├── task3_chain_comparison.py      # stuff 与 refine 链对比
├── asia_documents/                # 9 篇英文示例文档
├── network_documents/             # 6 篇英文计算机网络文档
├── GPT2/                          # 本地生成模型目录
├── all-MiniLM-L6-v2/              # 本地文本嵌入模型目录
├── RESULT/                        # 实验运行结果截图
├── requirements.txt               # 实验依赖及兼容性版本约束
├── 实验6-实验指导手册.pdf
└── 实验六报告模版.docx
```

## 2. 实现原理

1. 使用 `TextLoader` 读取知识库中的 TXT 文档，并保留来源文件信息。
2. 将文档分块，通过 all-MiniLM-L6-v2 生成文本向量，建立 FAISS 索引。
3. 根据问题检索相关文本块，将检索结果与问题组织为提示词。
4. 使用 GPT-2 生成回答，并输出检索到的来源文档与文本块编号。

示例系统使用 `CharacterTextSplitter`；自建知识库使用 `RecursiveCharacterTextSplitter`。默认分块大小为 500 字符、重叠大小为 100 字符，检索参数 `k=3`。GPT-2 每次最多生成 200 个新 token，关闭随机采样。

## 3. 环境配置

推荐 Python 3.10。实验使用 CPU 或 CUDA 均可，代码自动检测 CUDA 并选择设备。在已有 PyTorch 环境中，无须重新安装 PyTorch 或 CUDA。

实验开发环境为 Ubuntu 22.04、Python 3.10、RTX 5070 Laptop GPU、PyTorch 2.11.0+cu130。若从空环境开始，请先安装适合自身平台的 PyTorch（支持 CPU 或对应的 CUDA 构建），随后安装其余依赖。

```bash
conda create -n rag python=3.10 -y
conda activate rag
# 如有需要，先按自己的 CPU/CUDA 平台安装 PyTorch。
python -m pip install -r requirements.txt
python -m pip check
```



LangChain 固定为 0.3.27、LangChain Community 固定为 0.3.31，与指导手册一致。为避免旧接口与新版库的兼容问题，同时约束 Transformers、Tokenizers、Hugging Face Hub 等版本。若环境中已存在 datasets 5.x，依赖文件会将其调整为与当前 Hugging Face Hub 兼容的 4.8.5，并约束配套的 fsspec。

## 4. 本地模型备

本仓库忽略大型模型权重文件（如 `.bin`、`.safetensors`）。仅克隆仓库不能直接执行推理。

请将完整 `GPT2/` 和 `all-MiniLM-L6-v2/` 目录复制到项目根目录，保留模型权重、配置、分词器，以及嵌入模型原有的 Sentence Transformers 配置（如有）。不要仅复制模型配置文件。

程序默认使用本地模型，设置 Hugging Face 离线环境变量，不会自动下载权重。启动后若提示 `Missing local model weights`，请检查上述目录是否包含完整模型。

## 5. 运行实验

进入仓库根目录后依次执行下列命令，均无需额外命令行参数。

### 示例系统

```bash
python RAG.py
```

使用亚洲主题知识库，测试 3 个问题，输出生成回答和检索来源。

### 任务 1：自建知识库

```bash
python task1_custom_rag.py
```

使用 `network_documents/` 中的六篇文档，分别测试 ARP、IPv4、ICMP、UDP/TCP、TCP 三次握手以及 DNS/HTTP 等知识点。

### 任务 2：参数对比

```bash
python task2_experiments.py
```

固定比较问题为 `How does UDP differ from TCP in reliability and delivery?`，自动执行以下实验：

| 实验 | 对比设置 |
| --- | --- |
| 文档分块 | `(chunk_size, chunk_overlap)` = `(250, 100)`、`(500, 100)`、`(800, 100)`、`(500, 0)` |
| 提示模板 | 原始模板、JSON 输出、JSON + 至少两个来源引用 |
| 检索参数 | `k=1、3、5` |

程序记录分块数量与长度、回答、检索来源，并检查生成文本是否为合法 JSON、引用文件是否来自实际检索结果。模型选择思考题为报告中的分析内容，不额外下载或运行其他模型。

### 任务 3：stuff 与 refine 链对比

```bash
python task3_chain_comparison.py
```

在相同知识库、模型、问题及 `k=3` 下，分别运行两种链。stuff 一次性拼接检索内容，refine 逐个处理文档并修订回答。使用 LangChain 回调统计实际 LLM 输入提示次数，使用 `perf_counter()` 记录问答链耗时（不计模型加载和预热）。比较结果在 `Summary` 中输出。

## 6. 实验结果

运行截图保存在 [`RESULT/`](RESULT/) 中，覆盖示例系统、自建知识库、分块策略、提示模板、检索参数与链类型对比。实际回答和耗时以本机输出为准。

GPT-2 是基础语言模型而非指令微调模型，可能产生重复、偏离问题或不遵循 JSON 格式的回答。检索得到的 `Sources` 是实际返回的文本块来源，不代表生成回答一定正确。实验重点为 RAG 流程和不同配置的影响，不人为修正模型输出。

## 7. 常见问题

- `LangChainDeprecationWarning`：旧版接口的弃用提示；为保持与实验指导手册一致，不必因此升级至 LangChain 1.x。
- `temperature` 警告：关闭随机采样后，该生成参数可能被忽略。
- `BucketNotFoundError` 导入失败：检查 datasets 与 huggingface-hub 版本是否符合本仓库依赖约束。
- `Missing local model weights`：补齐老师实验包中的本地模型文件。
- `CUDA available: False`：程序将使用 CPU；若希望使用 GPU，请检查 PyTorch 的 CUDA 构建和显卡驱动。
