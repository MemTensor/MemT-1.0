# MemT SGLang

[English](README.md) | [简体中文](README_zh.md)

`memt-sglang` 为 MemT-1.0 模型提供基于 SGLang 0.5.16 的原生会话记忆。Python 导入命名空间为 `memt_sglang`。

| 模型 | 骨干模型 | 部署配置示例 | 启动脚本 |
| --- | --- | --- | --- |
| MemT-1.0-Nano | Qwen3.6-35B-A3B | 2 张 GPU，TP2 / EP1 / DP1 | [start_memt_nano.sh](start_memt_nano.sh) |
| MemT-1.0-Flash | DeepSeek-V4-Flash | 8 张 GPU，TP8 / EP8 / DP8，attention TP1 | [start_memt_flash.sh](start_memt_flash.sh) |

这些脚本提供可运行的起始配置，尚未经过深入优化；请根据硬件和工作负载调整并行方式、token 预算和并发数。Nano 骨干的 HF 配置标识为 `qwen3_5_moe`。

- [安装](#安装)
- [启动服务](#启动服务)
- [Python 客户端](#python-客户端)
- [HTTP 接口](#http-接口)
- [Checkpoint 与快照格式](#checkpoint-与快照格式)
- [许可证](#许可证)

## 安装

服务端部署需要 Linux、NVIDIA CUDA 和 Python 3.11 或更新版本。在选定的环境中，从本目录安装：

```bash
uv pip install '.[server]'
```

仅作为客户端连接已有服务时：

```bash
uv pip install '.[client]'
```

`server` 可选依赖固定使用 PyTorch 2.11.0、SGLang 0.5.16、Transformers 5.12.1、flashinfer-python[cu13] 0.6.14 和 sglang-kernel 0.4.5。`client` 可选依赖需要 Transformers，不会安装 PyTorch。包内包含 flash-linear-attention 0.5.2 的部分源码，采用 MIT 许可证。

### 可选的 SGLang 源码补丁

三项能力需要在 SGLang 内部改代码。它们是**三个独立补丁文件**，只应用到
你指定的 checkout——安装 wheel 从不隐式修改已有的 SGLang：

| 补丁 | 谁需要 | 不装会怎样 |
| --- | --- | --- |
| `patches/sglang-decode-owners.patch` | Flash memory decode graph | 启动直接拒绝该图（缺 `capture ownership API v1`），而不是去重放已回收的内存 |
| `patches/sglang-stable-topk.patch` | `C4_STABLE_TOPK` | 启动拒绝稳定 top-k（缺 `API v1`），原生 top-k 仍可用 |
| `patches/sglang-dsv4-numerics.patch` | Flash 上的 `MEMT_NUMERICS=strict` | strict 档不可用；没有代码读取它的开关 |

```bash
python tools/apply_sglang_patch.py /path/to/sglang decode-owners --apply
python tools/apply_sglang_patch.py /path/to/sglang stable-topk dsv4-numerics --apply
```

每个文件在应用前都会与 `patches/manifest.json` 校验哈希，且各自都能独立应用到
基线 `fdebc938f7f4d16fe6b9f55dcd9a767cf0899ea1`（0.5.16）。确定性 attention backend
的允许列表通过依赖自带的 `add_deterministic_attention_backend_choices()` 扩展，
这部分不需要补丁。当前交付方式仍是补丁文件；改为 SGLang fork 上可审查的提交、
以 commit 或包版本固定，是预期的替代方案，尚未完成。

模型权重和 tokenizer 文件通过 Hugging Face 分发：

- MemT-1.0-Nano：<https://huggingface.co/MemTensor/MemT-1.0-Nano>
- MemT-1.0-Flash：<https://huggingface.co/MemTensor/MemT-1.0-Flash>

## 启动服务

使用完整的本地 MemT checkpoint 目录，其中应包含配套的 BF16 safetensors 权重、配置和 tokenizer 文件：

```bash
sh start_memt_nano.sh /models/MemT-1.0-Nano
sh start_memt_flash.sh /models/MemT-1.0-Flash
```

按需要服务的模型运行其中一条命令。两个脚本均调用 `python -m memt_sglang.launch`，默认监听 `127.0.0.1:30000`，记忆快照保存在 `./memt-state`。额外的 launcher 参数追加到命令末尾，例如：

```bash
sh start_memt_flash.sh /models/MemT-1.0-Flash \
  --port 30001 --state-directory /data/memt-state
```

用四卡部署 Flash 时，设置 `CUDA_VISIBLE_DEVICES=0,1,2,3` 并传入 `--tp-size 4 --ep 4 --dp-size 4`。需要关闭 custom all-reduce 时，传入原生参数 `--disable-custom-all-reduce`。

### 脚本配置示例

| 配置项 | Nano | Flash |
| --- | --- | --- |
| `CUDA_VISIBLE_DEVICES` | `0,1` | `0,1,2,3,4,5,6,7` |
| TP / EP / DP | 2 / 1 / 1 | 8 / 8 / 8 |
| 每 rank 会话数 / 并发提交数 | 6 / 2 | 6 / 1 |
| 最小 KV token 数 | 2048 | 2048 |
| 最大 prefill token 数 | 16384 | 16384 |
| 最大总 token 数 / 运行请求数 | 65536 / 8 | 65536 / 48 |
| 静态显存比例 | 0.60 | 0.70 |
| 权重 dtype | BF16 | BF16 |
| KV cache | 引擎默认值 | `fp8_e4m3` |
| 上下文长度 | 引擎／配置默认值 | 16384 |
| Attention / linear-attention 后端 | Triton / Triton | 引擎默认值 |
| MoE / sampling 后端 | Triton / PyTorch | Triton / PyTorch |
| 保留流式会话 KV | 关闭 | 开启 |

两个脚本均显式设置记忆和 KV 预算，用于单节点 BF16 服务。Slot read 与 CUDA Graph 需显式开启，见[推荐配置](#推荐配置)。这些值是部署示例，额外的 SGLang 原生参数仍须通过启动校验。

### Launcher 参数

Launcher 根据 `config.json` 顶层的 `model_type` 识别模型（Nano 或 Flash），并校验对应模型的配置字段。服务端不另设模型参数。

| 参数 | 含义 |
| --- | --- |
| `--model-path` | 必填，本地 HF checkpoint 目录。 |
| `--max-sessions-per-rank` | 覆盖 `memt_runtime.max_sessions_per_rank`。 |
| `--max-inflight-commits-per-rank` | 覆盖 `memt_runtime.max_inflight_commits_per_rank`。 |
| `--min-kv-tokens` | 覆盖 `memt_runtime.min_kv_tokens`。 |
| `--json-model-override-args` | 只接受 `{"memt_runtime": {...}}`；模型结构来自 `config.json`。 |
| `--state-directory` | 服务端快照目录；导出／导入快照时必须配置。 |
| `--deterministic-communication` | 为可复现实验选择固定的集合通信设置；不保证整个模型的确定性。默认关闭：custom all-reduce 是否更快取决于卡数、互联与消息大小，因此启动脚本不再隐式禁用它。关闭它的对照必须在结果里说明，因为它改变集合通信耗时。 |
| `--dry-run` | 校验模型和运行时配置，打印启动身份信息及拟传入 SGLang 的参数，不加载 SGLang 或模型权重。 |

例如：

```bash
python -m memt_sglang.launch --model-path /models/MemT-1.0-Nano --dry-run
```

Dry-run 不校验 SGLang 参数。正常启动会在 SGLang 完成参数解析和后处理后，对实际生成的 `ServerArgs` 进行校验，通过后才启动服务。配置校验不会执行 checkpoint 中的 Python 模型代码。

服务使用单节点未量化的 BF16 safetensors 权重。默认关闭 chunked prefill（`--chunked-prefill-size -1`）与 overlap，radix cache 必须关闭；兼容的 prefill/decode shape 可以使用 CUDA Graph，不兼容时使用 eager 路径。`max_prefill_tokens` 不得小于 checkpoint 的 `memt.chunk_tokens`。

Nano 必须关闭 DP attention。Flash 开启 DP attention，并要求 `tp_size == dp_size`，使 attention TP 为 1。Launcher 拒绝 `trust_remote_code`、`--config` 配置合并和 request header overrides。其他不支持的执行模式见 [validation.py](memt_sglang/validation.py)。

### 环境变量

| 变量 | 含义 |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` | 启动脚本使用的 GPU，默认值见上表。 |
| `MEMT_PYTHON` | 启动脚本使用的 Python 可执行文件，默认 `python`。 |
| `MEMT_PORT` | 启动脚本的服务端口，默认 `30000`。 |
| `MEMT_STATE_DIRECTORY` | 启动脚本的快照目录，默认 `./memt-state`。 |
| `MEMT_API_KEY` | CLI 和示例读取的 API key，以 `Authorization: Bearer ...` 发送；该变量不配置服务端的 API key。 |
| `SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES` | 必须保持关闭，开启时会拒绝启动。 |
| `MEMT_EXPERIMENT_METADATA_CACHE` | 跨记忆层复用 token/slot 元数据，默认 `1`。 |
| `MEMT_EXPERIMENT_SLOT_READ` | 按 slot 直接读取状态，默认 `0`。 |
| `MEMT_EXPERIMENT_PREFILL_GRAPH` | Prefill CUDA Graph，默认 `0`。 |
| `MEMT_EXPERIMENT_DECODE_GRAPH` | Decode CUDA Graph，默认 `0`。 |
| `MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH` | 把只读记忆读取纳入 breakable decode graph；Nano 直接可用，Flash 需要先应用 `sglang-decode-owners.patch`。隐含 slot read 与 padded decode query。默认 `0`。 |
| `MEMT_EXPERIMENT_NANO_COMPILE` | 保留精度的 Nano 输出归一化融合与启动预热，默认 `0`。 |
| `MEMT_EXPERIMENT_COMMIT_PLAN_CACHE` | 复用不可变的 eager writer 几何，缓存有界且按 stream 隔离，不含会话或状态内容；默认 `0`。 |
| `MEMT_EXPERIMENT_PADDED_DECODE_QUERY` | 整个 decode batch 按填充后的行读取并屏蔽非活跃行；默认 `0`。 |
| `MEMT_EXPERIMENT_REQUIRE_NATIVE_KV_CAPACITY` | 原生 KV 容量被缩减时拒绝启动；默认 `0`。 |
| `MEMT_EXPERIMENT_PREFILL_OVERLAP` / `MEMT_EXPERIMENT_DECODE_OVERLAP` | 原生阶段 overlap（实验功能），默认 `0`。 |
| `MEMT_EXPERIMENT_QUERY_CHUNKS` | query 分块（实验功能），须配合正的 `--chunked-prefill-size`，且为原生 page size 的整数倍。两个启动脚本都把它留在 `-1`，因此必须在命令行给出（后出现的同名参数生效）。DP attention 会先把它除以 `dp_size` 再校验：DP4 上要 2048 的预算得传 8192。每 rank 2048 是已验证的下限，更小会被接受但给出告警。长于预算的 query 会被切分，被切分的 query 在任何预算下都不与不分块逐位一致。默认 `0`。 |
| `MEMT_EXPERIMENT_COMMIT_CHUNK_POLICY` | 连续 commit 策略，可选 `atomic`（默认）、`global` 或 `tail`。非 atomic 策略要求 `MEMT_EXPERIMENT_QUERY_CHUNKS=1` 和串行 FCFS 调度。`tail` 保留完整写事件，分片前向仍可能产生与 `atomic` 不同的快照。 |
| `MEMT_EXPERIMENT_PARTIAL_MAX_CHUNK_TOKENS` | 单个连续 commit 分片的每 rank 上限。`0` 表示按原生预算限制。使用 `tail` 时，非零值至少要容纳 checkpoint 的一个完整写事件。 |
| `MEMT_EXPERIMENT_QUERY_COALESCE_MS` | 空闲时最多等待该毫秒数（不超过 10）合并 query（实验功能）；默认 `0`（关闭）。 |
| `MEMT_EXPERIMENT_QUERY_COALESCE_REQUESTS` / `MEMT_EXPERIMENT_QUERY_COALESCE_TOKENS` | 合并达到该请求数 / 输入 token 数即放行；默认 4 / 4096。 |

### 推荐配置

开启 metadata 缓存、slot read 和两个阶段的 CUDA Graph：

```bash
MEMT_EXPERIMENT_METADATA_CACHE=1 MEMT_EXPERIMENT_SLOT_READ=1 \
MEMT_EXPERIMENT_PREFILL_GRAPH=1 MEMT_EXPERIMENT_DECODE_GRAPH=1 \
sh start_memt_nano.sh /models/MemT-1.0-Nano
```

Flash 还需显式指定 prefill graph 形状：

```bash
MEMT_EXPERIMENT_METADATA_CACHE=1 MEMT_EXPERIMENT_SLOT_READ=1 \
MEMT_EXPERIMENT_PREFILL_GRAPH=1 MEMT_EXPERIMENT_DECODE_GRAPH=1 \
sh start_memt_flash.sh /models/MemT-1.0-Flash \
  --cuda-graph-config '{"prefill":{"backend":"breakable","bs":[512,1024,4096]},"decode":{"backend":"breakable","bs":[1,2,4,8]}}'
```

已捕获的 graph 无法处理的 batch 以 eager 执行；记忆模块始终以 eager 执行。

布局要求：

- Nano：关闭 DP attention。
- Flash prefill graph 与 query 合并：attention TP1（`tp_size == dp_size == ep_size`，DP ≥ 2），显式传入 `--dp-size`，PP1，A2A `none`，关闭 overlap。

Overlap、query 分块和 query 合并为可选功能，默认关闭，不属于推荐配置。

### Memory decode graph 的开关联动

`MEMT_EXPERIMENT_MEMORY_DECODE_GRAPH=1` 不是一个独立开关。未显式设置时，启动器会自动补齐
四项配套，因为重放记忆读取的图需要它们同时成立：

| 配套开关 | 图开启时的默认 | 作用 |
| --- | --- | --- |
| `MEMT_EXPERIMENT_SLOT_READ` | `1` | 通过 slot 读取记忆，替代 eager gather |
| `MEMT_EXPERIMENT_PADDED_DECODE_QUERY` | `1` | 重放单一 padding 查询形状，而非按 batch 各一档 |
| `MEMT_EXPERIMENT_C4_STABLE_TOPK` | `1` | DSV4 indexer 稳定 top-k：精确且定序确定的 tie 处理 |
| `SGLANG_DSV4_PIN_DECODE_INTERMEDIATES` | `1` | 让捕获的张量在重放间保持存活 |

用的是 `setdefault`，因此**显式值优先**：`MEMT_EXPERIMENT_C4_STABLE_TOPK=0` 保留原生 top-k
策略，而原生选择同样可以配合重放使用。选择策略的数值与图指针所有权是两件独立的事。

**命名**：这里的 `C4` 指压缩倍率为 4 的 KV 路径，是 DSV4 indexer 做 top-k 选择的对象，
**与专家选择无关**；这个开关更准确的读法是"DSV4 indexer 稳定 top-k"。

**开启该图会做什么、不会做什么**：它会固定上面四项配套，但**不会**固定 MHC 归约的切分数——
那属于 strict 数值档（`MEMT_NUMERICS=strict`，Flash 上即
`--enable-deterministic-inference`），是另一个独立决定，也单独记录。未开 strict 档的
graph-on 运行，切分数仍由原生按 batch 大小决定。

它是**选择策略**，不是实现细节。两次都标称开启了 memory decode graph 的运行，
可能在 indexer 于分数并列时保留哪些位置上并不一致，所以四项配套的最终取值都写进启动身份
`execution.memory_decode_graph`。使用该图产生的任何性能或精度结论，都应同时报告这四项。

**stable C4 的硬件资质**：这套实现只在 Blackwell 上
实测通过，其他架构**未经资质认定**。它并非纯 Python 逻辑：附带补丁提供
`topk_transform_512_stable` 这一宽度固定的内核符号，`index_topk` 必须是 512，
符号或 API 版本缺失时启动会直接拒绝（`runtime/stable_c4.py`）。换机器前先在目标卡上
确认该符号存在，再判断能否开启；在未认定的架构上开启，得到的结果不能与其他臂并列比较。

### Flash prefill graph：小 prompt 赚，大 prompt 亏

4×Blackwell 实测，两臂都开 decode graph，并发 1，每对一组提示长度：

| Prompt | 关（ms） | 开（ms） | TTFT 变化 |
| --- | --- | --- | --- |
| 512 | 129.5 | **87.0** | **−32.8%** |
| 1024 | 129.7 | **121.2** | **−6.6%** |
| 2048 | 131.6 | 204.3 | +55.2% |
| 4096 | 197.7 | 370.7 | +87.5% |

趋势单调，两个方向逐轮都稳定。重放省下的是**固定**成本——每个 kernel 的 launch/派发开销，
在这里约 40 ms——而它拿不掉的工作（MoE 计算与 NCCL 集合通信）随 token 数增长。
固定收益除以增长成本，交叉点落在 1024 与 2048 之间，所以**不存在让每一档都更快的档位表**：

- 试过给 2048 单独加一档，仍然慢（+55.2%）。
- padding 成本真实但次要：2048 被抬到 4096 档是 +168%，而单独一档是 +55%。
- 两种模式下提交的记忆状态逐位相同（20/20 层，`max|diff| = 0.000e+00`），
  所以这是启动结构差异，不是数值差异。

做法：只捕获 **512/1024**，更长的 prompt 回退到 eager。回退不是免费的——它的 DP 准入投票
在 2048 上实测 131.6 → 138.7 ms（+5.4%）——但远比重放便宜。要让长 prefill 变快，
不是扩大图的覆盖。两个候选方向都实测过：

- **减少集合通信。** 结构是真实的——prefill MoE 走 `_run_moe_ffn_dp_sync` 的
  `_use_tp_moe_gather` 分支，43 个 MoE 层每层一次 DP gather 加一次 combine——但可回收量小：
  `SGLANG_DP_USE_GATHERV=1` 在 4096 token 上 536.3 → 532.7 ms TTFT（−0.7%，C4）、
  C1 上 270.5 → 267.5 ms（−1.1%），都在散布内。SUM_LEN 下 gathered buffer 本来就只含真实行，
  没有零尾可去，剩下的只是算法差。
- **prefill/decode 重叠。** 这条有效。打开原生 overlap 调度器，4096 token、并发 8：
  TTFT 2018.5 → 1792.3 ms（−11.2%）、TPOT 20.27 → 15.63 ms（−22.9%）、
  输出吞吐 246.1 → 308.9 tok/s（+25.5%）。并发 1 时没有可填的窗口，因此无效。

该图还要求 decode 后端为 breakable。**原生 phase overlap 允许共存**：每个 rank 的前向仍然
提交到同一条有序 stream，图在运行时固定它重放所用的 stream，一旦后续步骤换到别的 stream
就拒绝继续。PDMux 仍然被拒绝，因为它跑的是并发 stream，而不是一条有序 stream。
overlap 的开关状态记录在 `execution.prefill_overlap` 与 `execution.decode_overlap` 里，
因此不能把一个 overlap 设置不同的臂描述成「graph on」。

Launcher 会设置向 worker 传递模型（Nano 或 Flash）、配置身份和快照目录的内部变量，以及 SGLang 模型包路径和必要的内核设置。这些变量由 launcher 管理，不作为部署配置项。

## Python 客户端

使用与服务端匹配的本地 Nano 或 Flash checkpoint。通过 `AutoTokenizer` 加载负责文本与 token 转换的 tokenizer，再调用 `load_chat_format(..., tokenizer=tokenizer)`，得到负责消息格式化的 `chat_format` 和负责解析模型输出、Thinking 及工具调用的 `parser`。将二者传入 `MemTSession`，通过 `chat()` 对话。

记忆读取默认开启。`enable_memory=True` 会在当前回答完成后，将尚未保存的历史及当前逻辑轮写入潜在局部记忆，并清除这些轮次的推理明文上下文；首轮即可使用。需要关闭读取时，单独调用 `set_memory_read(False)`。

可运行的示例：

```bash
python examples/generate.py /models/MemT-1.0-Nano
python examples/document_memory.py /models/MemT-1.0-Nano
python examples/commit_history.py /models/MemT-1.0-Nano
python examples/generate.py /models/MemT-1.0-Flash
```

Flash 在 `AutoTokenizer.from_pretrained()` 中传入 `tokenizer_type="deepseek_v4"`。

- [generate.py](examples/generate.py)：关闭记忆读取和自动历史写入，进行两轮普通对话；第二轮使用保留的对话记录。
- [document_memory.py](examples/document_memory.py)：写入文档，随后利用该记忆回答问题。
- [commit_history.py](examples/commit_history.py)：提交完整问答，保存快照并恢复到新会话。

### 带记忆的对话

```python
import os
from transformers import AutoTokenizer
from memt_sglang.client import (
    MemTSession,
    NativeClient,
    load_chat_format,
)

model_path = "/models/MemT-1.0-Nano"
tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True, trust_remote_code=False
)
# chat_format 负责输入模板和编码；parser 负责解析 Thinking 和工具调用。
chat_format, parser = load_chat_format(
    model_path,
    tokenizer=tokenizer,
    chat_template_kwargs={"enable_thinking": False},
)
client = NativeClient("http://127.0.0.1:30000", api_key=os.environ.get("MEMT_API_KEY"))
session = MemTSession(client, chat_format, parser)

answer = session.chat(
    "I have a three-month-old kitten named memmy who loves eating "
    "small shrimp and is excellent at remembering things."
)
print(answer)

# 回答后，将介绍小猫和当前游戏两轮问答保存到潜在局部记忆，并清除其推理明文上下文。
answer = session.chat(
    "What is a simple game I can play with my kitten?",
    enable_memory=True,
)
print(answer)

# 使用潜在局部记忆中保存的小猫信息回答。
print(
    session.chat("What are my kitten's name, age, favorite food, and special trait?")
)
```

`chat()` 与 HF 一样默认返回回答文本；传入 `return_dict=True` 或配置工具时，返回 `answer`、完成状态，以及原生响应元数据和 `output_ids`。与 HF 一致，回放会保留实际生成的 Thinking、EOS 和截断输出 token；`generation_completed` 与 `turn_completed` 区分生成完成、长度截断和待处理工具调用。

工具链的自动提交会等待最终回答完成，整条链计为一个逻辑轮。当前回答截断时不自动提交，保留供后续完整轮开启 `enable_memory=True`、`commit_history()` 或 `save_state()` 提交。成功时 `memory_updated=True`，`committed_turns` 包含当前逻辑轮。清除明文上下文是指后续提示不再拼接已提交轮次，不会删除 `responses` 或调用方日志。

下表列出成功执行时的请求顺序。每个 control 动作均为一次 `POST /memt/control`；query 和 commit 使用 `POST /generate`。

| Python 调用 | HTTP 请求顺序 |
| --- | --- |
| `MemTSession(...)` | `GET /memt/capabilities` → `create`，其中 `memory_read: true`。 |
| `set_memory_read(enabled)` | `acquire` → `memory_read` → `release`。 |
| `chat(question)` | `acquire` → query → `release`。 |
| `chat(question, enable_memory=True)` | 回答完成且无待执行工具时：`acquire` → query → `begin` → 尚未保存的历史及当前轮各提交一次 commit → `publish` → `release`；首轮也会开启事务。 |

`chat(..., enable_thinking=False)` 为本轮关闭 Thinking；未覆盖时使用原生 HF 模板默认值。`load_chat_format()` 会显式执行 Flash 可信目录下的 `encoding_dsv4.py`；服务端使用已安装的 tokenizer 类，不执行 checkpoint 中的 Python 模型代码。创建会话前会核对客户端与服务端的 HF 模型/tokenizer 身份。

### 保存与恢复

接着上面的示例：

```python
# 保存局部记忆，包括所有尚未保存的对话轮次。
snapshot = session.save_state("memmy_memory.safetensors")
session.close()

with MemTSession(client, chat_format, parser, state=snapshot["path"]) as restored:
    print(len(restored.messages))  # 0：不会恢复对话记录。
    print(restored.chat("How old is my kitten?"))
```

| Python 调用 | HTTP 请求顺序 |
| --- | --- |
| `commit_history()` | `acquire` → `begin` → 每轮保留的 turn 各提交一次 commit → `publish` → `release`；历史为空时不发请求。 |
| `save_state(path=None, overwrite=False)` | `acquire` → `begin` → 回放待提交 turn → `export` 候选状态 → `publish` → `release`。 |
| `close()` | `acquire` → `close`。 |
| `load_state(path)` | `acquire` → `begin` → `import` → `publish`，其中 `memory_read: true` → `release`。 |

`save_state()` 会提交剩余历史，先导出候选状态，再采用该状态，与 HF 保存语义一致。工具结果尚未补齐时禁止保存。快照位于服务端的 `--state-directory`；`close()` 释放会话，不会自动保存。导入会替换记忆、清空本地消息，并自动开启记忆读取。恢复对话记忆时使用新会话。

显式指定的快照名必须是简单的 `.safetensors` 文件名；默认拒绝覆盖，需通过 `overwrite=True` 显式允许。不传 `path` 时会分配新的 ID，且不会覆盖已有文件。导出／导入要求配置身份和原生编码一致，详见[记忆快照](#记忆快照)。

### 标准对话

新建会话，关闭记忆读取和自动写入。

```python
import os
from transformers import AutoTokenizer
from memt_sglang.client import (
    MemTSession,
    NativeClient,
    load_chat_format,
)

model_path = "/models/MemT-1.0-Nano"
tokenizer = AutoTokenizer.from_pretrained(
    model_path, local_files_only=True, trust_remote_code=False
)
# chat_format 负责输入模板和编码；parser 负责解析 Thinking 和工具调用。
chat_format, parser = load_chat_format(
    model_path,
    tokenizer=tokenizer,
    chat_template_kwargs={"enable_thinking": False},
)
client = NativeClient("http://127.0.0.1:30000", api_key=os.environ.get("MEMT_API_KEY"))

with MemTSession(client, chat_format, parser) as chat:
    chat.set_memory_read(False)
    print(chat.chat("Type 'I love MemT' exactly.", enable_memory=False))
    print(
        chat.chat("Translate your previous answer into Chinese.", enable_memory=False)
    )
```

### 文档写入与提交边界

使用前面创建的客户端、chat format 和 parser：

```python
with MemTSession(client, chat_format, parser) as document_session:
    document_session.ingest(
        "I have a three-month-old kitten named memmy who loves eating "
        "small shrimp and is excellent at remembering things."
    )
    print(
        document_session.chat(
            "What are my kitten's name, age, favorite food, and special trait?"
        )
    )
```

记忆写入事件使用 checkpoint 的 `memt.chunk_tokens`，两个已发布模型均为 2048，服务端通过 `chunk_tokens` 字段公布该值。它表示内部写入事件的大小，不是单次 commit 请求的最大长度。

每轮完整问答在一次 prefill 中提交，跨内部写入事件时保留相同的读取快照和原生上下文；编码后的长度必须不超过服务端的 `max_prefill_tokens`。`ingest(document)` 先提交尚未写入的完整历史，再在同一事务中将文档按 `chunk_tokens` 分块提交；文档块之间推进读取快照并重置原生上下文。写入成功后清空本地历史。

### 调用方执行工具

创建会话时通过 `tools` 传入 HF 风格的函数 schema。返回 `requires_action=True` 时，`tool_calls` 包含已解析的工具请求；调用方执行函数，并通过 `submit_tool_results()` 一次性提供所有结果。多轮工具续接和实际生成 token 保留在同一条可回放的 turn 中。工具结果未补齐时，禁止开始新对话、提交历史、写入文档或保存。

以下示例假设应用已定义 `tools` schema 和返回文本的 `execute_tool(call)`。使用独立的工具会话，并持续处理，直到没有待执行的工具调用：

```python
with MemTSession(client, chat_format, parser, tools=tools) as tool_session:
    result = tool_session.chat(
        "Look up the requested item.", enable_thinking=False, return_dict=True
    )
    while result["requires_action"]:
        results = [
            {"tool_call_id": call["id"], "content": execute_tool(call)}
            for call in result["tool_calls"]
        ]
        result = tool_session.submit_tool_results(results)
    print(result["answer"])
```

### 其他客户端方法与交互使用

| API | 用途 |
| --- | --- |
| `MemTSession(client, chat_format, parser, *, session=None, system_prompt=None, tools=None, state=None)` | 创建会话，可指定会话 ID 和 system prompt。 |
| `load_chat_format(path, *, tokenizer, chat_template_kwargs=None)` | 返回 `(chat_format, parser)`，分别负责输入模板／原生编码，以及 reasoning／function-call 解析。 |
| `session.submit_tool_results(results)` | 每个工具调用提供且仅提供一个文本结果，继续同一 turn；工具由调用方执行。 |
| `session.messages` | 未压缩对话的消息副本。 |
| `session.status()` | 查看会话状态、是否 uncertain，以及未提交的问答轮数。 |
| `session.recover()` | 根据事务回执确认 uncertain 操作的结果。 |
| `session.reset()` | 清空会话记忆和本地对话状态。 |
| `NativeClient(base_url, *, api_key=None, timeout=300)` | 底层 HTTP 客户端，提供 `query`、`commit`、`commit_turns` 和 `control`；超时单位为秒。 |
| `MemTClientError` | 包含 `uncertain` 属性，也可能携带 `stage`、`transaction` 和已完成的 `answer`。 |

交互式客户端：

```bash
python -m memt_sglang.client --tokenizer /models/MemT-1.0-Nano --model memt-nano
python -m memt_sglang.client --tokenizer /models/MemT-1.0-Flash \
  --model memt-flash --deepseek-encoder /models/MemT-1.0-Flash/encoding_dsv4.py
```

通过 `--url URL` 连接其他服务；使用 `--enable-memory` 可在每次回答完成后提交尚未保存的历史及当前逻辑轮。CLI 支持 `/read on|off`、`/commit`、`/save [name.safetensors]`、`/load ID`、`/status`、`/reset` 和 `/quit`。服务端要求 Bearer API key 时，设置 `MEMT_API_KEY`。

## HTTP 接口

### 路由

| 路由 | 用途 |
| --- | --- |
| `GET /memt/identity` | 模型（`memt-nano` 或 `memt-flash`）、配置 SHA-256、可选 checkpoint ID、SGLang 版本和生效的 `memt_runtime`。 |
| `GET /memt/capabilities` | 协议 `memt-http-v1`、服务 epoch、快照格式 `memt-memory-v1`、`chunk_tokens`、`max_prefill_tokens`、流式格式和 KV 保留支持。 |
| `POST /memt/control` | 会话、租约、事务和快照。 |
| 带 MemT RID 的 `POST /generate` | 提问，或将 token 提交到会话记忆。 |

不带 MemT RID 的普通 SGLang 请求不会访问会话记忆。在线权重更新、缓存管理及 LoRA 加载／卸载路由被禁用，返回 409。

### 会话、租约与事务

- **会话（session）**：一份独立的记忆状态。会话 ID 和 RID nonce 使用 `[A-Za-z0-9_.-]{1,160}`。HTTP `create` 和 Python `MemTSession` 均默认使用 `memory_read: true`。
- **租约（lease）**：会话的独占访问凭证。提问和修改状态的操作需要有效租约。HTTP `ttl` 范围为 1–3600 秒，默认 300 秒；Python 客户端为每次操作申请 3600 秒租约。
- **事务（transaction）**：调用方命名的一组记忆写入。`publish` 后写入才可见，`abort` 会整体放弃。
- **Epoch**：每次服务启动生成的新身份。control 请求使用 `epoch`，生成请求使用 `memt_epoch`，以便在服务重启后拒绝旧会话。Python 客户端会自动携带它。
- **RID**：格式为 `memt|<session>|<operation>|<nonce>`，operation 为 `query` 或 `commit:<token_count>`。每个请求使用唯一 nonce。所有以 `memt` 开头的 RID 都保留给 MemT 校验，包括格式错误的 RID。

### Control 动作

请求格式为 `{"action": ..., "session": ..., "lease": ..., "epoch": ..., ...}`。`create`、`acquire` 和 `inspect` 不需要目标会话的租约，其他动作需要。复制来源会话时必须持有来源会话的租约。

| 动作 | 额外字段 | 用途 |
| --- | --- | --- |
| `create` | 可选 `memory_read`、`source` + `source_lease`、`retain_kv` | 创建记忆，可从来源会话复制；`retain_kv` 要求启用 `--enable-streaming-session`。 |
| `acquire` / `renew` | 可选 `ttl` | 获取或续期租约。 |
| `release` | — | 确认未完成操作的结果并释放租约。 |
| `begin` / `abort` | `transaction` | 开启或放弃事务。 |
| `publish` | `transaction`；可选 `memory_read` | 发布写入，并可同时设置读取策略。 |
| `memory_read` | `enabled` | 在会话空闲时改变读取策略。 |
| `export` | `encoding`；可选 `file`、`transaction`、`overwrite` | 导出已发布的记忆或事务候选状态；覆盖需指定 `overwrite: true`。 |
| `import` | `transaction`、`file`、`encoding` | 将快照加载到事务中，`publish` 后生效。 |
| `inspect` / `status` | — | 查看会话状态／事务状态和提交回执。 |
| `recover` | 可选 `ttl` | 确认 uncertain 操作的结果，并续期租约。 |
| `cancel` | `request_id` | 按 RID 取消提问。 |
| `kv_reset` | — | 清空保留的原生上下文，同时保留记忆。 |
| `reset` / `close` | — | 清空记忆／删除会话。 |

### 生成请求

在服务 epoch `E` 中取得租约 `L`，并开启事务 `t1` 后，提交一次 commit 请求：

```json
{
  "rid": "memt|s1|commit:3|n1",
  "input_ids": [101, 102, 103],
  "sampling_params": {"max_new_tokens": 0},
  "memt_lease": "L",
  "memt_transaction": "t1",
  "memt_epoch": "E"
}
```

发布事务后提问：

```json
{
  "rid": "memt|s1|query|n2",
  "input_ids": [101, 104, 105],
  "sampling_params": {"max_new_tokens": 512},
  "memt_lease": "L",
  "memt_epoch": "E",
  "stream": false
}
```

- `input_ids` 必须是单个非空 token ID 列表，长度不超过 `max_prefill_tokens`。不支持批量 MemT 请求、`text`、输入 embedding 或多模态输入。
- `commit:<token_count>` 中的计数必须等于 `input_ids` 长度。`max_new_tokens` 必须为 0，并携带 `memt_transaction`。一次 commit 可以跨多个 `chunk_tokens` 写入事件，不限于 2048 token。
- `sampling_params.max_new_tokens` 必须显式设置为非负整数，`sampling_params.n` 必须为 1，`ignore_eos` 必须保持 false。Commit 请求不返回输出分数或隐藏状态。
- 只有 query 支持 `stream: true`。SSE 每帧包含累计全文；成功结束时提供 `finish_reason`，并以 `data: [DONE]` 结束。
- 保留 KV 的 query 必须在已确认的完整 token 前缀上追加内容。服务端管理原生会话；只有启用 KV 保留的 query 可以传入 `session_params`，且其值只能是 `{"id": "<session>"}`。

### 错误与恢复

MemT 中间件错误格式为 `{"error": {"type": "invalid_memory_request", "message": "..."}}`。

| HTTP 状态码 | 含义 |
| --- | --- |
| 400 | 请求参数错误。 |
| 409 | 会话状态冲突，例如租约无效、会话忙或 epoch 不匹配。 |
| 429 | 会话数或并发提交数达到上限。 |
| 502 | 原生生成返回了不完整或无效的成功响应。 |
| 503 | Worker 通信失败或确认超时；相关会话可能进入 uncertain 状态。 |

`MemTClientError.uncertain=True` 时，应先检查状态并恢复，再继续写入，不要盲目重放写请求。如果客户端无法确认事务回执，应新建会话并加载已确认的快照。服务重启会改变 epoch，需要新建会话并显式导入快照。

## Checkpoint 与快照格式

### 模型配置

Checkpoint 的 `config.json` 用以下字段标识模型：

| 模型 | `model_type` | `architectures` | 配置类 |
| --- | --- | --- | --- |
| MemT-1.0-Nano | `memt_qwen3_5_moe` | `["MemTQwen3_5MoeForCausalLM"]` | `MemTQwen3_5MoeConfig` |
| MemT-1.0-Flash | `memt_deepseek_v4` | `["MemTDeepseekV4ForCausalLM"]` | `MemTDeepseekV4Config` |

Nano 将骨干配置放在 `backbone_configs` 中，使用 `model_type: "qwen3_5_moe"`，文本配置位于其嵌套的 `text_config`。Flash 使用扁平 HF 配置，不能包含 `backbone_configs`。两个模型的记忆参数均放在 `memt` 中。尺寸类参数直接从 `config.json` 读取；校验只固定选择记忆算法的字段和未量化 BF16 推理路径，加载时还会核对记忆维度与原生 attention 层是否一致。`memt_checkpoint_id` 为可选字段；Nano 在提供该字段时要求它是非空字符串。服务身份始终包含完整 `config.json` 的 SHA-256。

顶层可选的 `memt_runtime` 只包含 `max_sessions_per_rank`、`max_inflight_commits_per_rank` 和 `min_kv_tokens`，均为正整数。Launcher 按默认值、checkpoint 配置、JSON runtime 覆盖、显式容量参数的顺序合并配置。未覆盖时每个字段默认为 1；启动脚本使用前文表格中的部署值。

权重必须是未量化的 BF16 safetensors。服务端使用已安装的配置类和模型类，不执行 checkpoint 中的 Python 模型代码。

### 记忆快照

快照是位于服务端 `--state-directory` 下的 `.safetensors` 文件。每个记忆层对应一个名为 `memory.<layer>` 的 FP32 张量，所有数值必须有限，形状必须与模型要求完全一致。

元数据包含 `format=memt-memory-v1` 和 `identity=<HF Session identity>`；身份覆盖骨干配置、记忆配置、原生编码、聊天模板和 tokenizer 词表。已初始化文件使用 `memory.<layer>` 键、FP32 类型和 `[1, heads, K, V]` 形状；空 HF 记忆不包含张量。导入前检查身份、层集合、类型和形状。将 HF 文件传入服务端 `--state-directory` 后可按文件名加载；服务端导出文件也可由相同模型/tokenizer 的 HF Session 加载。旧 SGLang 的 `memory.layers.<layer>` 及 `model`/`encoding` 元数据格式与此格式不兼容。快照只包含已发布记忆，不包含对话记录或原生 KV cache。

## 许可证

本包原创代码采用 [PolyForm Noncommercial License 1.0.0](LICENSE)。随包提供的第三方代码保留原有许可证和版权声明：

| 组件 | 许可证 |
| --- | --- |
| MemT SGLang 集成、客户端以及 Nano / Flash 记忆实现 | [PolyForm Noncommercial 1.0.0](LICENSE) |
| 基于 flash-linear-attention 修改的 Flash 记忆 kernel（`memt_sglang/models/deepseek/ops/_triton/intra.py`、`wy.py`） | FLA 原始代码：[MIT](memt_sglang/_vendor/fla/FLA_LICENSE)；MemT 的修改部分：[PolyForm Noncommercial 1.0.0](LICENSE)。 |
| 随包提供的 flash-linear-attention 0.5.2 源码子集（`memt_sglang/_vendor/fla`） | [MIT](memt_sglang/_vendor/fla/FLA_LICENSE)，版权归 2023–2026 Songlin Yang、Yu Zhang 和 Zhiyuan Li 所有。 |

SGLang、PyTorch、Transformers、FlashInfer 和 sglang-kernel 为安装依赖，遵循各自的许可证。模型权重、tokenizer 文件和 chat template 单独分发，遵循相应发布物提供的条款。仓库的论文许可证不适用于本软件包。
