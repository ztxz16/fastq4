# fastq4

只提供 Qwen4-Exp / Qwen3.8-Flash-Next 的独立 C++ / CUDA 推理程序。命令行、分词、图像与视频处理、HTTP、调度和推理均由原生代码实现。严格 HTTP 服务将分词和网络处理放在单独的子进程。构建和运行不依赖 Python、PyTorch、Triton、原 FastLLM 安装。一个进程加载一个模型，切换模型请重新启动进程。

程序入口见 [app/main.cpp](app/main.cpp)，代码来源见 [NOTICE.md](NOTICE.md)。

**默认启用严格内存模式。** 单卡文本推理使用固定的 CUDA 图和缓冲区，封存后不允许借用内存池。各 SM 均按提示长度尝试预捕获多行预填充图。文本推测解码、固定并发槽位、前缀缓存和 HTTP 推理都能使用严格模式。需要兼容调度器的连续合批、模型并行、CPU 专家计算或多模态时，显式传入 `--pooled-memory`。两种模式的内存保证和性能不同，详见[内存契约](#内存契约)。

## 公共运行时

构建使用 [cmake/Runtime.cmake](cmake/Runtime.cmake) 指定的 FastLLM Runtime 版本。单独克隆本仓库即可。首次配置时，若未找到本地源码或已安装的 SDK，CMake 会通过 Git 下载 [Runtime](https://github.com/ztxz16/fastllm-runtime) 的锁定提交。后续构建复用同一构建目录的缓存。Hub 的 C++ 接口随 Runtime 提供，无需克隆平台仓库。

本地开发可传入 `-DFASTLLM_RUNTIME_DIR=/path/to/fastllm-runtime`，也可将源码放在 `third_party/fastllm-runtime` 或与引擎并列的 `fastllm-runtime` 目录。使用已安装的 SDK 时通过 `CMAKE_PREFIX_PATH` 指定安装前缀。离线构建可加 `-DFASTLLM_RUNTIME_FETCH=OFF` 禁止自动下载。

主机专家统一使用 `--moe cpu`，不再接受 `--moe numa` 和 `--moe numas`。可用多节点自动分片，单节点或系统不允许绑定时使用普通 CPU。

支持的模型、架构和功能范围见 [acceptance.json](acceptance.json)。

## 快速开始

目标环境为 Linux x86-64、glibc、GCC 和 GNU ld、CMake 3.24+、Ninja、CUDA Toolkit、cuBLAS / cuBLASLt、NCCL、libpcre2-8、GNU libunistring。需要 NVIDIA 驱动以及对应的开发头文件和库。当前用 `-march=native`，在目标机上构建。构建 SM70 时使用 CUDA 12.9。

```bash
# 在本项目根目录
cmake -S . -B build -G Ninja -DFASTQ4_SM=120
cmake --build build --parallel 32
cmake --install build --prefix "$PWD/dist"
export CUDA_VISIBLE_DEVICES=0
MODEL=/data/models/Qwen4-35B-A3B-NVFP4
./dist/bin/fastq4 "$MODEL" --prompt '中国的首都是哪里？只回答城市名。' --effort off
```

`FASTQ4_SM` 一次只编一代架构，取值如 `75`、`89`、`120`。SM120 构建目标为 `sm_120f`。不同架构分开建目录，低内存主机可降低 `--parallel`。头文件或链接库装在非标准目录时，先配置 CMake 的搜索路径。安装后 `fastq4` 和 `libfastq4core.so` 保持同目录即可。项目不包含模型权重。

可选的本地视频解码依赖 FFmpeg 开发库 libavformat、libavcodec、libswscale 和 libavutil。配置阶段输出 `Local video input enabled` 表示可直接使用 `--video`。头文件安装在非标准目录时，可传 `-DFASTQ4_AV_INCLUDE=/path/to/include`。没有这些开发库时仍可通过 HTTP 传视频帧列表。

## 常用操作

```bash
Q=./dist/bin/fastq4
"$Q" --help
"$Q" "$MODEL" --prompt '为什么海水是咸的？' --effort low --max-tokens 256
"$Q" "$MODEL" --raw --file input.txt --encode-only
"$Q" "$MODEL" --pooled-memory --prompt '描述图片。' --image sample.png --effort off
"$Q" "$MODEL" --pooled-memory --video clip.mp4 --prompt '描述画面变化。' --effort off
"$Q" "$MODEL" --projection fp8 --precision w4a4 --threads 24 \
  --prompt '从 1 开始列出自然数' --effort off --bench 128 --runs 7
"$Q" "$MODEL" --mtp 3 --draft-min-p auto --prefix --context 32768 \
  --batch 2 --serve 8000 --model-name qwen4
```

最后一条命令默认监听 `127.0.0.1`。启动日志中的 `fastq4 serving` 表示预热和内存封存均已完成。另开终端运行下面的请求。

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"三加五等于几？只回答数字。"}],"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32}'
```

FastLLM Hub Engine API v1 提供 `GET /v1/capabilities` 查询当前实例、协议、上下文与并发上限。`GET /metrics` 返回 Metrics v1 JSON，包括活跃请求、累计用量、逻辑 KV、推测解码与最近一次耗时。按 `instance` 区分重启，未采集字段为 `null`。严格模式通过固定大小的进程间消息采集回放槽位，不查询 GPU。兼容调度器未提供的回放与推测计数保持为空。

在 FastLLM Hub 节点设置可执行文件路径 `FASTLLM_HUB_FASTQ4` 和本地权重目录 `FASTLLM_HUB_QWEN4_DIR`，均使用绝对路径。FP8 权重使用 `FASTLLM_HUB_QWEN4_FP8_DIR`，可选 DFlash2 草稿使用 `FASTLLM_HUB_FASTQ4_DFLASH_DIR`。用 `fastllm-hub run qwen4 --dry-run` 预览启动方案。独立运行可用 `fastq4 --hub-help` 查看统一参数。

接口支持 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions` 和 `POST /v1/completions`。支持流式 SSE、`stream_options.include_usage`、历史消息、思考内容、自动工具调用、工具返回、停止字符串和前缀用量。另有无状态的 `POST /v1/responses` 和 `POST /v1/messages`，可传文本、思考设置、函数调用历史和工具结果，支持流式和非流式输出。Responses 不提供会话持久化、后台执行或托管工具。

`tool_choice` 支持 `auto`、`none`、`required` 和指定函数，也识别 Messages 的 `any`、`tool`。指定函数时只把对应定义交给模型。输出前校验声明、并行调用限制、参数基本类型、必填项、枚举和额外字段。需要工具却未生成有效调用时，服务报告错误。这里没有逐 token 语法约束，不保证支持完整的 JSON Schema。服务不会执行工具。

HTTP 服务按分词后的实际输入长度计算剩余上下文。若请求的输出上限超过剩余空间，服务自动缩短本次生成上限。输入为空或已占满上下文时返回 HTTP 400。只有占满或超过上限时才返回 `error.code=context_length_exceeded`，客户端应缩短历史再请求。命令行仍要求输入长度与指定输出上限之和不超过 `--context`。

图文 HTTP 请求使用 `image_url.url` 的内联 data URI，启动时需给出 `--pooled-memory --image-patches`，例如 `1024`。请求体上限 4 MiB。服务面向本机，未内置鉴权或 TLS。

开启 `--prefix` 后，图片和视频按实际输入的 RGB 数据、尺寸、网格和在提示中的位置匹配。换图或删图时可以退回媒体前的文本检查点，命中长度取决于快照预算。单路 KVMem 可原地复用前缀。媒体指纹使用系统的 `libcrypto`，按需加载。缺少该库时仍可推理，带媒体的请求会跳过缓存复用。使用带视觉和 MTP 权重的原版模型、双 GPU 和上述库时，可在测试构建目录运行 `./test_prefix "$MODEL" tp2-media` 验证加图、同图、换图和删图。

视频按每秒 2 帧均匀采样，最多 768 帧，每两帧生成一个带时间戳的视觉块。HTTP 的用户消息中可将下列对象作为 content 数组的一项。每帧使用完整 PNG 或 JPEG data URI，尺寸一致，fps 为原始帧率，默认 24。HTTP 仅接收内联媒体，不能读取客户端指定的路径。单请求至多 8 项媒体，解码后的 RGB 合计上限 48 MiB。服务的 `--image-patches` 约束单个视觉项的整个网格。分辨率较大的视频会按预算缩小。当前按恒定帧率近似时间，无音频处理。

```json
{"type":"video","video":{"fps":2,"frames":["data:image/png;base64,...","data:image/png;base64,..."]}}
```

普通 CLI 默认贪心。显式采样或启动服务时默认 `top_k=20`、`top_p=0.95`、`temperature=1`。`top_k=0` 放开全词表，`temperature=0` 为贪心。`repetition_penalty` 为乘性重复惩罚，非零 `frequency_penalty` 或 `presence_penalty` 返回 400。`--effort auto` 对原版 tiktoken 词表用 high，对新版 HF 词表用 xhigh。新版的 low、xhigh 和工具说明来自模型的 `chat_template.jinja` 或 tokenizer 配置，只读取固定说明文字。程序不执行模板脚本。`--effort off` 或请求中的 `enable_thinking: false` 关闭思考。推理时只需要模型目录中已有的权重、配置、分词器及模板文件。

## 选择计算路径

通过命令行或 C++ 的 `fastq4::Plan` 设置并行度、图开关、前缀缓存、图像预算和草稿参数。引擎不再改写进程环境。权重加载器和各 TP rank 在模型初始化前收到同一份配置。CUDA Graph 开关仍通过后端全局接口设置。修改公共头文件后请重新编译使用这些头文件的程序。

严格模式使用一张计算卡、FP16 激活、常驻 KV 和完整解码图。CPU 或磁盘专家计算、兼容调度器的连续合批、TP、PP、DP、EP、多模态、KV 卸载、BF16 激活和关闭图仍需显式指定 `--pooled-memory`。

| 目的 | 参数与边界 |
|---|---|
| 单卡自动 | 默认按可用显存估计专家放置。`--gpu-mib 11264` 可指定估算目标，非硬上限。`--moe cuda:0` 显式全卡专家。 |
| 借用显存或主存 | 严格 Auto 对支持直接加载的 safetensors 专家，在预算不足时用固定页锁定主存。可指定 `--expert-peer 1` 使用支持 P2P 的第二张可见卡。无法建立对等访问时会提示并改用锁页主存。计算保留在主卡。支持借存 NVFP4、FP8 和堆叠 BF16 专家，NVFP4 借存仅启用 SM120 的直接布局。GGUF 借存仍需兼容模式。 |
| 堆叠 BF16 | Qwen4 35B A3B 原版专家在读取时转换成 FP16。单卡严格模式的解码按专家读取，预填充按层复用 GPU 暂存区。混推时预捕获覆盖前 16K，超过范围的输入继续通过验证图或单行图处理。Hub 支持单并发、MTP 或关闭推测。 |
| NVFP4 | 在 SM120 独立启动时，默认投影用 FP8。符合条件的专家预填充默认使用 W4A4 有序归约（Ordered），`--precision w4a4` 允许快速归约。两者均使用 4 位激活，可能影响精度。可用 `--precision w4a8` 选择 8 位激活。 |
| FP8 或 GGUF | FP8 直接传模型目录。显式 `--precision fp8` 会检查权重配置，MoE 激活沿用默认选择。投影精度由 `--projection` 控制。GGUF 传文件或分片首文件，并给 `--tokenizer DIR`。Q4_K_M 在严格模式下可能缺少常驻图，可用 `--pooled-memory` 加载并使用 DFlash2。可用 `--mtp-file FILE`、`--vision FILE` 加载配套权重。 |
| MTP | `--mtp 3` 固定最大草稿数。`--draft-min-p 0.2` 设静态阈值，`--draft-min-p auto` 自动调节。 |
| 双 V100 的 MTP | Qwen4-35B-A3B-FP8 在双卡并行预填充、GPU 专家、FP16 激活、非严格模式和 `--mtp 3 --draft-min-p 0` 下，`--projection fp8` 启用分块 FP8 注意力投影。单请求贪心草稿词表默认用 FP4 E2M1，每 16 个值共享一个 FP16 缩放因子。设 `FASTQ4_DRAFT_QUANT=fp8` 切换到 FP8 E4M3，设为 `off` 关闭量化。草稿和验证共用一份词表，验证恢复原 FP16 权重。无法无损打包时保留原布局。 |
| GGUF 草稿短词表 | 可选的 `FASTQ4_MTP_DRAFT_VOCAB` 指向无文件头的小端 `int32` token ID 数组，ID 需合法且互不重复。适用于 Q8_0 或 Q6_K 词表头，TP 在分片前选取草稿行。目标模型保留完整词表，拒绝采样时短词表外的草稿概率为零。未指定文件时使用完整词表。 |
| DFlash2 | `--dflash DIR --block 8 --draft-min-p auto`，与 MTP 二选一。显式块长至少为 2，不能超过检查点上限，严格模式最大为 8。接受率依赖输入。 |
| DSpine2 b8 | `--dspine2 DIR --draft-min-p auto`，自动选择兼容调度。也可用 `--pooled-memory --dflash DIR` 按模型配置识别。块长 2～8，默认 8。 |
| 合批、前缀、长上下文 | `--batch 8 --prefix --context 65536 --chunk 4096`。`--parallel 8` 在基准测试中同时启动八个请求。`--context` 约束输入加输出。 |
| KV | `--kv fp16`、`bf16` 或 `fp8`。兼容调度器的设备端共享 KV 池在预热时按可用显存、`--gpu-ratio` 和工作区需求定容，最多容纳 `--batch × --context` 个 token。`--kv-mib` 可进一步限制预算。`--resident 8192` 指定分层 KV 的常驻 token 数，与 `--kv-mib` 互斥。 |
| CPU 混推 | `--moe cpu --layers 36 --expert-mib 2048` 将最后 36 层的专家放在主机，并给 GPU 专家缓存 2048 MiB。磁盘专家用 `--moe disk`。 |
| PLE 大表 | `--ngram disk` 默认按需并行读取，`cpu` 常驻内存，`cuda:0` 走 GPU 可访问的表路径。`FASTQ4_PLE_CACHE_BYTES` 设置主机行缓存上限，默认 64 MiB，设为 0 时仍保留批内去重和并行读取。 |
| Hub 启动 | 单卡 safetensors 支持 `--engram cpu`，表大小计入主存预算。`--engram mmap` 对应 `--ngram disk`。 |
| 双卡 | 先设置 `CUDA_VISIBLE_DEVICES=0,1`。`--tp 2`、`--tp 2 --ep 2`、`--tp 2 --dp 2` 或 `--pp 2`。TP 与 PP 互斥。DP2 限文本、GPU 专家、本地 KV，支持普通或 DFlash 解码，禁用前缀。 |
| 调试 | `--no-graph` 关闭 CUDA Graph，`--kernel-tune quick --kernel-profile profile.json` 测量并写出配置，`--kernel-tune cache --kernel-profile profile.json` 复用。 |

严格模式预捕获不同验证长度。严格 DFlash2 的草稿块长上限为 8。固定 `--draft-min-p 0` 使用完整可用窗口，正数按草稿置信度截断。`--draft-min-p auto` 根据请求和草稿置信度选择验证长度。

严格 DFlash2 依赖可捕获的 GPU 选择器。温度为正、`top_k` 为 2 到 64、重复惩罚为 1 时，用实际草稿分布和目标分布做拒绝采样。其他 DFlash2 采样配置沿用逐行目标验证。严格 MTP 用贪心草稿，按目标分布采样，保留从首行起连续匹配的草稿和首个不同的目标 token。推荐的对照参数为 `--top-k 20 --top-p 0.95 --temperature 0.7`。

- 启用动态专家缓存时，`--draft-min-p auto` 的拒绝采样路径根据每行条件分布估计多验一行的收益。草稿温度取用户温度的 0.8 倍，目标温度、top-k、top-p 和全词表验证保持不变。日志中的 `window=adaptive` 表示该策略生效。采样结果和消耗的随机数可能变化。
- 严格模式下，专家全部常驻 GPU、单并发、输入至少 8192 tokens 且草稿上限至少为 2 时，MTP 和 DFlash2 拒绝采样在 `auto` 下使用 Runtime 的统计窗口。每个请求独立统计草稿置信度、前缀接受率和验证耗时，MTP 还会计入每步草稿的生成耗时。MTP 连续两轮满宽且全部接受时，暂时跳过置信度计算，遇到首次未完全接受的轮次就恢复统计选宽。日志中会显示 `window=statistical`。选宽只使用已捕获的验证图，固定阈值和草稿长度上限仍按用户设置执行。
- 其他严格 DFlash2 拒绝采样路径在 `auto` 下按近期接受量调节。运行至少 6 轮后，平均每轮接受不足 1.6 个草稿时，会把验证窗口暂时缩到最多 6 行。

### 腾讯 DSpine2 b8

请使用包含 `bridge.cluster_routers` 的完整草稿权重。将 [Qwen4-35B-A3B-DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8/tree/52c91fbb36fb9e9e6de6300869b931fd9b18c97e) 放在单独的目录。以下为双卡 FP8 主模型的示例。

```sh
CUDA_VISIBLE_DEVICES=0,1 build/fastq4 "$HOME/models/Qwen4-35B-A3B-FP8" \
  --tp 2 --dspine2 "$HOME/models/Qwen4-35B-A3B-DSpine2-b8" \
  --draft-min-p auto --kv fp8 --prefix --chunk 512 --context 8192 --gpu-ratio 0.98 \
  --temperature 1 --top-k 20 --top-p 0.95 --prompt '用 Python 实现 LRU 缓存'
```

该草稿读取主模型提交后的 QSA 和 GDN 状态，每轮最多提出 7 个 token。每个位置先筛选 1024 个候选，逐位置修正后保留前 16 个，复用 DFlash2 的温度采样、动态宽度和拒绝采样。主模型按请求的 top-k、top-p 和温度验证。拒绝时使用主模型分布与实际草稿分布之差的正部重新采样。实现参考 [Tencent/DSpine](https://github.com/Tencent/DSpine)，采用原生 CUDA 实现。

当前支持单请求纯文本、单卡或 TP2、设备 KV 和前缀缓存。不能与 MTP、KVMem 或多模态组合。默认启用 CUDA Graph，可用 `--no-graph` 关闭。主模型验证和草稿网络分别回放。动态模式下，草稿图按配置的最大宽度执行，再根据本轮的草稿概率决定验证几个 token。

使用默认投影和浮点 embedding。TP2 在双向 P2P 可用时将 GDN 与 QSA 分配到两张卡并行执行。否则草稿网络在主卡运行，分片词表仍留在各卡，通过锁页主存中转所需状态和候选数据。双向 P2P 可用且两张卡均为 SM75、支持 Marlin 且主模型使用 FP16 词表头分片时，默认将草稿的大部分稠密投影、两张核心词表和初筛头压为 NVFP4。初筛仍覆盖全部 248,320 个词，修正后的 1,024 个候选直接用主模型原有的 FP16 权重重排。主模型权重和验证分布保持不变，草稿概率及接受率可能变化。可用 `FASTQ4_DRAFT_QUANT=nvfp4_head` 仅量化初筛头，或用 `FASTQ4_DRAFT_QUANT=off` 关闭草稿量化。

若主模型使用映射的主存 embedding 且显存充足，草稿会在第二张卡上缓存一份词向量表（BF16 约 970 MiB）。双卡 NVFP4 初筛头每卡约占 136 MiB。GGUF 量化词表头会额外展开为 FP16（约 970 MiB）。请按实际显存设置上下文。上例的显存比例仅供双 22 GiB 卡参考。

### CPU 专家自动分配

使用 `--pooled-memory --moe cpu`。单卡 `--pooled-memory --auto` 根据显存预算选用主机专家时也走同一条路径。`--layers`、TP 和 PP 的层分配规则保持不变。旧参数 `--moe numa` 和 `--moe numas` 等同于 `--moe cpu`。

迁移旧启动脚本时，用 `--threads` 配置工作线程数。需要限制可用节点时，可在启动进程前用 `taskset` 限定 CPU，或用 `numactl --membind` 指定内存节点。后端不再读取 `FT_THREADS`、`FASTQ4_NUMA_THREADS`、`FT_NUMAS`、`FASTQ4_ACTIVATE_NUMA` 和 `FASTQ4_NUMAS_DISABLE_LLC_SPREAD`。

Linux 在首次加载主机专家前检查 CPU 亲和性、允许使用的内存节点、当前内存绑定策略和实际绑页权限。推理核心不依赖 libnuma。至少有两个可用节点和两个工作线程时，按节点分片并绑定工作线程。为保证矩阵能等分，分片数为不超过可用节点数和线程数的最大 2 的幂。其余情况使用一片主存，沿用进程原有的亲和性与内存策略。启动日志中的 `fastq4 host experts placement=numa shards=2` 表示双节点，`placement=cpu shards=1` 表示单片。严格模式的 GPU 主存映射也会在 CUDA 注册前尝试按可用节点布置页面。

可选的 FFmpeg 可能通过 x265 间接依赖 libnuma。系统未安装该库且不需要本地视频解码时，可在配置 CMake 时加 `-DFASTQ4_AV_INCLUDE:PATH=OFF`。

兼容模式下，可由 GPU 专家缓存直接使用的 GGUF 主机专家会按批读取并打包到最终分片。布局、合并规则或分片不满足条件时，沿用原加载流程。AVX2 主机上的混推 IQ 专家优先使用与 GPU 对应的 32 值激活分组。其他格式和不支持的 CPU 保留既有实现。

单卡 GGUF 混推在 `--batch 1` 下对从零开始的贪婪请求重建专家分配记录，尽量复用尚未覆盖的显卡权重。此操作不清空 KV 前缀缓存。它减少了历史请求和计时波动造成的输出分叉，可能增加首次预填耗时。多请求合批、前缀恢复、弹性显存和不同机器间的输出不保证逐 token 相同。

### 16 GiB 严格混推

单卡 SM120 上直接读取 Qwen4-35B-A3B-NVFP4 safetensors，启用默认严格模式和自动放置，显存放不下全部专家时，单请求普通解码及 DFlash2 可使用动态专家缓存。该路径要求 `--precision auto` 或 `--precision w4a4`、没有第二张卡承载冷专家。其他配置沿用各自的放置策略。示例使用外部 16 GiB 限额，`--gpu-ratio` 按物理显存计算，单独设置它不能强制此上限。

```bash
fastq4 "$MODEL" --prompt "请说明归并排序的稳定性。" --context 9216 --chunk 8192 \
  --threads 64 --ngram cpu --projection fp8 --gpu-ratio 0.98 \
  --dflash "$DRAFT" --block 8 --draft-min-p auto \
  --temperature 0.7 --top-p 0.95 --top-k 20
```

普通解码去掉草稿参数即可。默认 `auto` 使用有序归约。显式 `--precision w4a4` 允许更快的原子归约，长输入预填充有收益，重复生成的首 token 也可能改变。优先保留 FP8 投影。支持词块筛选的动态 DFlash2 路径会保留常用词块和提示中的词块。最新输出 token 未覆盖，或最近 16 个已提交 token 中有至少 2 个未覆盖时，下一轮草稿从完整词表选择候选。覆盖恢复后自动收窄。固定阈值和贪心路径不启用词块筛选。

混推把完整的紧凑专家副本存于映射的页锁定主存。长提示按层预取冷专家，路由结果决定哪些专家留下。解码共用预填充专用缓冲区，下一次预填充前撤销所有临时地址。预热日志 `fastq4 mapped expert cache` 中 `slots` 是常驻槽数，`borrowed` 是解码阶段额外可用的槽数。它们已在封存前分配，实际命中取决于路由。主存需容纳约 17 GiB 专家及 PLE、嵌入、草稿与加载缓冲区。PCIe 带宽、实际空闲显存、上下文、分块大小和前缀快照都会影响速度。

兼容模式的 CPU 专家可配合推测解码使用。DFlash2 示例为 `--pooled-memory --moe cpu --expert-mib 7552 --ngram cpu --projection fp8 --dflash DIR --block 8 --draft-min-p auto`。具体缓存大小需要按显存预算设置。

### Windows CUDA 构建

Windows x64 可用 MSVC、Ninja、CMake 和 CUDA Toolkit 构建 `fastq4_host` 静态库及其测试。公共库在 Windows 上枚举处理器组并按可用节点选取工作线程与首选内存，单节点使用普通线程池。默认只生成这个库和测试，无需编译 CUDA 内核。

```powershell
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-host
```

启用 `FASTQ4_WINDOWS_ENGINE` 后，Windows 与 Linux 共用 `app/main.cpp` 和推理核心。以下示例面向 SM120，在 x64 MSVC 2022 开发者终端中运行，需 CUDA 12.9、Ninja 和 PCRE2 8 位库。把示例中的库路径换成本机路径。动态链接 PCRE2 时，将对应 DLL 放在 `fastq4.exe` 旁或加入 `PATH`。大型 CUDA 模板编译占用较多内存，建议先用单任务编译。

```powershell
cmake -S . -B build-win-cli -G Ninja -DCMAKE_BUILD_TYPE=Release -DFASTQ4_WINDOWS_ENGINE=ON -DFASTQ4_SM=120 -DCMAKE_CUDA_ARCHITECTURES=120 -DPCRE2_8=C:/pcre2/lib/pcre2-8.lib
cmake --build build-win-cli --parallel 1
./build-win-cli/fastq4.exe --help
```

Windows CLI 默认单卡并使用 `--pooled-memory`。实验性多卡模式二选一，均在单进程内运行。根据实际卡数调整 `CUDA_VISIBLE_DEVICES` 及并行度。多卡模式不能与 `--auto`、`--moe auto` 或 `--gpu-mib` 同用。

* `--pp N` 把连续的层分给 2～8 张 GPU。分块预填充可以流水执行，单请求普通解码仍逐段执行。先用 `--no-graph` 验证，跨卡图回放尚未验证。
* `--tp N` 把每层张量分给 2～8 张 GPU，自动关闭 CUDA Graph。Qwen4 的查询头数和线性注意力 K、V 头数都要能被 N 整除，KV 头数和 N 需满足其中一个能整除另一个。稠密权重和 KV 缓存放在 GPU 上。

```powershell
$env:CUDA_VISIBLE_DEVICES = "0,1"
./build-win-cli/fastq4.exe D:/models/MODEL --tp 2 --raw --prompt "Hello" --max-tokens 16
./build-win-cli/fastq4.exe D:/models/MODEL --pp 2 --no-graph --raw --prompt "Hello" --max-tokens 16
```

Windows TP 不依赖 NCCL。优先使用已有的 CUDA 自定义归约和双卡优化。其余通信按每个参与方 1 MiB 的块经主存交换。归约可由 GPU 直接读取映射的锁页缓冲区。锁页或映射不可用时，回退到 CPU 归约，按需为每个参与方另分配 1 MiB 暂存区。主存中转可能限制速度。

Windows 多卡整模型推理与性能尚未验证。

主机端使用系统堆，不提供 Linux 的分配拦截与封存保证。严格内存模式、HTTP 服务、EP、DP 和 `--expert-peer` 会报错。Windows 构建未启用 SM120 的 CUTLASS 分块 FP8 和 MXFP8 投影特化。

## 内存契约

safetensors 的多个分片头最多用 8 个线程并行解析，按固定顺序合并。单卡自动放置、线程数至少为 16 且专家全部直接驻留时，专家读取和打包与其他权重转换重叠，全部完成后发布模型。支持 AVX-512F 和 BW 的构建可批量转换 BF16 投影到 E4M3，其余使用标量实现。

加载阶段先为可直接放置的权重确定目标及偏移。按文件和偏移排序，4 MiB 合并读取，最多 16 个读线程，每线程两套页锁定窗口和异步 CUDA 流。单一连续 CPU 区间直接 `pread` 到目标。GPU 经固定窗口上传到最终地址，gate/up 直接写入合并后的对应区间，符合条件的 NVFP4 在卡上重排。兼容模式的主机专家分批交给混推布局转换器。严格模式在主存映射专家前尝试使用透明大页并行预触页，无法注册时回退到 CUDA 页锁定分配。NVFP4 映射权重通过两个 32 MiB 缓冲区交替上传、重排和回传。日志 `fastq4 direct import` 显示实际走该路径的张量、字节和线程数。TP、GGUF、部分转换与其他特殊布局仍有中间步骤。磁盘模式的 PLE 大表按需读取，首次请求可能承担缺页和 I/O。

### 严格模式

默认启用，也可显式传入 `--strict-memory`。命令行分词在预热前完成。预热只用输入长度规划图，使用占位数据运行，实际输入在封存后处理。解码图、KV 页表、GDN 和 PLE 状态、主机输入区、采样数组和输出区均在封存前绑定。未命中前缀时从位置零开始，在上下文长度越过索引预算时切换 QSA 图。磁盘 PLE 与兼容模式共用按需读取器。预热时打开分片并预留批次、去重及行缓冲区，推理时在批内去重，命中压缩行缓存时直接复用，未命中时由 I/O 线程池并行读取。默认缓存上限为 64 MiB，各请求槽共享。推理入口见 [qwen4_replay.cpp](src/models/qwen4_replay.cpp)。严格模式所需的解码图或配置不受支持时启动失败，程序不会自动切换到兼容模式。

严格模式的命令行按输入分词结果自动设置 `Plan::prefillRows`。固定输入的命令行按已知长度捕获连续窗口。嵌入调用可在创建引擎前将它设为预计的提示长度，默认保留短窗口。若每轮输入长度固定，可显式设置 `Plan::fixedPrompt = true`。HTTP 服务按可变长度规划。严格模式纯 GPU 服务连续预捕获最多 32 个窗口。单并发、`--ngram cpu` 且分块至少为 4096 时使用 4096 行窗口，连续覆盖最多 131072 行，并在前 65536 行保留 2048 行尾段和缓存续写窗口。其余纯 GPU 服务每个窗口最多取 `min(--chunk, 2048)` 行。超出覆盖范围的部分使用验证图或逐 token 处理。动态专家缓存路径的单窗口上限为 `min(--chunk, 8192)` 行。每个窗口保存独立的绝对位置和注意力调度表，顺序回放时共享临时缓冲区。磁盘 PLE 按预填充窗口和推测验证批次查表，能放进预留缓冲区的短提示尾段一次读完。冷启动和额外常驻显存随图数量增加。每个窗口先用占位输入运行，记录所需空间，再捕获、检查节点、实例化并试回放。图内只允许内核、设备间复制、清零和空节点。若某个窗口依赖主机专家路由或无法安全捕获，预热日志会输出 `strict prefill fallback` 及原因。引擎保留通过检查的窗口。批量图和单槽图在同一条 CUDA 流中顺序执行，可共享临时工作区。MTP 在最后一层取出全部目标隐藏状态，前面的层可以沿用普通预填充的 HyperMix 融合。执行失败或持久状态地址变化仍会报错。

如果首个预填充窗口在预热试算时无法取得足够的 CUDA 工作区，引擎会在封存前尝试更小的窗口，最小为 16 行。可用 `fastq4 strict prefill fallback` 和最终的 `width` 确认实际窗口。改变分块可能影响浮点归约次序，逐 token 比对时请核对窗口宽度。

`fastq4 strict prefill` 记录预热时图覆盖的行数、宽度和图数。嵌入调用可用 `Engine::replayedPrefillRows()` 查询最近一次成功启动请求中已由多行图处理的行数。多槽引擎可能推迟到取回结果时才执行，建议在该请求的首次 `fetch` 后读数。各架构按能力选择 GDN、PLE 和专家计算内核。

`--batch N` 按每个请求的 `--context` 预留 N 份独立状态。普通模式和原生 MTP 在 `launch` 返回前将输入复制到槽位。可以连续提交多个请求，首次 `fetch` 时一起处理已排队提示，无需等待其他请求到达。开启前缀缓存时，如果新请求需要复用排队中的完整提示，引擎会先完成该提示。

在全 GPU 路径上，每组最多 4 个相邻槽，首个窗口相同且每路不超过 2048 行时，可合并逐层 MoE 计算。各路的输入、注意力、递归状态、KV 和采样仍独立。未凑齐、首窗不一致、显存不足或没有可用组图时继续使用单槽窗口。后续窗口按槽处理。日志中的 `fastq4 strict batch prefill` 记录各组已捕获的图数。

普通解码和原生 MTP 可将已取走首个 token、没有未读结果的请求合批，复用预热阶段捕获的多请求图。每个请求最多暂存一轮结果，慢客户端不阻塞其他槽。严格 HTTP 前端按到达顺序发送已排队的调用。DFlash2 仍按槽推进。

[严格批量回放](src/models/qwen4_replay_batch.cpp) 按批内最长上下文选择 QSA 布局，逐请求维护置信度阈值、最近 64 个输出 token 的重复惩罚、思考掩码和接受长度。验证宽度不足时使用更宽的已捕获图，填充行不计入输出和已提交状态。缺少可用图时缩小批次或回到单请求图。批量前向的浮点舍入、采样消耗的随机数都可能改变生成结果。日志中 `batched` 是该请求进入批量图的 MTP 轮数。`Engine::batchReplays()` 统计预填充与解码的多请求目标图调用次数，每次合批只计一次。

`--prefix` 为每个槽保留上一个完整提示的快照，命中要求该提示是新输入的起始部分。完全相同的提示直接复用。部分命中时，引擎按实际捕获的图比较续写和从头预填充的覆盖范围。若续写需要大量小图，可能选择从头计算，此时 `cached_tokens` 为 0。可复用的快照中优先选最长匹配。另一请求占用匹配槽时，复制提示 KV、压缩索引、递归状态和草稿历史到空闲槽。不会复用已经生成的答案。

严格模式的纯 GPU 单并发服务使用 2048 或 4096 行分块时，预热会在显存预算内补充续写图和长输入尾段图。优先补齐前 24K 内按 1K 对齐的缓存续写，再为前 32K 内的长输入补充不同大小的尾段图。额外捕获会增加启动时间和常驻显存。剩余预算不足或捕获失败时，保留已通过检查的图，请求期间不会补捕获。

严格 HTTP 在引擎初始化前启动前端子进程，通过本地套接字传递 token 和固定大小的指令。推理进程封存，网络、JSON 和分词子进程仍可分配内存。启动日志中的 `strict prefill` 会列出预捕获范围、图数量、窗口宽度和 PLE 读取方式。

未覆盖的尾段直接读取提示 ID。普通模式可以按行跨请求合批。原生 MTP 多槽和严格服务可复用多行验证图，衔接前一窗口的隐藏状态并更新草稿 KV，只提交真实行。DFlash2 服务可通过单槽验证图处理尾段。没有相应图时使用已捕获的单请求路径，最后一行可使用常驻单 token 图。

封存对推理进程内全部线程生效。受保护的分配请求会立即打印 `fastq4 FATAL allocation after seal`、接口名和大小，再执行 `_exit(86)`。不重试、不借池、不运行清理回调。禁止第二次封存。封存前分配的内存仍可释放。

- [memory.cpp](app/memory.cpp) 通过链接器保护直接调用的 C、mmap 和 CUDA 接口，覆盖常规、数组、对齐及 nothrow 形式的 C++ new。页锁定临时区、后端 CUDA 分配器及工作区的借用入口也会拒绝请求。
- [indirect.cpp](app/indirect.cpp) 拦截经 ELF 公开符号调用的 malloc 家族、mmap、mmap64、mremap，以及 [cuda_alloc.inc](app/cuda_alloc.inc) 中的 CUDA Runtime 和 Driver 分配接口。直接调用者落在加载的 CUDA 驱动可执行段时，允许驱动自身的内部分配，单独统计为 `driver`。应用调用 cuMemAlloc 等驱动接口仍会被拦截。没有整线程或整个 CUDA 调用期间的豁免。
- 成功运行检查 `sealed=1 arena_peak=0 arena_cursor=0 pool_requests=0 external=0 denied=0 strict=1`。其中 `driver` 只记录可见且获准的驱动调用。保护依赖 Linux x86-64、glibc、GNU ld 与当前链接方式。不可用替代分配器或 LD_PRELOAD 替换这些符号。私有入口、原始系统调用、显式符号查找和闭源库内部行为不在可证范围，计数也不代表物理驻留量恒定。

### 显式兼容模式

`--pooled-memory` 使用原调度器和多行预填充。预热时以占位输入运行调度器、预留主机及设备工作区并冻结算子选择。对小于密集注意力范围的多行分块，还会预留 FlashInfer 分段计算所需的临时空间。项目直接调用受保护的分配接口仍以 86 退出。C++ new 和外部库的公开 glibc 堆请求可从固定主机池取还，文本池的基础容量为 512 MiB 虚拟地址。Linux 上，含块头和对齐开销在内不超过 2 KiB 的块按线程优先从不同的空闲链表借还，以减少锁竞争。优先链表为空时，先查找同尺寸的其他链表，再扩展池内已用空间。线程退出后，其他线程仍可复用这些块。磁盘专家按最大一层的权重和比例表大小另计，考虑分配块对齐，图像与快照另算。预热也会为每张计算卡准备 HyperMix 查找表，避免短尾分块切换计算路径时首次申请显存。池耗尽以 86 退出。此模式输出 `strict=0`，存在动态借还，不具备严格模式的零借用保证。

封存后仍会在预留的显存池内借还临时张量。混推会为后续分块的 FP32 残差和前缀快照留出空间，再确定 KV 容量。`--gpu-ratio` 参与启动时的容量规划，运行时不能用显卡剩余显存扩充已封存的池。排查分配失败时请同时看 `ready`、`phase`、`allocator` 和 `reserved workspace free`。`gpuFree` 是驱动报告的空闲显存，池内的剩余字节也可能分散在多个不连续的区间。

默认设备端 KV 池供所有请求共用。`--context` 限制单条序列的长度。多路长对话可能需要更多显存，启动日志中的 `startup KV capacity` 给出实际总容量。显存紧张时可用 `--kv-mib` 限制池大小，代价是更早淘汰旧前缀。

单卡文本服务开启 `--prefix` 后，除提示末尾外，调度器会尽量保留回答末尾和一个靠近提示尾部的公共状态。下一轮带回完整的回答和工具调用记录更有利于复用。新请求必须逐 token 匹配到快照位置。完全相同的提示仍会重算最后一个 token 以取得 logits。可用页不足时会淘汰旧快照，正在恢复的记录不会被覆盖。

多轮文本对话推荐 `--pooled-memory --turn-prefill --prefix --chunk 8192`。从上一个边界开始计数，遇到第 64 行或之后的首个 `<think>` 特殊 token 就结束当前块，块长最多为 `--chunk`。缓存记录最后一个完整边界。下一轮可以复用到上次回答的开头，重新计算回答和新增的提示。是否开启推理掩码不影响切分。若提示恰好结束在边界，后续扩展可以命中该边界，原样重复则要从更早的位置计算末位 logits。长首轮提示在缓存空间允许时还会保留前一个完整块，供改写结尾时使用。没有轮次标记的长文本按固定块切分。

对照时只去掉 `--prefix`，保留 `--turn-prefill`，让开关缓存时的分块相同。C++ 接口设置 `Plan::strictMemory = false` 和 `Plan::turnPrefill = true`，用 `Plan::prefix` 控制复用。此模式需要含 `<think>` 的配套分词器，限单卡文本、设备端 KV，要求 `--chunk` 至少为 2。多轮冷输入可能增加分块次数，结果也可能与原有固定分块不同。

要保持原有固定分块下关缓存的预填充结果，可以用 `--pooled-memory --prefix-aligned --chunk 8192`。这个选项会自动打开前缀缓存，不能与 `--turn-prefill` 同用，限单卡文本、设备端 KV，要求 `--chunk` 至少为 2。C++ 调用者设置 `Plan::strictMemory = false`、`Plan::prefix = true` 和 `Plan::alignedPrefix = true`。默认的 `--prefix` 仍优先复用尽可能长的前缀，可能因为分块改变而产生不同的 logits。

对齐模式只在完整预填充分块末尾记录快照，保留至少一行计算 logits。贪心请求还要避开原有的尾部分页切分。长度不超过一个分块的提示不会命中，后续对话需要重算不足一块的部分和历史回答。比如分块为 8192 时，长度为 8208 的采样提示重复提交可以复用前 8192 个 token。两侧对照请固定相同的分块大小、模型、精度和输入 token。改变分块本身就可能改变结果。合批解码或随机采样也可能使后续输出分叉。

客户端丢弃一次回答并改写提示结尾时，调度器会优先保留实际命中的公共分叉点。旧回答和无会话标识的旧提示会在出现一批更新记录后降低优先级。缓存记录数和显存预算不变。响应中的 `cached_tokens` 只计入成功恢复的输入，新增加的文字、重新分词的部分和重算的末尾都会计入未命中。

普通单卡、非分层 KV 下，至少 2,048 token 的贪心文本提示会按页划分末尾区域。缓存开关采用相同的划分，降低量化和递归状态因分块变化引起的差异。短距离改写可重算一至两页，默认每页 128 token。跨页、较早的修改和预算不足可能需要处理更多输入。采样请求沿用现有分块。不同批次及独立进程仍可能产生不同输出。

指定 `--resident` 时，分层 KV 以 `--context` 作为共享总预算。预热阶段会为主存中的 KV 和各卡可能需要的 QSA 索引预留锁页内存，并为 GPU 上的常驻页和页表预留空间。单路服务复用预热时的 KV，多路服务按请求分配。较长的上下文会增加启动所需的物理主存。多路服务启用 `--prefix` 后，还会按前缀快照预算和主机池的分档方式额外预留虚拟地址，默认上限为 16 GiB，实际占用取决于写入量。

在 GPU 推理中同时启用 `--resident` 和 `--prefix` 时，如果使用直接 QSA 索引，长前缀的 KV 和索引即使超过快照复制预算，也可以原地复用。此时需要共享池空闲、所有 TP 分片命中同一前缀，且原分配能容纳新请求及其输出上限。共享池最多为每路预留一个预填充分块的追加空间，上限为 2,048 个 token。若最长前缀无法复用，引擎会尝试更短的有效快照。可通过响应的 `cached_tokens` 核对实际命中量。

`arena_peak` 是主机池中同时借出的峰值字节，`arena_cursor` 是已划出块的高水位，`pool_requests` 是借用次数，`external` 是其中来自外部 C ABI 的请求数。兼容模式不单独统计驱动请求。
