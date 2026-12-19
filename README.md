# Q4Lite

只提供 Qwen4-Exp / Qwen3.8-Flash-Next 的独立 C++ / CUDA 推理程序。命令行、分词、图像与视频处理、HTTP、调度和推理都在同一进程内完成。构建和运行不依赖 Python、PyTorch、Triton、原 FastLLM 安装或旁边的仓库。一个进程加载一个模型，切换模型请重新启动进程。

这个版本从 FastLLM 提取 Qwen4 的执行路径，保留已优化的底层算子。新入口见 [app/main.cpp](app/main.cpp)，来源见 [NOTICE.md](NOTICE.md)。

## 快速开始

目标环境为 Linux x86-64、glibc、GCC 和 GNU ld、CMake 3.24+、Ninja、CUDA Toolkit、cuBLAS / cuBLASLt、NCCL、libnuma、libpcre2-8、GNU libunistring。实测 CUDA 13.5。需要 NVIDIA 驱动以及对应的开发头文件和库。当前用 `-march=native`，在目标机上构建。

```bash
# 在本项目根目录
cmake -S . -B build -G Ninja -DQ4_SM=120 -DQ4_TESTS=ON
cmake --build build --parallel 32
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/dist"
export CUDA_VISIBLE_DEVICES=0
MODEL=/data/models/Qwen4-35B-A3B-NVFP4
./dist/bin/q4 "$MODEL" --prompt '中国的首都是哪里？只回答城市名。' --effort off
```

`Q4_SM` 一次只编一代架构，取值如 `75`、`89`、`120`。SM120 构建目标为 `sm_120f`。不同架构分开建目录，低内存主机可降低 `--parallel`。头文件或链接库装在非标准目录时，先配置 CMake 的搜索路径。安装后 `q4` 和 `libq4core.so` 保持同目录即可。项目不包含模型权重。

可选的本地视频解码依赖 FFmpeg 开发库 libavformat、libavcodec、libswscale 和 libavutil。配置阶段输出 `Local video input enabled` 表示可直接使用 `--video`。没有这些开发库时仍可通过 HTTP 传视频帧列表。

## 常用操作

```bash
Q=./dist/bin/q4
"$Q" --help
"$Q" "$MODEL" --prompt '为什么海水是咸的？' --effort low --max-tokens 256
"$Q" "$MODEL" --raw --file input.txt --encode-only
"$Q" "$MODEL" --prompt '描述图片。' --image sample.png --effort off
"$Q" "$MODEL" --video clip.mp4 --prompt '描述画面变化。' --effort off
"$Q" "$MODEL" --projection fp8 --precision w4a4 --threads 24 \
  --prompt '从 1 开始列出自然数' --effort off --bench 128 --runs 7
"$Q" "$MODEL" --mtp 3 --draft-min-p auto --prefix --context 65536 \
  --batch 8 --serve 8000 --model-name qwen4
```

最后一条命令默认监听 `127.0.0.1`。启动日志中的 `q4 serving` 表示预热和内存封存均已完成。另开终端运行下面的请求。

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"三加五等于几？只回答数字。"}],"temperature":0,"chat_template_kwargs":{"enable_thinking":false},"max_tokens":32}'
```

接口支持 `GET /health`、`GET /v1/models`、`POST /v1/chat/completions` 和 `POST /v1/completions`。支持流式 SSE、`stream_options.include_usage`、历史消息、思考内容、自动工具调用、工具返回、停止字符串和前缀用量。`tool_choice` 接受 `auto`、`none`。图文 HTTP 请求使用 `image_url.url` 的内联 data URI，启动时需给出 `--image-patches`，例如 `1024`。请求体上限 4 MiB。服务面向本机，未内置鉴权或 TLS。

视频按每秒 2 帧均匀采样，最多 768 帧，每两帧生成一个带时间戳的视觉块。HTTP 的用户消息中可将下列对象作为 content 数组的一项。每帧使用完整 PNG 或 JPEG data URI，尺寸一致，fps 为原始帧率，默认 24。HTTP 仅接收内联媒体，不能读取客户端指定的路径。单请求至多 8 项媒体，解码后的 RGB 合计上限 48 MiB。服务的 `--image-patches` 约束单个视觉项的整个网格。分辨率较大的视频会按预算缩小。当前按恒定帧率近似时间，无音频处理。

```json
{"type":"video","video":{"fps":2,"frames":["data:image/png;base64,...","data:image/png;base64,..."]}}
```

普通 CLI 默认贪心。显式采样或启动服务时默认 `top_k=20`、`top_p=0.95`、`temperature=1`。`top_k=0` 放开全词表，`temperature=0` 为贪心。`repetition_penalty` 为乘性重复惩罚，非零 `frequency_penalty` 或 `presence_penalty` 返回 400。`--effort auto` 对原版 tiktoken 词表用 high，对新版 HF 词表用 xhigh。新版的 low、xhigh 和工具说明来自模型的 `chat_template.jinja` 或 tokenizer 配置，只读取固定说明文字。程序不执行模板脚本。`--effort off` 或请求中的 `enable_thinking: false` 关闭思考。推理时只需要模型目录中已有的权重、配置、分词器及模板文件。

## 选择计算路径

| 目的 | 参数与边界 |
|---|---|
| 单卡自动 | 默认按可用显存估计专家放置。`--gpu-mib 11264` 可指定估算目标，非硬上限。`--moe cuda:0` 显式全卡专家。 |
| NVFP4 | SM120 下识别到 NVFP4 时默认投影用 FP8、预填充用 Ordered。`--projection fp8 --precision w4a4` 启用快速路径。另有 `--precision w4a8`。 |
| FP8 或 GGUF | FP8 直接传模型目录。GGUF 传文件或分片首文件，并给 `--tokenizer DIR`。可用 `--mtp-file FILE`、`--vision FILE` 加载配套权重。 |
| MTP | `--mtp 3` 固定最大草稿数。`--draft-min-p 0.2` 设静态阈值，`--draft-min-p auto` 在采样时自适应。 |
| DFlash2 | `--dflash DIR --block 8 --draft-min-p auto`，与 MTP 二选一。接受率依赖输入。 |
| 合批、前缀、长上下文 | `--batch 8 --prefix --context 65536 --chunk 4096`。`--parallel 8` 在基准测试中同时启动八个请求。`--context` 约束输入加输出。 |
| KV | `--kv fp16`、`bf16` 或 `fp8`。`--resident 8192` 指定常驻 token 数，`--kv-mib` 指定预算，两者互斥。 |
| CPU 混推 | `--moe cpu --layers 36 --expert-mib 2048` 将最后 36 层的专家放在主机，并给 GPU 专家缓存 2048 MiB。另有 `numa` 和 `disk` 后端。 |
| PLE 大表 | `--ngram disk` 默认按需读，`cpu` 常驻内存，`cuda:0` 走 GPU 可访问的表路径。 |
| 双卡 | 先设置 `CUDA_VISIBLE_DEVICES=0,1`。`--tp 2`、`--tp 2 --ep 2`、`--tp 2 --dp 2` 或 `--pp 2`。TP 与 PP 互斥。DP2 限文本、GPU 专家、本地 KV，支持普通或 DFlash 解码，禁用前缀。 |
| 调试 | `--no-graph` 关闭 CUDA Graph，`--kernel-tune quick --kernel-profile profile.json` 测量并写出配置，`--kernel-tune cache --kernel-profile profile.json` 复用。 |

`--draft-min-p auto` 沿用原版行为。普通贪心解码继续用固定最大草稿窗口。要运行自适应对照，在单卡命令中同时传 `--top-k 20 --top-p 0.95 --temperature 1`，并检查请求没有再次把温度改为零。

## 迭代与测试

```bash
ninja -C build q4
# 实验时只降低正在修改的源文件的优化级别
cmake -S . -B build -DQ4_FAST_EDIT=ON \
  -DQ4_EDIT_FILES='src/models/qwen4_exp.cpp;src/devices/cuda/models/qwen4-io.cu'
ninja -C build q4
# 性能对比前恢复优化并打开模型级回归
cmake -S . -B build -DQ4_FAST_EDIT=OFF -DQ4_TESTS=ON -DQ4_TEST_MODEL="$MODEL"
ninja -C build
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build --output-on-failure
```

开发阶段直接用 `build/q4`，安装副本要单独执行 `cmake --install` 更新。`Q4_FAST_EDIT` 对选中的 C++ 使用 `-O0`，对 CUDA 使用 `-Ofc=mid`。`Q4_TEST_MODEL` 为空时跳过依赖真实模型的三项测试。无 GPU 时可加 `-E packing` 运行纯主机测试。

- `app/` 是命令行、HTTP、分词器和推理接口。改协议不需要编译 CUDA。`app/engine.cpp` 把参数转为后端配置。
- `src/weights/` 负责放置估算、文件读取、逐张量计划和投影转换。`src/model.cpp` 处理权重映射，模型只保留 Qwen4。不同厂商导出和不匹配布局保留兼容读取。
- `src/models/qwen4_exp*` 实现模型、图与并行路径，`draft.cpp` 保留 DFlash 所需的代码。`src/devices/cuda/models/qwen4-*.cu` 分别编译 IO、GDN、QSA、索引、稀疏计算、PLE 和权重打包。采样和验证在 `src/devices/cuda/qwen4-sampling.cu`。
- `tests/` 里有内存拦截、并发复用、截断文件、量化布局、协议和真实模型前缀分叉测试。`--output-ids` 输出 token ID，模型诊断走 stderr。`--ids` 输入为小端 int32 文件，`--encode-only` 输出为十进制文本。

## 内存契约

加载阶段先为可直接放置的权重确定目标及偏移。按文件和偏移排序，4 MiB 合并读取，最多 16 个读线程，每线程两套页锁定窗口和异步 CUDA 流。单一连续 CPU 区间直接 `pread` 到目标。GPU 经固定窗口上传到最终地址，gate/up 直接写入合并后的对应区间，符合条件的 NVFP4 在卡上重排。主机专家分批交给混推布局转换器，限制临时占用。日志 `q4 direct import` 显示实际走该路径的张量、字节和线程数。TP、GGUF、部分转换与其他特殊布局仍有中间步骤。磁盘模式的 PLE 大表按需读取，首次请求可能承担缺页和 I/O。

预热运行模型预捕获及调度器上的真实请求，预留主机、页锁定和 GPU 工作区，冻结算子选择，再在进程内永久封存。项目直接调用受保护的 `malloc/calloc/realloc/mmap`、CUDA 分配或注册等接口将打印 `q4 FATAL allocation after seal` 并以 86 退出。显式使用驱动虚拟内存的专家缓存和多卡通信另有检查。KV 已分配物理页可以重映射。禁止通过额外分配器或 `LD_PRELOAD` 替换本项目的分配符号。

`operator new` 及外部库经公开 glibc 接口发出的请求在固定主机池内取还，文本池默认预留 512 MiB 虚拟地址，图像模式另算。`arena_peak` 是池中同时借出的峰值字节，`arena_cursor` 是已划出块的高水位，`pool_requests` 是借用次数，`external` 是其中来自外部 ABI 的调用数。池耗尽同样退出，禁止回退。`sealed=1 denied=0` 表示本次运行没有触发受保护接口。池内仍有动态借用和回收，首次触页也可能带来物理内存增长。封存无法证明 glibc 私有入口、闭源库和驱动内部完全无分配。

