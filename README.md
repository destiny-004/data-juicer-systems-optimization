# Data-Juicer 视频预处理的跨层性能分析与优化

项目研究提前过滤、跨层线程分配和动态任务派发对视频归一化及样本交付的影响。报告包含研究意义、方法、实验结果，以及与 Data-Juicer 上游融合和原生执行方式的实测对比。

| 提交材料 | 位置 |
| --- | --- |
| 研究报告 | [REPORT.pdf](REPORT.pdf) |
| 实验源码与入口 | [src/](src/) · [reproduce.sh](reproduce.sh) |
| 环境与配置清单 | [系统、CPU 亲和性与编解码器](evidence/environment-recheck.json) · [主实验配置](evidence/main/design.json) · [依赖锁](requirements.lock) |
| 数据与结果 | [测量输入及校验和](fixtures/w5/) · [原始、中间与结果数据](evidence/) |

## 前置条件

| 项目 | 要求 |
| --- | --- |
| 系统 | x86-64 Linux 或 WSL2，Bash，CPython 3.10，`taskset`、`lscpu`、`findmnt` 及可用的系统 CA 证书。 |
| CPU 与存储 | 冒烟测试和大部分对照需来宾可用拓扑中至少 8 个不同核心，含 4/8/16 核资源扩展的完整流程需至少 16 个。宜在 Linux ext4 存放媒体和缓存，完整流程建议预留约 20 GiB。 |
| 完整实验的构建与采样 | GCC、make、pkg-config、binutils、curl、tar、xz、NASM，以及可记录 `cpu-clock:u` 的 perf。Debian/Ubuntu 下有 `dpkg-deb` 时可使用脚本的 NASM 下载。验证向量内核需要来宾支持 AVX2。 |
| 下载与依赖 | 初次安装从 PyPI 和 PyTorch CPU 索引按 `requirements.lock` 安装。片源和自建 FFmpeg 的依赖按下表准备。 [依赖锁](requirements.lock) |

用 `python3.10 --version` 和 `lscpu -e=CPU,CORE,SOCKET,ONLINE` 检查解释器与可用核心。需要采样时可用 `perf stat -e cpu-clock:u -- sleep 0.1` 检查权限。测量期间串行执行，并尽量避免其他重负载。

## 一键测量

满足前置条件后，解压进入 `data-juicer-study`，执行一条命令。

```bash
bash reproduce.sh
```

脚本串行安装锁定依赖、准备并校验媒体、运行各项测量和形式化检查、汇总结果并从空环境复验 W5。实验使用默认轮次时，主系列记录 621 次正式计时，机制与选参对照另计。同一个入口也支持以下核验方式。

| 命令 | 预期结果 |
| --- | --- |
| `bash reproduce.sh` | 完整实验和业务汇总。主系列有 621 次正式计时，另运行融合、机制选型和线程留出对照。 |
| `bash reproduce.sh smoke` | W5 的 10 种配置各跑 1 轮，每组保留 65 条，另核查 96 个 FFmpeg 子进程的切换计数。 |
| `bash reproduce.sh methods` | 运行单滤镜图与绑核对照、上游融合、工作量复用、线程选参与底层内核实验。 |
| `bash reproduce.sh clean` | 复用已下载的依赖包和原始片源，在新的 Linux 临时目录重建虚拟环境和媒体清单。以输出指纹和输入哈希比对 W5 冒烟结果。首次使用可先运行 `smoke` 填充下载缓存。 |
| `bash reproduce.sh summary` | 从随包的 `run.json` 和最终清单重算八组业务指标，输出 `business-metrics.csv`。只需 Python 3.10。 |

每次运行的证据目录会通过 `Results` 打印。可指定一个尚不存在的目录，例如 `bash reproduce.sh smoke w5-check`。在已装好锁定依赖后，可用 `DJ_SKIP_BOOTSTRAP=1` 复用虚拟环境。使用其他位置的 Python 3.10 时可设置 `DJ_SYSTEM_PYTHON`。

已用 `DJ_REPEATS=1 bash reproduce.sh` 在原实验环境验证完整入口。核验复用了锁定依赖和校验过的源媒体，运行了 194 次测量，并在末尾从空环境重新安装依赖、核对 650 条 W5 输出。报告中的中位数和配对区间使用正式轮次，其中主要对照为 5 轮，最强手工 LPT 对照为 16 轮。

## AI 与形式化验证

项目开发过程中，选题和优化思路自主完成。使用 OpenAI Codex 实现和核对实验脚本、执行测试。测量、统计、绘图与形式化验证由随包源码在本地执行，脚本运行期间的模型调用数为 0。实验配置和随机种子记在对应的 `design.json` 中。

形式化验证使用锁定的 Python 包 `z3-solver==4.15.4.0`，求解器运行时为 4.15.4。一键入口自动执行补边几何、提前过滤条件和 AVX2 舍入的反例查询，预期结果为 `unsat`。 [补边模型及结果](src/verify.py) · [反例查询结果](evidence/pipeline/formal.json) · [过滤与舍入实现](src/checks.py) · [过滤与舍入结果](evidence/main/formal.json)

## 片源与缓存

缓存默认位于 Linux 的 `~/.cache/dj-course`，可用 `DJ_STUDY_HOME` 指定其他位置。重建的清单与媒体分别放入该缓存的 `workloads/manifests` 和 `workloads/media`。

| 内容 | 准备与验证 |
| --- | --- |
| W1、W2、W4、W6 及融合对照 | 自动下载两部 W3C 测试视频，校验 SHA-256 并保存到 `sources` 后切分输入。 [Big Buck Bunny](https://media.w3.org/2010/05/bunny/trailer.mp4) · [Sintel](https://media.w3.org/2010/05/sintel/trailer.mp4) |
| W3、W5 的 MOT17 样本 | 从固定 Git 对象获取原始预览与标注，保存在 `workloads/downloads/mot17`。W5 的 128 个测量输入随包提供，按 SHA-256 校验。W3 使用同批媒体的多轨迹标注。 [随包文件与许可](fixtures/w5/NOTICE.md) · [数据卡](https://fragompul.github.io/edge-multi-object-tracking/docs/dataset-card/) |
| OpenCV vtest | 从 GitHub API 下载 OpenCV 4.10.0 的测试视频，并校验 SHA-256。可通过 `DJ_VTEST` 提供相同文件的本地路径。 [视频原件](https://github.com/opencv/opencv/blob/4.10.0/samples/data/vtest.avi) |
| 编码器 | 常规计时使用 imageio-ffmpeg wheel 提供的 FFmpeg 7.0.2-static。带符号实验构建 FFmpeg 7.0.2 和 x264 `31e19f9`，源压缩包有锁定 SHA-256。 [构建配置](src/build_profile.sh) |

W5 的 `source_gt` 保持源预览坐标。将这些框用于归一化输出画布的训练时，需要相应的坐标变换。可在单独的工作缓存中设置 `DJ_REENCODE_W5=1` 检查有损切片对输入哈希的影响。 [切片校验](evidence/reproduction/input-encoding.json)

## 证据索引

下表路径在随包记录中位于 `evidence/` 下。通过完整入口重跑后，同名目录位于 `Results` 给出的路径内。各计时值会随机器与负载变化，可核对配置、实际作业数、输出条数和验证结果。

| 实验 | 目录与关键证据 |
| --- | --- |
| 单图、线程与绑核 | [pipeline/](evidence/pipeline/) 收录三种规模的逐轮记录、析因表、上下文切换与补边形式化验证。 |
| 上游自动及显式融合 | [fusion/](evidence/fusion/) 的 `results/summary.csv` 列出双 Mapper、内置融合和单图配方。16 条主样本对应 32 次或 16 次 FFmpeg 调用。 |
| 瓶颈拆解、冗余计算与资源选参 | [mechanisms/](evidence/mechanisms/) 含 `diagnosis` 的串行阶段 CPU 拆解、`joint` 的留出线程对照、`kernel` 的 AVX2 微基准及 W3/W4 的逐轮数据。 |
| W2/W5 统一组合消融 | [main/](evidence/main/) 含 `results/factorial.csv`、Worker 时间线、`wait4` 审计与 Z3 结果。W2 交付 144 条，W5 交付 65 条。 |
| 选择率、核心扩展与 W6 持续吞吐 | [scaling/](evidence/scaling/) 提供过滤比例和成本、4/8/16 核对照以及 512 段 W6 的输出、PSS 时间线。W6 的各配置均交付 384 条。 |
| 整进程计时、监测、排列与保护条件 | [executor/](evidence/executor/) 共 110 次计时，另有 8 个边界用例。参见 `results/contrasts.csv`、`results/order-sensitivity.png` 与 `guards/results.json`。 |
| 同资源最强手工 LPT 基线 | [manual-lpt/](evidence/manual-lpt/) 保留 W2 和 W5 各 16 个配对区组。两次 LPT 的实际分片均可逐 Worker 对回媒体作业。 |
| 等比例过滤与线程迁移 | [filter-and-thread-controls/](evidence/filter-and-thread-controls/) 比较同样淘汰四分之一的三种掩码，并验证固定线程预算在 MOT17 和 OpenCV 视频上的表现。 |
| 函数热点与底层 kernel | [profiles/](evidence/profiles/) 含基线和 FTQ 的绝对 CPU 工作量、火焰图、原始 perf 数据。 [area/](evidence/area/) 保留 80 次同算法组合计时。 |
| 干净复验与业务汇总 | [reproduction/clean/](evidence/reproduction/clean/) 含依赖、日志、逐帧比对及审计。`audit.json` 记录了 169 个锁定包、320 个输入哈希和 650 条匹配的 W5 输出。 [业务汇总](evidence/business-metrics.csv) |

各实验的 `raw/` 与 `jobs.jsonl` 保存原始测量，`observations.json` 保存逐轮中间汇总，`results/` 保存 CSV、统计与图表。`run.json` 记录计时口径与亲和性，`output.jsonl` 记录最终交付样本。媒体产物在校验后清理，清单保留测量时的 Linux 路径。 [完整审计](evidence/audit.json)
