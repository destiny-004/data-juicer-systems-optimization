# MOT17 课程基准输入

原始数据为 Anton Milan、Laura Leal-Taixé、Ian Reid、Stefan Roth、Konrad Schindler 等贡献的 MOT17（MOTChallenge）。七段训练预览来自 EMOT 项目，镜像来源与处理说明见其数据卡。本目录沿用 CC BY-NC-SA 3.0 许可，仅供非商业使用，改编材料须相同方式共享。[原始研究](https://arxiv.org/abs/1603.00831) · [EMOT 数据卡](https://fragompul.github.io/edge-multi-object-tracking/docs/dataset-card/) · [许可全文](https://creativecommons.org/licenses/by-nc-sa/3.0/)

课程项目将预览切为互不重叠的短窗口，重新赋予 24 fps 时间轴，并用 H.264 CRF 20 编成 128 个基准输入。文件名标记源序列和窗口起始帧。逐文件校验和见同目录的 sha256.json。原始标注与七段预览的 Git 对象标识保存在 src/labeled.py。归一化输出、过滤选择和性能测量由复现程序重新计算。
