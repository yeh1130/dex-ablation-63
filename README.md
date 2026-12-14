# Dex 灵巧手世界模型实验

本仓库包含 Hand1 方块旋转、Hand2 方块旋转和 Hand2 转笔的训练、仿真评测、配对复评与报表代码。每个任务比较 7 种方法，每种方法用 3 个独立种子从头训练，共 63 次训练、9 组配对比较。完整任务列表见 [manifest.json](manifest.json)，任务和评测起点的生成规则见 [protocol.py](protocol.py)。

## 安装与输入校验

使用 Linux、Python 3.12、NVIDIA GPU 及支持所装 PyTorch 的驱动。调度脚本依赖 `fcntl.flock` 和 `nvidia-smi`。在仓库根目录运行以下命令。

```bash
git clone https://github.com/yeh1130/dex-ablation-63.git
cd dex-ablation-63
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python prepare.py --download
```

仓库内含手部模型定义、转笔片段索引和原始文件的 SHA-256 清单。首次执行 `python prepare.py --download` 会从 [Dex 固定版本](https://github.com/CumulusAlpha/Dex-Supermimic/tree/64284e1c6171bcc4c636adf3fb877184fb3229fe) 获取 97 个网格和纹理文件，从 [Wuji 固定版本](https://github.com/wuji-technology/wuji-mjlab/releases/tag/v2026.10.22) 获取 40 个转笔片段，并下载 Hand2 参考文件。总下载量约 380 MB。已有文件会先校验，校验失败时会停止，避免覆盖本地修改。`prepare.py` 校验 63 项训练配置、40 个转笔片段和 Hand2 方块所用的[官方参考文件](https://github.com/CumulusAlpha/Dex-Supermimic/releases/download/pretrained-wuji-v2/model_hand2_reorient_8000.pt)。参考文件用于核对 Hand2 的 193 维输入布局，训练从随机初始化开始。离线运行时，需预先按 `experiment.sha256` 中的路径放好上述仿真资源，将参考文件放在 `references/model_hand2_reorient_8000.pt`，然后用 `python prepare.py` 进行本地校验。

## 方法与训练配置

| 编号 | 方法 | 世界模型物理输出 | 位姿更新 | 每步网络调用 |
| --- | --- | --- | --- | ---: |
| B0 | Dex | 52 维位姿及速度增量 | 直接应用预测增量，旋转用指数映射更新 | 1 |
| S0、S1 | GenCoord | 26 维速度增量 | 用子步加权速度 `v + (d+1)/(2d) × Δv` 积分 | 1 |
| E0、E1 | Euler | 26 维速度增量 | 用当前速度做显式欧拉积分 | 1 |
| M0、M1 | Midpoint | 26 维速度增量 | 先推进半步，再从中点状态重新预测整步速度增量 | 2 |

后缀 **0** 关闭动作抗饱和正则化（AS），**1** 对策略的 `tanh` 前输出施加系数为 0.01 的惩罚。所有方法都保留辅助接触预测。每个控制步的仿真子步数 `d` 在方块任务中为 2，在转笔任务中为 4。正式训练使用 1,024 个并行环境、50 Hz 控制频率和 8,000 次迭代，训练种子为 42、43、44。

## 从单项训练开始

```bash
# 两次迭代的快速检查，输出与正式实验分开
CUDA_VISIBLE_DEVICES=0 python one_train.py hand1-reorient S0 42 checks/smoke --smoke

# 单项正式训练并评测三个起点批次
CUDA_VISIBLE_DEVICES=0 python pipeline.py hand1-reorient S0 42
```

任务可选 `hand1-reorient`、`hand2-reorient`、`hand2-pen-spin`。每项输出位于 `runs/<任务>_<编号>_s<种子>/`。重复运行会复用已校验的训练和已完成的评测。未通过校验的训练会保留原目录，并从头开始新的尝试。

## 运行全部实验

```bash
# 在主机上启动一个主队列。按可用设备调整列表，单卡也可以运行
CUDA_VISIBLE_DEVICES=0,1,2,3 python queue_run.py

# 在另一个终端查看进度
python status.py
```

主队列负责全部 63 项训练、逐模型评测和 9 组配对比较。启动时会检查所选 GPU 是否已有计算进程。可以在同一台主机上重新启动已停止的队列，已完成的任务会被跳过。

如需第二台双卡主机协作，两台机器必须以相同的绝对路径挂载同一份仓库，且共享文件系统须支持跨主机文件锁。分别激活两台机器各自的 Python 环境。在第二台主机上选择两张空闲卡，在两个终端分别运行下面的两条 `lane` 命令。

```bash
python two5090.py plan
CUDA_VISIBLE_DEVICES=0,1 python two5090.py lane 0
CUDA_VISIBLE_DEVICES=0,1 python two5090.py lane 1
```

第二台主机只领取计划中的部分任务。主队列遇到已被占用的任务时，会优先寻找其他未完成且可加锁的任务。两台主机都依靠 `state/job_locks/` 下的文件锁防止重复训练。

## 单独评测和汇总

```bash
# 单个模型、单个评测批次。按实际训练尝试编号调整 train-1
CUDA_VISIBLE_DEVICES=0 python evaluate.py hand1-reorient 71 checks/example.json \
  S0=runs/hand1-reorient_S0_s42/train-1/model_final.pt

# 同一任务和训练种子的七种方法都评测完成后执行
CUDA_VISIBLE_DEVICES=0 python pipeline.py hand1-reorient pair 42

# 重新生成配对结果、分任务报表与完成状态
python report.py
```

评测种子为 71、72、73。方块的三个批次分别有 54、53、53 个起点，每种方法在三个训练种子上累计 480 次。转笔每批使用相同的 9 条参考轨迹，累计 81 次。配对时会核对起点哈希，若有差异，七种方法会从同一仿真快照重新评测。

- `runs/<任务>_<编号>_s<种子>/eval_*.json` 保存逐模型结果。
- `eval/<任务>_s<种子>/paired_*.json` 保存配对后的逐批结果。
- `eval/per_training_seed.csv`、`eval/method_summary.csv` 和 `eval/paired_summary.csv` 保存各次训练的评测结果、方法汇总与配对差值汇总。`eval/report_status.json` 记录已纳入统计的训练次数。
- `python scripts/dex_hand.py --help` 列出训练、回放、基准评测和世界模型评测入口。

## 测试

```bash
sha256sum --check experiment.sha256
python -m unittest discover -s dex_hand/tests -v
python check_report.py
```

[experiment.sha256](experiment.sha256) 记录了与原实验逐字节一致的 262 个文件，覆盖训练、模型、任务、评测、测试和仿真资源。为便于在其他主机上运行，调度脚本改用可配置的 GPU 列表，去除了对原主机保活程序的依赖。报表入口同时生成总表和分项表。

## 参考实现

- [Dex-SuperMimic](https://github.com/CumulusAlpha/Dex-Supermimic) 提供灵巧手任务、Dex 基线和 Hand2 参考文件。
- [SuperMimic](https://github.com/HybridRobotics/supermimic) 提供 GenCoord 广义坐标更新的参考实现。
- [SuperMimic-LocoMuJoCo](https://github.com/Alchedata/supermimic-locomujoco) 提供 ODE 积分和 AS 正则化的参考实现。

本实验在 Dex-SuperMimic 的基础上加入了多种世界模型、训练配置和配对评测。保留了 [Dex-SuperMimic 许可](third_party/Dex-Supermimic/LICENSE)和 [SuperMimic 许可](third_party/SuperMimic/LICENSE)。其他第三方资源的许可和来源说明保留在 [Wuji 模型目录](dex_hand/packages/wuji-description/)、[方块任务目录](dex_hand/src/dex_supermimic/tasks/dex_reorient/)和[转笔任务目录](dex_hand/src/dex_supermimic/tasks/pen_spin/)中。训练产出的模型、日志、运行状态及原始评测输出均保存在运行环境中，未随代码提交。
