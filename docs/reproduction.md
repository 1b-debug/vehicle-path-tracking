# 车辆与差速闭环复算

本页对应 v1.2.0，所有输入均由本仓生成。旧版 [72 条车辆记录](robustness.md) 和 [48 条历史对照](../results/control-v1/) 使用各自原有校验程序。请在仓库根目录用 Python 3.11 的干净环境执行。仅需 CPU，完整重跑前预留 2 GiB 可用空间。与原试验最接近的环境为 Windows、Python 3.11.7、Core i7-14650HX。无需 MATLAB、云服务、外部数据或模型权重。

## 1　最小示例

```sh
python -m pip install -r requirements-control.txt
python -m pip check
python -m tracking.batch demo --mini --seed 304 --family chirp
python -m pytest -q
python replay_control.py
```

首次运行在 demo 中保存同一车辆正常工况的五份轨迹，计数 new=5。再次执行时预期 reused=5。末条命令读取方案和表格，验证代码、程序、输入、配对、指标与判断，输出 126 组、5,040 条轨迹和两种底盘的主差值（m）。只核对表格时无需下载原始附件。开发编号 304 不在正式样本内。

## 2　从原始记录复查

从[版本附件](https://github.com/1b-debug/vehicle-path-tracking/releases/tag/v1.2.0)取得 SHA256SUMS 和 control-traces.zip。先比对外层校验和，再将压缩包解到空目录 traces。压缩包内还有每个文件的 SHA-256 清单。可用下列跨平台命令核验。

```sh
python -c "from pathlib import Path as P; import hashlib as h; f=P('control-traces.zip'); print(h.sha256(f.read_bytes()).hexdigest())"
python -m zipfile -e control-traces.zip traces
python replay_control.py --raw traces
```

核对每条记录的配置、字段、顺序、数组摘要、参考轨迹、回退标志、超期标志、完成判据及指标。重新统计求解器状态和合并各帧后的耗时分位数。该命令不运行优化器。原始文件名为 `traces/编号/对象-工况-方法.npz`。例如下列命令打印一条记录的状态、首帧和字段顺序。

```sh
python -c "import numpy as np,json; z=np.load('traces/5101-car-combined-adaptive.npz',allow_pickle=False); print(z['status'][0],z['data'][0],json.loads(str(z['receipt']))['fields'])"
```

## 3　重新运行

```sh
python replay_control.py --simulate rerun --seed 5101
python replay_control.py --simulate rerun
```

第一条命令复算一个编号，预期写出 126 份 NPZ。第二条覆盖全部 40 个编号，先校验已有记录再复用，缺项逐条写入，末尾生成 rerun/recomputed/scores.csv 与方案副本。完整汇总目录已存在时须另选输出目录，避免混用两次复算。不要把 --raw 的解压目录当成新仿真的输出目录。原始方案、轨迹、耗时和数组摘要保留不变。数学库、求解器或 CPU 负载的细微差异可能改变输入字节、计时和回退，不能要求跨平台结果逐字节相同。

运行中在 rerun 创建名为 STOP 的文件，下一编号派发前停止。明确恢复后移走该文件，重复运行完整命令。异常断电后先检查当前编号的 active.lock 和 PID。只有确认原进程已经退出，才将遗留锁移至单独归档处。切勿同时启动两份脚本指向同一目录。程序对摘要或输入不一致的既有记录报错退出。单个程序内连续时间上限与数值异常详见 [batch.py](../tracking/batch.py)。此入口用于复算，不会重写已发表材料。

## 4　读表

- [方案](../results/control-v2/plan.json)的 digest 使用 LF，原始 inputs.json 按 Windows CRLF 计算摘要。校验程序会还原相应行尾。原始冻结提交是方案的 commit 字段。后续撰稿与核验脚本不影响其中的五个仿真文件。
- [逐条表](../results/control-v2/scores.csv)以 seed、kind、scene、method 唯一定位。family 表示交替弯 bends 或扫频 chirp，rank 为同一编号、对象、工况内的从零开始运行次序。exit 非零表示整条运行失败，complete 为零表示未完成。求解器单拍回退仍可产生完整轨迹。
- [分组表](../results/control-v2/tables.json)的配对差均为该方法减去 MPC，等速方法只与等速 MPC 配对。横向、切向和终点误差单位 m，航向误差 rad。cross_rms 是每条 RMSE 的算术均值，cross_peak 是组内绝对最大值。v_variation 和 u_variation 是相邻实际输入绝对差之和的组均值，单位分别为 m/s 和 rad（差速为 rad/s）。统计饱和或变化率触限以余量小于 10⁻⁶ 为准，与违反约束分开。
- cycle_ms95 等字段是逐条分位数的均值，cycle_pooled 和 solve_pooled 是帧合并后的 P50、P95、P99、最大值，单位 ms，求解器只取非零计时。空列表表示无求解时间样本。所有计时均为墙钟。具体计时范围见[推导](prediction.md)。
- [异常索引](../results/control-v2/exceptions.json)每行依次是编号、组、完成标记、整条错误信息、超期数及回退帧与原因。帧号从零开始。单帧字段 i 为执行前索引，执行后时刻为 (i+1)×0.1 s。请求 sent_v、sent_u 与实际 v、u 之间隔着执行队列。
- [判断](../results/control-v2/decision.json)的 eligible、practical、interval、completion、constraints、deadline 分别对应样本完整性、实际幅度、区间上界、完成数、输入限制和周期要求。speed 单列等速差值是否小于零。
- [展示数据生成器](../control_replays.py)可用 `python control_replays.py records.json` 另行生成 64 条开发记录。网页每次同时比较两条，故有 32 种参数组合。开发数据不进入正式评测。
