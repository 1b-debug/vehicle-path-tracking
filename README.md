# 车辆与差速底盘的轨迹跟踪

[版本记录与附件校验](CHANGELOG.md)

## 转向模型有偏差时，怎样降低跟踪误差？

在长度偏差、侧向扰动和已知延迟同时存在的运动学仿真中，联合估计转向增益与平移扰动，相比名义 MPC，车辆和差速底盘的平均横向 RMSE 分别降低 **126.5 毫米和 34.5 毫米**。两种底盘各有 40 条未参与调参的轨迹。等速复算时仍有改善。在常规组合中，两种底盘的实际输入总变差和触及变化率上限的拍数都增加了。

**转向需求超限时，车辆的平均误差反而增加了 243.9 毫米。** 在编号 5114 的扫频转弯里，自适应方案有 64 拍触及输入上限，横向 RMSE 达到 7.33 米。这个反例说明了几何参数补偿的局限。测试使用理想位姿和已知指令队列，不能推断实车表现。

[交互回放与两段视频](https://1b-debug.github.io/control/) · [中文研究稿](docs/study/study.pdf) · [研究摘要](docs/study/study.md) · [方法推导](docs/prediction.md) · [文献复核](docs/replication.md)

在 Python 3.11 独立环境中，从本仓根目录运行以下命令。第一条仿真生成五份车辆记录，第二条核对 126 组、5,040 条正式轨迹的统计表。

```sh
python -m pip install -r requirements-control.txt
python -m tracking.batch demo --mini --seed 304 --family chirp
python replay_control.py
```

[冻结方案与全部记录](results/control-v2/) · [逐帧核验和完整复算](docs/reproduction.md) · [原始数据下载](https://github.com/1b-debug/vehicle-path-tracking/releases/tag/v1.2.0)

## 早期车辆实验

以下结果使用旧版正弦路线、不同的误差定义和求解器，不能与本次轨迹直接合并。[排序变化的追加试验](docs/delay.md)分别检验了十步求解近似和排队输入推演。

### 六种控制器在扰动下的表现

在相同正弦路线的 72 次仿真中，实际轴距增加 15% 时，线性 MPC 和 NMPC 的平均后轴横向 RMSE 分别为 **0.147 m 和 0.125 m**。加入 200 ms 执行延迟后，结果变为 **0.240 m 和 0.267 m**。此时 Pure Pursuit 的误差更小，只有 0.117 m。三个种子只改变初值和侧扰方向，不能据此判断实际道路表现。

[六控制器技术报告](docs/robustness.md) · [冻结计划](experiments/vehicle-v2.json) · [逐步记录](results/vehicle-v2/) · [36 秒中文演示](results/vehicle.webm)

在仓库根目录使用 Python 3.11。下面的命令安装锁定依赖，核验原始记录并输出 24 行统计表，最后重新运行全部 72 组。输出目录必须尚不存在。实测约半分钟，控制耗时随机器负载变化。

~~~bash
python -m pip install -r requirements-control.txt
python verify_robust.py
python robust.py results/reproduction-v2
~~~

## 转向延迟补偿在什么时候有效？

执行器要等 0.40 秒才能响应时，车辆仍在按旧指令转向。在 7.5 m/s 恒速的正弦道路仿真中，把排队指令先在模型里执行一遍，再从预测位置计算新转角，LQR 的横向 RMSE 从 **2.640 m 降至 0.061 m**。延迟缩短到 0.20 秒后，Pure Pursuit 的误差从 0.113 m **增至 0.207 m**。这是一条已知路径上的仿真对照，模型与延迟均已知。

![同一速度下两种延迟的配对误差，左右纵轴刻度不同](results/control-v1/paired.svg)

[冻结协议](experiments/control-study.md) · [控制器](predictive.py) · [48 组完整结果与轨迹](results/control-v1/) · [数学与边界](docs/steering.md)

0.40 秒延迟、7.5 m/s 恒速。箭头从未补偿指向补偿。用时按后轴首次通过 8 至 72 米弧长计算。命令延迟统计列为开启补偿后的 CPU 实测。

| 控制器 | RMSE (m) | 区段用时 (s) | 转角饱和 (%) | 计算 P50/P95 (ms) |
|---|---:|---:|---:|---:|
| Pure Pursuit | 1.539 → 0.207 | 9.93 → 8.51 | 48.9 → 0 | 0.355 / 0.617 |
| Stanley | 1.075 → 0.216 | 9.47 → 8.39 | 48.9 → 0 | 0.311 / 0.420 |
| LQR | 2.640 → 0.061 | 11.52 → 8.57 | 86.8 → 0 | 5.928 / 7.978 |
| MPC | 2.701 → 0.062 | 11.58 → 8.57 | 86.7 → 0 | 9.739 / 11.338 |

48 组都跑完了。11,304 条记录中有 1 次超时，发生在零延迟、恒速、未补偿的 MPC 组第 8.70 秒，命令耗时 62.90 ms，回退到 Pure Pursuit。该组与开启补偿组的 RMSE 分别为 0.0651 和 0.0641 m，这个差异受计时影响。控制器计算耗时与模拟的执行器延迟分别记录。实验未包含轮胎滑移、定位误差、碰撞和真实硬件控制。

误差 $e=(e_y,e_\psi)$ 由有符号横向偏移与航向差构成。LQR 给出 $u=\mathrm{clip}(f-Ke,\pm27^\circ)$，其中 $f$ 是曲率前馈。MPC 在 16 步窗口逐步限制转角。每个工况取弧长 8 至 72 m 间首次前进通过的 641 个等距点。误差、用时、饱和率和耗时均以较低为优，同时检查完成状态。

从 Git 克隆的仓库根目录执行，使用全新 Python 3.11 环境和单线程 BLAS。先复算 48 条轨迹，quick 运行恒速 0.40 s 延迟下的 8 个组合，最后重跑 48 个组合。输出目录须不存在，重复运行请改名。正式环境为 Windows x64、i7-14650HX，CPU 实测约 51 秒。实机负载会改变超时次数和回退轨迹。

```bash
python -m pip install -r requirements-control.txt
python verify_control.py
python -m ruff check .
python -m pytest -q
python compare_control.py results/quick --quick
python compare_control.py results/reproduction
```

项目代码实现离散模型、反馈增益迭代、MPC 代价与约束、延迟队列和仿真。OSQP 求解二次规划。[来源与使用范围](LICENSE.md)

## 历史实验

历史清单保留实验时的 SHA-256。中文展示版更新了协议译文、四个脚本的帮助、提示和图表标签。核验器逐文件锁定原摘要与中文版本摘要，按 LF 换行复核。用 `git diff ce694f0 -- compare_control.py run_matrix.py run_speed_plan.py simulate.py` 可复查展示层变更。运行 `python verify_control.py` 可查看 48 组轨迹的复核结论。

重新绘图时建议安装微软雅黑、思源黑体对应的 Noto Sans CJK SC 或黑体。缺少中文字体时，PNG 可能缺字，SVG 的文本可由浏览器使用本机字体显示。

沿用上面的环境。历史命令会重新生成旧文件，请仅在独立副本中运行。仿真无需外部数据集。

## 曲率速度规划

在几何可行的正弦路径上，固定 **Pure Pursuit**，对比 7.5 m/s 恒速和按曲率减速的轨迹。0.40 s 延迟下，速度规划把横向 RMSE 从 **1.539 m 降至 0.984 m**，通过同一段路径的时间从 **9.93 s 增至 13.13 s**。此时仍有约 46% 的评测弧段达到转角上限，速度规划只能减轻这一工况下的误差。

![相同路径区段的速度、曲率、实际转角与横向误差](results/speed-plan/comparison.svg)

[九种工况的交互回放](results/speed-plan/replay.html) · [速度规划原始指标](results/speed-plan/metrics.json) · [参考速度与曲率](results/speed-plan/reference_profile.csv) · [逐步轨迹](results/speed-plan/trajectory.csv) · [实验配置](experiments/speed_plan.json)

| 转向延迟 | 速度策略 | 横向 RMSE（m） | 绝对误差 P95（m） | 转角饱和 | 通过时间（s） |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 s | 恒速 | 0.205 | 0.276 | 0.0% | 8.51 |
| 0 s | 曲率规划 | 0.142 | 0.180 | 0.0% | 11.81 |
| 0.20 s | 恒速 | 0.113 | 0.227 | 0.0% | 8.61 |
| 0.20 s | 曲率规划 | 0.050 | 0.093 | 0.0% | 11.91 |
| 0.40 s | 恒速 | 1.539 | 3.315 | 48.9% | 9.93 |
| 0.40 s | 曲率规划 | 0.984 | 1.737 | 46.4% | 13.13 |

参考路径的最小曲率半径为 **6.94 m**，大于 2.7 m 轴距和 ±27° 转角对应的 **5.30 m**。两种模式从同一位置、航向和 7.5 m/s 开始，使用相同的转向限幅、0.05 s 步长和延迟。采用初次经过的 8–72 m 弧长区间，按 0.1 m 采样横向误差和饱和比例，按区间端点的首次到达时间计算通过时间。

速度上限取 9.0 m/s 和曲率约束 `sqrt(2.5 / |κ|)` 的较小值。规划先沿弧长倒推可达的减速边界，再从初始速度向前限制加速。纵向速度更新把实际加速限制在 1.8 m/s²、减速限制在 3.0 m/s²。参考曲率对应的侧向加速度只是规划依据。用仿真实际速度估算时，无延迟方案仍短时到了 2.55 m/s²，0.40 s 时也出现转角饱和。当前仿真使用无侧滑自行车模型，尚未验证轮胎附着和实车行驶边界。

### 复现速度规划

```powershell
python -m unittest discover -s tests -v
python run_speed_plan.py
```

下载回放 HTML 并用浏览器打开。可切换三种速度规划延迟工况和六种既有工况，拖动时间轴查看轨迹及状态。

### 复试追问

1. 为什么用 `v²` 沿弧长正反传播？如果下一弯道速度上限更低，需要从哪里开始减速？
2. 两辆车速度不同，应该怎样定义同一段横向误差和通过时间？为什么比较同一段参考弧长？
3. 为什么最小半径满足几何约束时，0.40 s 延迟仍出现明显饱和和横向误差？从速度、曲率和实际转角曲线中可以怎样看出来？

## 第二轮速度、曲率与转向延迟对照

实现运动学自行车模型，对比 Pure Pursuit 和 Stanley 在不同车速、参考曲率与转向延迟下的表现。两个控制器都从相同初始位姿出发，在同一条路径的 **8–72 m** 区段比较后轴横向误差和转角。更新周期为 0.05 s，转角上限为 ±27°。

在 10 m/s 缓弯上，转向延迟从 0 增至 0.40 s 后，Pure Pursuit 的横向 RMSE 从 **0.143 m 升到 2.615 m**，Stanley 从 **0.281 m 升到 1.735 m**，两者的转角都在约 63% 的评测弧段上达到上限。该路径最小半径 33.06 m，车辆几何极限为 5.30 m，因此这组误差增长发生在几何可行的路径上。

![不同转向延迟下的横向误差与实际转角](results/matrix/delay.svg)

[交互回放 HTML](results/matrix/replay.html) · [运行命令](#复现) · [指标 JSON](results/matrix/metrics.json) · [逐步轨迹 CSV](results/matrix/trajectory.csv) · [固定配置](experiments/matrix.json)

将 HTML 保存后用浏览器打开即可离线运行。可切换四种速度与曲率组合，以及同一高速缓弯的两种延迟工况。

## 速度 × 曲率

| 车速 | 路径 | 控制器 | 横向 RMSE（m） | 绝对误差 P95（m） | 转角总变化（°） | 转角饱和 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 4 m/s | 缓弯 | Pure Pursuit | 0.040 | 0.062 | 24.2 | 0.0% |
| 4 m/s | 缓弯 | Stanley | 0.159 | 0.391 | 20.0 | 0.0% |
| 4 m/s | 急弯 | Pure Pursuit | 0.211 | 0.393 | 195.9 | 28.2% |
| 4 m/s | 急弯 | Stanley | 0.345 | 0.637 | 196.9 | 31.4% |
| 10 m/s | 缓弯 | Pure Pursuit | 0.143 | 0.301 | 23.3 | 0.0% |
| 10 m/s | 缓弯 | Stanley | 0.281 | 0.745 | 20.9 | 0.0% |
| 10 m/s | 急弯 | Pure Pursuit | 0.494 | 0.651 | 193.7 | 8.8% |
| 10 m/s | 急弯 | Stanley | 0.357 | 0.794 | 197.4 | 30.4% |

急弯参考线的最小半径是 **3.78 m**，小于轴距 2.7 m 与 ±27° 转角对应的 **5.30 m**。两种车速下都存在几何上无法精确跟随的弯段。高速急弯的 Stanley 有更低的 RMSE、更大的 P95 和更高的转角饱和比例，说明各指标反映的是不同的误差特征。 [四工况横向误差曲线](results/matrix/matrix.svg)

## 转向延迟对照

| 延迟 | Pure Pursuit RMSE | Stanley RMSE | Pure Pursuit 转角总变化 | Stanley 转角总变化 |
| --- | ---: | ---: | ---: | ---: |
| 0.00 s | 0.143 m | 0.281 m | 23.3° | 20.9° |
| 0.20 s | 0.187 m | 0.241 m | 79.0° | 66.8° |
| 0.40 s | 2.615 m | 1.735 m | 310.1° | 360.1° |

延迟通过限幅后指令的 FIFO 实现，0.20 s 和 0.40 s 分别对应 4 和 8 个更新周期。0.20 s 时 Stanley 的 RMSE 在这条路径上略降，但实际转角总变化增至约 3.2 倍。按 0.5° 最小转向幅度计数，转角方向改变从 2 次增至 8 次。0.40 s 时出现较长的饱和区间，转角方向改变次数与总变化量应结合查看。

误差和饱和比例用区段内 0.1 m 等间距的 641 个参考弧长点计算，转角总变化和变化率用对应时间区间内的原始步长序列计算。路径用 `y = A sin(kx)` 生成。车速恒定，车辆采用运动学模型，忽略轮胎侧滑。

## 复现

```bash
python run_matrix.py
```

## 复试追问

1. 为什么在相同的参考弧长区间比较 4 m/s 与 10 m/s？若在相同时间窗统计，两辆车各经过哪个弯道区段？
2. 怎样从车辆模型和 ±27° 上限推出 5.30 m？为什么降低车速仍无法精确贴合半径 3.78 m 的位置？
3. 0.20 s 时 Stanley 的 RMSE 小幅改善，为何不等于控制更平稳？请用总转角、方向改变次数，以及 0.40 s 下的饱和段解释。

## 首轮对照记录

![常规弯道与急弯的轨迹、横向误差和转角对照](results/comparison.svg)

下载 [交互回放 HTML](results/replay.html) 后用浏览器打开，即可在两种工况间切换，暂停或拖动时间轴查看两个控制器的横向误差和转角。页面内嵌仿真数据，支持离线使用。

### 首轮复现

```powershell
python simulate.py --steps 25 --output results/smoke
python simulate.py
```

完整运行包含两种工况、每种 20 s 和 401 个时间点。参考线由 `y = A sin(kx)` 离散成线段。投影在各段上计算，Pure Pursuit 用弧长选取前方目标，Stanley 用前轴投影计算航向偏差与带符号的横向误差。轨迹和每一步控制量保存在 [trajectory.csv](results/trajectory.csv)，完整配置与汇总见 [metrics.json](results/metrics.json)。

### 首轮实测

| 工况 | 控制器 | 横向 RMSE | 转角总变化 | 转角变化率 P95 | 转角饱和比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| 常规弯道，5 m/s | Pure Pursuit | 0.255 m | 68.2° | 7.2°/s | 0.0% |
| 常规弯道，5 m/s | Stanley | 0.316 m | 59.3° | 4.7°/s | 0.0% |
| 高速急弯，10 m/s | Pure Pursuit | 0.503 m | 636.9° | 52.6°/s | 5.2% |
| 高速急弯，10 m/s | Stanley | 0.323 m | 643.1° | 71.1°/s | 25.4% |

高速急弯的参考线最小转弯半径为 3.78 m。2.7 m 轴距和 27° 转角上限对应的最小转弯半径约为 5.30 m。该工况中 Stanley 的后轴 RMSE 较小，约四分之一的时间达到转角上限。时序图可以看出转角削顶与较大的转角变化率。这里的高曲率与高速一起变化，两组实验支持控制器之间的同工况对照。

仿真假设速度恒定，无轮胎侧滑、执行器迟滞或外部扰动。结论对应表中的模型、参数和路径。

## 实现与来源

本项目实现的模块包括车辆状态更新、最近线段投影、两个控制器和仿真回放。实验路径使用代码生成。NumPy 负责数值计算，Matplotlib 生成曲线。控制器的原理参考下列资料。

[Pure Pursuit 技术报告](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/) · [Stanley 论文元数据](https://api.crossref.org/works/10.1002/rob.20147) · [PythonRobotics 说明](https://atsushisakai.github.io/PythonRobotics/modules/6_path_tracking/path_tracking.html)

### 首轮面试追问

1. `Path.project` 为什么对线段参数做截断？相比直接找最近的离散点，它如何影响误差曲线？
2. Pure Pursuit 的目标点为什么用弧长选，转角公式为什么用车辆到目标的直线距离？
3. Stanley 为什么在前轴算误差？为何评测统一用后轴，以及如何从 `trajectory.csv` 验证转角饱和？
