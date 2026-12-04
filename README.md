# 车辆路径跟踪仿真

实现运动学自行车模型，并在相同路径、车速和初始位姿下比较 Pure Pursuit 与 Stanley。比较用同一套后轴横向误差定义、0.05 s 更新周期和 ±27° 转角上限。

![常规弯道与急弯的轨迹、横向误差和转角对照](results/comparison.svg)

下载 [交互回放 HTML](results/replay.html) 后用浏览器打开，即可在两种工况间切换，暂停或拖动时间轴查看两个控制器的横向误差和转角。页面内嵌仿真数据，支持离线使用。

## 复现

```powershell
python -m pip install -r requirements.txt
python simulate.py --steps 25 --output results/smoke
python simulate.py
```

完整运行包含两种工况、每种 20 s 和 401 个时间点。参考线由 `y = A sin(kx)` 离散成线段。投影在各段上计算，Pure Pursuit 用弧长选取前方目标，Stanley 用前轴投影计算航向偏差与带符号的横向误差。轨迹和每一步控制量保存在 [trajectory.csv](results/trajectory.csv)，完整配置与汇总见 [metrics.json](results/metrics.json)。

## 实测

| 工况 | 控制器 | 横向 RMSE | 转角总变化 | 转角变化率 P95 | 转角饱和比例 |
| --- | --- | ---: | ---: | ---: | ---: |
| 常规弯道，5 m/s | Pure Pursuit | 0.255 m | 68.2° | 7.2°/s | 0.0% |
| 常规弯道，5 m/s | Stanley | 0.316 m | 59.3° | 4.7°/s | 0.0% |
| 高速急弯，10 m/s | Pure Pursuit | 0.503 m | 636.9° | 52.6°/s | 5.2% |
| 高速急弯，10 m/s | Stanley | 0.323 m | 643.1° | 71.1°/s | 25.4% |

高速急弯的参考线最小转弯半径为 3.78 m。2.7 m 轴距和 27° 转角上限对应的最小转弯半径约为 5.30 m。该工况中 Stanley 的后轴 RMSE 较小，约四分之一的时间达到转角上限。时序图可以看出转角削顶与较大的转角变化率。这里的高曲率与高速一起变化，两组实验支持控制器之间的同工况对照。

仿真假设速度恒定，无轮胎侧滑、执行器迟滞或外部扰动。结论对应表中的模型、参数和路径。

## 实现与来源

自行实现的项目模块包括车辆状态更新、最近线段投影、两个控制器和仿真回放。实验路径使用代码生成。NumPy 负责数值计算，Matplotlib 生成曲线。Codex 协助编写和验证项目代码、仿真和文档。控制器的原理参考下列资料。

[Pure Pursuit 技术报告](https://www.ri.cmu.edu/publications/implementation-of-the-pure-pursuit-path-tracking-algorithm/) · [Stanley 论文](https://robots.stanford.edu/papers/thrun.stanley05.pdf) · [PythonRobotics 说明](https://atsushisakai.github.io/PythonRobotics/modules/6_path_tracking/path_tracking.html)

## 面试追问

1. `Path.project` 为什么对线段参数做截断？相比直接找最近的离散点，它如何影响误差曲线？
2. Pure Pursuit 的目标点为什么用弧长选，转角公式为什么用车辆到目标的直线距离？
3. Stanley 为什么在前轴算误差？为何评测统一用后轴，以及如何从 `trajectory.csv` 验证转角饱和？
