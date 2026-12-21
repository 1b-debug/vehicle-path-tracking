# 许可与来源

版权所有 1b-debug，保留所有权利。原仓库未指定开源许可证，本次未额外授予代码或仿真材料的再分发权。所有路径、轨迹和图表来自项目仿真。外部依赖单独安装。NumPy 和 SciPy 使用 BSD 许可，OSQP 使用 Apache 2.0，Matplotlib 遵循其自身许可。测试使用 SciPy 和 SLSQP 作数值核对。几何控制参考资料见中文首页。

- [SciPy DARE](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_are.html)
- [OSQP 求解与引用](https://osqp.org/docs/citing/index.html)
- [LQR 推导, MIT Underactuated Robotics](https://underactuated.mit.edu/lqr.html)
- [OSQP 模型预测控制建模](https://osqp.org/docs/examples/mpc.html)

## 版本与材料

| 提交 | 来源与变化 |
|---|---|
| 81dfbe6 | 既有几何控制、速度规划与回放 |
| 5489de5 | 同速协议、队列预测、LQR、受限 MPC |
| 1c986a7 | 48 条仿真、离散动力学核查和双语推导 |
| 23d6a3f | 标准库空间误差复算、表格和命令核对 |

2026-12-17 复查的旧证据包仅含 control-v1。仿真无需下载道路数据或模型权重。项目不分发第三方论文、运行环境或私人日志。没有实车验证。
