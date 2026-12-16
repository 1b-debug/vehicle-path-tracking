# Rights and sources / 许可与来源

Copyright 1b-debug. All rights reserved. No additional redistribution license is granted for the project code or simulation artifacts. The repository owner retains control over future licensing. 上游仓库未指定开源许可证。本轮沿用原有权利范围，未额外授权再分发。仿真路径和轨迹由本项目生成，无第三方道路素材。

The repository contains no vendored runtime libraries. NumPy and SciPy (BSD), OSQP (Apache 2.0) and Matplotlib (Matplotlib license) are installed separately. The tests compare feedback with SciPy and constrained control with SLSQP. Existing geometric controller references are retained in the Chinese README.

- [SciPy DARE](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.solve_discrete_are.html)
- [OSQP solver and citations](https://osqp.org/docs/citing/index.html)
- [LQR derivation, MIT Underactuated Robotics](https://underactuated.mit.edu/lqr.html)
- [OSQP model predictive control formulation](https://osqp.org/docs/examples/mpc.html)

The frozen implementation is commit 5489de5. Codex wrote and executed the new comparison, numerical tests and evidence checks. The owner defined the project scope and required comparisons. No independent manual authorship or field testing is claimed.
