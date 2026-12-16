# 车辆控制推导 / Steering derivation

后轴在世界平面的位置为 $(x,y)$，逆时针航向为 $\psi$。令 $d=v\Delta t$，轴距 $L=2.7$ m，实际转角 $u$。Euler 更新为 $(x+d\cos\psi,y+d\sin\psi,\psi+d\tan u/L)$。延迟补偿使用当前车速和已提交的转角依次预测。曲率限速时预测忽略了排队期间的加速度。

The rear axle follows the Euler bicycle update above, with counterclockwise yaw and applied steering in radians. Roll out pending angles in order at constant current speed. A varying speed plan therefore introduces prediction error. Only the actuator queue delays plant input. Wall-clock time affects the fallback decision but adds no simulated latency.

以路径左侧为正，取横向误差和航向误差组成 $e$。对小航向误差和小转角线性化。参考转角由切线角相邻差给出。16 步预测只利用已知参考路径。LQR 对当前转角前馈叠加反馈，MPC 对每一步都限制绝对转角。

For left-positive lateral and heading error, small angles give the following approximation. The tangent change comes from the known reference path.

$$
e_{k+1}=Ae_k+B(u_k-f_k),\quad A=\begin{bmatrix}1&d\\0&1\end{bmatrix},\quad B=\begin{bmatrix}0\\d/L\end{bmatrix},\quad f_k=\arctan(L\Delta\psi_{ref}/d).
$$

$$
K=(R+B^TPB)^{-1}B^TPA,\qquad P_{next}=Q+A^TP(A-BK),\qquad u=\mathrm{clip}(f-Ke,\pm27^\circ).
$$

$Q=\mathrm{diag}(1,3)$，$R=6$。LQR 从 $P=Q$ 迭代，相对 Frobenius 变化小于 $10^{-11}$ 停止。MPC 将状态写成 $e_{j+1}=G_j U+c_j$，最小化下式，在每个时刻只执行首个控制量。

LQR iterates from Q to relative Frobenius tolerance $10^{-11}$. MPC substitutes the affine predicted states and applies the first solution component only. OSQP uses half the cost below and omits its constant.

$$
\min_{|u_j|\le27^\circ}\sum_{j=0}^{15}\big[(G_jU+c_j)^T Q(G_jU+c_j)+R(u_j-f_j)^2\big].
$$

代价中未加入转角速度限制。0.20 秒未补偿时 Pure Pursuit 的预瞄与延迟可能恰好抵消部分误差，本次对照不能分离这种机制。恒速 0.40 秒下四组均满足预注册的 0.10 m 减误差门槛和饱和约束。零延迟误差变化均在 0.05 m 以内。

There is no steering-rate constraint. At 0.20 s, lookahead may partially offset lag in Pure Pursuit, but this design cannot identify that mechanism. At constant speed and 0.40 s all four methods met the 0.10 m reduction and saturation criteria. Zero-delay changes stayed within 0.05 m. The historical speed comparison varies a different factor. IDs encode controller, delay in seconds, compensation flag and planned-speed flag. Cold command time is the first call in each trial, not interpreter startup. Regenerate the paired plot with `python scripts/plot_control.py`.
