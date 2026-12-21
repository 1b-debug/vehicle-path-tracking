# 车辆控制推导

后轴在世界平面的位置为 $(x,y)$，逆时针航向为 $\psi$。令 $d=v\Delta t$，轴距 $L=2.7$ m，实际转角 $u$。Euler 更新为 $(x+d\cos\psi,y+d\sin\psi,\psi+d\tan u/L)$。延迟补偿使用当前车速和已提交的转角依次预测。曲率限速时预测忽略了排队期间的加速度。



以路径左侧为正，取横向误差和航向误差组成 $e$。对小航向误差和小转角线性化。参考转角由切线角相邻差给出。16 步预测只利用已知参考路径。LQR 对当前转角前馈叠加反馈，MPC 对每一步都限制绝对转角。



$$
e_{k+1}=Ae_k+B(u_k-f_k),\quad A=\begin{bmatrix}1&d\\0&1\end{bmatrix},\quad B=\begin{bmatrix}0\\d/L\end{bmatrix},\quad f_k=\arctan(L\Delta\psi_{ref}/d).
$$

$$
K=(R+B^TPB)^{-1}B^TPA,\qquad P_{next}=Q+A^TP(A-BK),\qquad u=\mathrm{clip}(f-Ke,\pm27^\circ).
$$

$Q=\mathrm{diag}(1,3)$，$R=6$。LQR 从 $P=Q$ 迭代，相对 Frobenius 变化小于 $10^{-11}$ 停止。MPC 将状态写成 $e_{j+1}=G_j U+c_j$，最小化下式，在每个时刻只执行首个控制量。



$$
\min_{|u_j|\le27^\circ}\sum_{j=0}^{15}\big[(G_jU+c_j)^T Q(G_jU+c_j)+R(u_j-f_j)^2\big].
$$

代价中未加入转角速度限制。0.20 秒未补偿时 Pure Pursuit 的预瞄与延迟可能恰好抵消部分误差，本次对照不能分离这种机制。恒速 0.40 秒下四组均满足预注册的 0.10 m 减误差门槛和饱和约束。零延迟误差变化均在 0.05 m 以内。

原试验只有队列引入模拟延迟。墙钟耗时会影响回退。OSQP 使用上述代价的一半并略去常数。记录名依次编码控制器、延迟秒数、补偿开关及规划速度开关。冷启动耗时指每次试验的第一条命令。历史速度试验另行改变速度策略。运行 python scripts/plot_control.py 重新绘制配对图。
