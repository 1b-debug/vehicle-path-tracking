# 版本记录

## v1.1.0 · 车辆路径跟踪

基线为 v1.0.0，提交 `ce694f03db3769e6601bac426ca8e96309b61b7b`。

新增六种控制器的 72 组扰动对照、复算工具与视频。保留 48 组历史轨迹和原校验入口，新增实验另用 vehicle-v2 目录。

### 离线复核

按[首页](README.md)配置环境，在仓库根目录运行以下命令。

```bash
python -B verify_control.py
python -B verify_robust.py
```

依次检查历史轨迹与新增扰动组。200 毫秒延迟下，线性 MPC 的平均横向 RMSE 为 0.240 米，NMPC 为 0.267 米。三个种子只改变初值和侧扰方向，结果限于仿真横向跟踪。

### 报告与演示文件

下表列出仓内文件的 SHA-256。Markdown 按 UTF-8 和 LF 换行计算，二进制文件按原始字节计算。

| 文件 | SHA-256 |
|---|---|
| [docs/robustness.md](docs/robustness.md) | `56b4a8282534d68e23dc614bcf6a8d3d67d119837189d18ffa2d3bc0d39ab37f` |
| [results/vehicle.webm](results/vehicle.webm) | `0994faa6b3b047db5fae2aca52084992b1d243ba0ff57a2f03f5ca61ad14da7b` |

原创代码和仿真材料保留所有权利，依赖项单独安装。详见[许可与来源](LICENSE.md)。
