# Any4HDMI → MetalBrew 动作转换

2026-12-11 使用 EMR v0.2.1（输出版本 `metalbrew-emr-0.2.1-3`）重转全部 12 个数据集。每款机器人各输出 17,908 段、11,638,159 帧。三进程总用时 282.99 秒。

| 目标机器人 | 关节数 | 突变帧 | 关节 jerk RMS（rad/s³） |
| --- | ---: | ---: | ---: |
| MetalBrew_LV1_Dual_Arm | 14 | 2,428 | 2,242.35 |
| Semi_MetalBrew_LV1 | 19 | 7,470 | 2,438.46 |

突变帧指任一关节相邻两帧变化超过 0.5 rad。jerk RMS 衡量关节加速度变化的剧烈程度，按每段原始帧率计算三阶差分，再汇总所有关节和时间窗。逐文件核对了路径、帧数、帧率、模型摘要、关节顺序及数值。全部输出满足关节位置与逐帧速度限制，角度核对容差为 1e-6 rad。

## 转换方法

17,204 段 G1 动作通过正向运动学提取双臂肘腕位置和腕部朝向；704 段 OakInk2 动作直接提供双腕观测。目标侧用 EMR 微分逆运动学逐帧求解关节角，固定基座，约束关节位置、速度和自碰撞。Semi 另外保留观测到的腰部运动。

跟踪误差保留系数为 0.5。碰撞胶囊按模型中立姿态校准，重叠超过 0.5 mm 时最多追加两次校正。输出平滑阶段再检查碰撞与速度。穿地取决于场景安装高度，求解器未约束地面。

## 复现

从仓库根目录运行。每个 NPZ 保留源帧率，`qpos` 的列按 `joint_names` 排列，`model_sha256` 标识目标 MJCF。

```bash
uv sync --frozen --python 3.12 --extra eval
uv run --no-sync python scripts/retarget/metalbrew.py ../any4hdmi/G1 --output ../any4hdmi/EMR --workers 3
uv run --no-sync python scripts/eval/metalbrew.py ../any4hdmi/G1/any4hdmi-g1-lafan ../any4hdmi/GMR --output ../any4hdmi/EMR
```

## 历史基线（2026-12-10）

| 方法 | 全量突变帧（Dual Arm / Semi） | 全量 jerk RMS（Dual Arm / Semi） | LAFAN 腕位置误差 mm（Dual Arm / Semi） |
| --- | ---: | ---: | ---: |
| EMR v0.2.0 | 1,220 / 732 | 1,784.56 / 762.65 | 74.28 / 37.52 |
| GMR | 1,759 / 1,633 | 2,801.51 / 2,033.21 | 755.64 / 57.89 |
| UMR | 0 / 0 | 1,598.90 / 1,339.57 | 150.52 / 77.48 |

历史腕位置误差来自 LAFAN 的 40 段、264,705 帧，以肩为原点，按目标骨长重建，结果对躯干坐标轴约定敏感。本次重转仅复核全量平滑性和关节限位。
