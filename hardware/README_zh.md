# 3D 打印文件：球拍、标定探针、TCP 底座

[English](README.md) | **中文**

所有零件都装在 B601-RS 夹爪的两个官方柔性夹爪底座（TCP 底座，Soft_Gripper_Mount）之间，不用拆夹爪。接口和官方的末端 XYZ 坐标轴工具一样：用底座靠中缝的四个孔，4 × M2.5×12 螺丝 + 螺母 + 垫圈。

![球拍装配](out/paddle_preview.png)

## 文件

| 文件（`out/`） | 用途 | 打印朝向 | 建议参数 | 必需 |
|---|---|---|---|---|
| `paddle_tcp.stl` / `.step` | 一体球拍，183.9 × 150 × 35 mm，Ø150 带加强筋的拍面 + 实心根部 + 3 条斜筋 | 拍面朝下平放；安装端（悬空约 6 mm）和螺母窗口加树状支撑（允许落在模型上） | 白色 PLA（板球平衡要找白色拍面），4 圈墙，顶 / 底 5 层，30 % 填充 | 是 |
| `paddle_tcp_A1_PLA.3mf` | 现成切片：Bambu Lab A1 0.4 喷嘴 + Bambu PLA Basic，0.20 mm | — | 零件 95.5 g + 支撑 2.4 g，约 2 h 13 min | |
| `fit_sample.stl` / `.step` | 只有安装端的小样（13.9 × 28.9 × 20 mm），先打这个试装 | 侧放 | 默认 | 推荐 |
| `face_sheet_D149_T0.8.stl` | 拍面贴片 Ø149 × 0.8 mm（约 17 g） | 平放，无支撑 | 哑光黑 PLA，纹理 PEI 板，100 % 填充；纹理面朝上，另一面用薄双面胶整面贴（不要用泡棉胶） | 推荐 |
| `ball_probe_tcp.stl` / `.step` | 标定探针：同一接口，杆端是球托，粘一个真乒乓球（球心在 `gripper_end` 下 (85.2, 0, 0) mm） | 侧放，需要支撑 | 默认 | 可选 |
| `soft_gripper_base_DM.stl` / `.step` | 补打用的 TCP 底座（官方 Soft_Gripper_Mount 的 DM 版，侧面有三角斜筋） | 翼板平贴热床，上翼板下面加支撑（层纹和翼板平行，抗弯最强） | PETG / ABS / ASA，不要用 TPU；≥ 6 圈墙或 100 % 填充 | 底座坏了时 |
| `paddle_fwd.stl` / `.step` | 备选：拍面转 90°（朝前）的球拍，给平飞球对打用 | — | — | 暂不需要 |
| `paddle_print_props.json` | 打印后球拍的质量 / 质心 / 惯量（按切片 G-code 积分） | | | |
| `tool_props.json` | 各零件的实心质量、坐标系变换 | | | |

`vendor/Soft_Gripper_Mount.step` 是 Seeed 官方 reBot Arm 仓库里的柔性夹爪底座模型（第三方文件，遵循原仓库许可证），`make_tools.py` 用它做干涉检查和生成补打件。

`calibration/charuco_A4.pdf` 是顶部相机的内参标定板（7×5，DICT_4X4_50，A4）。打印时选实际大小 / 100 %，打出来下方的标尺应该正好 100 mm。

## 五金

4 × M2.5×12 内六角圆柱头螺丝、4 × M2.5 六角螺母、4 × M2.5 平垫圈，和 XYZ 工具用的是同一套。

## 安装步骤

1. 两个 TCP 底座都要装上。底座坏了就用 `soft_gripper_base_DM.stl` 补打（PETG），最好两个都换成新打的，保证左右一致。
2. 机械臂停在有支撑的姿态，确认夹爪是闭合的（两个底座贴在一起，缝隙为 0）。如果装着 XYZ 工具，先拆掉它的 4 颗螺丝。
3. 4 颗 M2.5 螺母从球拍安装端侧面的窗口放进螺母槽。
4. 球拍从工具前方沿 −X 推进两个底座的上下翼板之间。上面两颗螺丝从上往下拧，下面两颗从下往上拧，各配一片垫圈，交替轻拧。去掉支撑后检查四个承压凸台（和翼板的名义间隙只有 0.1 mm），有毛刺就轻轻打磨，不要靠拧螺丝把翼板压平。
5. **装好以后第 7 轴（夹爪电机）不能再动。** 安装块把两个底座连成了一体，齿轮齿条又让两个滑块反向运动，所以夹爪在机械上已经锁死。**不要再给第 7 轴发开合、回零、标零指令**，否则电机会顶着安装块，力全压在底座翼板上。本仓库的真机程序用 `real/config/rebotarm_rs_arm_only.yaml`（去掉了夹爪组），根本不连第 7 轴。
6. （可选）贴上黑色贴片。贴完拍面会高 0.8 mm，外参标定时要加 `--face-layer-mm 0.8`。
7. 检查方向：`python real/goto_pose.py --backend real --target bounce`，拍面应该水平朝上，在底座前方约 0.44 m、高约 0.36 m 的位置。
8. 称重（球拍 + 4 套紧固件 + 贴片），把实测质量写进训练用 URDF。质量分布还是用切片结果，只按秤的读数缩放：
   ```bash
   python3 tools/make_urdf.py --task bounce --paddle-mass 0.116
   ```
   对打的话，同样的质量再跑一次 `--task return`，然后跑 `--task return_v4`。

## 坐标系和质量

- 球拍坐标系：原点在拍面中心，轴向和 URDF 的 `gripper_end` 相同（+x 沿工具轴向前，+z 为拍面法向）；原点在 `gripper_end` 下 (50.2, 0, 20.5) mm。
- 质量（`paddle_print_props.json`，按上表参数）：打印件 95.46 g + 紧固件 3.98 g = 99.4 g；质心在球拍系 (−25.7, 0, −8.4) mm；加黑色贴片后约 116 g。训练时球拍质量有 ±15 % 的随机化。
- 用 A1 默认参数（2 圈墙、15 % 填充）打出来是 74 g，更轻但也更弱，不推荐，颠球和对打的冲击都压在根部。
- 换了打印参数要重算：`python3 hardware/print_props.py --walls 4 --infill 30`（需要 Bambu Studio 命令行）。

## 重新生成

```bash
pip install cadquery trimesh
python hardware/make_tools.py          # 球拍、探针、小样、补打底座 → out/，同时生成 assets/b601_rs/meshes/tools/
python hardware/make_tools.py --fwd    # 只生成朝前的备选球拍
python hardware/make_face_sheet.py     # 黑色贴片
```

生成时会自动检查是否单实体、STL 是否水密，以及和两个底座、4 套紧固件有没有干涉（结果 0 mm³）。

## 已知情况

- 对打早期有一次真机测试，机械臂一下拧到关节窗口的角上，J4 落后指令约 99°，把 TCP 底座打印件弄断了。现在策略和部署里都有限速、动作区墙和看门狗（见 [Demo 3](../docs/demo3_table_tennis.md)），底座建议用 PETG 打。
- 打印出来的拍面有纹理，静止的乒乓球会卡在 0.02–0.1 mm 深的纹理里，拍面要倾斜 2.5–6° 才滚得出来。贴一层光滑的黑色贴片或胶带，平衡和颠球的表现都会更一致。
- 贴片或胶皮会改变恢复系数（黑色拍面实测 0.73–0.89），贴了就要重新测（[Demo 2](../docs/demo2_ball_bounce.md#恢复系数)）。
