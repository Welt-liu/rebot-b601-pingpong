# B601-DM 的 MotorBridge 扩展

本页只处理主机端依赖和离线验证。无需接入相机、USB2CAN 或机械臂。以 Linux x86-64、Python 3.11 为参考。

## 固定的依赖

| 组件 | 本次使用的版本 | 用途 |
|---|---|---|
| Seeed-Projects/reBotArm_control_py | `131dcf2c252802be54903e3f14c3222e16ce4125` | SDK 文件与电机配置，放在 `external/reBotArm_control_py/` |
| motorbridge/motorbridge | v0.5.0，`082cbb8c36dfdc8fbf9baa4cc02c5992ab0dc2ad` | 原生 Rust 库的源版本 |
| Python 包 | `motorbridge==0.5.0` | 与原生 ABI 同版本 |
| 工具链 | Rust 和 Cargo，参考 rustc 1.89.0，GCC/G++ 13 | 另需 Git、tar、GNU patch、GNU coreutils 和 binutils |

请在新克隆的颠球工程根目录执行。已准备好的外部依赖可复用。以下命令假设项目 Python 虚拟环境位于 `.venv/`，本页仅固定通信依赖。

```bash
git clone https://github.com/Seeed-Projects/reBotArm_control_py.git external/reBotArm_control_py
git -C external/reBotArm_control_py checkout --detach 131dcf2c252802be54903e3f14c3222e16ce4125
git clone --branch v0.5.0 --depth 1 https://github.com/motorbridge/motorbridge.git external/motorbridge
.venv/bin/python -m pip install 'motorbridge==0.5.0'
```

## 补丁与构建

```bash
bash tools/build_dm_pair.sh --check
bash tools/build_dm_pair.sh
```

构建脚本取固定提交的归档，在临时目录应用 `tools/motorbridge_pair.patch`。可用 `MOTORBRIDGE_SOURCE` 指向含该提交的本地 Git 仓库。脚本不改 SDK 源树、系统库或电机设置。第一步仅检验补丁和三个文件的 SHA-256，不需 Rust 或联网。第二步使用 Cargo.lock 构建并检查四个导出符号，成功后替换项目内 `.local/dm_pair/libmotor_abi.so`。初次构建可能下载锁定的 Rust 依赖，已缓存时可用 `CARGO_NET_OFFLINE=true bash tools/build_dm_pair.sh`。

原实验分三次修改 MotorBridge，交付补丁已合并。三个 Rust 文件与此前依次应用状态年龄、串口、双帧补丁后的内容逐字节一致。上游 MIT 许可附在补丁开头。原机使用的主机库 SHA-256 为 `734f9702c2e5102dba5324cbf5db8e2031ea50c71958820b12cecb56841d58ba`，不同工具链、路径或系统库可能产生不同的二进制摘要。无需复制原机的动态库、Cargo 缓存或其他仓库的辅助补丁。

## 本地加载与回归

```bash
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1
export MOTORBRIDGE_LIB="$PWD/.local/dm_pair/libmotor_abi.so"
.venv/bin/python -B - <<'PY'
import os
from motorbridge import __version__, abi_version
from motorbridge.abi import get_abi
assert __version__ == abi_version() == '0.5.0'
lib = get_abi().lib
assert os.path.samefile(lib._name, os.environ['MOTORBRIDGE_LIB'])
for name in ('rebot_dm_state_age', 'rebot_dm_serial_counts',
             'rebot_dm_frame_pair', 'rebot_dm_frame_pair_v2'):
    assert hasattr(lib, name), name
print('ABI OK', lib._name)
PY
.venv/bin/python -B tests/test_dm_link_pty.py -v
```

上面的测试只在私有伪终端模拟 J6 和六轴反馈中断。应看到两个测试均通过。模拟中出现故障日志符合预期，跳过测试不能当作通过。此检查没有验证真实 CAN 转发、电机限流、掉线时的输出或失能后的机械动作。

## 运行依赖的边界

- 实机入口使用项目内原生库和 `MOTORBRIDGE_TX_GAP_US=250`。未修改的 Python wheel 缺少本工程需要的额外 ABI，不能仅依赖 wheel 自带库。
- 状态年龄以 SDK 解码时刻为基准，串口计数来自主机读取，双帧记录描述解析顺序和发布序号。主机写入成功不能证明电机已经收到 CAN 帧。此扩展针对单进程、单总线、反馈 ID 0x11–0x16 的六轴配置。
- 保留现有反馈期限和停机路径。离线通过不构成上电或运动授权。
