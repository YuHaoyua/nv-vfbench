# 技术实现原理与调优方法论

## 1. Linux 下逐点 V/F 曲线控制原理

Linux 上的 NVIDIA 专有驱动随包安装了 `libnvidia-api.so.1`，其中导出了 `nvapi_QueryInterface(uint32_t id)`。与 Windows 下的 `nvapi64.dll` 类似，可通过传入未公开的 32 位接口 ID 获取内部函数指针。

本工具在 `nv_vfbench/nvapi.py` 中仅依赖以下经过实测验证的接口：

- `0x0150E828`：初始化 NVAPI 会话
- `0xE5AC921F`：枚举物理 GPU 句柄
- `0x1BE0B8E5`：查询 GPU 对应的 PCI Bus ID
- `0x6C2D048C`：将 NVAPI 错误码转为人类可读字符串
- `0x465F9BCF`：读取核心电压轨实时电压（`uV`）
- `0x507B4B59`：`ClockClientClkVfPointsGetInfo`（v1）—— 获取 255 位掩码（`uint32_t[8]`）和点类型，过滤出 `type == 0` 且 `vbased == 1` 的电压基准点
- `0x21537AD4`：`ClockClientClkVfPointsGetStatus`（v3）—— 获取每个点的当前 `(uv, khz)` 以及出厂 `base (uv, khz)`
- `0x23F1B133`：`ClockClientClkVfPointsGetControl`（v1）—— 获取当前每个点的 `offset_khz`
- `0x0733E009`：`ClockClientClkVfPointsSetControl`（v1）—— 写入新的 `offset_khz` 数组

所有结构体首字段 `version` 均遵循 NVAPI 标准编码：`sizeof(struct) | (version << 16)`。

## 2. 为什么使用“平滑电压左移 + 局部肩部”而非全局拉高？

1. **避免低压闲置点与高压极限点失稳**：全局加频会把极低压（< 760 mV）的轻载切换点和最高压（> 1040 mV）的极限 Boost 点一并抬高，这些区域往往电压余量最小、最容易在空闲切载或瞬态峰值时触发 Xid。
2. **基于基准曲线做电压左移插值**：`ShiftSpec` 在 `[taper_low_mv, taper_high_mv]`（默认 `760–1040 mV`）内做两端线性淡入淡出，将目标电压 `uv` 映射到基准曲线 `uv + shift_uv` 对应的频率，从而自然贴合原厂 V/F 曲线斜率，并在两端平滑归零。
3. **局部梯形肩部（`ShoulderSpec`）**：当功耗上限设定为 275 W / 300 W 时，重度 AI 计算主要集中在 `850–920 mV` 区间；叠加梯形肩部可以只针对这一工作窗口精调，不动高压 Boost 区。
4. **单调性约束与 15 MHz 对齐**：NVIDIA 现代架构核心时钟以 15 MHz 为步进分箱，所有偏移强制按 `15000 kHz` 对齐，并校验 `base_khz + offset_khz` 随电压单调不减。

## 3. 推荐的服务器调优与排障闭环

1. **备份基准**：先执行 `vfbench.py snapshot -o stock.json` 保存零偏移结构。
2. **从小步幅起步**：先用 `vfbench.py plan --shift-mv 15`（或 `20`）生成候选曲线，避免一步拉太高。
3. **多卡分别按体质建模**：同一型号的不同显卡体质差异明显（例如作者双卡 4080S，两张卡的稳定偏移余量就相差 15–20 mV），应逐卡独立验证。
4. **先测全精度确定性，再测真实负载**：
   - 使用 `bench/run_stability.py` 并发跑完 **FP8 / FP16 / BF16 / TF32 / FP32 + 热机 FP32 重启 + 显存校验**；
   - 务必检查 `journalctl -k` / `dmesg` 是否出现任何 `NVRM: Xid`；
   - 通过后再跑实际推理（校验相同种子下的输出/哈希）或训练任务（检查 loss 曲线与梯度/参数是否出现 NaN）。
5. **定位故障电压段并局部回退**：一旦某张卡在特定负载下出现 Xid 或数值不匹配，记录该负载运行时的核心电压区间，用 `vfbench.py nudge --delta-mhz -15` 仅回退该电压段（步进 15 MHz），再重新跑完整验证。

## 4. 高阶原理：如何在不刷写 EEPROM 的情况下降低 VMIN

显卡在极低功耗上限或轻载下能降到的最低电压受 VBIOS 中的 VMIN（最低电压下限）表约束。仅靠用户态 `ClockClientClkVfPointsSetControl` 只能修改各电压点对应的频率偏移，无法把工作点压到低于原厂 VBIOS VMIN 的电压。

在 Ada Lovelace（RTX 40 系列）等带固件签名校验的显卡上，直接把修改后的 VBIOS 硬刷入显卡 EEPROM 通常会被签名校验拦截或带来变砖风险。本机实测中采用了一种**纯内存注入、不触碰硬件 EEPROM 的两步法**（仅供技术原理参考，本开源仓库不分发任何专有 ROM 或闭源驱动补丁）：

### 第一步：离线修改 VBIOS 镜像中的 VMIN 字段
1. 从显卡 PCI BAR0 只读导出原始 VBIOS 镜像（例如完整 768 KiB / `0xc0000` 字节镜像）。
2. 使用社区开源的 VBIOS 表结构解析/编辑工具（如 `nvidia-vbios-vix-editor` 等）定位 VBIOS 中的电压下限（VMIN）表项，将对应电压下限按步进下调（例如从原厂 725 mV 降至 695 mV 或 685 mV），并重新计算 ROM 校验和。
   - 单纯调整 VMIN 往往只涉及极少数字节改动（如两处电压表项 + 1 字节校验和，共 5 字节）。

### 第二步：在闭源 Legacy RM 模式下通过驱动内存劫持 VBIOS 入口
1. **关闭 GSP 固件（Legacy RM 模式）**：在 Linux 上加载 NVIDIA 闭源专有驱动并传入 `NVreg_EnableGpuFirmware=0`。在该模式下，VBIOS 表的读取与解析由宿主机内核态的 Resource Manager（RM）完成，而非交由片上 GSP 处理器执行。
2. **Linux 胶水层识别目标卡**：在驱动开源胶水层（如 `nv-pci.c`、`nv-acpi.c`）的 PCI probe 路径中，按 PCI 设备 ID / 子系统 ID / 槽位精确记录目标显卡的 `nv_state_t` 指针，并新增一个内核模块参数用于开关控制（如 `0` 禁用、`1` 使用原版镜像调试、`2` 启用修改版镜像），同时把修改后的 ROM 镜像静态编译进驱动模块。
3. **重定向 RM 内部 VBIOS 读取调用点**：
   - 在编译链接阶段，通过一段极简的汇编跳板（trampoline）和 ELF 重定位修改（修改 `.rela.text` 中对应 `call` 指令的 `R_X86_64_PC32` 重定位表项），拦截闭源 RM（`nv-kernel.o_binary`）内部的 VBIOS 加载函数入口。
   - 当 RM 为显卡初始化 VBIOS 表时，跳板函数从 `OBJGPU` 结构体对应偏移取出 `nv_state_t` 指针核对归属；命中目标显卡且模块参数开启时，将内存中的修改版 ROM 指针与长度（`0xc0000`）替换传入原厂函数，否则原样走厂商默认流程。
4. **效果与可逆性**：RM 初始化完成后，驱动内部生成的 V/F 曲线表即基于新的 VMIN 下限展开；随后用户态再通过本仓库的 `vfbench.py` 叠加逐点频率偏移即可。由于全程未写显卡 EEPROM，关闭模块参数或恢复原厂 `nvidia.ko` 即可 100% 还原。

### 该方案的严格限制与高风险提示
- **强绑定闭源 Legacy RM**：依赖 `NVreg_EnableGpuFirmware=0`（不适用于 NVIDIA 开源内核模块 `open-gpu-kernel-modules` 或强制 GSP 的新架构显卡如 Blackwell/RTX 50 系）。
- **强绑定特定驱动版本**：闭源 RM 内部符号名、`.rela.text` 调用点偏移以及 `OBJGPU` 到 `nv_state_t` 的结构体偏移在每个驱动版本间都可能变化，每次升级驱动或内核都需要重新逆向核对并重新编译模块。
- **合规与安全边界**：VBIOS 镜像与闭源 `nv-kernel.o_binary` 均为专有二进制，不应二次分发；内核模块汇编跳板一旦偏移出错会直接导致内核 Panic 或驱动无法加载。因此本仓库将代码范围严格限定在**安全、通用、纯用户态的 NVAPI 逐点调优与确定性压测工具**。
