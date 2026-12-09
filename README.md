# nv-vfbench

**面向 Linux 无头（Headless）多卡 AI/计算服务器的 NVIDIA 显卡逐点 V/F 曲线调优与数值稳定性验证工具集。**

- **零第三方依赖**：纯 Python 标准库 + `ctypes`，直接调用驱动自带的 `libnvidia-api.so.1`，无需桌面环境、无需 Web 服务。
- **参数化曲线塑形**：支持基于出厂基准曲线的平滑电压左移插值、局部梯形“肩部”抬升、指定电压区间局部回退（针对 Xid 故障快速收敛），强制 15 MHz 步进对齐与曲线单调性校验。
- **生产级安全写入**：支持 **GPU UUID 强绑定**的 JSON 快照（换插槽也不串卡）、写后逐点回读比对（Readback Verification）、多卡原子写入与失败自动回滚、标准 `systemd` 持久化模板。
- **面向计算卡的确定性压测**：附带 CUDA 压测套件，覆盖 FP8 / FP16 / BF16 / TF32 / FP32 五种精度 8192³ GEMM 精确数值校验、原生 MMA/FMA 指令校验和满带宽 SplitMix64 显存校验，专门捕捉游戏烤机容易漏掉的静默计算错误（SDC）和 Xid 异常。
- **进阶文档（突破 VBIOS 最低电压下限）**：想进一步在低功耗档压低最低电压？参见下方 [不刷写 EEPROM 降低 VMIN 的实现思路](#进阶不刷写-eeprom-降低-vmin-的实现思路) 与 [完整技术原理](docs/methodology.md#4-高阶原理如何在不刷写-eeprom-的情况下降低-vmin)。

---

> ### ⚠️ 重要风险提示（使用前必读）
>
> 1. **依赖未公开驱动接口**：本工具通过 `libnvidia-api.so.1` 的 `nvapi_QueryInterface` 调用 NVIDIA 未公开内部函数（如 `0x21537AD4`、`0x0733E009`）。**NVIDIA 随时可能在驱动大版本更新中修改结构体布局或移除接口**，导致报错、写入异常、驱动崩溃甚至系统死机。驱动升级后务必重新核对兼容性。
> 2. **存在静默计算错误（SDC）与数据损坏风险**：降压/超频即便通过短时间烤机，仍可能在特定精度（尤其是 FP32 / FP8）、特定算子或长时间高负载下触发 **Xid 13 / 31 / 43 / 79**、CUDA 异常、**训练权重/梯度损坏**或推理结果漂移。请勿将未经长时验证的曲线用于关键生产训练或科学计算。
> 3. **严禁与 NVML 全局偏移工具混用**：本工具操作底层逐点 V/F 控制表，请勿同时使用 `nvmlDeviceSetGpcClkVfOffset` 或 LACT / GreenWithEnvy 等修改全局频率偏移的工具，否则可能引发状态覆盖或曲线畸变。
> 4. **不刷写显卡，但开机持久化需谨慎**：本工具仅在运行时修改内存中的驱动状态，重启即恢复出厂（除非启用了 `systemd` 服务）。务必先经过多精度确定性压测与真实负载验证，再配置开机自启，并保留 SSH/救援启动回退手段。
> 5. **免责声明**：不同显卡体质（Silicon Lottery）、散热与供电差异极大，**严禁直接套用他人的曲线偏移数值**。本软件按 MIT 协议以“现状（AS IS）”提供，使用本工具造成的硬件异常、服务中断、数据或保修风险均由使用者自行承担。

---

## 目录结构

```text
nv-vfbench/
├── vfbench.py                   # CLI 主入口
├── nv_vfbench/
│   ├── nvapi.py              # libnvidia-api.so.1 ctypes 封装（逐点读写 + 电压查询 + 回读校验）
│   ├── devices.py            # nvidia-smi 序号 / GPU UUID / PCI 槽位联合识别与选择器
│   ├── curve.py              # 曲线生成（电压左移、梯形肩部、局部回退、单调性检查、多卡回滚）
│   └── cli.py                # 子命令实现（list/dump/snapshot/plan/nudge/apply/verify/reset）
├── bench/
│   ├── Makefile              # 编译 CUDA 验证程序
│   ├── matmul_verify.cu      # 8192³ 五精度 GEMM + 16 点精确 CPU 参考校验
│   ├── throughput_verify.cu  # 寄存器级 MMA/FMA 指令吞吐 + 精确累加校验
│   ├── vram_verify.cu        # SplitMix64 显存全带宽读写完整性校验（自动适配显存容量）
│   └── run_stability.py      # 多卡并发压测 + 遥测采集 + 内核 Xid 检查
├── systemd/                  # 开机持久化与回退模板
├── docs/
│   ├── benchmarks-4080s.md   # 双卡 RTX 4080 SUPER 详细实测报告与 Xid 复调案例
│   └── methodology.md        # 实现原理、曲线建模与稳定性排障指南
└── tests/
    └── test_curve.py         # 离线单元测试（无需 GPU/root）
```

---

## 快速开始

### 1. 查看当前显卡与 V/F 曲线（只读）

```bash
# 查看检测到的 GPU（含 nvidia-smi 序号、PCI 槽位、硬件 UUID、实时电压与当前偏移）
python3 vfbench.py list

# 导出 GPU 0 在 800~1000 mV 区间内的逐点基准与当前曲线
python3 vfbench.py dump --gpu 0 --min-mv 800 --max-mv 1000

# 备份当前曲线快照（自动绑定各卡硬件 UUID，写操作前建议先备份）
python3 vfbench.py snapshot -o baseline.json
```

> `--gpu` 支持三种无歧义写法：`nvidia-smi` 编号（如 `0`、`1`、`gpu0`）、GPU UUID 或唯一前缀（如 `GPU-12345678`）、显式 PCI 槽位（如 `81:00.0`、`0x81`），或 `all`。

### 2. 参数化生成候选曲线（Dry-Run，不修改硬件）

例如，对 `GPU 0` 生成一个 `shift=25 mV` 的平滑电压左移曲线（在 760–1040 mV 区间自动平滑淡入淡出）：

```bash
python3 vfbench.py plan --gpu 0 --shift-mv 25 -o candidate.json
```

也可以在平滑偏移基础上叠加局部梯形“肩部”抬升（例如在 880–920 mV 区间额外抬升 +60 MHz，向 850 / 975 mV 平滑收回）：

```bash
python3 vfbench.py plan --gpu 0 --shift-mv 25 \
  --shoulder 60 850 880 920 975 \
  -o candidate-shoulder.json
```

### 3. 写入、验证与归零（需要 root 权限）

```bash
# 开启持久化模式后应用曲线（默认按 GPU UUID 严格匹配物理卡，写后回读校验，多卡失败自动回滚）
sudo nvidia-smi -pm 1
sudo python3 vfbench.py apply candidate.json

# 随时核对运行中的曲线是否与快照逐点一致
sudo python3 vfbench.py verify candidate.json

# 一键恢复所有偏移为 0 MHz
sudo python3 vfbench.py reset
```

> 快照中带有 `uuid` 时，`apply` / `verify` 默认强制按硬件 UUID 精确匹配，防止物理换插槽或增减显卡后把 A 卡曲线误刷到 B 卡；如确实需要将旧配置迁移到新卡，可显式传入 `--match-by pci` 或 `--match-by index`。

### 4. 编译并运行确定性稳定性压测

```bash
# 编译 CUDA 验证程序（默认 -arch=native，可按需指定 CUDA_ARCH=sm_89 等）
make -C bench

# 在所有 GPU 上并发运行五精度 GEMM + 热机 FP32 重启 + 显存完整性校验，并检查 Xid
python3 bench/run_stability.py \
  --gemm-seconds 120 \
  --hot-restart-seconds 45 \
  --vram-seconds 120 \
  --output-csv stability-result.csv
```

### 5. 如果某电压段出现不稳定 / Xid 报错：局部精确回退

无需推倒重来。比如 `GPU 1` 在 860–1025 mV 区间偶发 Xid 13，可仅对该区间统一下调 15 MHz 并保持曲线单调：

```bash
python3 vfbench.py nudge \
  -i candidate.json -o candidate-retuned.json \
  --gpu 1 --low-mv 860 --high-mv 1025 --delta-mhz -15

sudo python3 vfbench.py apply candidate-retuned.json
```

开机持久化部署请参考 [systemd/README.md](systemd/README.md)。

---

## 进阶：不刷写 EEPROM 降低 VMIN 的实现思路

仅靠用户态 NVAPI 逐点调优无法让显卡运行在低于原厂 VBIOS 最低电压（VMIN）的频点。如果你希望在低功耗上限（如 275 W / 300 W）下进一步释放低压段能效，同时又不想冒险硬刷显卡 EEPROM，本机采用的**纯内存注入两步法**核心思路如下：

1. **离线修改 VBIOS VMIN 表**：从 PCI BAR0 只读导出原始 VBIOS 镜像，使用社区开源的 VBIOS 编辑工具调整其中的 VMIN 电压下限表项并重算校验和（单纯调整 VMIN 通常仅改动极少数字节）。
2. **在闭源 Legacy RM 中内存劫持 VBIOS 入口**：加载闭源专有驱动并关闭 GSP 固件（`NVreg_EnableGpuFirmware=0`），在 Linux 胶水层识别目标显卡并在编译链接阶段重定向 RM 内部 VBIOS 读取调用点，命中目标卡时传入内存中的修改版镜像。

> 📖 **完整技术细节、前提条件与风险边界**：👉 **[docs/methodology.md — 高阶原理：如何在不刷写 EEPROM 的情况下降低 VMIN](docs/methodology.md#4-高阶原理如何在不刷写-eeprom-的情况下降低-vmin)**
>
> **注意**：该方法仅适用于支持 Legacy RM 的闭源驱动（RTX 40 系及以前，不适用于强制 GSP 的 RTX 50 系或开源内核模块），且强绑定具体驱动版本。出于合规与安全考虑，本开源仓库**仅公开技术思路，不包含任何专有 VBIOS ROM 或闭源驱动补丁**。

---

## 本机实测效果摘要（双卡 RTX 4080 SUPER）

> **测试条件说明**：
> 以下数据实测于一台**双卡 RTX 4080 SUPER** Linux 服务器（驱动 `580.178.04`，两张卡同时满载并发，保留原厂自动静音风扇曲线与自动 GPU Boost，能耗为板卡采样积分、不含主机 CPU 与电源损耗）。
> 需要特别说明：实测机除使用本工具的逐点 V/F 曲线外，还通过闭源 Legacy RM 内存注入加载了 685 mV VMIN 固件参数（仅公开技术原理见 [docs/methodology.md](docs/methodology.md#4-高阶原理如何在不刷写-eeprom-的情况下降低-vmin)，**本开源仓库不包含任何 VBIOS ROM 或闭源驱动补丁**）。在纯原厂 VBIOS 上仅使用本工具的用户态 V/F 曲线时，高功耗/中压段表现接近，但极低压段收益可能略有差异。完整数据见 [docs/benchmarks-4080s.md](docs/benchmarks-4080s.md)。

### 1. 自动 Boost 双卡并发 8192³ GEMM A/B 对照（同功耗上限，调优 vs 原厂）

两卡在相同功耗上限下并发运行 `matmul_verify`，全部通过确定性数值校验：

| 每卡功耗上限 | 精度 | 原厂双卡算力 (TFLOPS) | 调优双卡算力 (TFLOPS) | 算力变化 | 能效变化 (TFLOPS/W) |
|---:|---|---:|---:|---:|---:|
| **275 W** | FP8 (E4M3) | 570.30 | **639.15** | **+12.07%** | **+12.06%** |
| **275 W** | BF16 | 353.79 | **365.69** | **+3.36%** | **+3.47%** |
| **275 W** | FP16 | 361.27 | **371.95** | **+2.96%** | **+2.95%** |
| **275 W** | TF32 | 189.91 | **195.87** | **+3.14%** | **+3.07%** |
| **275 W** | FP32 | 73.69 | **76.06** | **+3.22%** | **+3.26%** |
| **300 W** | FP8 (E4M3) | 629.21 | **682.26** | **+8.43%** | **+8.46%** |
| **300 W** | BF16 | 366.69 | **376.43** | **+2.66%** | **+2.66%** |
| **320 W** | FP8 (E4M3) | 674.20 | **698.21** | **+3.56%** | **+3.46%** |
| **320 W** | BF16 | 374.91 | **381.75** | **+1.83%** | **+1.83%** |

> 关键观察：在 275 W / 300 W 功耗墙下，FP8 Tensor Core 受限于功耗撞墙降频最明显，逐点优化中低压段频率后收益最大（+8.4% ~ +12.1%）；而在不撞功耗墙的纯寄存器指令测试（`throughput_verify`）中，自动 Boost 下算力与原厂基本持平（±0.5%）。

### 2. 真实 AI 推理负载对照（对比原厂 320 W 默认配置）

| 负载场景 | 调优配置 | 端到端耗时变化（vs 原厂 320 W） | 单次/每 token GPU 能耗变化（vs 原厂 320 W） | 输出一致性 |
|---|---|---:|---:|---|
| **IDOL 3D 生成**（每卡并发 50 步） | 275 W + 局部精调自动 Boost | +0.9% ~ +4.3% | **−10.5% ~ −13.5%** | 稳定通过 |
| **IDOL 3D 生成**（每卡并发 50 步） | 320 W + 同一套精调曲线 | **−3.6% ~ −5.7%（更快）** | **−4.6% ~ −6.8%（更省电）** | 稳定通过 |
| **IDOL 3D 生成**（每卡并发 50 步） | 300 W + 固定频点（2340/2280 MHz） | +0.3% ~ +0.9% | **−10.3% ~ −14.0%** | 匹配原版 |
| **Qwen TP2 大模型推理**（256/4K/16K 输入） | 275 W + 局部精调自动 Boost | −0.02% ~ +0.18%（几乎无损） | +0.4% ~ **−5.2%**（长上下文收益更明显） | 全文哈希 100% 一致 |
| **Qwen TP2 大模型推理**（256/4K/16K 输入） | 275 W + 固定频点（2220 MHz） | +4.7% ~ +10.2% | **−27.9% ~ −30.6%** | 全文哈希 100% 一致 |

### 3. 长期运行 Xid 复调案例（为什么需要局部区间 `nudge`）

- 本机在早期激进曲线（+135 MHz 局部肩部）跑 240s 耐久测试时，FP8/FP16/BF16/TF32 全部通过，但 **FP32 启动即触发 CUDA 716 + Xid 13/43**——说明单测 Tensor Core 并不能代表全精度稳定。
- 后续保守精调曲线在日常运行多日后，GPU 1 在重负载 2K 视频生成窗口偶发两次 Xid 13/43；使用局部回退策略对 GPU 1 的 **860–1025 mV 共 28 个点统一回退 15 MHz** 后，重新通过：
  - 故障复现请求（15 秒 2K 50 步视频生成，2063.5 s，耗时仅增加约 1.73%）；
  - 双卡 275 W 五精度 GEMM 各 120s + 热机 FP32 45s + 显存校验 120s（吞吐变化仅 −0.91% ~ +0.58%）；
  - 双卡 BF16 FSDP 300 步训练校验（两 rank 参数与优化器审计通过，单步耗时 +0.10%）；
  - 全程内核日志 **0 Xid**。

---

## 运行离线单元测试

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
