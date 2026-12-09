# Systemd 持久化部署说明

> **请务必在充分完成稳定性压测、确认无静默计算错误（SDC）且无 Xid 报错后再启用开机自启。**

## 1. 安装文件

```bash
sudo mkdir -p /opt/nv-vfbench /etc/nv-vfbench
sudo cp -r nv_vfbench vfbench.py /opt/nv-vfbench/
sudo install -m 0644 your-tested-curve.json /etc/nv-vfbench/curve.json
```

## 2. 验证配置并安装服务

```bash
# 先手动验证一次写入和回读
sudo python3 /opt/nv-vfbench/vfbench.py apply /etc/nv-vfbench/curve.json
sudo python3 /opt/nv-vfbench/vfbench.py verify /etc/nv-vfbench/curve.json

# 安装 systemd unit
sudo install -m 0644 systemd/nv-vf-apply.service /etc/systemd/system/
sudo systemd-analyze verify /etc/systemd/system/nv-vf-apply.service
sudo systemctl daemon-reload
sudo systemctl enable nv-vf-apply.service
```

如需同时持久化功耗上限，按你的实际显卡修改 `systemd/nv-power-limit.service` 中的瓦数（或按 PCI ID 分别设置）后再安装启用：

```bash
sudo install -m 0644 systemd/nv-power-limit.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable nv-power-limit.service
```

> 单独修改 `nvidia-smi -pl` 功耗上限不会清除已经写入的 V/F 曲线偏移。

## 3. 紧急回退

- **立即归零并停用服务**（无需重启）：
  ```bash
  sudo systemctl disable --now nv-vf-apply.service
  sudo python3 /opt/nv-vfbench/vfbench.py reset
  ```
- **如果开机即不稳定**：进入 GRUB 救援模式或在启动参数加 `systemd.mask=nv-vf-apply.service`，开机后禁用该服务即可恢复原厂曲线（本工具不刷写显卡 VBIOS，重启且不运行服务即完全还原）。
