# GPU 硬件参数记录

`gpu_hardware_profiles.json` 是 TestAgent 模型级 Roofline 的唯一自动硬件参数
来源。程序不会因为找不到型号而回退到 A800 或其他默认 GPU。

## 使用流程

1. `InspectGPUHardware` 使用环境扫描阶段的 `nvidia-smi` 型号和显存容量。
2. 按 `match.nvidia_smi_name_patterns` 与显存容量范围匹配一条记录。
3. 匹配成功后，benchmark 计划和分析程序使用 `roofline` 中的 dense 峰值与
   HBM 理论带宽。
4. 没有匹配记录时，Agent 必须请用户提供官方规格页面，或明确确认
   `peak_tflops` 和 `memory_bandwidth_tb_s`，不得猜测。

## 新增型号要求

- 为不同容量、PCIe/SXM 形态分别建立记录，避免把不同 SKU 混在一起。
- `peak_tflops` 记录当前实验精度下的 dense 值，不记录结构化稀疏翻倍值。
- `memory_bandwidth_tb_s` 使用十进制 TB/s。
- `sources` 应优先填写 GPU 厂商的产品页、数据表或架构白皮书。
- 官网没有直接给出最终值而需要推导时，在 `verification.method`、`formula` 和
  `notes` 中明确记录公式与本机属性，不能标记为官网直接给出。
- 修改后运行：

```bash
python -m unittest tests.test_hardware -v
```
