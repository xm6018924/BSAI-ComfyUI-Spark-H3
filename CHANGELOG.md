# CHANGELOG

## 0.2.39+bsai.1 (2026-11-30)

BSAI 独立构建，从 `zechengtang/Spark-H3` 完整源码（含全部 Python 模块）与
官方 ComfyUI 打包件合并而成。

### Added

- `MiniMaxH3SparkAttentionAuto`：运行时读取 GPU compute capability，自动匹配
  已安装的 SM86 / SM89 / SM120 内核；无匹配内核或未安装内核时告警并回退 dense
  attention，不再抛出 `this node targets SM120, found SM89`。
- `BSAIH3SparkKernelStatus`：只读诊断节点，输出内核版本、已装架构、设备算力、
  `spark_attn` / native entry / INT8 可用性与总判定。
- 内置 `wheelhouse/`：`spark-h3-kitchen` 0.2.37 与 0.2.39 的 SM86 / SM89 / SM120
  Windows cu130 轮子，离线安装。
- `spark_h3_build.json` 改为多架构清单（`architectures` / `platforms` / 全部
  `kernel_wheels`），`install.py` 相应支持多架构校验。

### Fixed

- `install.py` 在 ComfyUI 自定义节点目录下执行时 `ModuleNotFoundError:
  package_manager`：导入前把脚本目录加入 `sys.path`。
- 单一架构打包导致的安装失败（`spark_h3_build.json` 固定 `sm120` 时，
  4090 机器被 `_validate_package_identity` 拒绝）。

### Notes

- SM90 / SM100 与 20 系 SM75 无预编译内核，Auto 节点自动回退 dense。
- Linux 轮子未随包内置；需要时从上游 Release 取 `linux-x86_64-<arch>-cu130.zip`。
