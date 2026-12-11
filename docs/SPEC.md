# 数据契约与运行规范 (`kaolin_bright_al`)

## 1. 领域实体与特征契约

### 1.1 矿浆批次记录 (`PulpFeedRecord`)
| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `feed_id` | `str` | 非空唯一标识 | 单次矿浆采样流水号 |
| `cycle_id` | `str` | 非空 | 磁选机励磁周期编号 |
| `canister_id` | `str` | 非空 | 选矿罐编号（如 `CAN-A1`） |
| `sample_seq` | `int` | `>= 0` | 罐内采样序号 |
| `timestamp_ms` | `int` | 毫秒时间戳 | 采样发生时间，按 `[start, end)` 裁剪 |
| `process_gen` | `str` | 非空 | 磁选工艺代次标识（如 `cryo-gen-2026a`） |
| `bg_tesla` | `float` | `0.0 ~ 6.5` T | 超导背景磁场强度 |
| `slurry_velocity_mps` | `float` | `0.05 ~ 12.0` m/s | 矿浆过罐流速 |
| `solids_pct` | `float` | `5.0 ~ 65.0` % | 矿浆固含质量浓度 |
| `dispersant_ph` | `float` | `2.0 ~ 12.5` | 分散剂调浆 pH 值 |
| `fe2o3_ppm` | `float` | `0.0 ~ 80000.0` ppm | 入料氧化铁含量 |
| `raw_whiteness_iso` | `float` | `40.0 ~ 95.0` ISO | 除铁前矿浆白度 |
| `delta_whiteness_iso` | `float` | `-12.0 ~ 35.0` ISO | 除铁后实测白度提升量（回归目标） |
| `sample_weight` | `float` | `> 0.0` | 矿浆体积或流量加权系数 |
| `is_padding` | `bool` | 默认 `False` | 空罐或对齐填充槽位标记 |
| `quench_flag` | `bool` | 默认 `False` | 超导线圈失超报警标记 |

### 1.2 励磁周期时间窗规则
- 窗口规范 `ExcitationWindowSpec(window_start_ms, window_end_ms)` 强制采用**左闭右开** `[window_start_ms, window_end_ms)` 判定。
- 位于 `timestamp_ms == window_end_ms` 的样本严格归属下一励磁周期，禁止在相邻两窗重复计入。
- `is_padding=True` 或 `sample_weight <= 0` 的槽位记录保留在回执统计的 `padded_count` 中，绝不参与缩放统计、分片归约或梯度分母。

## 2. 数值与异常裁决规范

### 2.1 哨兵值、零方差与极端尺度
- 特征输入命中配置哨兵集合（`-999.0`、`-9999.0`、`999999.0`）或非有限数（`NaN`、`±Inf`）时，对应维度在 `feature_mask` 中标记为 `False`，输出安全替代值 `0.0` 并在 `ScalingAudit` 中累加哨兵计数。
- 若特征缩放因子 `scale <= zero_variance_eps`（默认 `1e-12`），该维输出固定 `0.0` 并记入 `zero_var_features`，禁止除零。
- 当缩放后幅值超出安全线性区（如原始输入达 `1e120` 或 `1e-120`）时，启用最大幅值提取与有界对数符号压缩，保证欧氏范数与二次项有限且无上溢。

### 2.2 失超飞点隔离与高含铁难选原矿保留
- 满足以下任一条件即判定为异常分片样本并降权隔离（默认权重乘子 `0.0`）：
  1. `quench_flag=True` 且有效背景场强低于 `min_active_tesla`（`0.35 T`）；
  2. 实测 `delta_whiteness_iso` 越过物理上下界 `[-12.0, 35.0]` 或单点跳变超过 `spike_iso_jump`；
  3. 特征维度存在核心传感器哨兵/非有限失效或特征 z-score 超出 `quench_z_threshold` 且非难选原矿工况。
- **高含铁难选原矿长尾保留**：当 `fe2o3_ppm >= refractory_fe2o3_threshold_ppm`（`14000 ppm`）、`quench_flag=False` 且磁场与白度提升均在合法物理界内时，判定为 `REFRACTORY_PRESERVED`，保持不低于 `refractory_min_weight`（`0.35`）的有效权重，确保模型学习难选高岭土矿样的真实除铁响应。

## 3. CLI 与 HTTP 接口规范

### 3.1 CLI 子命令 (`python3 -m kaolin_bright_al`)
- `demo`：运行内置多罐高岭土工况对齐、异常隔离、检查点落盘与五态对拍，输出结构化 JSON 报告。
- `bench --pulps N --batch-size K`：生成 `N` 条多罐矿浆数据，测量吞吐率 (`pulps_per_sec`)、微批延迟 `p95_ms` 与 `tracemalloc` 峰值内存 `peak_kb`。
- `fault-replay`：回放失超飞点、哨兵污染、大偏移抵消、跨代混算与重复批次/迟到分片撤回故障场景，输出逐项校验结果。
- `serve --host H --port P --db PATH`：启动基于 `ThreadingHTTPServer` 的多线程诊断 HTTP 服务。

### 3.2 HTTP 端点契约
| 路由 | 方法 | 请求 / 响应说明 |
| --- | --- | --- |
| `/healthz` | `GET` | 返回 `{"status": "ok", "db_path": ..., "active_revision": ...}` |
| `/routes` | `GET` | 返回全部已注册路由及方法清单 |
| `/kaolin/pulp/align` | `POST` | 接收 `batch_key`、`process_gen`、`expected_revision`、`expected_active_gen`、`records` 与可选 `window`，执行对齐并提交检查点；`process_gen` 为首次出现的代次时即时提升为现行工艺，已知旧代仅记账。`expected_revision` 或 `expected_active_gen` 冲突返回 `409`，参数错误返回 `400` |
| `/kaolin/ledger` | `GET` | 返回当前检查点版本、工艺代次、岭回归权重、活跃批次数、工艺版本状态清单及最近回执 |
| `/kaolin/shards/retract` | `POST` | 接收 `batch_key` 与 `reason`，事务撤回指定罐次并重算检查点 |
| `/kaolin/rules` | `POST` | 接收并持久化更新物理限值或长尾保留阈值，后续对齐即时生效 |

## 4. 二期契约预留说明

`ScalingProfile`、`QuenchPolicy` 与 `CheckpointSnapshot` 均预留可扩展的元数据字典字段，便于二期平滑接入液氦热负荷指标、磁介质疲劳衰减系数与跨厂区统计摘要导出，无需破坏现有 JSON 与 SQLite 表结构。
