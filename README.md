> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 高岭土超导磁选机除铁白度提升微批梯度累积与数值对齐 (`kaolin_bright_al`)

面向高岭土低温超导高梯度磁选（HGMS）生产线的数值对齐与微批模型更新引擎。系统围绕多选矿罐矿浆励磁工况批次，完成时间窗裁剪、特征版本化缩放、多罐分片确定性归约、工艺代次锁定的加权岭回归微批梯度累积、超导失超异常隔离、SQLite WAL 检查点持久化与批后白度残差对账。

## 本机纯 Python 快速运行与验证

本项目仅使用 Python 3.11 标准库，无需安装任何第三方依赖，可在本机直接运行全量单元测试与命令行探测：

```bash
# 运行全量单元测试（纯标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本机已安装 pytest，也可直接执行
pytest -q

# 运行端到端工况演示、性能基准与故障回放
PYTHONPATH=src python3 -m kaolin_bright_al demo
PYTHONPATH=src python3 -m kaolin_bright_al bench --pulps 600 --batch-size 8
PYTHONPATH=src python3 -m kaolin_bright_al fault-replay

# 启动本地 HTTP 诊断服务（默认端口 8080）
PYTHONPATH=src python3 -m kaolin_bright_al serve --host 127.0.0.1 --port 8080 --db /tmp/kaolin_ledger.sqlite3
```

## 业务流程与模块结构

源码位于 `src/kaolin_bright_al/`，按单向依赖关系拆分为 7 个职责独立的领域子包：

1. `pulp_intake`：多选矿罐矿浆批次接入、左闭右开励磁周期时间窗裁剪、空罐/填充槽位掩码过滤及规范键微批切分。
2. `cryo_scale`：版本化特征缩放（背景场强、矿浆流速、固含浓度、分散剂 pH、原矿氧化铁含量）、缺失哨兵隔离、极端尺度防溢出映射与零方差保护。
3. `canister_fold`：基于规范排序与有理数精确累加 / 锚点平移二阶矩的多选矿罐分片确定性归约，确保单条、微批、合批、乱序与分片切分五种执行形态结果一致。
4. `coil_arbiter`：超导失超与白度仪飞点分片识别降权、物理上下界裁决，同时保留高含铁难选原矿长尾工况样本权重。
5. `whiteness_acc`：工艺代次锁定的加权岭回归微批梯度累积器，换版强制清零隔离历史梯度，支持溢出安全范数裁剪步进。
6. `clay_ledger`：基于 SQLite WAL 的磁选工艺版本表、按代次分链检查点、批次幂等去重回执、乐观锁快照、现行代次指针（新代即时上线、旧代迟到/撤回仅回算自身）及迟到罐次撤回回滚。
7. `iron_verify`：批前/批后白度残差对账、五态等价对拍验证器以及吞吐量、P95 延迟与 `tracemalloc` 峰值内存基准。

详细架构与数据契约参见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 诊断接口概览

启动 `serve` 命令后提供以下标准库 HTTP JSON 接口：

- `GET /healthz`：服务存活与账本连接健康状态
- `GET /routes`：列出当前可用路由及请求方法
- `POST /kaolin/pulp/align`：提交多罐矿浆批次，执行对齐、仲裁、梯度步进与检查点落盘
- `GET /kaolin/ledger`：查询当前工艺版本、活跃检查点、最新权重与批次计数
- `POST /kaolin/shards/retract`：撤回指定迟到或复检不合格的选矿罐分片并重算检查点
- `POST /kaolin/rules`：在线更新物理限值与长尾原矿保留策略参数

## 可选容器化部署

如需在隔离容器中运行 HTTP 服务，可使用根目录单容器配置（映射宿主端口 `18555` 至容器 `8080`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18555/healthz
```
