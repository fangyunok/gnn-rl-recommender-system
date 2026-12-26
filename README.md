# MovieLens 电影推荐 · LightGCN 召回与策略重排

[![CI](https://github.com/fangyunok/gnn-rl-recommender-system/actions/workflows/ci.yml/badge.svg)](https://github.com/fangyunok/gnn-rl-recommender-system/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**给同一批候选电影重新排序，能让推荐列表更多样，同时保留下一部电影的命中率吗？**

在 MovieLens-1M 的 6,040 名用户上，LightGCN 先召回 100 部候选电影，策略网络再挑出前 10 部。三个随机种子的平均 Diversity@10 从 **0.5496 升到 0.6034**，Recall@10 从 0.0461 变为 0.0462。重排最明显的收益是列表里不同类型的电影搭配得更多。

[三种子结果 JSON](results/experiment_005_multiseed.json) · [实验报告](docs/EXPERIMENT_005_MULTISEED.md) · [策略网络](src/gnn_rl_recommender/reranker.py) · [API 源码](src/gnn_rl_recommender/app.py)

## 先试一次推荐

仓库自带 [MovieLens 推理包](artifacts/serving_bundle.pt)，包含预计算向量、策略参数、ID 映射和训练期交互记录。体验接口无需重新训练或下载原始评分文件。

```bash
git clone https://github.com/fangyunok/gnn-rl-recommender-system.git
cd gnn-rl-recommender-system
docker compose up --build -d
curl http://127.0.0.1:8000/health
curl "http://127.0.0.1:8000/v1/recommendations/3?limit=5"
```

服务就绪后，检查 [健康状态](http://127.0.0.1:8000/health) 的 `dataset` 为 `movielens-1m`、`artifact_loaded` 为 `true`。在 [API 文档](http://127.0.0.1:8000/docs) 中更换用户 ID 或返回数量（1–50）。

[用户 3 的推荐接口](http://127.0.0.1:8000/v1/recommendations/3?limit=5)会返回 5 条记录。`item_id` 使用 MovieLens 原始电影 ID，`category` 是编码后的首个类型，`score` 是相关性与策略分数的加权和。这个分数用于同一请求内排序，不能直接当作点击概率。未知用户会返回 HTTP 404。

## 分开看召回和重排

三次独立训练使用随机种子 `7`、`42`、`2026`。下表报告均值 ± 样本标准差，策略分数权重为 0.2。

| 方法 | Recall@10 | NDCG@10 | Coverage@10 | Diversity@10 |
|---|---:|---:|---:|---:|
| 热门推荐 | 0.035099 ± 0 | 0.017322 ± 0 | 0.053157 ± 0 | 0.590430 ± 0 |
| LightGCN + 困难负采样 | 0.046082 ± 0.001755 | 0.023175 ± 0.001053 | **0.337291** ± 0.015226 | 0.549648 ± 0.010757 |
| 同一召回 + 策略重排 | 0.046247 ± 0.002413 | 0.023318 ± 0.001141 | 0.336391 ± 0.016019 | **0.603379** ± 0.014963 |

- **召回**带来大部分命中率增益。相对热门推荐，最终方案的平均 Recall@10 高约 31.8%，NDCG@10 高约 34.6%。
- **重排**相对同一 LightGCN 召回的平均 Diversity@10 高约 9.8%，目录覆盖率略降。Recall@10 的均值差只有 0.000165，小于两组各自的种子间标准差。三次运行不足以据此断言重排提升了命中率。

[数据切分](src/gnn_rl_recommender/movielens.py)把每次评分视为一次交互，不区分打分高低。按用户时间顺序，最后一次交互作为测试目标，倒数第二次用于策略奖励，更早的记录用于建图。每名用户只有一个测试目标，所以 Recall@10 等于该目标进入前十的用户比例。

[指标实现](src/gnn_rl_recommender/metrics.py)用 NDCG 衡量命中位置，用 Coverage 衡量所有推荐覆盖的电影占比。Diversity 统计每张列表中首个类型不同的电影对占比，10 部电影共有 45 对。这个指标忽略了电影的其他类型标签，离线结果也无法直接推断用户满意度。

## 从训练到服务

1. [图召回](src/gnn_rl_recommender/lightgcn.py)在用户与电影的二部图上做两层传播，用 BPR 损失训练 32 维向量。[困难负采样](src/gnn_rl_recommender/sampling.py)按流行度的 0.75 次幂抽样，在候选池中挑选当前模型打分高的未交互电影。
2. [策略训练与权重扫描](scripts/experiment_movielens.py)排除训练期看过的电影，在前 100 个候选中用 REINFORCE 学习排序。奖励由验证目标命中和类目新颖性组成，后者权重为 0.15。同类电影越多，新颖性越低。
3. [MovieLens 推理](src/gnn_rl_recommender/movielens_service.py)分别标准化相关性与策略分数，按 `相关性 + 0.2 × 策略分数` 排序。服务优先读取 `serving_bundle.pt`，否则从 checkpoint 和原始数据构建向量。详见[架构说明](docs/ARCHITECTURE.md)。

## 本地开发与复现实验

在仓库根目录使用 Python 3.10+。下面的示例使用 PowerShell。若已经启动 Docker 服务，先运行 `docker compose down` 释放端口。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m pytest -q
$env:DATASET = "movielens"
python -m uvicorn gnn_rl_recommender.app:app --host 127.0.0.1 --port 8000
```

直接运行 Python 服务时，未设置 `DATASET` 会使用合成数据。[Docker Compose](docker-compose.yml) 默认选择 MovieLens。若只想验证合成数据的训练流程，可单独运行 `python scripts/train.py --epochs 5`。

### 复跑三个随机种子

从 GroupLens 下载 MovieLens-1M 后，按[实验 005](docs/EXPERIMENT_005_MULTISEED.md)设置训练轮数、负采样和评测用户数。每轮策略训练人数沿用[实验 004 的配置](results/experiment_004_hard_negative.json)。默认脚本只评测 1,000 名用户并使用均匀负采样，以下命令显式覆盖这些选项。

```powershell
python scripts/download_movielens.py
foreach ($seed in 7, 42, 2026) {
    python scripts/experiment_movielens.py `
        --seed $seed --gnn-epochs 20 --samples-per-epoch 100000 `
        --negative-sampling hard --hard-pool 5 --rl-epochs 3 --rl-users 2000 `
        --eval-users 6040 --candidate-k 100 --top-k 10 --policy-weights 0.2 `
        --output-dir "artifacts/seed-$seed"
    if ($LASTEXITCODE -ne 0) { throw "Training failed for seed $seed" }
}
python scripts/aggregate_multiseed.py `
    artifacts/seed-7/movielens_metrics.json `
    artifacts/seed-42/movielens_metrics.json `
    artifacts/seed-2026/movielens_metrics.json `
    --policy-weight 0.2 --output artifacts/multiseed.json
```

各次运行分别保存 `movielens_metrics.json` 和 `movielens_model.pt`。将 `artifacts/multiseed.json` 与[仓库汇总](results/experiment_005_multiseed.json)对照。汇总文件保留了原实验的本地路径，仓库未包含所有逐种子模型和明细。若想用新模型提供服务，请将 `MODEL_DIR` 指向对应种子目录，或使用[导出脚本](scripts/export_serving_bundle.py)在该目录生成推理包。

## 实验与部署索引

| 实验 | 对照设计 | 报告与数据 |
|---|---|---|
| 001 | LightGCN 召回与策略权重扫描 | [报告](docs/EXPERIMENT_001_MOVIELENS.md) · [结果](results/experiment_001_movielens.json) |
| 002 | 增量训练与热门推荐 | [报告](docs/EXPERIMENT_002_EXTENDED_TRAINING.md) · [结果](results/experiment_002_extended_training.json) |
| 003 | 同等训练轮数下对比 BPR-MF 与两层 LightGCN，后者的 Recall@10 高约 64% | [报告](docs/EXPERIMENT_003_BPR_MF_ABLATION.md) · [结果](results/experiment_003_bpr_mf_ablation.json) |
| 004 | 困难负采样与策略重排 | [报告](docs/EXPERIMENT_004_HARD_NEGATIVE.md) · [结果](results/experiment_004_hard_negative.json) |
| 005 | 三个随机种子的均值与波动 | [报告](docs/EXPERIMENT_005_MULTISEED.md) · [结果](results/experiment_005_multiseed.json) |

[部署手册](docs/DEPLOYMENT.md)涵盖本地、Docker 与云服务器。 [GitHub Actions](.github/workflows/ci.yml) 运行 Ruff、pytest 和 MovieLens 容器健康检查。推送到主分支时，工作流还会发布 CPU 推理镜像 `ghcr.io/fangyunok/gnn-rl-recommender-system:latest`。

## 后续方向

- 用多标签 Jaccard 距离改进多样性评估，探索困难负样本池、流行度指数和策略权重的组合。
- 对照 ANN 检索和精确召回的延迟与命中率，为权重切换增加双缓冲。
- 用线上 A/B 实验和漂移监控检验离线奖励与实际反馈的一致性。

## License

[MIT](LICENSE)
