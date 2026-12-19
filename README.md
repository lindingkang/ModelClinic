# ModelClinic · 多智能体信贷风控模型自动刷新（ACRM 复现 + 可信闭环增强）

> **ModelClinic —— 会给风控模型看病的多智能体诊所。**
> 诊断漂移 → 开处方（adapt）→ 疗效达标才接受、不达标回滚停药 → patience 不过度治疗。

最大程度复现论文 **ACRM**（Automated Credit Risk Model Refreshing，Ant Group）的多智能体
信贷风控模型自动刷新系统，在 **Lending Club** 公开数据集上验证「风控模型在新的数据分布上
保持优势」。**唯一跳过 DPO**（无 GPU），其余严格按论文架构实现。
在复现之上做了两层工程增强：**v8 可信闭环**（OOT 时间切分 validation/test、接受/回滚、
patience 早停、信用分配+空转抑制、六专家收敛为 3 专家+Adapt）与 **v9 漂移适应补全**
（adapt_train 近期窗口/近期加权、credit 确定性动作建议器、消融静态基线档、收敛汇总工具）。

## 一句话架构
把「模型刷新」建模为带类型轨迹 `τ={(s,a,o)}`，由 **1 Orchestrator + 6 Specialist Agents** 协作，
经 **三流大脑（Rule 护栏 / Retrieval 检索 / Alignment 对齐）+ generate-then-validate** 逐步闭环，
最终 bounded automation（人工终审）。

## 快速开始
```bash
cd /root/riskcontrol_agent
# 1) 单测（135 项，全离线）
python3 -m pytest tests/ -q
# 2) 单次端到端刷新（真实 LLM 决策，约 2~4 分钟）
python3 -u -m experiments.run_refresh --scenario behavioral_0 --subset 50000 --tmax 4 --best-of-n 1
# 3) 四档消融（HPO / 静态基线 reweight/calibrate / Rules / Rules+Retrieval / Full）
python3 -u -m experiments.run_ablation --scenario mild_stable_0 --subset 50000 --tmax 3 --skip-static
# 4) 收敛实验一键报告（哨兵+轨迹+credit → markdown）
python3 -m experiments.report_converge --stdout
```

## 已实现（对照论文）
| 论文章节 | 实现 |
|---|---|
| 3.0 轨迹形式化 | `src/acrm/types.py`（State/Action/Outcome/Step/Trajectory/Plan）|
| 3.1 Structured Memory | `memory/`（类型化三元组落盘 + 余弦向量索引）|
| 3.2 专家层 | `agents/`（v8 收敛：**FeatureSelect / TrainStrategist / Adapt(cohort·reweight·calibrate·adapt_train) + Terminate**；旧六专家名保留兼容）|
| 3.3 Rule Stream | `knowledge/rules.py`（PSI/窗口/泄露列/最小样本 四硬约束）|
| 3.3 Retrieval Stream | `knowledge/retrieval.py`（s₀ 编码 → top-3 → few-shot）|
| 3.3 Alignment Stream | `knowledge/alignment.py`（**no-DPO surrogate**：R(τ)=αRperf−βCstab−γCgap + best-of-N）|
| 3.3 Stream Fusion | `knowledge/fusion.py`（generate-then-validate，违规 re-prompt）|
| Algorithm 1 | `orchestrator.py`（四阶段 + 双终止 + 转人工；v8：validation 决策/接受回滚/patience/credit 抑制）|
| v8/v9 增强 | `orchestrator.py` + `data/adapt_train.py` + `models/calibration.py` + `data/reweight.py`（可信闭环 + 漂移适应原语）|
| 指标 | `metrics/`（KS/PSI/Gap/AUC/IV，纯函数）|
| 实验 | `experiments/`（漂移分析 / 刷新 / 消融 / 报告）|

## 关键决策（详见 `docs/02_决策记录.md`，ADR-1~9）
- **数据集**：Lending Club `wordsforthewise/lending-club`（天然时序漂移 2007–2018）；Home Credit 为备选。
- **DPO**：无卡 → 复合偏好评分 + best-of-N（模拟滚动评估）替代，全程标注 `no-DPO surrogate`。
- **嵌入**：网关 embeddings 余额不足 → 确定性结构化向量 `StructuredEmbedder`（`no-embedding-API surrogate`）。
- **消融基线**：无真人专家 → 相对锚点 = HPO-Only（确定性网格）。
- **特征级(0.20)/模型级(0.10) PSI 阈值分离**（ADR-9）；观察窗口 1460 天适配贷款数据（ADR-7）。

## 实验结果（诚实记录）
- 3 个场景（`structural_0` Δ=0.186 / `behavioral_0` Δ=0.088 / `mild_stable_0` Δ=0.071）：
  - 2 个自主 CONVERGED（1 轮 `high_regularization` 压低 Gap），1 个（结构性最大漂移）转人工 ——
    复现论文「78% 自主 / 22% 人工」的格局。
- Lending Club 稳态漂移为**温和量级**，模型级 PSI 天然≈0，达不到论文银行交易数据的幅度；
  故复现的是**架构与方向性**，而非 Table 3 的精确数值（详见 `docs/05_消融报告.md`）。

## 文档导航
- `docs/00_上下文与技术决策.md` — 项目目标/架构/指标/技术栈
- `docs/01_数据探查笔记.md` — 数据 schema / 目标映射 / 泄露列
- `docs/02_决策记录.md` — 9 条 ADR（关键决策）
- `docs/PRD.md` / `docs/TRD.md` — 需求 / 技术设计
- `docs/03_漂移分析.md` — 漂移实测与事件策展
- `docs/05_消融报告.md` — 四档消融结果
- `docs/开发说明.md` — 如何运行 / 实现取舍 / 已知限制
- `docs/测试报告.md` + `docs/缺陷清单.md` — 测试与缺陷（子 agent#3 产出）
- `docs/PRD_v8.md` / `docs/TRD_v8.md` / `docs/PRD_v9.md` / `docs/TRD_v9.md` — v8/v9 需求与设计
- `docs/收敛实验报告.md` — v8 闭环真实收敛实验（一键再生成：`python3 -m experiments.report_converge`）
- 论文全文抽取：`/tmp/opencode/acrm_text.txt`