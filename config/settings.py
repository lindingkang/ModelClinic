"""全局配置：API 密钥、模型、路径、超参。

- 密钥从环境变量读（/root/.env 或本项目 .env，用 python-dotenv 加载）。
- 数据路径、模型默认值等也集中在这里，后续 RSI / GRUARD 阈值逐步加入。
"""
import os
from pathlib import Path

from dotenv import load_dotenv

# 项目根目录 = 本项目 config/ 的上一级
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 先加载项目内 .env（若存在），再加载 /root/.env（后者不覆盖已有值）
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv("/root/.env", override=False)


# ---------- 大模型 API ----------
LLM_BASE_URL = os.getenv("LLM_API_BASE_URL", "https://api.scnet.cn/api/llm/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_API_MODEL", "GLM-5.3-Flash")

# 备用模型：DeepSeek-V4.1-Flash-1017-Event（默认**不启用**，确保始终用 GLM；
# 如确需额度兜底，显式设置 LLM_ALLOW_FALLBACK=1）。
LLM_DS_BASE_URL = os.getenv("LLM_DS_BASE_URL", LLM_BASE_URL)
LLM_DS_API_KEY = os.getenv("LLM_DS_API_KEY", "")
LLM_DS_MODEL = os.getenv("LLM_DS_MODEL", "DeepSeek-V4.1-Flash-1017-Event")
LLM_ALLOW_FALLBACK = os.getenv("LLM_ALLOW_FALLBACK", "0") not in (
    "", "0", "false", "False")

# 推理模型（GLM-5.3-Flash 会先吐 reasoning_content），必须给足 token 预算
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "8192"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
# HR-5：best-of-N 开启时的候选采样温度（>0 才可能产生不同候选）。
LLM_CANDIDATE_TEMPERATURE = float(os.getenv("LLM_CANDIDATE_TEMPERATURE", "0.8"))
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "300"))


# ---------- 数据 ----------
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# Home Credit 原始文件（下载后落到这里）
HOME_CREDIT_FILES = {
    "application_train": "application_train.csv",
    "application_test": "application_test.csv",
}

# 评估子集规模（LLM 逐条决策只跑这个量级，控制 token 成本）
EVAL_SUBSET_SIZE = 2000


# ---------- 模型默认行为 ----------
SEED = 42


# ==========================================================================
# 以下为 ACRM 复现项目追加配置（对应 TRD §5 配置项表）
# ==========================================================================

# ---------- 路径 ----------
LOGS_DIR = PROJECT_ROOT / "logs"
RAW_DATA_FILE = RAW_DIR / "accepted_2007_to_2018Q4.csv.gz"
MEMORY_INDEX_PATH = LOGS_DIR / "memory_index.npz"


# ---------- LLM 追加 ----------
LLM_RETRY = int(os.getenv("LLM_RETRY", "3"))          # 重试次数
EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen3-Embedding-8B")  # ADR-6：默认不用

# ---------- 检索流（Retrieval，FR-9）----------
RETRIEVAL_TOP_K = int(os.getenv("RETRIEVAL_TOP_K", "3"))
RETRIEVAL_SIM_FLOOR = float(os.getenv("RETRIEVAL_SIM_FLOOR", "0.60"))  # 弱匹配阈值
# HR-6：多视图 + 晚期融合。视图权重（全局 / 特征 / 客群），特征名 hashing 维度。
RETRIEVAL_VIEW_WEIGHTS = tuple(float(x) for x in
                               os.getenv("RETRIEVAL_VIEW_WEIGHTS", "0.4,0.4,0.2").split(","))
RETRIEVAL_HASH_DIM = int(os.getenv("RETRIEVAL_HASH_DIM", "256"))
# HR-4：run 前从历史轨迹暖机检索记忆（修复冷启动空索引）。
RETRIEVAL_WARMUP = os.getenv("RETRIEVAL_WARMUP", "1") not in ("0", "false", "False", "")

# ---------- 对齐流（Alignment，no-DPO surrogate，FR-10/FR-11，ADR-5）----------
BEST_OF_N = int(os.getenv("BEST_OF_N", "3"))          # best-of-N 候选数
ALIGN_WEIGHTS = (1.0, 2.0, 1.5)                       # (α, β, γ)：稳定性>泛化>原始性能

# ---------- Stream Fusion（FR-12）----------
REPROMPT_MAX = int(os.getenv("REPROMPT_MAX", "2"))    # re-prompt 上限

# ---------- Rule Stream / 场景（FR-7 / TRD §3.2 ScenarioConfig）----------
KS_DECAY_DELTA = float(os.getenv("KS_DECAY_DELTA", "0.03"))   # 刷新触发阈值（ADR-1）
TMAX = int(os.getenv("TMAX", "10"))                   # 主循环最大轮数
PSI_THRESHOLD = float(os.getenv("PSI_THRESHOLD", "0.10"))     # 模型级(部署)PSI 硬阈值
# ADR-9：特征级 PSI 阈值与模型级分离。按业界常用 PSI 分档：
#   <0.10 稳定；0.10~0.25 中等（保留观察）；>=0.25 不稳定（剔除）。
# Lending Club 的 int_rate 随宏观漂移约 0.16，属中等，不应误删。
FEATURE_PSI_THRESHOLD = float(os.getenv("FEATURE_PSI_THRESHOLD", "0.25"))
# ADR-7：Lending Club 贷款数据的「观察窗口」= 训练集覆盖的放款时间跨度（天）。
# 论文的 90 天上限针对高频交易日数据；LC 贷款天然切 1~4 年，故放宽到 1460 天。
# PSI<0.10 仍为最核心硬约束。MAX_OBS_WINDOW_DAYS 仅作「窗口上限」判定，可被 per-scenario 覆盖。
MAX_OBS_WINDOW_DAYS = int(os.getenv("MAX_OBS_WINDOW_DAYS", "1460"))  # 观察窗口上限（ADR-7）
MIN_SAMPLE_PER_SEGMENT = int(os.getenv("MIN_SAMPLE_PER_SEGMENT", "200"))  # 最小分段样本
# IV 仅作「排序/报告」用途，不再作为硬过滤（否则会把 183 维砍到 ~30，令 FeatureSelect 失效）。
# 置 0 表示「不因 IV 剔除」；如需极弱特征兜底，可设 0.005（IV 可忽略级）。
IV_WEAK_THRESHOLD = float(os.getenv("IV_WEAK_THRESHOLD", "0.0"))
# BUG-3：目标恢复门限（target_ks_recovery_min）支持 env/config 配置。
TARGET_KS_RECOVERY_MIN = float(os.getenv("TARGET_KS_RECOVERY_MIN", "0.0"))

# HR-7：preliminary（数据/特征步后的便宜重评估）限制树数量，权威指标由正式训练给出。
PRELIM_ESTIMATORS = int(os.getenv("PRELIM_ESTIMATORS", "80"))

# 实验控制：目标未达成时，是否禁止 LLM 提前 Terminate（改为再提示继续），
# 以便用较大 tmax 观察闭环能否逐步逼近严格收敛。默认关闭（保持论文语义：允许转人工）。
CONTINUE_ON_UNMET_TERMINATE = os.getenv("CONTINUE_ON_UNMET_TERMINATE", "0") not in (
    "", "0", "false", "False")

# FeatureSelect 自决提名时的最小特征数（防止 LLM 输出不可解析时回退成极少特征致欠拟合）。
FEATURE_SELECT_MIN = int(os.getenv("FEATURE_SELECT_MIN", "12"))
# FeatureSelect 的确定性兜底上限：LLM 不可用且当前特征过多时，按 |SHAP| 保留至多该数量。
FEATURE_SELECT_MAX = int(os.getenv("FEATURE_SELECT_MAX", "60"))

# per-scenario 覆盖（FR-7 / 论文 Appendix D 可配置护栏）
SCENARIO_PROFILES: dict = {}

# 固化的事件切分集（ADR-1，由 experiments/drift_analysis.py 写回）
DRIFT_EVENTS: list = []

# 特征扩张目标列数范围（FR-19，仅为目标，不足时如实报告）
N_FEATURES_TARGET_RANGE = (200, 400)


# ==========================================================================
# v8：时间外验证 + 最小闭环控制器 + 专家收敛（TRD_v8 §10）
# 全部有默认值；不改生产 /root/.env，仅环境变量/CLI 覆盖。
# ==========================================================================
def _env_flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default) not in ("", "0", "false", "False")


def _env_opt_float(name: str, default: str = "") -> float | None:
    v = os.getenv(name, default)
    if v in ("", "none", "None", "null"):
        return None
    try:
        return float(v)
    except ValueError:
        return None


V8_ENABLED = _env_flag("V8_ENABLED", "1")                 # 0 = 回退 v7 行为
OOT_VAL_FRAC = float(os.getenv("OOT_VAL_FRAC", "0.5"))    # OOT 前段 validation 比例
OOT_MIN_SPLIT = int(os.getenv("OOT_MIN_SPLIT", "200"))    # 每段最小样本
ACCEPT_DELTA = float(os.getenv("ACCEPT_DELTA", "0.002"))  # 接受阈值
PATIENCE = int(os.getenv("PATIENCE", "5"))                # 连续无新 best 早停轮数
STALL_PATIENCE = int(os.getenv("STALL_PATIENCE", "2"))    # 同一动作连续空转阈值
CREDIT_LOG_LIMIT = int(os.getenv("CREDIT_LOG_LIMIT", "200"))
CREDIT_PROMPT_LIMIT = int(os.getenv("CREDIT_PROMPT_LIMIT", "8"))
CREDIT_NEG_WINDOW = int(os.getenv("CREDIT_NEG_WINDOW", "5"))
CREDIT_NEG_THRESHOLD = int(os.getenv("CREDIT_NEG_THRESHOLD", "2"))
LEGACY_ACTIONS = _env_flag("LEGACY_ACTIONS", "0")
FEATURE_PREFILTER = _env_flag("FEATURE_PREFILTER", "1")
REWEIGHT_MODE = os.getenv("REWEIGHT_MODE", "none")        # none|time_decay|density_ratio
REWEIGHT_HALF_LIFE_DAYS = int(os.getenv("REWEIGHT_HALF_LIFE_DAYS", "180"))
REWEIGHT_CLIP = float(os.getenv("REWEIGHT_CLIP", "10.0"))
CALIBRATE_MODE = os.getenv("CALIBRATE_MODE", "none")      # none|prior|isotonic|platt
CALIBRATE_TARGET_PREVALENCE = _env_opt_float("CALIBRATE_TARGET_PREVALENCE")
ADAPT_TRAIN_ENABLED = _env_flag("ADAPT_TRAIN_ENABLED", "0")
TEST_EVAL_ONCE = _env_flag("TEST_EVAL_ONCE", "1")
CALIBRATION_MIN_SAMPLES = int(os.getenv("CALIBRATION_MIN_SAMPLES", "200"))

# ==========================================================================
# v9：adapt_train 完整实现 + credit 建议器 + 静态基线（TRD_v9 §8）
# 双门控：v9 行为生效 = V8_ENABLED=1 且 V9_ENABLED=1；ADAPT_TRAIN 另需单点开关。
# ==========================================================================
V9_ENABLED = _env_flag("V9_ENABLED", "1")                 # 0 = 全部 v9 行为关闭
ADAPT_TRAIN_MODE = os.getenv("ADAPT_TRAIN_MODE", "window")  # window|weight
ADAPT_TRAIN_WINDOW_DAYS = int(os.getenv("ADAPT_TRAIN_WINDOW_DAYS", "365"))
_AT_FRAC = _env_opt_float("ADAPT_TRAIN_WINDOW_FRAC")
ADAPT_TRAIN_WINDOW_FRAC = _AT_FRAC                        # None|0<f<=1；days 优先
ADAPT_TRAIN_MIN_SAMPLES = int(os.getenv("ADAPT_TRAIN_MIN_SAMPLES", "500"))
ADAPT_TRAIN_HALF_LIFE_DAYS = int(os.getenv("ADAPT_TRAIN_HALF_LIFE_DAYS", "90"))
CREDIT_ADVICE_ENABLED = _env_flag("CREDIT_ADVICE_ENABLED", "1")
CREDIT_ADVICE_WINDOW = int(os.getenv("CREDIT_ADVICE_WINDOW", "20"))
CREDIT_ADVICE_MIN_COUNT = int(os.getenv("CREDIT_ADVICE_MIN_COUNT", "2"))


def assert_configured() -> None:
    """启动时校验 API 密钥已配置，避免跑到一半才发现没 key。"""
    if not LLM_API_KEY:
        raise RuntimeError(
            "LLM_API_KEY 未配置：请在 /root/.env 或项目 .env 中设置 LLM_API_KEY"
        )