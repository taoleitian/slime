#!/usr/bin/env bash
# =============================================================================
# deploy_browsecomp_retrieval_pod.sh
#
# 在 Pod 上用 `retriever` conda 环境部署 BrowseComp-Plus 专用检索服务。
# 使用 OpenResearcher 的 deploy_search_service.py（dense 后端）。
#
# 在 Pod 上直接运行：
#   bash deploy_browsecomp_retrieval_pod.sh
#
# 可覆盖的环境变量：
#   PORT                检索服务端口 (默认 18000)
#   RETRIEVAL_GPU       用于检索模型的 CUDA 设备号 (默认 0)
#   OPENRESEARCHER_DIR  OpenResearcher 代码根目录 (默认 /root/OpenResearcher)
#   TEVATRON_DATA_DIR   Tevatron 数据目录 (默认 $OPENRESEARCHER_DIR/Tevatron)
#   CORPUS_SUBDIR       corpus 子目录名 (默认 browsecomp-plus-corpus)
#   INDEX_SUBDIR        index 子目录名 (默认 browsecomp-plus-indexes)
#   DENSE_MODEL_NAME    embedding 模型名 (默认 Qwen/Qwen3-Embedding-8B)
#   CONDA_ENV           conda 环境名 (默认 retriever)
#
# 服务启动后，用下面的命令跑 browsecomp 评测（在 slime 机器上）：
#   RETRIEVAL_URL=http://<POD_IP>:<PORT>/ \
#   MODEL=/path/to/ckpt \
#   bash data/synthetic/run_browsecomp_search_agent.sh
# =============================================================================

set -euo pipefail

# ── conda 初始化 ──────────────────────────────────────────────────────────────
_init_conda() {
    local candidates=(
        "/data/users/leitian/miniconda3/etc/profile.d/conda.sh"
        "/opt/conda/etc/profile.d/conda.sh"
        "/root/miniconda3/etc/profile.d/conda.sh"
        "/root/anaconda3/etc/profile.d/conda.sh"
        "/usr/local/conda/etc/profile.d/conda.sh"
    )
    if command -v conda &>/dev/null; then
        local prefix
        prefix="$(conda info --base 2>/dev/null)"
        if [ -f "${prefix}/etc/profile.d/conda.sh" ]; then
            # shellcheck disable=SC1090
            source "${prefix}/etc/profile.d/conda.sh"
            return 0
        fi
    fi
    for f in "${candidates[@]}"; do
        if [ -f "$f" ]; then
            # shellcheck disable=SC1090
            source "$f"
            return 0
        fi
    done
    echo "[ERROR] 找不到 conda.sh，请确认 conda 已安装"
    exit 1
}

# ── 路径配置 ─────────────────────────────────────────────────────────────────
PORT="${PORT:-18000}"
RETRIEVAL_GPU="${RETRIEVAL_GPU:-0}"
CONDA_ENV="${CONDA_ENV:-retriever}"

OPENRESEARCHER_DIR="${OPENRESEARCHER_DIR:-/root/OpenResearcher}"
TEVATRON_DATA_DIR="${TEVATRON_DATA_DIR:-${OPENRESEARCHER_DIR}/Tevatron}"
CORPUS_SUBDIR="${CORPUS_SUBDIR:-browsecomp-plus-corpus/data}"
INDEX_SUBDIR="${INDEX_SUBDIR:-browsecomp-plus-indexes/qwen3-embedding-8b}"
DENSE_MODEL_NAME="${DENSE_MODEL_NAME:-Qwen/Qwen3-Embedding-8B}"

CORPUS_PARQUET_PATH="${CORPUS_PARQUET_PATH:-${TEVATRON_DATA_DIR}/${CORPUS_SUBDIR}/*.parquet}"
DENSE_INDEX_PATH="${DENSE_INDEX_PATH:-${TEVATRON_DATA_DIR}/${INDEX_SUBDIR}/*.pkl}"
LUCENE_EXTRA_DIR="${LUCENE_EXTRA_DIR:-${OPENRESEARCHER_DIR}/tevatron}"

echo "================================================"
echo " BrowseComp Retrieval Service (OpenResearcher)"
echo "================================================"
echo "  Port:             ${PORT}"
echo "  GPU:              ${RETRIEVAL_GPU}"
echo "  conda env:        ${CONDA_ENV}"
echo "  OpenResearcher:   ${OPENRESEARCHER_DIR}"
echo "  Corpus:           ${CORPUS_PARQUET_PATH}"
echo "  Index:            ${DENSE_INDEX_PATH}"
echo "  Embedding model:  ${DENSE_MODEL_NAME}"
echo ""

# ── 路径检查 ─────────────────────────────────────────────────────────────────
if [ ! -d "$OPENRESEARCHER_DIR" ]; then
    echo "[ERROR] OpenResearcher 目录不存在: ${OPENRESEARCHER_DIR}"
    exit 1
fi

CORPUS_FILES=$(ls ${CORPUS_PARQUET_PATH} 2>/dev/null | wc -l) || CORPUS_FILES=0
if [ "$CORPUS_FILES" -eq 0 ]; then
    echo "[ERROR] Corpus parquet 未找到: ${CORPUS_PARQUET_PATH}"
    exit 1
fi
echo "[OK] Corpus: ${CORPUS_FILES} parquet 文件"

INDEX_FILES=$(ls ${DENSE_INDEX_PATH} 2>/dev/null | wc -l) || INDEX_FILES=0
if [ "$INDEX_FILES" -eq 0 ]; then
    echo "[ERROR] Dense index 未找到: ${DENSE_INDEX_PATH}"
    exit 1
fi
echo "[OK] Index: ${INDEX_FILES} pkl 文件"

if [ ! -d "$LUCENE_EXTRA_DIR" ]; then
    echo "[ERROR] Lucene JARs 目录不存在: ${LUCENE_EXTRA_DIR}"
    exit 1
fi
LUCENE_JAR_COUNT=$(ls "${LUCENE_EXTRA_DIR}"/lucene-*.jar 2>/dev/null | wc -l) || LUCENE_JAR_COUNT=0
if [ "$LUCENE_JAR_COUNT" -eq 0 ]; then
    echo "[ERROR] 未在 ${LUCENE_EXTRA_DIR} 找到 lucene-*.jar"
    exit 1
fi
echo "[OK] Lucene JARs: ${LUCENE_JAR_COUNT} 个"

# ── 激活 conda 环境 ───────────────────────────────────────────────────────────
_init_conda
conda activate "$CONDA_ENV"
echo "[OK] conda 环境 '${CONDA_ENV}' 已激活: $(which python)"

if ! python -c "import uvicorn, fastapi" 2>/dev/null; then
    echo "[ERROR] conda 环境 '${CONDA_ENV}' 缺少 uvicorn 或 fastapi"
    exit 1
fi

echo ""
echo "[INFO] 启动检索服务（Ctrl+C 停止）..."
echo "       RETRIEVAL_URL=http://<POD_IP>:${PORT}/"
echo ""

# ── 前台启动服务 ──────────────────────────────────────────────────────────────
cd "${OPENRESEARCHER_DIR}"
export CUDA_VISIBLE_DEVICES="${RETRIEVAL_GPU}"
export CORPUS_PARQUET_PATH DENSE_INDEX_PATH DENSE_MODEL_NAME LUCENE_EXTRA_DIR
export SEARCHER_TYPE="dense"

exec uvicorn scripts.deploy_search_service:app --host 0.0.0.0 --port "${PORT}"
