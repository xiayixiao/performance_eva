#!/usr/bin/env bash
# 6P + 2D：独立配置入口，P 默认 DP3 × TP2，D 默认 DP1 × TP2。
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PROFILE_MODE=pd

# ==================== GPU / TP（张量并行） ====================
export P_GPUS="${P_GPUS:-0,1,2,3,4,5}"
export D_GPUS="${D_GPUS:-6,7}"
export P_TP="${P_TP:-2}"
export D_TP="${D_TP:-2}"
# ==================== DP（数据并行） ====================
export P_DP="${P_DP:-3}"
export D_DP="${D_DP:-1}" # 每端 TP * DP 必须等于该端 GPU 数量
# ==================== EP（专家并行，P / D 可独立设置） ====================
export ENABLE_EP="${ENABLE_EP:-1}" # 兼容旧的统一开关；下面的端侧值优先
export P_ENABLE_EP="${P_ENABLE_EP:-$ENABLE_EP}"
export D_ENABLE_EP="${D_ENABLE_EP:-$ENABLE_EP}"
# 在设备与并行参数确定后生成名称；仍可通过 EXPERIMENT_NAME 手动覆盖。
p_gpu_ids="${P_GPUS//[[:space:]]/}"
d_gpu_ids="${D_GPUS//[[:space:]]/}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-pd_6p2d_p_dp${P_DP}_tp${P_TP}_gpus${p_gpu_ids//,/-}_d_dp${D_DP}_tp${D_TP}_gpus${d_gpu_ids//,/-}_p_ep${P_ENABLE_EP}_d_ep${D_ENABLE_EP}}"

# ==================== 调度 / 显存 ====================
# 两张 D 卡各自加载约 84 GiB 权重。缩小共用的上下文和批次预算，为 KV 和 DFlash 留出显存。
export MAX_MODEL_LEN="${MAX_MODEL_LEN:-65536}"
export MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-1024}" MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
export GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.96}"
export P_PORT="${P_PORT:-19210}" D_PORT="${D_PORT:-19220}" PROXY_PORT="${PROXY_PORT:-19200}"
export P_DP_RPC_PORT="${P_DP_RPC_PORT:-31350}" P_MASTER_PORT="${P_MASTER_PORT:-31301}"
export D_DP_RPC_PORT="${D_DP_RPC_PORT:-31450}" D_MASTER_PORT="${D_MASTER_PORT:-31401}"

# ==================== KV 传输：NixlConnector / MooncakeConnector ====================
export KV_CONNECTOR="${KV_CONNECTOR:-MooncakeConnector}"
export P_MOONCAKE_BOOTSTRAP_PORT="${P_MOONCAKE_BOOTSTRAP_PORT:-6600}"
export P_NIXL_PORT="${P_NIXL_PORT:-6300}" D_NIXL_PORT="${D_NIXL_PORT:-6400}"
# D 的 side-channel 占用 D_NIXL_PORT + dp_rank；P/D 使用同一 KV layout / dtype。
# KV_CACHE_LAYOUT、KV_BLOCK_SIZE 默认由 vLLM 决定，可通过环境变量覆盖。
if [[ "$KV_CONNECTOR" == MooncakeConnector && ! -v KV_EXTRA_CONFIG ]]; then
  KV_EXTRA_CONFIG='{"mooncake_protocol":"rdma","device_name":"mlx5_1"}'
fi
export KV_EXTRA_CONFIG="${KV_EXTRA_CONFIG-}"
# 本机 mlx5_1 的 RoCE v2 使用 GID 3，GPU 内存注册使用严格 PCIe 顺序。
export MC_GID_INDEX="${MC_GID_INDEX:-3}"
export MC_IB_PCI_RELAXED_ORDERING="${MC_IB_PCI_RELAXED_ORDERING:-0}"
export UCX_TLS="${UCX_TLS:-all}" UCX_NET_DEVICES="${UCX_NET_DEVICES:-all}"

# ==================== Prefix caching（1 开启 / 0 关闭） ====================
export ENABLE_PREFIX_CACHING="${ENABLE_PREFIX_CACHING:-1}" # PD 模式同时作用于 P / D
export ENABLE_RESET_PREFIX_CACHE="${ENABLE_RESET_PREFIX_CACHE:-1}" # 开启 P/D 的缓存重置接口

# ==================== Mooncake Store（仅 P 端接入，保留原 P/D 传输） ====================
export ENABLE_MOONCAKE_STORE="${ENABLE_MOONCAKE_STORE:-1}"
export MOONCAKE_STORE_MASTER_PORT="${MOONCAKE_STORE_MASTER_PORT:-50052}"
# embedded 模式：以下容量按每个 P worker 计算，D 不贡献 Store 内存。
export MOONCAKE_STORE_SEGMENT_SIZE="${MOONCAKE_STORE_SEGMENT_SIZE:-4GB}"
export MOONCAKE_STORE_LOCAL_BUFFER_SIZE="${MOONCAKE_STORE_LOCAL_BUFFER_SIZE:-1GB}"
export MOONCAKE_STORE_PROTOCOL="${MOONCAKE_STORE_PROTOCOL:-rdma}"
export MOONCAKE_STORE_DEVICE_NAME="${MOONCAKE_STORE_DEVICE_NAME-mlx5_1}"
export MOONCAKE_STORE_CACHE_PREFIX="${MOONCAKE_STORE_CACHE_PREFIX:-performance-eva}"
export MOONCAKE_STORE_LOOKUP_ASYNC="${MOONCAKE_STORE_LOOKUP_ASYNC:-0}"
export MOONCAKE_STORE_STARTUP_TIMEOUT="${MOONCAKE_STORE_STARTUP_TIMEOUT:-60}"

# ==================== EP / Attention 后端 ====================
export MOE_BACKEND="${MOE_BACKEND:-}" ATTENTION_BACKEND="${ATTENTION_BACKEND:-}"
export ALL2ALL_BACKEND="${ALL2ALL_BACKEND:-allgather_reducescatter}"
# EXPERT_PLACEMENT_STRATEGY 默认由 vLLM 决定，可通过环境变量覆盖。
# ==================== EPLB（专家负载均衡，要求对应端 EP=1） ====================
export ENABLE_EPLB="${ENABLE_EPLB:-1}" # 兼容旧的统一开关；下面的端侧值优先
export P_ENABLE_EPLB="${P_ENABLE_EPLB:-$ENABLE_EPLB}"
export D_ENABLE_EPLB="${D_ENABLE_EPLB:-$ENABLE_EPLB}"
# 下列 EPLB 调优参数由本脚本管理，作用于本次部署中开启 EPLB 的端。
export EPLB_WINDOW_SIZE="${EPLB_WINDOW_SIZE:-1000}" EPLB_STEP_INTERVAL="${EPLB_STEP_INTERVAL:-3000}"
# MiMo 每层 256 个逻辑专家；增加 2 个副本后，258 可被 P 的 EP6 和 D 的 EP2 整除。
export EPLB_NUM_REDUNDANT_EXPERTS="${EPLB_NUM_REDUNDANT_EXPERTS:-2}"
export EPLB_USE_ASYNC="${EPLB_USE_ASYNC:-true}" EPLB_CONFIG="${EPLB_CONFIG:-}"

# ==================== 投机解码：none / mtp / dflash ====================
# 由本目录 code/speculative_config.py 解析；默认使用 dflash，可显式选择 none / mtp。
export SPECULATIVE_METHOD="${SPECULATIVE_METHOD:-dflash}"
export NUM_SPECULATIVE_TOKENS="${NUM_SPECULATIVE_TOKENS:-7}"
export DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH-/host/models/MiMo-V2.6-Flash-MOPD/dflash}" # 显式空值用于 MTP；DFlash 必须提供模型
if [[ "${SPECULATIVE_CONFIG+x}" != x ]]; then
  SPECULATIVE_CONFIG='{
  "rejection_sample_method": "synthetic",
  "synthetic_acceptance_length": 4.2
}'
  [[ "$SPECULATIVE_METHOD" != none ]] || SPECULATIVE_CONFIG=''
fi
export SPECULATIVE_CONFIG

# 两端使用相同投机配置；P 仍仅做一步 prefill。
# ==================== 对外访问 ====================
export HOST="${HOST:-0.0.0.0}"
export ENABLE_NSYS=0 # 不执行 Nsight；服务指标由下面的独立开关控制

# ==================== 服务指标 / 前缀命中率（READY 后自动采集） ====================
export ENABLE_METRICS="${ENABLE_METRICS:-1}" # 1 开启；0 关闭部署侧采集
export METRICS_INTERVAL="${METRICS_INTERVAL:-5}" # 周期秒数
export METRICS_TIMEOUT="${METRICS_TIMEOUT:-3}" # 单次 HTTP 超时秒数
export METRICS_GPU="${METRICS_GPU:-1}" # 同时采集本次部署 GPU 的利用率/显存

# ==================== 模型 / Python / 超时 ====================
export MODEL_PATH="${MODEL_PATH:-/host/models/MiMo-V2.6-Flash-MOPD}"
export SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-MiMo-V2.6-Flash-MOPD}"
export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
# 部署预检和 vLLM worker 共用本地源码。
unset VLLM_SOURCE DEPS_DIR PYTHONHOME
export PYTHONPATH=/host/vllm
export STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-3600}" REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-7200}"
export DRY_RUN="${DRY_RUN:-0}" PREFLIGHT_ONLY="${PREFLIGHT_ONLY:-0}"

# ==================== 部署日志（实验结果由 run_load.sh 管理） ====================
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export OUTPUT_ROOT="${OUTPUT_ROOT:-$script_dir}"
export DEPLOY_MODE="${DEPLOY_MODE:-pd_6p2d}"
exec "$PYTHON_BIN" -I "$script_dir/code/deploy.py"
