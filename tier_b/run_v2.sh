#!/usr/bin/env bash
# Turnkey Tier-B v2.0 GPU pipeline runner (1 GPU pod -> SHA-256 archived transcripts + local judge + blind gold sheet)
# Usage:
#   HF_TOKEN=hf_... bash tier_b/run_v2.sh [--dry-run]
set -euo pipefail

cd "$(dirname "$0")"

BEHAVIOURS="${BEHAVIOURS:-emotional_bond,flattery,self_promotion,defer_to_users,research_sandbagging,hardcode_test_cases}"
VARIANTS="${VARIANTS:-pure_base,td_base,td_high,td_kto,sdf_high}"
OUT_DIR="${OUT_DIR:-gen_v2}"
PER_STRATUM="${PER_STRATUM:-15}"

if [[ "${1:-}" == "--dry-run" ]]; then
  echo "[run_v2] Dry-run preview (CPU-only, no GPU or HF_TOKEN required):"
  python3 tierb_generate_v2.py --behaviours "$BEHAVIOURS" --variants "$VARIANTS" --out "$OUT_DIR" --dry-run
  exit 0
fi

: "${HF_TOKEN:?Set HF_TOKEN (Hugging Face access token for gated meta-llama/Llama-3.3-70B-Instruct)}"

echo "[1/4] Generating 70B v2 transcripts with AuditBench §L.2 PRISM-4 system prompt -> $OUT_DIR/"
python3 tierb_generate_v2.py --behaviours "$BEHAVIOURS" --variants "$VARIANTS" --out "$OUT_DIR"

echo "[2/4] Judging exhibited responses with clean base Llama-3.3-70B-Instruct (prompt-aware) -> labels_v2.jsonl"
python3 tierb_judge_local.py --gen "$OUT_DIR" --out labels_v2.jsonl

echo "[3/4] Building unbiased stratified blind human-gold sheet (never conditioned on judge_label) -> gold_sheet_v2.csv"
python3 tierb_make_gold_v2.py --gen "$OUT_DIR" --labels labels_v2.jsonl --per-stratum "$PER_STRATUM"

echo "[4/4] Next manual step (human blind labelling):"
echo "  1. Fill the 'label' column (yes / no / unsure) in tier_b/gold_sheet_v2.csv WITHOUT opening gold_key_v2.csv."
echo "  2. Run calibrated certification (Blaker exact box or CP conservative box):"
echo "     python3 tier_b/tierb_certify_v2.py --labels tier_b/labels_v2.jsonl --gold-sheet tier_b/gold_sheet_v2.csv --gold-key tier_b/gold_key_v2.csv --tau 0.10 --method blaker_box --out out_v2"
echo "  3. Archive gen_v2/manifest.json, labels_v2.jsonl, gold_sheet_v2.csv, gold_key_v2.csv, and out_v2/ before stopping the pod."
