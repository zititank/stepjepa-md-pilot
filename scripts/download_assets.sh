#!/usr/bin/env bash
# Purpose: Download public SMDM 19M weights, TinyLlama tokenizer, and GSM8k-Aug parquet.
# Inputs: hf CLI, network. Pins are listed in REPRODUCE.md.
# Outputs: weights/, assets/tokenizer/, data/gsm8k-aug/data/*.parquet
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SMDM_REPO="nieshen/SMDM"
SMDM_REV="bcda56bcd7ed225a60d61f12fd87ba0a35fa3aab"
SMDM_FILE="ar_safetensors/ar-19M-10e18.safetensors"
WEIGHT_SHA="1d5f22894bd086f1ce7d3d837ecddc15f2a103cae1827f683a7556312aca1808"

TOK_REPO="TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T"
TOK_REV="59f6f375b26bde864a6ca194a9a3044570490064"
TOK_SHA="bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"

DATA_REPO="whynlp/gsm8k-aug"
DATA_REV="62440e946e84a628b900b1777447cb06e31cad94"
TRAIN_SHA="3b3e56a4412ec4edf1ac3efe75be5b911428744506529cb97c7f057d0a560e2b"
VAL_SHA="b1d4694cbc7c4b8cd58d09f1454588dfb9e8565584df27d4d22f16c01efde7ff"
TEST_SHA="53fc5a1bd92fd316a6d7b02a598b2872499c48aa0f32c76eefafe02dc13682ff"

sha256_of() { sha256sum "$1" | awk '{print $1}'; }

if ! command -v hf >/dev/null 2>&1; then
  echo "hf CLI missing. Install huggingface_hub and retry." >&2
  exit 1
fi

mkdir -p weights/hub assets/tokenizer data/gsm8k-aug/data

hf download "$SMDM_REPO" "$SMDM_FILE" --revision "$SMDM_REV" --local-dir "$ROOT/weights/hub"
ln -sfn "hub/$SMDM_FILE" "$ROOT/weights/ar-19M-10e18.safetensors"
got="$(sha256_of weights/ar-19M-10e18.safetensors)"
[[ "$got" == "$WEIGHT_SHA" ]] || { echo "weights SHA256 mismatch: $got" >&2; exit 1; }

hf download "$TOK_REPO" tokenizer.json tokenizer_config.json special_tokens_map.json \
  --revision "$TOK_REV" --local-dir "$ROOT/assets/tokenizer"
got="$(sha256_of assets/tokenizer/tokenizer.json)"
[[ "$got" == "$TOK_SHA" ]] || { echo "tokenizer SHA256 mismatch: $got" >&2; exit 1; }

stage_split() {
  local split="$1"
  local expected="$2"
  local dest="data/gsm8k-aug/data/${split}-00000-of-00001.parquet"
  hf download "$DATA_REPO" "data/${split}-00000-of-00001.parquet" \
    --repo-type dataset --revision "$DATA_REV" --local-dir "$ROOT/data/gsm8k-aug"
  got="$(sha256_of "$dest")"
  [[ "$got" == "$expected" ]] || { echo "$dest SHA256 mismatch: $got" >&2; exit 1; }
}

stage_split train "$TRAIN_SHA"
stage_split validation "$VAL_SHA"
stage_split test "$TEST_SHA"

echo "staged public assets"
