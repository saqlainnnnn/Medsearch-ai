#!/usr/bin/env bash
# Provisional retrieval-only baseline + chunking ablation on unreviewed candidates.
set -u
MAIN=/home/sqln/code/medsearch/Medsearch-ai
WT=/home/sqln/code/medsearch/Medsearch-ai-phase2
DS=$MAIN/eval/datasets/candidates.jsonl
OUT=$MAIN/eval/results/provisional
NOTE="provisional: 149 unreviewed candidates"
export HF_HUB_OFFLINE=1 LOG_FORMAT=text
BASE="bm25,dense,hybrid,hybrid_rerank"

run() { # name dir configs env...
  local name=$1 dir=$2 configs=$3; shift 3
  echo "=== $name $(date +%T)"
  (cd "$dir" && env "$@" .venv/bin/python -m eval.run_eval --dataset "$DS" --retrieval-only \
      --configs "$configs" --out-dir "$OUT/$name" --note "$NOTE; variant $name") \
      > "$OUT/$name.log" 2>&1
  echo "=== $name exit $? $(date +%T)"
}

run P1_phase1_code "$WT"   "$BASE" INDEX_DIR=data/indexes-phase1
run A_plain_recursive "$MAIN" "$BASE" INDEX_DIR=data/indexes-ablation/A PDF_LOADER=plain CHUNKER=recursive PARENT_CHILD_RETRIEVAL=false
run B_layout_recursive "$MAIN" "$BASE" INDEX_DIR=data/indexes-ablation/B PDF_LOADER=layout CHUNKER=recursive PARENT_CHILD_RETRIEVAL=false
run C_section_noheaders "$MAIN" "$BASE,hybrid_rerank_parent" INDEX_DIR=data/indexes-ablation/C PDF_LOADER=layout CHUNKER=section CONTEXTUAL_HEADERS=false PARENT_CHILD_RETRIEVAL=false
run D_section_headers "$MAIN" "$BASE,hybrid_rerank_parent" INDEX_DIR=data/indexes-ablation/D PDF_LOADER=layout CHUNKER=section CONTEXTUAL_HEADERS=true PARENT_CHILD_RETRIEVAL=false
echo ALL_DONE

# E: after the BM25 tokenizer fix (c310c1d), on D's index (BM25 stats are rebuilt on load).
# Run separately once the fix was merged:
#   run E_section_headers_tok2 "$MAIN" "$BASE,hybrid_rerank_parent" INDEX_DIR=data/indexes-ablation/D PDF_LOADER=layout CHUNKER=section CONTEXTUAL_HEADERS=true PARENT_CHILD_RETRIEVAL=false
