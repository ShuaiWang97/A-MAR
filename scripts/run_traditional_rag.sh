#!/bin/bash
# Run AMAR with traditional RAG (non-agentic, static retrieval)
# Usage: ./run_traditional_rag.sh

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"
cd "$PROJECT_ROOT"

# Configuration
WORKING_DIR="${WORKING_DIR:-./built_graph/my_art_graph}"
QA_FILE="${QA_FILE:-artcot_qa_generation/artcot_qa_50.json}"
BEDROCK_MODEL="${BEDROCK_MODEL:-us.anthropic.claude-haiku-4-5-20251001-v1:0}"
RETRIEVAL_STRATEGY="${RETRIEVAL_STRATEGY:-local}"

echo "Running AMAR with Traditional RAG (Retrieval Strategy: $RETRIEVAL_STRATEGY)"
echo "Working Directory: $WORKING_DIR"
echo "QA File: $QA_FILE"
echo "Model: $BEDROCK_MODEL"
echo "========================================"

python scripts/inference_eval_vqa.py \
    --working_dir "$WORKING_DIR" \
    --qa_file "$QA_FILE" \
    --llm_model_func bedrock_complete \
    --bedrock_model "$BEDROCK_MODEL" \
    --retrieval_strategy "$RETRIEVAL_STRATEGY" \
    --use_batch_processing \
    --inference_batch_size 10 \
    --max_concurrent 5 \
    --batch_size 4 \
    --use_llm_judge \
    --judge_model us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
    --judge_max_concurrent 5

echo "========================================"
echo "Done: Traditional RAG inference and evaluation completed."
