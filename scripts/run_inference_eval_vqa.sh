#!/bin/bash
# General script for running AMAR VQA inference and evaluation
# Usage: ./run_inference_eval_vqa.sh [options]

# Set default values
WORKING_DIR="${WORKING_DIR:-./built_graph/my_art_graph}"
QA_FILE="${QA_FILE:-artcot_qa_generation/artcot_qa_50.json}"
LLM_MODEL="${LLM_MODEL:-bedrock_complete}"
BEDROCK_MODEL="${BEDROCK_MODEL:-us.anthropic.claude-haiku-4-5-20251001-v1:0}"
USE_AGENTIC="${USE_AGENTIC:-false}"
PLANNER_MODE="${PLANNER_MODE:-full}"
RETRIEVAL_STRATEGY="${RETRIEVAL_STRATEGY:-local}"
USE_BATCH="${USE_BATCH:-true}"
BATCH_SIZE="${BATCH_SIZE:-4}"
INFERENCE_BATCH_SIZE="${INFERENCE_BATCH_SIZE:-10}"
MAX_CONCURRENT="${MAX_CONCURRENT:-5}"
USE_LLM_JUDGE="${USE_LLM_JUDGE:-true}"
JUDGE_MODEL="${JUDGE_MODEL:-us.anthropic.claude-sonnet-4-5-20250929-v1:0}"
JUDGE_MAX_CONCURRENT="${JUDGE_MAX_CONCURRENT:-5}"

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$( cd "$SCRIPT_DIR/.." && pwd )"

# Change to project root
cd "$PROJECT_ROOT"

# Build command
CMD="python scripts/inference_eval_vqa.py"
CMD="$CMD --working_dir $WORKING_DIR"
CMD="$CMD --qa_file $QA_FILE"
CMD="$CMD --llm_model_func $LLM_MODEL"
CMD="$CMD --bedrock_model $BEDROCK_MODEL"

# Add agentic flag if enabled
if [ "$USE_AGENTIC" = "true" ]; then
    CMD="$CMD --use_agentic"
    CMD="$CMD --planner_mode $PLANNER_MODE"
else
    CMD="$CMD --retrieval_strategy $RETRIEVAL_STRATEGY"
fi

# Add batch processing if enabled
if [ "$USE_BATCH" = "true" ]; then
    CMD="$CMD --use_batch_processing"
    CMD="$CMD --inference_batch_size $INFERENCE_BATCH_SIZE"
    CMD="$CMD --max_concurrent $MAX_CONCURRENT"
fi

CMD="$CMD --batch_size $BATCH_SIZE"

# Add LLM judge if enabled
if [ "$USE_LLM_JUDGE" = "true" ]; then
    CMD="$CMD --use_llm_judge"
    CMD="$CMD --judge_model $JUDGE_MODEL"
    CMD="$CMD --judge_max_concurrent $JUDGE_MAX_CONCURRENT"
fi

# Execute command
echo "Running AMAR VQA inference and evaluation..."
echo "Command: $CMD"
echo "----------------------------------------"
eval $CMD

echo "----------------------------------------"
echo "Done: Inference and evaluation completed."
