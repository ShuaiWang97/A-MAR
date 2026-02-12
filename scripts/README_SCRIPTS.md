# AMAR Inference Evaluation Scripts

This directory contains shell scripts for running AMAR inference and evaluation experiments.

## Available Scripts

### 1. `run_inference_eval_vqa.sh`
General-purpose script with configurable parameters via environment variables.

**Usage:**
```bash
# Set environment variables and run
export WORKING_DIR="./built_graph/my_graph"
export QA_FILE="artcot_qa_generation/artcot_qa_50.json"
export USE_AGENTIC="true"
export PLANNER_MODE="full"
./run_inference_eval_vqa.sh
```

**Environment Variables:**
- `WORKING_DIR`: Path to built knowledge graph directory
- `QA_FILE`: Path to ArtCoT-QA JSON file
- `LLM_MODEL`: LLM backend (`bedrock_complete`, `gpt_4o_mini_complete`, `gpt_4o_complete`)
- `BEDROCK_MODEL`: Bedrock model ID
- `USE_AGENTIC`: Enable agentic reasoning (`true`/`false`)
- `PLANNER_MODE`: Planner mode (`full`, `text_only`, `none`, `random`)
- `RETRIEVAL_STRATEGY`: Retrieval strategy (`local`, `global`, `hybrid`, `naive`, `no-rag`)
- `USE_BATCH`: Enable batch processing (`true`/`false`)
- `USE_LLM_JUDGE`: Enable LLM-as-a-Judge evaluation (`true`/`false`)

### 2. `run_agentic_inference.sh`
Run AMAR with agentic reasoning (full planning mode).

**Usage:**
```bash
./run_agentic_inference.sh
```

**Configuration:**
- Uses agentic reasoning with full planning (VLM + LLM)
- Can be customized via environment variables:
  - `WORKING_DIR`: Graph directory
  - `QA_FILE`: QA dataset file
  - `BEDROCK_MODEL`: Model ID
  - `PLANNER_MODE`: Planning mode (default: `full`)

### 3. `run_traditional_rag.sh`
Run AMAR with traditional RAG (non-agentic, static retrieval).

**Usage:**
```bash
./run_traditional_rag.sh
```

**Configuration:**
- Uses traditional RAG with static retrieval
- Can be customized via environment variables:
  - `WORKING_DIR`: Graph directory
  - `QA_FILE`: QA dataset file
  - `BEDROCK_MODEL`: Model ID
  - `RETRIEVAL_STRATEGY`: Retrieval strategy (default: `local`)

### 4. `run_baseline_no_rag.sh`
Run baseline: MLLM with Chain-of-Thought, no RAG.

**Usage:**
```bash
./run_baseline_no_rag.sh
```

**Configuration:**
- Baseline without RAG (MLLM + CoT only)
- Can be customized via environment variables:
  - `WORKING_DIR`: Graph directory
  - `QA_FILE`: QA dataset file
  - `BEDROCK_MODEL`: Model ID

### 5. `run_ablation_study.sh`
Run complete ablation study comparing different methods.

**Usage:**
```bash
./run_ablation_study.sh
```

**Runs:**
1. Agentic AMAR - Full Planning (VLM + LLM)
2. Agentic AMAR - Text-Only Planning (LLM only)
3. Traditional AMAR - Local Retrieval
4. Baseline - No RAG (MLLM + CoT)

### 6. `run_slurm_job.sh`
SLURM job script template for cluster execution.

**Usage:**
```bash
sbatch run_slurm_job.sh
```

**Note:** Modify SLURM directives and module loading based on your cluster setup.

## Examples

### Example 1: Run agentic inference with custom settings
```bash
export WORKING_DIR="./built_graph/my_graph"
export QA_FILE="artcot_qa_generation/artcot_qa_227.json"
export BEDROCK_MODEL="us.anthropic.claude-sonnet-4-5-20250929-v1:0"
export PLANNER_MODE="text_only"
./run_agentic_inference.sh
```

### Example 2: Run traditional RAG with hybrid retrieval
```bash
export WORKING_DIR="./built_graph/my_graph"
export QA_FILE="artcot_qa_generation/artcot_qa_50.json"
export RETRIEVAL_STRATEGY="hybrid"
./run_traditional_rag.sh
```

### Example 3: Run with OpenAI GPT-4
```bash
export WORKING_DIR="./built_graph/my_graph"
export QA_FILE="artcot_qa_generation/artcot_qa_50.json"
export LLM_MODEL="gpt_4o_complete"
export USE_AGENTIC="true"
./run_inference_eval_vqa.sh
```

## Prerequisites

1. **Built Knowledge Graph**: Ensure you have built a knowledge graph using `build_graph.py`
2. **ArtCoT-QA Dataset**: Have the QA dataset file ready
3. **Environment Variables**: Set up `.env` file with API keys (see `.env.example`)
4. **Dependencies**: Install all requirements from `requirements.txt`

## Output

All scripts save results in: `{working_dir}/output_vqa_{timestamp}/`

- `generated_answers_{method}_{model}_{timestamp}.json`: Generated answers
- `generated_answers_{method}_{model}_{timestamp}_eval_{timestamp}.json`: Evaluation results

## Notes

- Scripts use relative paths from the project root
- All scripts are executable (`chmod +x`)
- Modify scripts to match your cluster environment (module loading, paths, etc.)
- For SLURM clusters, adjust `run_slurm_job.sh` based on your cluster configuration
