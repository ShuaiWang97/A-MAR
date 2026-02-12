# Evaluation Guide

This document provides detailed instructions for reproducing the evaluation results from the paper.

## Overview

The evaluation system supports multiple metrics:
- **LLM-as-a-Judge**: Unified evaluation across reasoning, retrieval, and generation quality
- **CLIP Scores**: Image-text similarity (deprecated)

## Prerequisites

1. Built knowledge graph (see main README for building instructions)
2. ArtCoT-QA dataset (included or generated)
3. API access (OpenAI or AWS Bedrock)
4. Java 11+ (if using SPICE evaluation)

## Running Evaluation

### Basic Evaluation

Run inference and evaluation on ArtCoT-QA:

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --use_agentic \
    --planner_mode full \
    --use_llm_judge
```

### Evaluation Modes

#### 1. Agentic Reasoning (Recommended)

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --use_agentic \
    --planner_mode full \
    --use_llm_judge \
    --judge_model us.anthropic.claude-sonnet-4-5-20250929-v1:0
```

**Planner Modes:**
- `full`: Uses VLM for planning (default, recommended)
- `text_only`: LLM-only planning, no VLM
- `none`: No planning, uses defaults
- `random`: Random planning (for ablation)

#### 2. Traditional RAG (Non-Agentic)

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --retrieval_strategy local \
    --use_llm_judge
```

**Retrieval Strategies:**
- `local`: Local subgraph retrieval (entity-centric)
- `global`: Global context retrieval
- `hybrid`: Combines local and global
- `naive`: Simple vector similarity
- `no-rag`: Baseline without RAG

#### 3. Baseline (No RAG)

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --use_cot_no_rag \
    --use_llm_judge
```

### Batch Processing

For faster evaluation with concurrent API calls:

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --use_agentic \
    --use_batch_processing \
    --inference_batch_size 10 \
    --max_concurrent 5 \
    --batch_size 4 \
    --use_llm_judge \
    --judge_max_concurrent 5
```

**Parameters:**
- `--inference_batch_size`: Questions per batch (default: 10)
- `--max_concurrent`: Max concurrent inference API calls (default: 5)
- `--judge_max_concurrent`: Max concurrent judge API calls (default: 5)
- `--batch_size`: Evaluation batch size (default: 4)

## Evaluation Metrics

### LLM-as-a-Judge Metrics

The unified LLM-as-a-Judge evaluation provides scores (1-5 scale) for:

#### Reasoning Quality
- **CoT Faithfulness**: Is the answer grounded in evidence with clear reasoning?
- **CoT Step Completeness**: Does the reasoning plan show coherent multi-step structure?

#### Retrieval Quality
- **Subgraph Relevance**: Is the retrieved context useful for the question?
- **Evidence Coverage**: Does the context support expected evidence types?

#### Generation Quality
- **Answer Quality**: Is the answer on-topic, sensible, and informative?

### Output Format

Evaluation results are saved as JSON:

```json
{
  "reasoning_quality": {
    "mean_cot_faithfulness": 3.85,
    "mean_cot_step_completeness": 4.12,
    "cot_faithfulness_scores": [3, 4, 5, ...],
    "cot_step_completeness_scores": [4, 4, 5, ...],
    "scale": "1-5"
  },
  "retrieval_quality": {
    "mean_subgraph_relevance": 3.92,
    "mean_evidence_coverage": 3.78,
    "subgraph_relevance_scores": [3, 4, 4, ...],
    "evidence_coverage_scores": [3, 4, 4, ...],
    "scale": "1-5"
  },
  "generation_quality": {
    "mean_answer_quality": 4.05,
    "scores": [4, 4, 5, ...],
    "scale": "1-5"
  },
  "total_evaluated": 50
}
```

## Reproducing Paper Results

To reproduce the exact results from the paper:

1. **Use the same knowledge graph**: Build using the same Artpedia documents
2. **Use the same ArtCoT-QA split**: Use the exact dataset split from the paper
3. **Use the same LLM**: Match the LLM model used in the paper
4. **Use the same evaluation settings**: Match planner_mode, retrieval_strategy, etc.

### Example: Reproducing Main Results

```bash
# Agentic with full planning
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/paper_graph \
    --qa_file artcot_qa_generation/artcot_qa_227.json \
    --llm_model_func bedrock_complete \
    --bedrock_model us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
    --use_agentic \
    --planner_mode full \
    --vlm_weight 0.5 \
    --shot_number 1 \
    --fewshot_type SM_fewshot \
    --use_batch_processing \
    --use_llm_judge \
    --judge_model us.anthropic.claude-sonnet-4-5-20250929-v1:0
```

## Troubleshooting

### Memory Issues

If you encounter memory errors:
- Reduce `--batch_size` to 1 or 2
- Reduce `--inference_batch_size`
- Reduce `--max_concurrent`

### API Rate Limits

If hitting rate limits:
- Reduce `--max_concurrent`
- Reduce `--judge_max_concurrent`
- Add delays between batches

### Missing Images

If images are not found:
- Check image paths in the QA JSON file
- Use `--image_dir` to specify image directory
- Ensure image paths are relative to the JSON file or absolute

## Output Files

Results are saved in: `{working_dir}/output_vqa_{timestamp}/`

- `generated_answers_{method}_{model}_{timestamp}.json`: Generated answers with metadata
- `generated_answers_{method}_{model}_{timestamp}_eval_{timestamp}.json`: Evaluation scores

Each result includes:
- Question and ground truth answer
- Generated answer
- Retrieval context
- Generation plan (if agentic)
- Evaluation scores
- Metadata
