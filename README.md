# AMAR: Agentic Retrieval-Augmented Generation for Art Analysis

This repository accompanies the paper A-MAR submitted to ACM ICMR 2025. AMAR enables intelligent querying of art knowledge graphs with support for both text and visual inputs, featuring agentic reasoning capabilities for complex art-related questions.

## Overview

AMAR is a specialized RAG system that:
- **Builds knowledge graphs** from art-related text documents (Wikipedia pages, art descriptions, etc.)
- **Supports multimodal queries** combining text questions with painting images
- **Provides agentic reasoning** with planning capabilities for complex art analysis tasks
- **Evaluates on ArtCoT-QA** dataset for Visual Question Answering (VQA) on artworks
- **Supports multiple LLM backends** including OpenAI GPT-5 and AWS Bedrock (Claude) like Cluade4.5 Sonnet, Cluade4.5 Haiku, and Mistral Large 3.

## Architecture

The system consists of several key components:

- **`amar/`**: Core RAG implementation based on LightRAG
  - `lightrag.py`: Main LightRAG class with agentic reasoning support
  - `llm.py`: LLM integration (OpenAI, Bedrock)
  - `storage.py`: Vector storage and knowledge graph management
  - `inference_utils.py`: Inference utilities for VQA tasks
  - `evaluation.py`: Evaluation metrics and LLM-as-a-Judge
  - `prompt_art.py`: Art-specific prompts for entity extraction and generation

- **`scripts/`**: Main execution scripts
  - `build_graph.py`: Build knowledge graph from text documents
  - `inference_eval_vqa.py`: Run VQA inference and evaluation on ArtCoT-QA
  - `inference_eval_artpedia.py`: Evaluate on Artpedia dataset
  - `vlm_inference.py`: Vision-language model inference utilities

- **`artcot_qa_generation/`**: ArtCoT-QA dataset generation
  - `generate_artcot_qa.py`: Generate question-answer pairs with chain-of-thought reasoning

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended for CLIP scoring)
- OpenAI API key or AWS Bedrock access
- Java 11+ (for SPICE evaluation)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd amar-anonymous
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
Copy `.env.example` to `.env` and fill in your API keys:
```bash
cp .env.example .env
# Edit .env with your API keys
```

### Building a Knowledge Graph

Build a knowledge graph from art-related text documents:

```bash
python scripts/build_graph.py \
    --working_dir ./built_graph/my_art_graph \
    --llm_model_func gpt_4o_mini_complete \
    --directory /path/to/art/documents
```

**Parameters:**
- `--working_dir`: Directory to store the built graph
- `--llm_model_func`: LLM to use (`gpt_4o_mini_complete` or `gpt_4o_complete`)
- `--directory`: Path to directory containing `.txt` files or a single `.txt` file

See [DATASETS.md](DATASETS.md) for information on obtaining art datasets.

### Running VQA Inference and Evaluation

Run inference and evaluation on the ArtCoT-QA dataset:

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_art_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --llm_model_func bedrock_complete \
    --use_agentic \
    --planner_mode full \
    --use_batch_processing \
    --batch_size 4 \
    --use_llm_judge
```

**Key Parameters:**
- `--working_dir`: Path to built knowledge graph directory
- `--qa_file`: Path to ArtCoT-QA JSON file
- `--llm_model_func`: LLM backend (`gpt_4o_mini_complete`, `gpt_4o_complete`, `bedrock_complete`)
- `--use_agentic`: Enable agentic reasoning with planning
- `--planner_mode`: Planning mode (`full`, `none`, `random`, `text_only`)
- `--retrieval_strategy`: Retrieval mode (`local`, `global`, `hybrid`, `naive`, `no-rag`)
- `--use_batch_processing`: Enable concurrent batch processing
- `--use_llm_judge`: Enable LLM-as-a-Judge evaluation

See [EVALUATION.md](EVALUATION.md) for detailed evaluation instructions.

## Features

### 1. Knowledge Graph Construction

The system extracts entities and relationships from art documents:
- **Entity Types**: Artist, Art Movement/School, Art Style/Technique, Theme, Cultural/Historical Context
- **Relationships**: Automatically identifies relationships between entities
- **Storage**: Uses vector databases for efficient retrieval

### 2. Multimodal Query Support

Query with both text and images:
```python
from amar import LightRAG, QueryParam
from amar.llm import gpt_4o_mini_complete

rag = LightRAG(working_dir="./built_graph/my_graph", llm_model_func=gpt_4o_mini_complete)

# Text + Image query
prompt = {
    "text": "What is the artistic style of this painting?",
    "image": "path/to/painting.jpg"
}
result = rag.query(prompt, param=QueryParam(mode="local"), data_type="SemArtv2")
```

### 3. Agentic Reasoning

The system supports agentic reasoning with planning:
- **Planning Phase**: Generates a retrieval plan and generation plan
- **Retrieval Phase**: Retrieves relevant context based on the plan
- **Generation Phase**: Generates answers following the plan

```python
# Agentic query with planning
result = await rag.aquery_with_agentic_reasoning(
    query="Analyze this painting's historical context",
    multimodal_content=[{"type": "image", "img_path": "painting.jpg"}],
    metadata={"title": "The Harvesters", "artist": "Pieter Bruegel"},
    mode="local",
    planner_mode="full"  # Uses VLM for planning
)
```

### 4. Multiple Retrieval Strategies

- **`local`**: Local subgraph retrieval (entity-centric)
- **`global`**: Global context retrieval
- **`hybrid`**: Combines local and global retrieval
- **`naive`**: Simple vector similarity search
- **`no-rag`**: Baseline without RAG (question + image only)

### 5. Evaluation Metrics

The system supports comprehensive evaluation:
- **LLM-as-a-Judge**: Unified evaluation across multiple dimensions
  - Reasoning Quality (CoT Faithfulness, CoT Step Completeness)
  - Retrieval Quality (Subgraph Relevance, Evidence Coverage)
  - Generation Quality (Answer Quality)
- **CLIP Scores**: Image-text similarity (deprecated, use LLM judge instead)

## 📁 Project Structure

```
amar-anonymous/
├── amar/                    # Core RAG implementation
│   ├── lightrag.py           # Main LightRAG class
│   ├── llm.py                # LLM integrations
│   ├── storage.py            # Vector storage
│   ├── inference_utils.py    # Inference utilities
│   ├── evaluation.py         # Evaluation metrics
│   └── prompt_art.py         # Art-specific prompts
├── scripts/                   # Execution scripts
│   ├── build_graph.py        # Build knowledge graph
│   ├── inference_eval_vqa.py # VQA inference & evaluation
│   └── inference_eval_artpedia.py  # Artpedia evaluation
├── artcot_qa_generation/     # ArtCoT-QA dataset generation
│   ├── generate_artcot_qa.py # Generate QA pairs
│   └── artcot_qa_50.json     # Sample dataset
├── examples/                  # Example scripts
│   └── bedrock_agentic_example.py  # Bedrock usage example
├── built_graph/              # Built knowledge graphs (gitignored)
└── docs/                     # Documentation
```

## 🔧 Configuration

### LLM Backends

**OpenAI:**
```python
from amar.llm import gpt_4o_mini_complete, gpt_4o_complete

rag = LightRAG(
    working_dir="./built_graph/my_graph",
    llm_model_func=gpt_4o_mini_complete
)
```

**AWS Bedrock:**
```python
from amar.llm import create_bedrock_complete

llm_func = create_bedrock_complete("us.anthropic.claude-sonnet-4-5-20250929-v1:0")
rag = LightRAG(
    working_dir="./built_graph/my_graph",
    llm_model_func=llm_func
)
```

### Query Parameters

```python
from amar import QueryParam

param = QueryParam(
    mode="local",              # Retrieval mode
    top_k=5,                   # Number of retrieved chunks
    vlm_weight=0.5,            # Weight for VLM scores (0-1)
    data_type="SemArtv2",      # Dataset type
    shot_number=1,             # Few-shot examples (0-3)
    fewshot_type="SM_fewshot"  # Single-modal or multi-modal few-shot
)
```

## 📈 Evaluation

### Running Evaluation

The evaluation script automatically runs after inference:

```bash
python scripts/inference_eval_vqa.py \
    --working_dir ./built_graph/my_graph \
    --qa_file artcot_qa_generation/artcot_qa_50.json \
    --use_llm_judge \
    --judge_model us.anthropic.claude-sonnet-4-5-20250929-v1:0 \
    --judge_max_concurrent 5
```

### Evaluation Output

Results are saved in `{working_dir}/output_vqa_{timestamp}/`:
- `generated_answers_{method}_{model}_{timestamp}.json`: Generated answers
- `generated_answers_{method}_{model}_{timestamp}_eval_{timestamp}.json`: Evaluation results

The evaluation includes:
- Mean scores for each metric (1-5 scale)
- Per-question scores
- Detailed reasoning for each evaluation

See [EVALUATION.md](EVALUATION.md) for detailed instructions on reproducing paper results.

## 🎨 ArtCoT-QA Dataset

ArtCoT-QA is a Visual Question Answering dataset for art analysis with:
- Questions requiring chain-of-thought reasoning
- Ground truth answers with evidence types
- Metadata (artist, title, technique, timeframe)
- Difficulty and planning complexity annotations

Generate the dataset:
```bash
python artcot_qa_generation/generate_artcot_qa.py \
    --output_file artcot_qa_generation/artcot_qa_custom.json \
    --num_samples 50
```

## 🔬 Advanced Usage

### Custom Prompts

Modify prompts in `amar/prompt_art.py` to customize:
- Entity extraction
- Relationship identification
- Answer generation
- Planning prompts

### Batch Processing

Enable concurrent API calls for faster inference:
```bash
python scripts/inference_eval_vqa.py \
    --use_batch_processing \
    --inference_batch_size 10 \
    --max_concurrent 5
```

### Baseline Comparisons

Run baseline without RAG:
```bash
python scripts/inference_eval_vqa.py \
    --use_cot_no_rag \
    --llm_model_func bedrock_complete
```

## 📝 Examples

See `examples/` directory for:
- `bedrock_agentic_example.py`: Using Bedrock with agentic reasoning

## 📄 License

This project is built on top of LightRAG. Please refer to the original LightRAG license.

## 🙏 Acknowledgments

- [LightRAG](https://github.com/HKUDS/LightRAG) - Base RAG framework
- Artpedia and SemArt datasets for evaluation
- OpenAI and AWS Bedrock for LLM services

## 📚 Additional Documentation

- [DATASETS.md](DATASETS.md) - Information on obtaining and using datasets
- [EVALUATION.md](EVALUATION.md) - Detailed evaluation instructions
- [CITATION.md](CITATION.md) - Citation information
