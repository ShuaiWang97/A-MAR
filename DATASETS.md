# Dataset Information

This document provides information on obtaining and using the datasets required for AMAR.

## Required Datasets

### 1. SemArt Dataset

The SemArt dataset is used for training and evaluation. It contains art images with descriptions.

**Obtaining the Dataset:**
- The SemArt dataset should be obtained from the official source
- Place images in: `data/SemArt/Images/`
- Place metadata CSV in: `data/SemArt/`

**Expected Structure:**
```
data/
└── SemArt/
    ├── Images/
    │   ├── 1.jpg
    │   ├── 2.jpg
    │   └── ...
    └── semart.csv  # Metadata file
```

### 2. Artpedia Dataset

Artpedia contains Wikipedia pages about artworks.

**Obtaining the Dataset:**
- Artpedia Wikipedia pages should be obtained from the official source
- Place text files in: `data/wikipedia_art/Artpedia_wiki_pages/`

**Expected Structure:**
```
data/
└── wikipedia_art/
    └── Artpedia_wiki_pages/
        ├── page1.txt
        ├── page2.txt
        └── ...
```

### 3. ArtCoT-QA Dataset

The ArtCoT-QA dataset is included in this repository as a sample (`artcot_qa_generation/artcot_qa_50.json`).

**Generating Your Own:**
You can generate additional ArtCoT-QA samples using:
```bash
python artcot_qa_generation/generate_artcot_qa.py \
    --output_file artcot_qa_generation/artcot_qa_custom.json \
    --num_samples 50
```

**Dataset Format:**
The ArtCoT-QA JSON file has the following structure:
```json
{
  "dataset_type": "SemArtv2",
  "questions": [
    {
      "question": "Question text",
      "answer": "Ground truth answer",
      "image_path": "relative/path/to/image.jpg",
      "painting_id": "unique_id",
      "metadata": {
        "title": "Painting Title",
        "artist": "Artist Name",
        "technique": "Oil on canvas",
        "timeframe": "1501-1600"
      },
      "cot_steps": [
        {
          "step": "Reasoning step",
          "grounding": "[Visual] or [Description] or [KG-Background]"
        }
      ],
      "evidence_types": ["Visual", "Description", "KG-Background"],
      "difficulty": "easy|medium|hard",
      "planning_complexity": "low|medium|high"
    }
  ]
}
```

## Image Path Resolution

The system resolves image paths in the following order:
1. Absolute paths (if provided)
2. Relative to the QA file directory
3. Relative to the script directory
4. Using `--image_dir` argument if provided

## Building Knowledge Graphs

To build a knowledge graph from Artpedia text files:

```bash
python scripts/build_graph.py \
    --working_dir ./built_graph/my_art_graph \
    --llm_model_func gpt_4o_mini_complete \
    --directory data/wikipedia_art/Artpedia_wiki_pages
```

The built graph will be stored in the `--working_dir` directory and can be reused for multiple queries.

## Notes

- Ensure you have proper permissions to use these datasets
- Some datasets may require separate download agreements
- Image paths in ArtCoT-QA JSON files should be relative to the JSON file location or absolute paths
- The system will automatically create necessary directories for built graphs
