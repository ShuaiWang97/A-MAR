"""
Generate ArtCoT-QA dataset from SemArt dataset using Bedrock Claude 4.5 Sonnet.

This script:
1. Loads SemArt dataset (same way as the main codebase)
2. For each painting, generates a question-answer pair with chain-of-thought reasoning
3. Uses Bedrock Claude 4.5 Sonnet API for generation
4. Saves results as JSON file
"""

import os
import sys
import json
import asyncio
import argparse
from pathlib import Path
from typing import Dict, Any, List
from datetime import datetime
import pandas as pd
import ast

# Add parent directory to path to import amar modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from amar.llm import bedrock_complete_if_cache
from amar.inference_utils import (
    load_dataset,
    extract_metadata,
    get_image_path,
    extract_painting_info,
    get_data_path
)


def load_filtered_dataset(filtered_csv_path: str) -> pd.DataFrame:
    """
    Load filtered SemArtv2 dataset from CSV file.
    
    Args:
        filtered_csv_path: Path to filtered CSV file (can be relative or absolute)
        
    Returns:
        pd.DataFrame: Loaded filtered dataset
    """
    # Handle relative paths - check in script directory first
    if not os.path.isabs(filtered_csv_path):
        script_dir = Path(__file__).parent
        potential_path = script_dir / filtered_csv_path
        if potential_path.exists():
            filtered_csv_path = str(potential_path)
        else:
            # Try as-is
            if not os.path.exists(filtered_csv_path):
                raise FileNotFoundError(f"Filtered dataset not found: {filtered_csv_path}")
    elif not os.path.exists(filtered_csv_path):
        raise FileNotFoundError(f"Filtered dataset not found: {filtered_csv_path}")
    
    # Load CSV with same encoding and delimiter as SemArtv2
    data = pd.read_csv(filtered_csv_path, encoding='latin1', delimiter=';')
    print(f"Loaded {len(data)} samples from filtered dataset")
    return data


# Bedrock Claude 4.5 Sonnet model ID
BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


def load_prompt_template() -> str:
    """Load the ArtCoT-QA prompt template."""
    template_path = Path(__file__).parent.parent / "ArtCoT_QA_PROMPT_TEMPLATE.md"
    if not template_path.exists():
        raise FileNotFoundError(f"Prompt template not found: {template_path}")
    
    with open(template_path, 'r') as f:
        return f.read()


def format_description(row: pd.Series, data_type: str) -> str:
    """Format description from SemArt row."""
    if data_type == "SemArtv2":
        description_parts = []
        
        # Extract content, form, context
        content = row.get('content', '')
        form = row.get('form', '') if 'form' in row else None
        context = row.get('context', '')
        
        # Parse if they are strings
        try:
            if pd.notna(content) and content != '[]':
                content_list = ast.literal_eval(content) if isinstance(content, str) else content
                if content_list:
                    description_parts.append("Content: " + " ".join(content_list))
        except:
            pass
        
        try:
            if form and pd.notna(form) and form != '[]':
                form_list = ast.literal_eval(form) if isinstance(form, str) else form
                if form_list:
                    description_parts.append("Form: " + " ".join(form_list))
        except:
            pass
        
        try:
            if pd.notna(context) and context != '[]':
                context_list = ast.literal_eval(context) if isinstance(context, str) else context
                if context_list:
                    description_parts.append("Context: " + " ".join(context_list))
        except:
            pass
        
        return " ".join(description_parts) if description_parts else ""
    
    elif data_type == "Artpedia":
        # For Artpedia, use tags or description if available
        tags = row.get('tags', '')
        description = row.get('description', '')
        return description if description else tags
    
    return ""


def build_generation_prompt(metadata: Dict[str, Any], description: str, image_path: str) -> str:
    """Build the prompt for question generation."""
    
    prompt_template = """You are an expert in art history and question generation. Your task is to generate a high-quality Chain-of-Thought Question-Answer pair for an art painting.

    INPUT FORMAT:
    - Image: Available at {image_path}
    - Metadata: {metadata_json}
    - Description: {description}

    YOUR OUTPUT MUST BE VALID JSON WITH THIS STRUCTURE:
    {{
    "question": "...",
    "answer": "...",
    "cot_steps": [
        {{ "step": "...", "grounding": "[Visual]" }},
        {{ "step": "...", "grounding": "[Metadata]" }},
        {{ "step": "...", "grounding": "[Description]" }},
        {{ "step": "...", "grounding": "[KG-Background]" }},
        {{ "step": "...", "grounding": "[Common-Knowledge]" }}
    ],
    "evidence_types": ["Visual", "Metadata", "Description", "KG-Background", "Common-Knowledge"],
    "requires_planning": true,
    "difficulty": "easy",
    "planning_complexity": "single-hop"
    }}
    (Vary "difficulty" among easy, medium, high; vary "planning_complexity" between single-hop and multi-hop per the rules below.)

    DIFFICULTY AND PLANNING COMPLEXITY (vary these; do not always use "high" and "multi-hop"):
    - **easy**: One main reasoning step, 1-2 evidence types (e.g. image + description). Answer in 2-4 sentences. Use "difficulty": "easy", "planning_complexity": "single-hop". CoT: 2-3 steps.
    - **medium**: Two or three reasoning steps, 2-3 evidence types. Answer in 4-6 sentences. Use "difficulty": "medium", "planning_complexity": "multi-hop". CoT: 3-4 steps.
    - **high**: Multiple reasoning steps, 3+ evidence types, synthesis of visual + description + context. Use "difficulty": "high", "planning_complexity": "multi-hop". CoT: 4-5 steps.
    Choose difficulty based on how much the painting and description support: sometimes generate easy or medium questions so the dataset has variety.

    QUESTION PHRASING DIVERSITY (use a variety; avoid overusing "How does/do"):
    Vary how you start and frame questions. Examples of diverse phrasings:
    - "What [visual elements / compositional choices] ...?" (e.g. What visual elements suggest that ...?)
    - "In what way(s) does ...?" / "In what way does this painting ...?"
    - "Why might the artist have ...?" / "Why does the composition ...?"
    - "Which [details / elements] in the painting support ...?"
    - "To what extent does ... reflect ...?"
    - "Describe how ..." / "Explain how ..."
    - "What evidence in the image and description indicates ...?"
    - "Compare ..." / "What is the relationship between ... and ...?"
    - "What role do [symbols / objects] play in ...?"
    - "How would you characterize ...?" / "What does the arrangement suggest about ...?"
    You may still use "How does/do" sometimes, but mix in the above and other natural variants so questions do not all sound the same.

    STRICT GENERATION RULES:

    1. **Question Requirements**:
    - Difficulty and complexity must match: easy → single-hop, 2-3 CoT steps; medium/high → multi-hop, 3-5 CoT steps.
    - Must use at least two evidence sources for medium/high; one or two for easy.
    - Topics: symbolism, context, objects, composition, meaning, or art-historical reasoning.
    - NO direct factual questions answerable from metadata alone (e.g. "Who painted this?").

    2. **Answer Requirements**:
    - Fully supported by provided metadata, description, and/or visible content.
    - No hallucinated facts or external art history beyond what is given.
    - If uncertain, answer conservatively using only stated evidence.

    3. **Chain-of-Thought Requirements**:
    - Easy: 2-3 steps. Medium: 3-4 steps. High: 4-5 steps.
    - Each step MUST have a single grounding tag: [Visual], [Metadata], [Description], [KG-Background], or [Common-Knowledge].
    - Use [KG-Background] ONLY when metadata/description implicitly implies background knowledge.
    - Use [Common-Knowledge] ONLY for universal facts (e.g., "A crown symbolizes authority").

    4. **Grounding Constraints**:
    - Every CoT step must cite ONLY evidence available in image/metadata/description.
    - Do NOT invent object names, historical facts, symbolism, or artist relationships.
    - If a detail is not in the metadata or description and not clearly visible, do NOT use it.

    5. **Output Format**:
    - Valid JSON only. No markdown. No text outside the JSON.

    6. **Quality Requirements**:
    - Question must be interesting, meaningful, and require real reasoning.
    - CoT must be truthful, grounded, and non-speculative.
    - Answer must follow directly from the CoT steps.
    - Phrasing must be diverse (see QUESTION PHRASING DIVERSITY above).

    Generate the question-answer pair now. Return ONLY valid JSON, no other text.
    """
    
    return prompt_template.format(
        image_path=image_path,
        metadata_json=json.dumps(metadata, ensure_ascii=True, indent=2),
        description=description
    )


async def generate_artcot_qa_for_painting(
    row: pd.Series,
    data_type: str,
    index: int,
    bedrock_model: str = BEDROCK_MODEL
) -> Dict[str, Any]:
    """
    Generate ArtCoT-QA for a single painting.
    
    Args:
        row: DataFrame row with painting data
        data_type: Dataset type ("SemArtv2" or "Artpedia")
        index: Row index
        bedrock_model: Bedrock model ID
        
    Returns:
        Dict with generated question-answer pair and metadata
    """
    try:
        # Extract painting information
        painting_info = extract_painting_info(row, data_type)
        img_id = painting_info['img_id']
        img_path = painting_info['img_path']
        metadata = painting_info['metadata']
        # import pdb; pdb.set_trace()
        
        # Format description
        description = format_description(row, data_type)
        
        # Check if image exists
        if not os.path.exists(img_path):
            print(f"Warning: Image not found: {img_path} (index {index})")
            return None
        
        # Build prompt
        prompt = build_generation_prompt(metadata, description, img_path)
        
        # Generate using Bedrock
        print(f"Generating ArtCoT-QA for painting {index}: {metadata.get('title', 'Unknown')}")
        
        response = await bedrock_complete_if_cache(
            model=bedrock_model,
            prompt=prompt,
            query_image_path=img_path,  # Pass image to Bedrock
            system_prompt="You are an expert in art history and question generation. Generate high-quality Chain-of-Thought Question-Answer pairs for art paintings.",
        )
        
        # Parse JSON response
        response_cleaned = response.strip()
        
        # Remove markdown code blocks if present
        if response_cleaned.startswith("```"):
            lines = response_cleaned.split('\n')
            # Remove first line (```json or ```)
            lines = lines[1:]
            # Remove last line (```)
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            response_cleaned = '\n'.join(lines)
        
        # Extract JSON
        start = response_cleaned.find('{')
        end = response_cleaned.rfind('}')
        if start != -1 and end != -1 and end > start:
            response_cleaned = response_cleaned[start:end+1]
        
        # Parse JSON
        try:
            qa_data = json.loads(response_cleaned)
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON for painting {index}: {e}")
            print(f"Response: {response[:500]}...")
            return None
        
        # Add metadata
        qa_data['painting_id'] = img_id
        qa_data['image_path'] = img_path
        qa_data['metadata'] = metadata
        qa_data['description'] = description
        qa_data['dataset_type'] = data_type
        
        return qa_data
        
    except Exception as e:
        print(f"Error generating ArtCoT-QA for painting {index}: {e}")
        import traceback
        traceback.print_exc()
        return None


async def generate_artcot_qa_batch(
    data_type: str = "SemArtv2",
    data_num: int = 10,
    start_index: int = 0,
    output_file: str = None,
    bedrock_model: str = BEDROCK_MODEL,
    max_concurrent: int = 5,
    filtered_csv_path: str = None
) -> str:
    """
    Generate ArtCoT-QA dataset for multiple paintings.
    
    Args:
        data_type: Dataset type ("SemArtv2" or "Artpedia")
        data_num: Number of samples to process
        start_index: Starting index in dataset
        output_file: Output JSON file path (auto-generated if None)
        bedrock_model: Bedrock model ID
        max_concurrent: Maximum concurrent API calls
        filtered_csv_path: Path to filtered CSV file (if None, uses full dataset)
        
    Returns:
        Path to output file
    """
    # Load dataset
    if filtered_csv_path:
        print(f"Loading filtered dataset from: {filtered_csv_path}")
        data = load_filtered_dataset(filtered_csv_path)
        # If using filtered dataset, limit to data_num samples
        if data_num > 0:
            data = data.iloc[start_index:start_index + data_num] if start_index + data_num <= len(data) else data.iloc[start_index:]
        else:
            data = data.iloc[start_index:] if start_index < len(data) else data
    else:
        print(f"Loading {data_type} dataset...")
        data = load_dataset(data_type, data_num + start_index)
        data = data.iloc[start_index:start_index + data_num]
    
    print(f"Loaded {len(data)} paintings. Starting generation...")
    
    # Create semaphore for rate limiting
    semaphore = asyncio.Semaphore(max_concurrent)
    
    async def generate_with_semaphore(row, index):
        async with semaphore:
            return await generate_artcot_qa_for_painting(
                row, data_type, index, bedrock_model
            )
    
    # Generate for all paintings
    # Use actual row indices from filtered dataset if using filtered CSV
    if filtered_csv_path:
        tasks = [
            generate_with_semaphore(row, idx)
            for idx, (_, row) in enumerate(data.iterrows())
        ]
    else:
        tasks = [
            generate_with_semaphore(row, start_index + idx)
            for idx, (_, row) in enumerate(data.iterrows())
        ]
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    # Filter out None and exceptions
    valid_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"Exception for painting {start_index + i}: {result}")
        elif result is not None:
            valid_results.append(result)
    
    print(f"\nGenerated {len(valid_results)} valid ArtCoT-QA pairs out of {len(data)} paintings.")
    
    # Save results
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = f"artcot_qa_{data_type}_{timestamp}.json"
    
    output_path = Path(__file__).parent / output_file
    
    output_data = {
        "dataset_type": data_type,
        "generation_date": datetime.now().isoformat(),
        "bedrock_model": bedrock_model,
        "total_paintings": len(data),
        "valid_results": len(valid_results),
        "used_filtered_dataset": filtered_csv_path is not None,
        "filtered_csv_path": filtered_csv_path if filtered_csv_path else None,
        "questions": valid_results
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"\nSaved results to: {output_path}")
    return str(output_path)


def main():
    parser = argparse.ArgumentParser(description="Generate ArtCoT-QA dataset from SemArt")
    parser.add_argument(
        '--data_type',
        type=str,
        default="SemArtv2",
        choices=["SemArtv2", "Artpedia"],
        help='Dataset type to use'
    )
    parser.add_argument(
        '--data_num',
        type=int,
        default=10,
        help='Number of samples to generate'
    )
    parser.add_argument(
        '--start_index',
        type=int,
        default=0,
        help='Starting index in dataset'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=None,
        help='Output JSON file path (auto-generated if not specified)'
    )
    parser.add_argument(
        '--bedrock_model',
        type=str,
        default=BEDROCK_MODEL,
        help='Bedrock model ID'
    )
    parser.add_argument(
        '--max_concurrent',
        type=int,
        default=5,
        help='Maximum concurrent API calls'
    )
    parser.add_argument(
        '--filtered_csv',
        type=str,
        default=None,
        help='Path to filtered CSV file (if provided, uses filtered dataset instead of full dataset)'
    )
    
    args = parser.parse_args()
    
    # Run async generation
    output_file = asyncio.run(
        generate_artcot_qa_batch(
            data_type=args.data_type,
            data_num=args.data_num,
            start_index=args.start_index,
            output_file=args.output_file,
            bedrock_model=args.bedrock_model,
            max_concurrent=args.max_concurrent,
            filtered_csv_path=args.filtered_csv
        )
    )
    
    print(f"\n✅ ArtCoT-QA generation complete!")
    print(f"Output file: {output_file}")


if __name__ == "__main__":
    main()
