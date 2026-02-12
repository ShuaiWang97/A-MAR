"""
Analyze and filter SemArtv2 dataset for ArtCoT-QA generation.

Filters samples based on:
1. Rich metadata (non-empty: artist, school, timeframe, technique, type, tags)
2. Informative descriptions (length > 120 chars, contains semantic keywords)
"""

import sys
import os
import ast
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from tqdm import tqdm

# Add parent directory to path to import amar modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from amar.inference_utils import get_data_path


def format_description(row: pd.Series, data_type: str) -> str:
    """Format description from SemArt row (same as in generate_artcot_qa.py)."""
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
    
    return ""


# Semantic keywords for informative descriptions
SEMANTIC_KEYWORDS = [
    "symbol", "symbolism", "symbolic",
    "gesture", "gestures",
    "emotion", "emotional", "emotions",
    "drama", "dramatic", "dramatically",
    "narrative", "narratives",
    "meaning", "meanings", "meaningful",
    "significance", "significant",
    "interpretation", "interpretations",
    "context", "contextual",
    "theme", "themes", "thematic",
    "allegory", "allegorical",
    "metaphor", "metaphorical",
    "representation", "represents",
    "depicts", "depiction",
    "portrayal", "portrays",
    "expresses", "expression",
    "conveys", "convey",
    "suggests", "suggest",
    "indicates", "indicate",
    "reflects", "reflect",
    "demonstrates", "demonstrate",
    "illustrates", "illustrate",
    "reveals", "reveal",
    "shows", "show",
    "represents", "represent"
]


def check_rich_metadata(row: pd.Series) -> Tuple[bool, Dict[str, bool]]:
    """
    Check if row has rich metadata (non-empty required fields).
    
    Args:
        row: DataFrame row
        
    Returns:
        tuple: (is_valid, field_status_dict)
    """
    # Required metadata fields for SemArtv2
    required_fields = {
        'author': 'AUTHOR',
        'school': 'SCHOOL',  # Check if this column exists
        'timeframe': 'TIMEFRAME',
        'technique': 'TECHNIQUE',
        'type': 'TYPE',  # Check if this column exists
        'tags': 'tags'
    }
    
    field_status = {}
    all_valid = True
    
    for field_name, column_name in required_fields.items():
        # Check if column exists
        if column_name not in row.index:
            if field_name in ['school', 'type']:
                # School and type might not exist, skip them
                field_status[field_name] = None  # Not available
                continue
            else:
                field_status[field_name] = False
                all_valid = False
                continue
        
        # Check if field is non-empty
        value = row[column_name]
        is_valid = pd.notna(value) and str(value).strip() != '' and str(value).strip() != '[]'
        
        # For tags, check if it's a valid list or string
        if field_name == 'tags':
            if isinstance(value, str):
                try:
                    tags_list = ast.literal_eval(value)
                    is_valid = isinstance(tags_list, list) and len(tags_list) > 0
                except:
                    is_valid = len(str(value).strip()) > 0
            elif isinstance(value, list):
                is_valid = len(value) > 0
            else:
                is_valid = False
        
        field_status[field_name] = is_valid
        
        # Author, timeframe, technique are required (if column exists)
        if field_name in ['author', 'timeframe', 'technique'] and not is_valid:
            all_valid = False
    
    return all_valid, field_status


def check_informative_description(row: pd.Series, data_type: str = "SemArtv2") -> Tuple[bool, Dict[str, any]]:
    """
    Check if description is informative:
    - Word count > 100 words
    - Contains semantic keywords
    - Has at least context AND content perspectives (form is optional)
    
    Args:
        row: DataFrame row
        data_type: Dataset type
        
    Returns:
        tuple: (is_valid, description_info_dict)
    """
    # Format description (combines content, form, context)
    description = format_description(row, data_type)
    
    # Check individual perspectives
    has_content = False
    has_form = False
    has_context = False
    
    if data_type == "SemArtv2":
        content = row.get('content', '')
        form = row.get('form', '') if 'form' in row else None
        context = row.get('context', '')
        
        # Check if each perspective exists and is non-empty
        try:
            if pd.notna(content) and content != '[]':
                content_list = ast.literal_eval(content) if isinstance(content, str) else content
                has_content = isinstance(content_list, list) and len(content_list) > 0
        except:
            pass
        
        try:
            if form and pd.notna(form) and form != '[]':
                form_list = ast.literal_eval(form) if isinstance(form, str) else form
                has_form = isinstance(form_list, list) and len(form_list) > 0
        except:
            pass
        
        try:
            if pd.notna(context) and context != '[]':
                context_list = ast.literal_eval(context) if isinstance(context, str) else context
                has_context = isinstance(context_list, list) and len(context_list) > 0
        except:
            pass
    
    # Count perspectives
    perspective_count = sum([has_content, has_form, has_context])
    # Require at least context AND content (form is optional)
    has_multiple_perspectives = has_content and has_context
    
    # Count words instead of characters
    word_count = len(description.split()) if description else 0
    
    description_info = {
        'length': len(description),  # Keep character length for reference
        'word_count': word_count,
        'has_semantic_keywords': False,
        'found_keywords': [],
        'meets_length_requirement': False,
        'has_content': has_content,
        'has_form': has_form,
        'has_context': has_context,
        'perspective_count': perspective_count,
        'has_multiple_perspectives': has_multiple_perspectives
    }
    
    # Check word count (threshold: > 100 words, approximately equivalent to ~500 characters)
    meets_length = word_count > 100
    description_info['meets_length_requirement'] = meets_length
    
    # Check for semantic keywords (case-insensitive)
    description_lower = description.lower()
    found_keywords = []
    for keyword in SEMANTIC_KEYWORDS:
        if keyword.lower() in description_lower:
            found_keywords.append(keyword)
    
    description_info['found_keywords'] = found_keywords
    description_info['has_semantic_keywords'] = len(found_keywords) > 0
    
    # All three conditions must be met
    is_valid = meets_length and len(found_keywords) > 0 and has_multiple_perspectives
    
    return is_valid, description_info


def analyze_semart_dataset(
    data_type: str = "SemArtv2",
    output_file: str = None,
    save_filtered: bool = True,
    verbose: bool = True
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict]:
    """
    Analyze SemArtv2 dataset and filter samples based on criteria.
    
    Args:
        data_type: Dataset type
        output_file: Output file path for filtered data
        save_filtered: Whether to save filtered dataset
        verbose: Whether to print detailed statistics
        
    Returns:
        tuple: (full_dataset, filtered_dataset, statistics_dict)
    """
    # Load full dataset
    data_path = get_data_path(data_type)
    print(f"Loading dataset from: {data_path}")
    
    if data_type == "SemArtv2":
        data = pd.read_csv(data_path, encoding='latin1', delimiter=';')
    else:
        raise ValueError(f"Unsupported data_type: {data_type}")
    
    print(f"Loaded {len(data)} total samples")
    
    # Analyze each sample
    results = []
    statistics = {
        'total_samples': len(data),
        'rich_metadata_count': 0,
        'informative_description_count': 0,
        'multiple_perspectives_count': 0,
        'both_criteria_count': 0,
        'all_three_criteria_count': 0,
        'metadata_field_stats': {},
        'description_stats': {
            'avg_length': 0,  # Character length (for reference)
            'avg_word_count': 0,  # Word count
            'min_length': float('inf'),
            'max_length': 0,
            'min_word_count': float('inf'),
            'max_word_count': 0,
            'samples_with_keywords': 0,
            'samples_with_multiple_perspectives': 0,
            'perspective_distribution': {
                'content_only': 0,
                'form_only': 0,
                'context_only': 0,
                'content_form': 0,
                'content_context': 0,
                'form_context': 0,
                'all_three': 0
            },
            'most_common_keywords': {}
        }
    }
    
    total_desc_length = 0
    total_word_count = 0
    keyword_counts = {}
    
    for idx, row in tqdm(data.iterrows(), total=len(data), desc="Analyzing samples"):
        # Check metadata
        has_rich_metadata, metadata_status = check_rich_metadata(row)
        
        # Check description
        has_informative_desc, desc_info = check_informative_description(row, data_type)
        
        # Update statistics
        if has_rich_metadata:
            statistics['rich_metadata_count'] += 1
        
        if has_informative_desc:
            statistics['informative_description_count'] += 1
        
        if desc_info['has_multiple_perspectives']:
            statistics['multiple_perspectives_count'] += 1
        
        if has_rich_metadata and has_informative_desc:
            statistics['both_criteria_count'] += 1
        
        if has_rich_metadata and has_informative_desc and desc_info['has_multiple_perspectives']:
            statistics['all_three_criteria_count'] += 1
        
        # Update description stats
        desc_length = desc_info['length']
        desc_word_count = desc_info['word_count']
        total_desc_length += desc_length
        total_word_count += desc_word_count
        statistics['description_stats']['min_length'] = min(
            statistics['description_stats']['min_length'], desc_length
        )
        statistics['description_stats']['max_length'] = max(
            statistics['description_stats']['max_length'], desc_length
        )
        statistics['description_stats']['min_word_count'] = min(
            statistics['description_stats']['min_word_count'], desc_word_count
        )
        statistics['description_stats']['max_word_count'] = max(
            statistics['description_stats']['max_word_count'], desc_word_count
        )
        
        for keyword in desc_info['found_keywords']:
            keyword_counts[keyword] = keyword_counts.get(keyword, 0) + 1
        
        if desc_info['has_semantic_keywords']:
            statistics['description_stats']['samples_with_keywords'] += 1
        
        if desc_info['has_multiple_perspectives']:
            statistics['description_stats']['samples_with_multiple_perspectives'] += 1
        
        # Track perspective distribution
        has_content = desc_info['has_content']
        has_form = desc_info['has_form']
        has_context = desc_info['has_context']
        
        if has_content and not has_form and not has_context:
            statistics['description_stats']['perspective_distribution']['content_only'] += 1
        elif has_form and not has_content and not has_context:
            statistics['description_stats']['perspective_distribution']['form_only'] += 1
        elif has_context and not has_content and not has_form:
            statistics['description_stats']['perspective_distribution']['context_only'] += 1
        elif has_content and has_form and not has_context:
            statistics['description_stats']['perspective_distribution']['content_form'] += 1
        elif has_content and has_context and not has_form:
            statistics['description_stats']['perspective_distribution']['content_context'] += 1
        elif has_form and has_context and not has_content:
            statistics['description_stats']['perspective_distribution']['form_context'] += 1
        elif has_content and has_form and has_context:
            statistics['description_stats']['perspective_distribution']['all_three'] += 1
        
        # Store result
        meets_all_three = has_rich_metadata and has_informative_desc and desc_info['has_multiple_perspectives']
        results.append({
            'index': idx,
            'image_file': row.get('IMAGE_FILE', ''),
            'title': row.get('TITLE', ''),
            'author': row.get('AUTHOR', ''),
            'has_rich_metadata': has_rich_metadata,
            'has_informative_description': has_informative_desc,
            'meets_both_criteria': has_rich_metadata and has_informative_desc,
            'meets_all_three_criteria': meets_all_three,
            'metadata_status': metadata_status,
            'description_info': desc_info
        })
    
    # Calculate averages
    if len(data) > 0:
        statistics['description_stats']['avg_length'] = total_desc_length / len(data)
        statistics['description_stats']['avg_word_count'] = total_word_count / len(data)
    
    # Most common keywords
    sorted_keywords = sorted(keyword_counts.items(), key=lambda x: x[1], reverse=True)
    statistics['description_stats']['most_common_keywords'] = dict(sorted_keywords[:20])
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    
    # Filter samples that meet all three criteria (metadata + description + perspectives)
    filtered_indices = results_df[results_df['meets_all_three_criteria'] == True]['index'].tolist()
    filtered_data = data.iloc[filtered_indices].copy()
    
    # Print statistics
    if verbose:
        print("\n" + "="*80)
        print("DATASET ANALYSIS RESULTS")
        print("="*80)
        print(f"\nTotal samples: {statistics['total_samples']}")
        print(f"\nRich Metadata Criteria:")
        print(f"  - Samples with rich metadata: {statistics['rich_metadata_count']} ({statistics['rich_metadata_count']/statistics['total_samples']*100:.1f}%)")
        
        print(f"\nInformative Description Criteria:")
        print(f"  - Samples with informative descriptions (words > 100 + keywords + context+content): {statistics['informative_description_count']} ({statistics['informative_description_count']/statistics['total_samples']*100:.1f}%)")
        print(f"  - Average description length: {statistics['description_stats']['avg_length']:.1f} characters / {statistics['description_stats']['avg_word_count']:.1f} words")
        print(f"  - Min/Max length: {statistics['description_stats']['min_length']} / {statistics['description_stats']['max_length']} characters")
        print(f"  - Min/Max word count: {statistics['description_stats']['min_word_count']:.0f} / {statistics['description_stats']['max_word_count']:.0f} words")
        print(f"  - Samples with semantic keywords: {statistics['description_stats']['samples_with_keywords']} ({statistics['description_stats']['samples_with_keywords']/statistics['total_samples']*100:.1f}%)")
        print(f"  - Samples with multiple perspectives (context AND content): {statistics['multiple_perspectives_count']} ({statistics['multiple_perspectives_count']/statistics['total_samples']*100:.1f}%)")
        
        print(f"\nPerspective Distribution:")
        dist = statistics['description_stats']['perspective_distribution']
        print(f"  - Content only: {dist['content_only']}")
        print(f"  - Form only: {dist['form_only']}")
        print(f"  - Context only: {dist['context_only']}")
        print(f"  - Content + Form: {dist['content_form']}")
        print(f"  - Content + Context: {dist['content_context']}")
        print(f"  - Form + Context: {dist['form_context']}")
        print(f"  - All three (Content + Form + Context): {dist['all_three']}")
        
        print(f"\nCombined Criteria:")
        print(f"  - Samples meeting BOTH criteria (metadata + description): {statistics['both_criteria_count']} ({statistics['both_criteria_count']/statistics['total_samples']*100:.1f}%)")
        print(f"  - Samples meeting ALL THREE criteria (metadata + description + perspectives): {statistics['all_three_criteria_count']} ({statistics['all_three_criteria_count']/statistics['total_samples']*100:.1f}%)")
        
        print(f"\nMost Common Semantic Keywords:")
        for keyword, count in list(statistics['description_stats']['most_common_keywords'].items())[:10]:
            print(f"  - '{keyword}': {count} occurrences")
        
        print("\n" + "="*80)
    
    # Save filtered dataset
    if save_filtered and len(filtered_data) > 0:
        if output_file is None:
            output_file = f"semartv2_filtered_{len(filtered_data)}_samples.csv"
        
        output_path = Path(__file__).parent / output_file
        filtered_data.to_csv(output_path, index=False, encoding='utf-8', sep=';')
        print(f"\n✅ Saved filtered dataset ({len(filtered_data)} samples) to: {output_path}")
        
        # Also save statistics
        stats_file = output_path.with_suffix('.json')
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(statistics, f, indent=2, ensure_ascii=False)
        print(f"✅ Saved statistics to: {stats_file}")
        
        # Save filtered indices for easy reference
        indices_file = output_path.parent / f"{output_path.stem}_indices.json"
        with open(indices_file, 'w', encoding='utf-8') as f:
            json.dump({
                'filtered_indices': filtered_indices,
                'total_filtered': len(filtered_indices),
                'criteria': {
                    'rich_metadata': 'Non-empty: author, timeframe, technique, tags',
                    'informative_description': 'Word count > 100 words AND contains semantic keywords AND has context+content',
                    'multiple_perspectives': 'Has at least context AND content perspectives (form is optional)'
                }
            }, f, indent=2)
        print(f"✅ Saved filtered indices to: {indices_file}")
    
    return data, filtered_data, statistics


def main():
    parser = argparse.ArgumentParser(
        description="Analyze and filter SemArtv2 dataset for ArtCoT-QA generation"
    )
    parser.add_argument(
        '--data_type',
        type=str,
        default="SemArtv2",
        choices=["SemArtv2"],
        help='Dataset type'
    )
    parser.add_argument(
        '--output_file',
        type=str,
        default=None,
        help='Output CSV file path for filtered data'
    )
    parser.add_argument(
        '--no_save',
        action='store_true',
        help='Do not save filtered dataset'
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress verbose output'
    )
    
    args = parser.parse_args()
    
    # Run analysis
    full_data, filtered_data, stats = analyze_semart_dataset(
        data_type=args.data_type,
        output_file=args.output_file,
        save_filtered=not args.no_save,
        verbose=not args.quiet
    )
    
    print(f"\n✅ Analysis complete!")
    print(f"   Total samples: {len(full_data)}")
    print(f"   Filtered samples: {len(filtered_data)}")
    print(f"   Filter rate: {len(filtered_data)/len(full_data)*100:.1f}%")


if __name__ == "__main__":
    main()
