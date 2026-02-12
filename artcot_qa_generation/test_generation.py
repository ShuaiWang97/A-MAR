"""
Test script to verify ArtCoT-QA generation setup.

Run this to test if everything is configured correctly before generating the full dataset.
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from amar.inference_utils import load_dataset, extract_painting_info
from amar.llm import bedrock_complete_if_cache
import asyncio


async def test_setup():
    """Test if setup is correct."""
    print("Testing ArtCoT-QA generation setup...")
    
    # Test 1: Load dataset
    print("\n1. Testing dataset loading...")
    try:
        data = load_dataset("SemArtv2", 1)
        print(f"   ✅ Successfully loaded dataset: {len(data)} rows")
    except Exception as e:
        print(f"   ❌ Failed to load dataset: {e}")
        return False
    
    # Test 2: Extract painting info
    print("\n2. Testing painting info extraction...")
    try:
        row = data.iloc[0]
        painting_info = extract_painting_info(row, "SemArtv2")
        print(f"   ✅ Successfully extracted info for: {painting_info.get('title', 'Unknown')}")
        print(f"   Image path: {painting_info.get('img_path', 'N/A')}")
    except Exception as e:
        print(f"   ❌ Failed to extract painting info: {e}")
        return False
    
    # Test 3: Test Bedrock connection
    print("\n3. Testing Bedrock connection...")
    try:
        response = await bedrock_complete_if_cache(
            model="us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            prompt="Say 'Hello, ArtCoT-QA!'",
        )
        print(f"   ✅ Bedrock connection successful")
        print(f"   Response: {response[:50]}...")
    except Exception as e:
        print(f"   ❌ Bedrock connection failed: {e}")
        print("   Make sure AWS credentials are configured!")
        return False
    
    print("\n✅ All tests passed! Ready to generate ArtCoT-QA dataset.")
    return True


if __name__ == "__main__":
    success = asyncio.run(test_setup())
    sys.exit(0 if success else 1)
