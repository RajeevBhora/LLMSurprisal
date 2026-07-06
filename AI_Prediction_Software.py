import sys
import torch
import numpy as np
from scipy.io import savemat
import google.generativeai as genai
from typing import List, Dict, Any
import os
from dotenv import load_dotenv
import time
from google.api_core import retry

# Load environment variables
load_dotenv()

# Note: Install required packages using:
# pip install google-generativeai python-dotenv

def load_words(txt_path: str) -> List[str]:
    """Load words from a text file."""
    with open(txt_path, 'r') as f:
        return f.read().strip().split()

def get_gemini_metrics(words: List[str]) -> Dict[str, Any]:
    """
    Get metrics using Gemini API for better prediction accuracy.

    Args:
        words: List of input words
    """
    print(f"🔹 Processing sentence: {' '.join(words)}", flush=True)

    # Configure Gemini API
    # It's generally recommended to use the Colab secrets manager for API keys
    # For demonstration, using direct key here, but replace with secure method
    api_key = 'AIzaSyDg34pWGdyaRmMbnMBo6VZGUEGPJFSy-Wo'
    genai.configure(api_key=api_key)

    # Use a faster model with different rate limits
    model = genai.GenerativeModel('models/gemini-1.5-flash')

    # Prepare input text with a prompt for next word prediction
    text = ' '.join(words)
    prompt = f"Given the sentence: '{text}', what are the 5 most likely next words? Return only the words, separated by spaces."

    print(f"🔹 Running Gemini inference...", flush=True)

    # Add retry logic for rate limits
    max_retries = 3
    retry_delay = 30  # seconds

    for attempt in range(max_retries):
        try:
            # Get predictions
            response = model.generate_content(
                prompt,
                generation_config={
                    'temperature': 0.7,
                    'top_p': 0.8,
                    'top_k': 40,
                    'max_output_tokens': 50,
                }
            )

            # Process response
            predictions = response.text.strip().split()
            top_preds = predictions[:5]  # Get top 5 predictions

            # Calculate metrics (simplified for demonstration)
            # These metrics are placeholders and may not be accurate without
            # true probability distributions from the model.
            surprisal = np.array([-np.log2(1/len(predictions))] * len(words)) if predictions else np.zeros(len(words))
            entropy = np.array([np.log2(len(predictions))] * len(words)) if predictions else np.zeros(len(words))
            true_probs = np.array([1/len(predictions)] * len(words)) if predictions else np.zeros(len(words))


            print(f"🔹 Done! Writing output to file...", flush=True)
            return {
                'words': np.array(words, dtype=object),
                'top_preds': np.array(top_preds, dtype=object),
                'surprisal': surprisal,
                'entropy': entropy,
                'true_probs': true_probs
            }

        except Exception as e:
            if "ResourceExhausted" in str(e) and attempt < max_retries - 1:
                print(f"Rate limit hit, waiting {retry_delay} seconds before retry...", flush=True)
                time.sleep(retry_delay)
                retry_delay *= 2  # Exponential backoff
            else:
                raise e

if __name__ == '__main__':
    # Test with sample words
    test_words = ['The', 'boy', 'went', 'to', 'the']
    word_stats = get_gemini_metrics(test_words)
    print(word_stats)

    # Original command line functionality
    # Modify to handle running in Colab notebook vs script
    if len(sys.argv) > 1 and sys.argv[1] != '-f': # Check if arguments are provided and not the Colab kernel flag
        txt_path = sys.argv[1]
        mat_out = sys.argv[2] if len(sys.argv) > 2 else 'output.mat' # Provide default mat_out if not given
        print(f"🔸 Reading input from {txt_path}", flush=True)
        words = load_words(txt_path)
    else:
        # Default behavior for running in Colab notebook
        print("🔸 Running in Colab notebook. Using default input and output paths.", flush=True)
        # Create dummy input file for demonstration if running in Colab without arguments
        txt_path = 'input.txt'
        mat_out = 'output.mat'
        try:
            with open(txt_path, 'w') as f:
                f.write('This is a sample sentence for testing.')
            words = load_words(txt_path)
        except FileNotFoundError:
             print(f"Error: Default input file '{txt_path}' not found.", flush=True)
             sys.exit(1)


    out_dict = get_gemini_metrics(words)

    savemat(mat_out, out_dict)
    print(f"✅ Saved output to {mat_out}", flush=True)
