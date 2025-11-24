import json
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import Dict, List, Any, Optional
import os
import fire
from collections import defaultdict
import numpy as np


def calculate_token_entropies(model_path: str, texts: List[str], device: str = "auto") -> Dict[str, List[float]]:
    """
    Calculate entropy for each token in the given texts using the specified model.

    Args:
        model_path: Path to the HuggingFace model
        texts: List of text strings to calculate entropies for
        device: Device to run inference on ('auto', 'cpu', 'cuda', etc.)

    Returns:
        Dictionary mapping text to list of token entropies
    """
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True)

    # Set pad token if not exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Determine device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model.to(device)
    model.eval()

    entropies_dict = {}

    with torch.no_grad():
        for text in texts:
            # Tokenize input
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True).to(device)

            # Forward pass to get logits
            outputs = model(**inputs, return_dict=True)
            logits = outputs.logits  # Shape: (batch_size, seq_len, vocab_size)

            # Calculate probabilities
            probs = F.softmax(logits, dim=-1)  # Shape: (batch_size, seq_len, vocab_size)

            # Calculate entropy for each token position
            # Entropy = -sum(p * log(p)) for each position
            entropies = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)  # Shape: (batch_size, seq_len)

            # Convert to list and store
            entropies_dict[text] = entropies[0].cpu().tolist()  # Take first (only) batch

    return entropies_dict


def get_top_entropy_tokens(tokenizer: AutoTokenizer, text: str, entropies: List[float], top_k: int) -> List[str]:
    """
    Get the top-k tokens with highest entropy from the text.

    Args:
        tokenizer: The tokenizer used to tokenize the text
        text: The original text
        entropies: List of entropy values for each token position
        top_k: Number of top entropy tokens to return

    Returns:
        List of token strings with highest entropy
    """
    # Tokenize to get token positions
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text, add_special_tokens=False)

    # Ensure lengths match (sometimes they don't due to special tokens)
    min_len = min(len(entropies), len(token_ids))
    entropies = entropies[:min_len]
    token_ids = token_ids[:min_len]

    # Get indices of top-k highest entropy positions
    top_indices = np.argsort(entropies)[-top_k:][::-1]  # Sort descending

    # Convert token IDs back to strings
    top_tokens = [tokenizer.decode([token_ids[i]]) for i in top_indices]

    return top_tokens


def calculate_token_set_distance(set1: set, set2: set) -> float:
    """
    Calculate Jaccard distance between two token sets.

    Args:
        set1: First set of tokens
        set2: Second set of tokens

    Returns:
        Jaccard distance (1 - Jaccard similarity)
    """
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))

    if union == 0:
        return 0.0

    jaccard_similarity = intersection / union
    return 1.0 - jaccard_similarity


def calculate_entropy_analysis(
    metadata_path: str,
    output_dir: str,
    reference_model: str,
    top_k: int = 10,
    device: str = "auto"
):
    """
    Perform entropy analysis on model outputs.

    Args:
        metadata_path: Path to metadata.json file
        output_dir: Directory containing the output files
        reference_model: Name of the reference model for distance calculation
        top_k: Number of top entropy tokens to extract per model
        device: Device for inference ('auto', 'cpu', 'cuda', etc.)
    """
    # Load metadata
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print(f"Loaded metadata for {len(metadata)} models: {list(metadata.keys())}")

    # Load all model outputs
    model_outputs = {}
    model_paths = {}  # Store model paths for entropy calculation
    all_texts = []  # Collect all texts for batch processing

    for model_name, model_info in metadata.items():
        if isinstance(model_info, dict):
            output_file = model_info["output_file"]
            model_paths[model_name] = model_info["model_path"]
        else:
            # Backward compatibility with old format
            output_file = model_info
            model_paths[model_name] = model_name  # Fallback

        output_path = os.path.join(output_dir, output_file)
        with open(output_path, "r", encoding="utf-8") as f:
            outputs = json.load(f)
            # Extract complete outputs
            texts = [item["complete_output"] for item in outputs]
            model_outputs[model_name] = texts
            all_texts.extend(texts)

        print(f"Loaded {len(texts)} outputs for model: {model_name}")

    # Calculate entropies for each model
    model_entropies = {}
    model_top_tokens = {}

    for model_name, texts in model_outputs.items():
        print(f"Calculating entropies for model: {model_name}")

        # Get model path
        model_path = model_paths[model_name]

        # Calculate entropies for this model's outputs
        entropies_dict = calculate_token_entropies(model_path, texts, device)

        # Extract top-k entropy tokens for each text
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

        text_top_tokens = []
        for text in texts:
            if text in entropies_dict:
                top_tokens = get_top_entropy_tokens(tokenizer, text, entropies_dict[text], top_k)
                text_top_tokens.append(top_tokens)

        model_top_tokens[model_name] = text_top_tokens
        model_entropies[model_name] = entropies_dict

    # Calculate distances to reference model
    if reference_model not in model_top_tokens:
        raise ValueError(f"Reference model '{reference_model}' not found in metadata")

    reference_tokens = set()
    for tokens_list in model_top_tokens[reference_model]:
        reference_tokens.update(tokens_list)

    distances = {}
    for model_name, tokens_lists in model_top_tokens.items():
        if model_name == reference_model:
            distances[model_name] = 0.0
            continue

        model_tokens = set()
        for tokens_list in tokens_lists:
            model_tokens.update(tokens_list)

        distance = calculate_token_set_distance(reference_tokens, model_tokens)
        distances[model_name] = distance

    # Save results back to metadata
    updated_metadata = metadata.copy()
    updated_metadata["entropy_analysis"] = {
        "reference_model": reference_model,
        "top_k": top_k,
        "model_top_tokens": model_top_tokens,
        "distances_to_reference": distances,
        "model_entropies": model_entropies
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(updated_metadata, f, ensure_ascii=False, indent=2)

    print(f"Entropy analysis completed. Results saved to: {metadata_path}")
    print(f"Reference model: {reference_model}")
    print("Distances to reference model:")
    for model, distance in distances.items():
        print(f"  {model}: {distance:.4f}")


if __name__ == "__main__":
    fire.Fire(calculate_entropy_analysis)
