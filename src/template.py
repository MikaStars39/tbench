import re
from typing import List
from vllm import LLM, SamplingParams

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from itertools import combinations

import json

# ================= Configuration Area =================
# Replace this with your actual model path, e.g. "Qwen/Qwen2.5-7B-Instruct" or a local path
MODEL_PATH = "Qwen/Qwen2.5-7B-Instruct" 

# System prompt that strictly constrains the model to judge whether a segment is a thinking action
# Core logic: Action is meta-cognitive (planning, checking, pausing) and must not contain concrete data (years, numbers, specific conclusions)
JUDGE_PROMPT_TEMPLATE = """
You are a classifier. Analyze the following text segment from a chain-of-thought process.
Determine if it is a "Thinking Action".

**Criteria for YES (Thinking Action):**
- It expresses intent, planning, pausing, or checking (e.g., "Let's look at", "Wait", "Let me confirm", "So", "First").
- It is a meta-cognitive step.

**Criteria for NO (Content/Calculation):**
- It contains specific data, numbers, years, or calculation results (e.g., "In 2013", "The value is 4%", "4 + 5 = 9").
- It describes the image or facts directly (e.g., "The green dots are high").

Text segment: "{segment}"

Answer only with YES or NO.
"""
# ===========================================

def extract_and_split_think_content(response_text: str) -> List[str]:
    """
    1. Extract <think>...</think>
    2. Split by comma, period, or newline
    3. Remove empty strings
    """
    # 1. Extract think block
    match = re.search(r'<think>(.*?)</think>', response_text, re.DOTALL)
    if not match:
        return []
    
    content = match.group(1)
    
    # 2. Split (regex matches: comma, period, newline)
    # Note: delimiters will be removed
    segments = re.split(r'[,\.\n]', content)
    
    # 3. Clean and filter empty strings
    cleaned_segments = [s.strip() for s in segments if s.strip()]
    return cleaned_segments

def get_thinking_actions(model_responses: List[dict]) -> List[str]:
    """
    Main function: takes a list of responses and returns a list of extracted action sentences
    """
    
    # --- Step 1: Preprocess all data ---
    all_segments = []
    # Flatten segments for later mapping back to original text (though we only need the list here)
    for item in model_responses:
        text = item.get("response", "")
        segs = extract_and_split_think_content(text)
        all_segments.extend(segs)

    if not all_segments:
        return []

    print(f"Total segments to classify: {len(all_segments)}")
    
    # --- Step 2: Build prompts ---
    prompts = [JUDGE_PROMPT_TEMPLATE.format(segment=seg) for seg in all_segments]
    
    # --- Step 3: vLLM loading and inference ---
    # Note: In production scripts, LLM is usually initialized once outside; here it's inside for demo completeness
    # If GPU memory is tight, ensure the llm object is initialized only once
    try:
        llm = LLM(model=MODEL_PATH, tensor_parallel_size=1, trust_remote_code=True)
    except Exception as e:
        print(f"Error loading model: {e}")
        # In notebooks or when running multiple times, vLLM cannot be re-initialized; handle accordingly
        # Here we assume a standalone script run
        return []

    sampling_params = SamplingParams(temperature=0, max_tokens=5)  # Temperature 0 for determinism
    
    print("Running classification...")
    outputs = llm.generate(prompts, sampling_params)
    
    # --- Step 4: Parse results and extract ---
    thinking_actions = []
    
    for i, output in enumerate(outputs):
        generated_text = output.outputs[0].text.strip().upper()
        original_segment = all_segments[i]
        
        # Strictly match YES with regex
        # Model might output "Answer: YES" or "YES."
        if re.search(r'\bYES\b', generated_text):
            thinking_actions.append(original_segment)
            # Debug print (optional)
            # print(f"[YES] {original_segment}")
        else:
            # Debug print (optional)
            # print(f"[NO ] {original_segment}")
            pass
            
    return thinking_actions

def analyze_action_similarity(model_actions_dict, method='cosine'):
    """
    Calculates the pairwise similarity matrix for n models.
    
    Args:
        model_actions_dict (dict): Dictionary {model_name: [list_of_actions]}
        method (str): 'jaccard' (set overlap) or 'cosine' (frequency distribution)
        
    Returns:
        pd.DataFrame: A symmetric matrix of similarity scores (0 to 1).
    """
    
    model_names = list(model_actions_dict.keys())
    n = len(model_names)
    
    # Initialize an empty n x n matrix
    matrix = np.zeros((n, n))
    
    if method == 'jaccard':
        # --- Jaccard Similarity Strategy ---
        # Good for comparing unique capabilities (Sets).
        # Formula: (Intersection) / (Union)
        
        for i in range(n):
            for j in range(n):
                name_i = model_names[i]
                name_j = model_names[j]
                
                set_i = set(model_actions_dict[name_i])
                set_j = set(model_actions_dict[name_j])
                
                # Calculate intersection and union
                intersection = len(set_i.intersection(set_j))
                union = len(set_i.union(set_j))
                
                # Avoid division by zero
                score = intersection / union if union != 0 else 0.0
                matrix[i][j] = score

    elif method == 'cosine':
        # --- Cosine Similarity Strategy ---
        # Good for comparing the frequency/count of actions (Vectors).
        
        # 1. Convert lists of actions into space-separated strings
        corpus = [" ".join(actions) for actions in model_actions_dict.values()]
        
        # 2. Vectorize: Count occurrences of each action token
        vectorizer = CountVectorizer()
        X = vectorizer.fit_transform(corpus)
        
        # 3. Compute Cosine Similarity matrix directly
        matrix = cosine_similarity(X)
        
    else:
        raise ValueError("Method must be 'jaccard' or 'cosine'")

    # Convert numpy matrix to a readable Pandas DataFrame
    df_similarity = pd.DataFrame(matrix, index=model_names, columns=model_names)
    return df_similarity

def template_sim(
    inputs: dict
):
    dicts = {}
    # if inputs is dict
    for model_name, json_name in inputs.items():
        with open(json_name["output_file"], "r") as f:
            data = json.load(f)
        actions = get_thinking_actions(data)
        dicts[model_name] = actions
    
    jaccard_similarity = analyze_action_similarity(
        dicts, method='jaccard')
    cosine_similarity = analyze_action_similarity(dicts, method='cosine')
    return jaccard_similarity, cosine_similarity

