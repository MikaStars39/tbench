from transformers import AutoTokenizer, AutoModelForImageTextToText
from typing import List, Tuple, Dict
import torch

def extract_top_k_entropy_tokens(
    texts: List[str],
    model_name: str,
    k: int = 10,
    batch_size: int = 8
) -> List[List[Tuple[str, float]]]:
    """
    Extract top-k highest entropy tokens from a list of strings using transformers.
    
    Args:
        texts: List of input strings
        model_name: HuggingFace model identifier
        k: Number of top entropy tokens to extract per text
        batch_size: Batch size for inference
    
    Returns:
        List of lists containing (token, entropy) tuples for each input text
    """
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    results = []
    
    # Process in batches
    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i+batch_size]

        # only extract before </think>
        batch_texts = [text.split("</think>")[0] for text in batch_texts]

        # Tokenize batch
        inputs = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048
        ).to(model.device)
        
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits  # [batch, seq_len, vocab]
        
        # Process each sequence in batch
        for b in range(len(batch_texts)):
            seq_len = (inputs.attention_mask[b] == 1).sum().item()
            seq_logits = logits[b, :seq_len-1]  # Exclude last position
            
            token_entropy_pairs = []
            for pos, logit in enumerate(seq_logits):
                # Convert logits to probabilities
                probs = torch.softmax(logit, dim=-1)
                log_probs = torch.log(probs + 1e-10)
                entropy = -torch.sum(probs * log_probs).item()
                
                # Get token string
                token_id = torch.argmax(logit).item()
                token = tokenizer.decode([token_id], skip_special_tokens=True)
                
                # Filter out empty or special tokens
                if token.strip():
                    token_entropy_pairs.append((token, entropy))
            
            # Get top-k highest entropy tokens
            top_k = sorted(token_entropy_pairs, key=lambda x: x[1], reverse=True)[:k]
            results.append([tok for tok, _ in top_k])
    
    return results

def calculate_jaccard_distances(list_of_lists):
    """
    Calculates the Jaccard distance between the first list (reference)
    and every other list in the input.

    Args:
        list_of_lists (list[list[str]]): A list containing multiple lists of strings. 
                                         The first element is the target.

    Returns:
        list[float]: A list of distances corresponding to the comparison 
                     between the first list and the subsequent lists.
    """
    
    # 1. Basic validation to ensure we have at least a reference list
    if not list_of_lists:
        return []
    
    # 2. Convert the reference list (first element) to a set for O(1) lookups
    #    and to handle set operations (intersection/union).
    reference_set = set(list_of_lists[0])
    
    distances = []
    
    # 3. Iterate through the rest of the lists (starting from index 1)
    for i in range(1, len(list_of_lists)):
        current_list = list_of_lists[i]
        current_set = set(current_list)
        
        # 4. Calculate Intersection (elements present in both)
        intersection = reference_set.intersection(current_set)
        
        # 5. Calculate Union (all unique elements from both)
        union = reference_set.union(current_set)
        
        # 6. Calculate Jaccard Distance
        #    Jaccard Index = (Intersection Count) / (Union Count)
        #    Jaccard Distance = 1 - Jaccard Index
        
        union_len = len(union)
        
        if union_len == 0:
            # Handle edge case where both sets are empty (distance is 0, as they are identical)
            dist = 0.0
        else:
            similarity = len(intersection) / union_len
            dist = 1.0 - similarity
            
        distances.append(dist)
        
    return distances

def entropy(
    dataset: dict,
    k: int,
) -> Dict[str, float]:
    model_names = list(dataset.keys())
    entropy_tokens = []
    
    for model_name, texts in dataset.items():
        tokens = extract_top_k_entropy_tokens(texts, model_name, k=k)
        # Flatten across all texts for this model
        flat_tokens = [tok for text_tokens in tokens for tok in text_tokens]
        entropy_tokens.append(flat_tokens)
    
    jaccard_distances = calculate_jaccard_distances(entropy_tokens)
    
    # Build dict with model_name: distance
    return {model_names[i+1]: jaccard_distances[i] 
            for i in range(len(jaccard_distances))}

if __name__ == "__main__":
    dataset = {
        "Qwen/Qwen3-VL-8B-Thinking": ["text_1", "text_2", "text_3"],
        "baidu/ERNIE-4.5-VL-28B-A3B-Thinking": ["text_1", "text_2", "text_3"],
    }
    print(entropy(dataset, k=1))
