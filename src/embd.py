import re

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
from tqdm import tqdm 

from vllm import LLM

class DTW:
    def __init__(self):
        self.embd_model = LLM(model="Qwen/Qwen3-Embedding-4B", task="embed")

    @staticmethod
    def _cosine_distance(v1, v2):
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        return 1.0 - (dot / norm) if norm > 0 else 1.0

    def _compute_dtw(self, seq_a, seq_b):
        """
        Compute DTW distance between two sequences.
        For speed, a fast-track can be added: return a penalty if length difference is too large.
        """
        n, m = len(seq_a), len(seq_b)
        if n == 0 or m == 0:
            return 100.0  # Penalty for empty thinking
        
        dtw = np.full((n + 1, m + 1), float('inf'))
        dtw[0, 0] = 0
        
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = self._cosine_distance(seq_a[i-1], seq_b[j-1])
                dtw[i, j] = cost + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])
        
        # Normalize distance: divide by path length to prevent longer sequences from having larger distances
        return dtw[n, m] / (n + m)

    def analyze_hivemind_scale(self, dataset: Dict[str, List[str]]) -> Tuple[pd.DataFrame, List[Dict]]:

        model_names = list(dataset.keys())
        num_samples = len(dataset[model_names[0]])

        # --- Phase 1: Pre-compute all thinking trajectories ---
        # This step is the most time-consuming; consider caching with pickle
        print("\n[Phase 1] Extract and vectorize thinking trajectories...")
        trajectories = {name: [] for name in model_names}
        
        for name in model_names:
            print(f"  -> Processing {name}...")
            for text in tqdm(dataset[name], total=num_samples, unit="sample"):
                match = re.search(r'<think>(.*?)</think>', text, re.DOTALL)
                content = match.group(1) if match else ""
                # Filter empty lines, keep meaningful steps
                steps = [line.strip() for line in content.split('\n') if len(line.strip()) > 5]
                
                if not steps:
                    trajectories[name].append([np.zeros(384)])  # Avoid empty trajectory
                    continue

                outputs = self.embd_model.embed(steps)
                embeddings = []
                for output in outputs:
                    # vLLM returns a list of EmbeddingOutput objects per request; take the first
                    if not output.outputs:
                        embeddings.append(np.zeros(384))
                        continue
                    vector = np.asarray(output.outputs[0].embedding, dtype=np.float32)
                    embeddings.append(vector)
                trajectories[name].append(embeddings)

        # --- Phase 2: Pairwise ATD (Average Trajectory Distance) ---
        print("\n[Phase 2] Compute inter-model thinking homogeneity (Pairwise DTW)...")
        
        # Initialize result matrix
        results_matrix = pd.DataFrame(index=model_names, columns=model_names, dtype=float)
        detailed_logs = []  # Store questions with largest divergence

        for i in range(len(model_names)):
            for j in range(i + 1, len(model_names)):
                name_a = model_names[i]
                name_b = model_names[j]
                
                total_distance = 0
                distances = []
                
                # Iterate over 500 questions
                for k in range(num_samples):
                    traj_a = trajectories[name_a][k]
                    traj_b = trajectories[name_b][k]
                    
                    # Core: compute thinking distance for question k
                    dist = self._compute_dtw(traj_a, traj_b)
                    total_distance += dist
                    distances.append(dist)

                    # Log outliers: large differences may be interesting
                    if dist > 0.5:  # Threshold adjustable
                        detailed_logs.append({
                            "Pair": f"{name_a} vs {name_b}",
                            "Question_ID": k,
                            "Distance": dist,
                            "Type": "High Divergence"
                        })

                # Compute ATD
                avg_dist = total_distance / num_samples
                results_matrix.loc[name_a, name_b] = avg_dist
                results_matrix.loc[name_b, name_a] = avg_dist
                print(f"  >> {name_a} vs {name_b}: ATD = {avg_dist:.4f}")

        # Fill diagonal with 0
        np.fill_diagonal(results_matrix.values, 0)

        return results_matrix, detailed_logs

if __name__ == "__main__":
    dataset = {
        "Model_O1": ["<think>...</think>"],
        "Model_R1": ["<think>...</think>"],
        "Model_QwQ": ["<think>...</think>"]
    }
    results_matrix, detailed_logs = DTW().analyze_hivemind_scale(dataset)
    print(results_matrix)
    print(detailed_logs)
