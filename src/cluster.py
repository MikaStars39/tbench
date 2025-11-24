import json
import fire
import re
import os
from collections import Counter
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.manifold import MDS
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Optional


def extract_string_after_newline(text: str) -> str:
    """
    Extract string after \n, keeping only letters (a-z, A-Z) and spaces,
    stop at any other character.
    
    Examples:
    - "\n\nThus, I will..." -> "Thus"
    - "\nI cannot do 1 + 2" -> "I cannot do"
    """
    # Match one or more newlines followed by letters and spaces
    pattern = r'\n+([a-zA-Z ]+)'
    match = re.search(pattern, text)
    
    if match:
        # Return matched content, strip leading/trailing spaces
        return match.group(1).strip()
    return ""


def extract_filler_phrases_from_outputs(output_file: str) -> Dict[str, int]:
    """
    Extract filler phrases from model output JSON file.
    
    Args:
        output_file: Path to JSON file containing model outputs with "text" field
    
    Returns:
        Counter dictionary of extracted phrases
    """
    with open(output_file, "r") as f:
        outputs = json.load(f)
    
    strings = [o["text"].strip() for o in outputs]
    
    # Apply extraction function to all strings
    extracted = [extract_string_after_newline(s) for s in strings]
    
    # Filter out empty strings
    extracted_filtered = [s for s in extracted if s]
    
    # Count occurrences of each unique string
    counter = Counter(extracted_filtered)
    
    return dict(counter)


def merge_prefixes(phrases_dict):
    """
    Merge phrases sharing common prefixes into base forms.
    E.g., 'Hmm' and 'Hmm I think' -> 'Hmm'
    """
    # Sort by length - shorter phrases become base forms
    sorted_items = sorted(phrases_dict.items(), key=lambda x: len(x[0]))
    merged = {}
    
    for phrase, count in sorted_items:
        # Check if this phrase extends any existing base
        base = None
        for existing_base in merged:
            # Match if phrase starts with base followed by space/comma
            if phrase.startswith(existing_base) and (
                len(phrase) == len(existing_base) or 
                phrase[len(existing_base)] in ' ,'
            ):
                base = existing_base
                break
        
        if base:
            merged[base] += count
        else:
            merged[phrase] = count
    
    return merged


def cluster_filler_phrases(model_dicts, model_names, output_image_path=None):
    """
    Cluster models by filler phrase similarity using hierarchical clustering.
    Visualizes results as both a dendrogram and a 2D scatter plot.
    
    Args:
        model_dicts: List of {phrase: count} dictionaries
        model_names: List of model name strings
        output_image_path: Optional path for saving dendrogram image
    
    Returns:
        dict: Results containing linkage_matrix, distances, normalized data, and vocab
    """
    # Step 1: Merge prefixes and normalize frequencies
    normalized = []
    merged_counts = []
    for d in model_dicts:
        merged = merge_prefixes(d)
        total = sum(merged.values())
        normalized.append({k: v/total for k, v in merged.items()})
        merged_counts.append(merged)
    
    # Step 2: Build common vocabulary and convert to vectors
    vocab = sorted(set().union(*[m.keys() for m in normalized]))
    vectors = np.array([[m.get(phrase, 0) for phrase in vocab] 
                        for m in normalized])
    
    # Step 3: Compute distances and perform hierarchical clustering
    distances = pdist(vectors, metric='cosine')
    linkage_matrix = linkage(distances, method='average')
    
    # Step 4: Get cluster assignments (cut tree at reasonable height)
    # Use 2-3 clusters based on number of models
    n_clusters = min(3, max(2, len(model_names) // 2))
    cluster_labels = fcluster(linkage_matrix, n_clusters, criterion='maxclust')
    
    # Step 5: Create 2D projection using MDS
    distance_matrix = squareform(distances)
    mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42)
    coords_2d = mds.fit_transform(distance_matrix)
    
    # Step 6: Visualize as dendrogram
    plt.figure(figsize=(10, 5))
    dendrogram(linkage_matrix, labels=model_names, orientation='top')
    plt.title('Model Clustering by Filler Phrase Similarity (Dendrogram)')
    plt.ylabel('Cosine Distance')
    plt.xlabel('Models')
    plt.tight_layout()
    
    # Save dendrogram
    if output_image_path is None:
        output_image_path = f"data/dendrogram_{'_and_'.join(model_names)}.png"
    plt.savefig(output_image_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Step 7: Visualize as 2D scatter plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Define colors for clusters
    colors = plt.cm.Set2(np.linspace(0, 1, n_clusters))
    
    # Plot points with cluster colors
    for i, (name, cluster_id) in enumerate(zip(model_names, cluster_labels)):
        color = colors[cluster_id - 1]  # cluster_id starts from 1
        ax.scatter(coords_2d[i, 0], coords_2d[i, 1], 
                  c=[color], s=300, alpha=0.7, edgecolors='black', linewidth=2)
        
        # Add model name labels
        ax.annotate(name, (coords_2d[i, 0], coords_2d[i, 1]),
                   fontsize=10, ha='center', va='center', weight='bold')
    
    # Draw lines connecting models within same cluster
    for cluster_id in range(1, n_clusters + 1):
        cluster_mask = cluster_labels == cluster_id
        cluster_coords = coords_2d[cluster_mask]
        
        if len(cluster_coords) > 1:
            # Connect all pairs within cluster with light lines
            for i in range(len(cluster_coords)):
                for j in range(i + 1, len(cluster_coords)):
                    ax.plot([cluster_coords[i, 0], cluster_coords[j, 0]],
                           [cluster_coords[i, 1], cluster_coords[j, 1]],
                           'k-', alpha=0.15, linewidth=1)
    
    ax.set_title('Model Similarity Map (2D Projection)', fontsize=14, weight='bold')
    ax.set_xlabel('MDS Dimension 1', fontsize=11)
    ax.set_ylabel('MDS Dimension 2', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal', adjustable='box')
    plt.tight_layout()
    
    # Save 2D plot
    scatter_path = output_image_path.replace('.png', '_2d.png')
    plt.savefig(scatter_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Prepare results
    results = {
        "linkage_matrix": linkage_matrix.tolist(),
        "distance_matrix": distances.tolist(),
        "model_names": model_names,
        "cluster_labels": cluster_labels.tolist(),
        "coords_2d": coords_2d.tolist(),
        "vocabulary": vocab,
        "normalized_frequencies": [
            {phrase: normalized[i].get(phrase, 0) for phrase in vocab}
            for i in range(len(model_names))
        ],
        "merged_phrase_counts": merged_counts,
        "output_image_path": output_image_path,
        "output_2d_image_path": scatter_path
    }
    
    return results


def analyze_outputs(
    output_files: List[str],
    model_names: Optional[List[str]] = None,
    output_image: str = None,
    output_json: str = "data/clustering_results.json",
    save_counters: bool = True,
    counter_dir: str = "data"
):
    """
    Analyze model outputs by extracting filler phrases and performing clustering.
    This is the main entry point that processes raw output JSON files.
    
    Args:
        output_files: List of paths to JSON files containing model outputs
        model_names: List of model names (if None, derived from filenames)
        output_image: Path to save dendrogram image (if None, auto-generated)
        output_json: Path to save clustering results as JSON
        save_counters: Whether to save extracted phrase counters
        counter_dir: Directory to save counter JSON files
    
    Example:
        python cluster.py analyze_outputs \
            --output_files outputs_model1.json outputs_model2.json outputs_model3.json \
            --model_names model1 model2 model3 \
            --output_image results/dendrogram.png \
            --output_json results/clustering.json
    """
    # Extract filler phrases from each output file
    print("Extracting filler phrases from output files...")
    model_dicts = []
    counter_files = []
    
    for i, filepath in enumerate(output_files):
        print(f"  Processing {filepath}...")
        counter = extract_filler_phrases_from_outputs(filepath)
        model_dicts.append(counter)
        
        # Save counter if requested
        if save_counters:
            base_name = os.path.splitext(os.path.basename(filepath))[0]
            counter_file = os.path.join(counter_dir, f"counter_{base_name}.json")
            os.makedirs(counter_dir, exist_ok=True)
            with open(counter_file, "w", encoding="utf-8") as f:
                json.dump(counter, f, ensure_ascii=False, indent=2)
            counter_files.append(counter_file)
            print(f"    Saved counter to {counter_file}")
        
        print(f"    Extracted {len(counter)} unique phrases from {sum(counter.values())} total occurrences")
    
    # Generate model names if not provided
    if model_names is None:
        model_names = [
            os.path.splitext(os.path.basename(f))[0].replace("outputs_", "")
            for f in output_files
        ]
    
    print(f"\nPerforming hierarchical clustering on {len(model_names)} models...")
    
    # Run clustering
    results = cluster_filler_phrases(model_dicts, model_names, output_image)
    
    # Save results to JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Dendrogram saved to: {results['output_image_path']}")
    print(f"✓ 2D scatter plot saved to: {results['output_2d_image_path']}")
    print(f"✓ Results saved to: {output_json}")
    if save_counters:
        print(f"✓ Counter files saved to: {counter_dir}/")
    print(f"\nClustering Summary:")
    print(f"  - Number of models: {len(model_names)}")
    print(f"  - Number of clusters: {len(set(results['cluster_labels']))}")
    print(f"  - Vocabulary size: {len(results['vocabulary'])}")
    print(f"  - Distance metric: Cosine")
    print(f"  - Linkage method: Average")
    
    return results


def run_clustering(
    counter_files: List[str],
    model_names: Optional[List[str]] = None,
    output_image: str = None,
    output_json: str = "data/clustering_results.json"
):
    """
    Run hierarchical clustering on pre-computed filler phrase counters.
    Use this if you already have counter JSON files.
    
    Args:
        counter_files: List of paths to JSON files containing phrase counters
        model_names: List of model names (if None, derived from filenames)
        output_image: Path to save dendrogram image (if None, auto-generated)
        output_json: Path to save clustering results as JSON
    
    Example:
        python cluster.py run_clustering \
            --counter_files counter_model1.json counter_model2.json \
            --model_names model1 model2 \
            --output_image results/dendrogram.png \
            --output_json results/clustering.json
    """
    # Load counter data
    model_dicts = []
    for filepath in counter_files:
        with open(filepath, "r") as f:
            model_dicts.append(json.load(f))
    
    # Generate model names if not provided
    if model_names is None:
        model_names = [
            os.path.splitext(os.path.basename(f))[0].replace("counter_", "")
            for f in counter_files
        ]
    
    # Run clustering
    results = cluster_filler_phrases(model_dicts, model_names, output_image)
    
    # Save results to JSON
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"✓ Dendrogram saved to: {results['output_image_path']}")
    print(f"✓ 2D scatter plot saved to: {results['output_2d_image_path']}")
    print(f"✓ Results saved to: {output_json}")
    print(f"\nClustering Summary:")
    print(f"  - Number of models: {len(model_names)}")
    print(f"  - Number of clusters: {len(set(results['cluster_labels']))}")
    print(f"  - Vocabulary size: {len(results['vocabulary'])}")
    print(f"  - Distance metric: Cosine")
    print(f"  - Linkage method: Average")
    
    return results


if __name__ == "__main__":
    fire.Fire({
        'analyze_outputs': analyze_outputs,
        'run_clustering': run_clustering,
    })