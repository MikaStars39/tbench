import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import pandas as pd

from src.embd import DTW
from src.template import template_sim


def parse_args():
    parser = argparse.ArgumentParser(description="Combine template similarity and DTW analysis.")
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("outputs/20251124_110408/metadata.json"),
        help="Path to metadata.json describing all model outputs.",
    )
    parser.add_argument(
        "--figure-path",
        type=Path,
        default=None,
        help="Optional path for the generated scatter figure.",
    )
    return parser.parse_args()


def load_metadata(metadata_path: Path) -> Dict:
    with metadata_path.open("r") as f:
        return json.load(f)


def load_responses(metadata: Dict[str, Dict[str, str]]) -> Dict[str, List[str]]:
    dataset = {}
    for model_name, info in metadata.items():
        output_path = Path(info["output_file"])
        with output_path.open("r") as f:
            records = json.load(f)
        dataset[model_name] = [item.get("response", "") for item in records]
    return dataset


def build_similarity_summary(
    reference_model: str,
    other_models: List[str],
    template_df: pd.DataFrame,
    dtw_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for model in other_models:
        template_score = float(template_df.loc[reference_model, model])
        dtw_distance = float(dtw_df.loc[reference_model, model])
        dtw_similarity = 1.0 / (1.0 + dtw_distance)  # convert distance to similarity
        rows.append(
            {
                "model": model,
                "template_similarity": template_score,
                "dtw_distance": dtw_distance,
                "dtw_similarity": dtw_similarity,
            }
        )
    return pd.DataFrame(rows)


def plot_similarity(
    summary_df: pd.DataFrame,
    reference_model: str,
    output_path: Path,
):
    plt.figure(figsize=(8, 6))
    plt.scatter(
        summary_df["template_similarity"],
        summary_df["dtw_similarity"],
        s=120,
        color="#4C72B0",
    )
    for _, row in summary_df.iterrows():
        plt.text(
            row["template_similarity"] + 0.01,
            row["dtw_similarity"] + 0.01,
            row["model"],
            fontsize=10,
        )
    plt.xlabel(f"Template similarity vs {reference_model}")
    plt.ylabel(f"DTW similarity vs {reference_model}")
    plt.title("Model similarity comparison (template vs DTW)")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.xlim(0, 1.05)
    plt.ylim(0, 1.05)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    args = parse_args()

    metadata = load_metadata(args.metadata)
    model_names = list(metadata.keys())
    reference_model = model_names[0]
    other_models = model_names[1:]

    # Template similarity matrices
    template_df, cosine_df = template_sim(metadata)

    # DTW similarity
    dataset = load_responses(metadata)
    dtw_results, _ = DTW().analyze_hivemind_scale(dataset)

    summary_df = build_similarity_summary(reference_model, other_models, template_df, dtw_results)

    figure_path = (
        args.figure_path
        if args.figure_path
        else args.metadata.parent / f"{reference_model}_similarity.png"
    )
    plot_similarity(summary_df, reference_model, figure_path)

    print("相似度概要：")
    print(summary_df)
    print(f"图像已保存至: {figure_path}")


if __name__ == "__main__":
    main()