import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


PLOT_COLORS = {
    "Epithelium": "#1f77b4",
    "Nerve": "#2ca02c",
    "Stroma": "#ff7f0e",
    "Endothelium": "#d62728",
    "HRT2": "#4c78a8",
    "HRT3": "#f58518",
    "Endothelium_Suitable": "#2ca02c",
    "Endothelium_Unsuitable": "#d62728",
    "Endothelium_Usability_Uncertain": "#ff7f0e",
    "Borderline_or_transition": "#9467bd",
    "Not_Endothelium": "#8c564b",
    "Uncertain_anatomy": "#7f7f7f",
}

DEFAULT_COLOR_COLUMNS = [
    "true_layer",
    "predicted_layer",
    "siraj_qc_label",
    "device",
    "source_tag",
    "image_type",
    "inferred_laterality",
    "patient_sex",
]


def get_embedding_columns(df):
    cols = [col for col in df.columns if col.startswith("emb_")]
    if not cols:
        raise ValueError("No embedding columns found. Expected columns named emb_000, emb_001, ...")
    return cols


def save_json(data, path):
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def safe_name(value):
    text = str(value)
    keep = []
    for char in text:
        if char.isalnum() or char in ("-", "_", "."):
            keep.append(char)
        else:
            keep.append("_")
    return "".join(keep).strip("_") or "unknown"


def get_values_for_plot(df, color_col, max_categories):
    if color_col not in df.columns:
        return pd.Series(["all"] * len(df), index=df.index), []

    values = df[color_col].fillna("unknown").astype(str)
    counts = values.value_counts()
    if len(counts) <= max_categories:
        return values, sorted(values.unique())

    keep = set(counts.head(max_categories - 1).index)
    collapsed = values.where(values.isin(keep), other="other")
    return collapsed, sorted(collapsed.unique())


def make_scatter(
    df,
    x_col,
    y_col,
    color_col,
    title,
    output_path,
    highlight_mask=None,
    highlight_label="highlighted cases",
    max_categories=12,
):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, unique_values = get_values_for_plot(df, color_col, max_categories)
    plt.figure(figsize=(9, 7))

    for value in unique_values:
        mask = values == value
        color = PLOT_COLORS.get(value, None)
        plt.scatter(
            df.loc[mask, x_col],
            df.loc[mask, y_col],
            s=18,
            alpha=0.68,
            label=f"{value} (n={int(mask.sum())})",
            c=color,
        )

    if highlight_mask is not None and highlight_mask.any():
        plt.scatter(
            df.loc[highlight_mask, x_col],
            df.loc[highlight_mask, y_col],
            s=90,
            facecolors="none",
            edgecolors="black",
            linewidths=1.6,
            label=f"{highlight_label} (n={int(highlight_mask.sum())})",
        )

    plt.title(title)
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=220)
    plt.close()


def build_hrt3_stroma_error_mask(df):
    required = {"device", "true_layer", "predicted_layer"}
    if not required.issubset(df.columns):
        return pd.Series(False, index=df.index)

    return (
        (df["device"].astype(str) == "HRT3")
        & (df["true_layer"].astype(str) == "Stroma")
        & (df["predicted_layer"].astype(str) == "Endothelium")
    )


def choose_representative_query_indices(df, n_queries, seed):
    rng = np.random.default_rng(seed)
    query_indices = []

    if "p_endothelium" in df.columns:
        score = pd.to_numeric(df["p_endothelium"], errors="coerce")
        if score.notna().any():
            query_indices.extend(score.sort_values(ascending=False).head(5).index.tolist())
            median_value = score.median()
            query_indices.extend((score - median_value).abs().sort_values().head(5).index.tolist())

    remaining = max(n_queries - len(set(query_indices)), 0)
    if remaining:
        random_count = min(remaining, len(df))
        query_indices.extend(rng.choice(len(df), size=random_count, replace=False).tolist())

    return list(dict.fromkeys(int(i) for i in query_indices))[:n_queries]


def nearest_neighbors_for_indices(df, emb, query_indices, top_k):
    if not query_indices:
        return pd.DataFrame()

    sim = cosine_similarity(emb[query_indices], emb)
    rows = []
    for local_i, query_idx in enumerate(query_indices):
        sims = sim[local_i].copy()
        sims[query_idx] = -np.inf
        neighbor_indices = np.argsort(-sims)[:top_k]

        for rank, neighbor_idx in enumerate(neighbor_indices, start=1):
            row = {
                "query_index": int(query_idx),
                "neighbor_rank": rank,
                "cosine_similarity": float(sims[neighbor_idx]),
                "query_image_path": df.iloc[query_idx].get("image_path", ""),
                "neighbor_image_path": df.iloc[neighbor_idx].get("image_path", ""),
            }
            for col in [
                "patient_id",
                "predicted_layer",
                "true_layer",
                "siraj_qc_label",
                "device",
                "source_tag",
                "image_type",
                "inferred_laterality",
                "p_endothelium",
            ]:
                if col in df.columns:
                    row[f"query_{col}"] = df.iloc[query_idx].get(col, "")
                    row[f"neighbor_{col}"] = df.iloc[neighbor_idx].get(col, "")
            if "patient_id" in df.columns:
                row["same_patient"] = bool(
                    df.iloc[query_idx].get("patient_id", "") == df.iloc[neighbor_idx].get("patient_id", "")
                )
            rows.append(row)

    return pd.DataFrame(rows)


def summarize_categorical_columns(df, columns, max_categories):
    summary = {}
    for col in columns:
        if col not in df.columns:
            continue
        counts = df[col].fillna("unknown").astype(str).value_counts().head(max_categories)
        summary[col] = {str(k): int(v) for k, v in counts.items()}
    return summary


def summarize_nearest_neighbors(nn_df):
    if nn_df.empty:
        return {}

    summary = {
        "n_rows": int(len(nn_df)),
        "mean_cosine_similarity": float(nn_df["cosine_similarity"].mean()),
        "median_cosine_similarity": float(nn_df["cosine_similarity"].median()),
        "min_cosine_similarity": float(nn_df["cosine_similarity"].min()),
        "max_cosine_similarity": float(nn_df["cosine_similarity"].max()),
    }
    if "same_patient" in nn_df.columns:
        summary["same_patient_rate"] = float(nn_df["same_patient"].mean())
        summary["same_patient_counts"] = {
            str(k): int(v) for k, v in nn_df["same_patient"].value_counts(dropna=False).items()
        }
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Generic embedding analysis with PCA/t-SNE plots and nearest-neighbour examples."
    )
    parser.add_argument("--embeddings-csv", required=True, help="CSV from 14_extract_resnet_embeddings.py")
    parser.add_argument("--output-dir", default=None, help="Output directory")
    parser.add_argument("--output-prefix", default="resnet_embedding_analysis", help="Output filename prefix")
    parser.add_argument("--tsne", action="store_true", help="Also run t-SNE. PCA is always generated.")
    parser.add_argument(
        "--color-cols",
        nargs="+",
        default=None,
        help="Metadata columns used for PCA/t-SNE colouring. Defaults to common available columns.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Nearest neighbours per query image")
    parser.add_argument("--query-count", type=int, default=30, help="Representative query images for neighbours")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for representative query selection")
    parser.add_argument("--max-categories", type=int, default=12, help="Maximum plotted categories per metadata column")
    parser.add_argument(
        "--highlight-hrt3-stroma-errors",
        action="store_true",
        help="Optionally highlight HRT3 true Stroma predicted as Endothelium cases if those columns exist.",
    )
    args = parser.parse_args()

    embeddings_csv = Path(args.embeddings_csv)
    output_dir = Path(args.output_dir) if args.output_dir else embeddings_csv.parent / args.output_prefix
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(embeddings_csv)
    emb_cols = get_embedding_columns(df)
    emb_raw = df[emb_cols].values.astype(np.float32)
    emb_scaled = StandardScaler().fit_transform(emb_raw)

    pca = PCA(n_components=2, random_state=args.seed)
    pca_xy = pca.fit_transform(emb_scaled)
    df["pca_1"] = pca_xy[:, 0]
    df["pca_2"] = pca_xy[:, 1]

    highlight_mask = build_hrt3_stroma_error_mask(df) if args.highlight_hrt3_stroma_errors else None
    highlight_count = int(highlight_mask.sum()) if highlight_mask is not None else 0
    highlight_label = "HRT3 Stroma -> Endothelium errors"

    color_cols = args.color_cols or [col for col in DEFAULT_COLOR_COLUMNS if col in df.columns]
    if not color_cols:
        color_cols = ["all"]
        df["all"] = "all"

    plot_outputs = []
    for color_col in color_cols:
        pca_path = output_dir / f"{args.output_prefix}_pca_by_{safe_name(color_col)}.png"
        make_scatter(
            df,
            "pca_1",
            "pca_2",
            color_col,
            f"PCA by {color_col}",
            pca_path,
            highlight_mask=highlight_mask,
            highlight_label=highlight_label,
            max_categories=args.max_categories,
        )
        plot_outputs.append(str(pca_path))

    if args.tsne:
        perplexity = min(30, max(5, (len(df) - 1) // 3))
        tsne = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            learning_rate="auto",
            random_state=args.seed,
        )
        tsne_xy = tsne.fit_transform(emb_scaled)
        df["tsne_1"] = tsne_xy[:, 0]
        df["tsne_2"] = tsne_xy[:, 1]

        for color_col in color_cols:
            tsne_path = output_dir / f"{args.output_prefix}_tsne_by_{safe_name(color_col)}.png"
            make_scatter(
                df,
                "tsne_1",
                "tsne_2",
                color_col,
                f"t-SNE by {color_col}",
                tsne_path,
                highlight_mask=highlight_mask,
                highlight_label=highlight_label,
                max_categories=args.max_categories,
            )
            plot_outputs.append(str(tsne_path))

    query_indices = choose_representative_query_indices(df, args.query_count, args.seed)
    nn_df = nearest_neighbors_for_indices(df, emb_raw, query_indices, args.top_k)
    nn_path = output_dir / f"{args.output_prefix}_nearest_neighbors_examples.csv"
    nn_df.to_csv(nn_path, index=False)

    if args.highlight_hrt3_stroma_errors and highlight_mask is not None and highlight_mask.any():
        hrt3_indices = np.where(highlight_mask.values)[0].tolist()
        hrt3_nn = nearest_neighbors_for_indices(df, emb_raw, hrt3_indices, args.top_k)
        hrt3_nn_path = output_dir / f"{args.output_prefix}_nearest_neighbors_for_hrt3_stroma_to_endothelium.csv"
        hrt3_nn.to_csv(hrt3_nn_path, index=False)
    else:
        hrt3_nn_path = None

    coords_path = output_dir / f"{args.output_prefix}_coordinates.csv"
    df.to_csv(coords_path, index=False)

    summary = {
        "input_csv": str(embeddings_csv),
        "n_images": int(len(df)),
        "n_embedding_dimensions": int(len(emb_cols)),
        "pca_explained_variance_ratio": [float(x) for x in pca.explained_variance_ratio_],
        "color_columns": color_cols,
        "categorical_summary": summarize_categorical_columns(df, color_cols, args.max_categories),
        "nearest_neighbors_summary": summarize_nearest_neighbors(nn_df),
        "highlight_hrt3_stroma_errors": bool(args.highlight_hrt3_stroma_errors),
        "n_highlighted_hrt3_stroma_to_endothelium_errors": highlight_count,
        "outputs": {
            "coordinates": str(coords_path),
            "nearest_neighbors_examples": str(nn_path),
            "hrt3_error_nearest_neighbors": str(hrt3_nn_path) if hrt3_nn_path else None,
            "plots": plot_outputs,
            "output_dir": str(output_dir),
        },
    }
    save_json(summary, output_dir / f"{args.output_prefix}_summary.json")

    print("Generic embedding analysis complete.")
    print(f"Images: {len(df)}")
    print(f"Embedding dimensions: {len(emb_cols)}")
    print(f"PCA variance ratio: {summary['pca_explained_variance_ratio']}")
    print(f"Nearest-neighbour examples: {nn_path}")
    if args.highlight_hrt3_stroma_errors:
        print(f"HRT3 Stroma -> Endothelium errors highlighted: {highlight_count}")
    print(f"Output dir: {output_dir}")


if __name__ == "__main__":
    main()
