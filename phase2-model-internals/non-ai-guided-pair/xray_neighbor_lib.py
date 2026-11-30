from __future__ import annotations

from collections import Counter
from typing import NamedTuple, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader, Dataset

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch

from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.neighbors import NearestNeighbors
import umap.umap_ as umap

from xray_core_lib import (
    RANDOM_STATE,
    THRESHOLD,
    XRayContext,
    convert_to_dataset_label_list,
)

__all__ = [
    # constants
    "CLASSIFICATIONS", "CLASSIFICATION_COLORS", "AUGMENTATION_METHODS",
    # classification helpers
    "classification_masks", "classify_sample", "select_query",
    # neighbor search
    "NeighborResult", "build_neighbor_feature_spaces", "find_neighbors",
    "query_error_with_downprojection",
    # overlap
    "neighbor_overlap", "calculate_overlap_matrix", "visualize_overlap",
    # neighbor plots
    "plot_neighbor_comparison", "plot_neighborhood_projections",
    "plot_knn_evolution",
    "calculate_agreement_heatmap", "plot_agreement_heatmaps",
    "create_neighbor_widget",
    # augmentation: single image
    "augment_xray", "augment_data", "predict_augmented",
    "plot_augmentation_comparison", "create_augmentation_widget",
    # augmentation: whole dataset
    "AugmentedXRayDataset", "predict_dataset", "compare_augmentations",
    "convert_results_to_dataset_order",
    "compare_prediction_scores", "plot_prediction_sensitivity",
    "get_classification_counts", "calculate_augmentation_changes",
    "plot_augmentation_heatmaps", "plot_augmentation_dashboard",
]


# ---------------------------------------------------------------------------
# 1 Constants
# ---------------------------------------------------------------------------

CLASSIFICATIONS = ("TP", "FP", "FN", "TN")

# Same Okabe-Ito colours as the outcome plots in xray_core_lib
CLASSIFICATION_COLORS = {
    "TP": "#009E73",
    "TN": "#0072B2",
    "FP": "#D55E00",
    "FN": "#CC79A7",
}

AUGMENTATION_METHODS = ("brightness", "contrast", "gamma", "blur", "resolution")

# Fixed colour order for augmentation methods in line plots (baseline is gray)
_METHOD_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

# torchxrayvision scales images to [-1024, 1024]
_XRV_MIN, _XRV_RANGE = -1024.0, 2048.0


# ---------------------------------------------------------------------------
# 2 Classification helpers
# ---------------------------------------------------------------------------

def classification_masks(
    ground_truth: np.ndarray,
    scores: np.ndarray,
    threshold: float = THRESHOLD,
) -> dict[str, np.ndarray]:
    """Boolean masks for TP/FP/FN/TN. Samples without a 0/1 label are excluded."""
    gt = np.asarray(ground_truth)
    scores = np.asarray(scores)
    valid = np.isin(gt, [0, 1]) & np.isfinite(scores)
    positive = scores >= threshold
    return {
        "TP": valid & (gt == 1) & positive,
        "FP": valid & (gt == 0) & positive,
        "FN": valid & (gt == 1) & ~positive,
        "TN": valid & (gt == 0) & ~positive,
    }


def classify_sample(gt: float, score: float, threshold: float = THRESHOLD) -> str:
    if gt == 1:
        return "TP" if score >= threshold else "FN"
    return "FP" if score >= threshold else "TN"


def select_query(candidate_idx: Sequence[int], seed: int = RANDOM_STATE) -> int:
    """Pick one index at random from ``candidate_idx`` (e.g. all FPs)."""
    candidate_idx = np.asarray(candidate_idx)
    if len(candidate_idx) == 0:
        raise ValueError("No candidates to choose a query from.")
    return int(np.random.default_rng(seed).choice(candidate_idx))


# ---------------------------------------------------------------------------
# 3 Neighbor search
# ---------------------------------------------------------------------------

class NeighborResult(NamedTuple):
    indices: np.ndarray        # neighbor indices, query excluded
    distances: np.ndarray      # distances to the query
    plot_indices: list[int]    # [query] + neighbors


def build_neighbor_feature_spaces(
    images: np.ndarray,
    n_pca_components: int = 100,
    umap_n_neighbors: int = 10,
    seed: int = RANDOM_STATE,
    include_raw: bool = True,
    verbose: bool = True,
) -> dict[str, np.ndarray]:
    """Compute Raw / PCA / UMAP feature spaces once, for reuse across queries.

    UMAP is fitted on the PCA features. ``include_raw=False`` drops the
    raw-pixel space, which is the slowest one for neighbor search.
    """
    X_raw = np.asarray(images, dtype=np.float32).reshape(len(images), -1)

    if verbose:
        print(f"PCA ({n_pca_components} components)...")
    X_pca = PCA(n_components=n_pca_components, random_state=seed).fit_transform(X_raw)

    if verbose:
        print("UMAP...")
    X_umap = umap.UMAP(
        n_components=2,
        n_neighbors=umap_n_neighbors,
        min_dist=0.1,
        random_state=seed,
    ).fit_transform(X_pca)

    spaces = {"Raw": X_raw} if include_raw else {}
    spaces.update({"PCA": X_pca, "UMAP": X_umap})
    return spaces


def find_neighbors(
    feature_spaces: dict[str, np.ndarray],
    query_idx: int,
    n_neighbors: int = 10,
) -> dict[str, NeighborResult]:
    """k nearest neighbors of ``query_idx`` in every feature space."""
    neighbors = {}
    for space, features in feature_spaces.items():
        nn = NearestNeighbors(n_neighbors=n_neighbors + 1, metric="euclidean").fit(features)
        distances, indices = nn.kneighbors(features[query_idx:query_idx + 1])

        mask = indices[0] != query_idx
        neighbor_indices = indices[0][mask][:n_neighbors]
        neighbor_distances = distances[0][mask][:n_neighbors]

        neighbors[space] = NeighborResult(
            neighbor_indices,
            neighbor_distances,
            [int(query_idx)] + [int(i) for i in neighbor_indices],
        )
    return neighbors


def query_error_with_downprojection(
    images: np.ndarray,
    error_idx: Optional[Sequence[int]] = None,
    query_idx: Optional[int] = None,
    n_features: int = 100,
    n_neighbors: int = 10,
    seed: int = RANDOM_STATE,
    feature_spaces: Optional[dict[str, np.ndarray]] = None,
):
    """Same interface as the notebook version: ``(query_idx, neighbors, feature_spaces)``.

    Pass precomputed ``feature_spaces`` to avoid refitting PCA/UMAP each call.
    """
    if query_idx is None:
        if error_idx is None:
            raise ValueError("query_idx or error_idx for FP/TP/FN/TN required!")
        query_idx = select_query(error_idx, seed)

    if feature_spaces is None:
        feature_spaces = build_neighbor_feature_spaces(
            images, n_pca_components=n_features, umap_n_neighbors=n_neighbors, seed=seed
        )

    neighbors = find_neighbors(feature_spaces, query_idx, n_neighbors)
    return query_idx, neighbors, feature_spaces


# ---------------------------------------------------------------------------
# 4 Neighbor overlap between feature spaces
# ---------------------------------------------------------------------------

def neighbor_overlap(result_1: NeighborResult, result_2: NeighborResult) -> float:
    set_1 = set(np.asarray(result_1[0]).ravel())
    set_2 = set(np.asarray(result_2[0]).ravel())
    return len(set_1 & set_2) / len(set_1) if set_1 else np.nan


def calculate_overlap_matrix(neighbors: dict[str, NeighborResult]) -> np.ndarray:
    methods = list(neighbors)
    return np.array([
        [neighbor_overlap(neighbors[a], neighbors[b]) for b in methods]
        for a in methods
    ])


def _annotated_heatmap(ax, values, xlabels, ylabels, cmap, vmin, vmax, fmt, norm=None):
    """imshow with a value in every cell; text colour switches on dark cells."""
    values = np.asarray(values, dtype=float)
    if norm is None:
        im = ax.imshow(values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    else:
        im = ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")

    ax.set_xticks(range(len(xlabels)), xlabels)
    ax.set_yticks(range(len(ylabels)), ylabels)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if not np.isfinite(v):
                continue
            r, g, b, _ = im.cmap(im.norm(v))
            luminance = 0.299 * r + 0.587 * g + 0.114 * b
            ax.text(j, i, format(v, fmt), ha="center", va="center", fontsize=9,
                    color="white" if luminance < 0.5 else "black")
    return im


def visualize_overlap(neighbors: dict[str, NeighborResult], show: bool = True):
    methods = list(neighbors)
    fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
    im = _annotated_heatmap(ax, calculate_overlap_matrix(neighbors), methods, methods,
                            cmap="Blues", vmin=0, vmax=1, fmt=".0%")
    fig.colorbar(im, ax=ax, label="Shared neighbors")
    ax.set_title("Shared Neighbors")
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 5 Neighbor image grid
# ---------------------------------------------------------------------------

def plot_neighbor_comparison(
    query_idx: int,
    neighbors: dict[str, NeighborResult],
    images: np.ndarray,
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    threshold: float = THRESHOLD,
    show: bool = True,
):
    """One row per feature space: the query followed by its neighbors.

    Border colour shows in how many feature spaces a neighbor appears.
    """
    n_methods = len(neighbors)
    shared_colors = {n_methods: "mediumseagreen", 1: "lightgray"}
    if n_methods >= 3:
        for n in range(2, n_methods):
            shared_colors[n] = "orange"

    counts = Counter(
        int(idx)
        for result in neighbors.values()
        for idx in set(result.indices)
        if idx != query_idx
    )

    n_cols = max(len(r.plot_indices) for r in neighbors.values())
    fig, axes = plt.subplots(
        n_methods, n_cols,
        figsize=(2.4 * n_cols, 3 * n_methods),
        squeeze=False,
    )

    for row, (method, result) in enumerate(neighbors.items()):
        for col, img_idx in enumerate(result.plot_indices):
            ax = axes[row, col]
            ax.imshow(np.asarray(images[img_idx]).squeeze(), cmap="gray")

            gt, pred = ground_truth[img_idx], predictions[img_idx]
            label = classify_sample(gt, pred, threshold)

            if col == 0:
                color = "red"
                title = f"Query ({label})\nGT: {gt:.0f} | Pred: {pred:.3f}\nIdx: {img_idx}"
            else:
                color = shared_colors.get(counts[img_idx], "orange")
                title = (
                    f"Neighbor {col} ({label})\n"
                    f"Dist: {result.distances[col - 1]:,.2f}\n"
                    f"GT: {gt:.0f} | Pred: {pred:.3f}\n"
                    f"Idx: {img_idx}"
                )

            ax.set_title(title, fontsize=9)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(color)
                spine.set_linewidth(3)
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(method, fontsize=12, labelpad=15)

        for col in range(len(result.plot_indices), n_cols):
            axes[row, col].axis("off")

    legend = [Patch(facecolor="red", label="Query"),
              Patch(facecolor="mediumseagreen", label=f"Shared by all {n_methods} spaces")]
    if n_methods >= 3:
        legend.append(Patch(facecolor="orange", label="Shared by some spaces"))
    legend.append(Patch(facecolor="lightgray", label="Unique to 1 space"))

    fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(0.5, 0.01),
               ncol=len(legend), frameon=False, fontsize=10)
    fig.suptitle("Nearest Neighbor Comparison")
    fig.subplots_adjust(top=0.85, bottom=0.10, hspace=0.65, wspace=0.12)

    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 6 Neighbors in the 2D projections
# ---------------------------------------------------------------------------

def plot_neighborhood_projections(
    query_idx: int,
    neighbors: dict[str, NeighborResult],
    feature_spaces: dict[str, np.ndarray],
    ground_truth: np.ndarray,
    k: int = 10,
    show_projected_neighbors: bool = True,
    reference_space: str = "Raw",
    show: bool = True,
):
    """Where the reference-space neighbors land in the PCA and UMAP 2D plots."""
    projections = {
        "PCA": feature_spaces["PCA"][:, :2],   # first two PCA components
        "UMAP": feature_spaces["UMAP"],
    }
    if reference_space not in neighbors:
        reference_space = next(iter(neighbors))
    reference_neighbors = np.asarray(neighbors[reference_space].indices)[:k]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout="constrained")
    gt = np.asarray(ground_truth, dtype=float)

    for ax, (method, X_2d) in zip(axes, projections.items()):
        scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=gt, cmap="coolwarm",
                             vmin=0, vmax=1, s=12, alpha=0.5, linewidths=0,
                             rasterized=True)

        ax.scatter(X_2d[reference_neighbors, 0], X_2d[reference_neighbors, 1],
                   s=110, facecolors="none", edgecolors="limegreen", linewidths=2,
                   label=f"{reference_space} neighbors")

        title = method
        if show_projected_neighbors:
            nn = NearestNeighbors(n_neighbors=k + 1).fit(X_2d)
            _, indices = nn.kneighbors(X_2d[query_idx:query_idx + 1])
            projected = indices[0][indices[0] != query_idx][:k]

            ax.scatter(X_2d[projected, 0], X_2d[projected, 1], s=160,
                       facecolors="none", edgecolors="orange", linewidths=1.5,
                       label="2D neighbors")
            overlap = len(set(reference_neighbors) & set(projected))
            title = f"{method} | Overlap: {overlap}/{k}"

        ax.scatter(X_2d[query_idx, 0], X_2d[query_idx, 1], c="red", marker="*",
                   s=250, edgecolors="black", label="Query", zorder=5)

        ax.set_title(title)
        ax.set_xlabel("Component 1")
        ax.set_ylabel("Component 2")
        ax.legend()

    fig.colorbar(scatter, ax=axes, ticks=[0, 1], label="Ground Truth", shrink=0.8)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 7 Neighborhood evolution with growing k
# ---------------------------------------------------------------------------

def plot_knn_evolution(
    query_idx: int,
    feature_spaces: dict[str, np.ndarray],
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    threshold: float = THRESHOLD,
    max_k: int = 100,
    show: bool = True,
) -> dict[str, pd.DataFrame]:
    """Prediction agreement and TP/FP/FN/TN composition of the k nearest neighbors.

    Returns one DataFrame per feature space; the figure is under ``results["figure"]``.
    """
    ground_truth = np.asarray(ground_truth)
    predictions = np.asarray(predictions)

    valid = np.isin(ground_truth, [0, 1]) & np.isfinite(predictions)
    valid[query_idx] = False  # the query must not vote for itself
    valid_indices = np.flatnonzero(valid)

    max_k = min(max_k, len(valid_indices))
    if max_k < 1:
        raise ValueError("No valid neighbors available.")

    fig, axes = plt.subplots(len(feature_spaces), 2,
                             figsize=(15, 4 * len(feature_spaces)),
                             squeeze=False, layout="constrained")

    query_positive = predictions[query_idx] >= threshold
    k = np.arange(1, max_k + 1)
    results: dict = {}

    for row, (method, features) in enumerate(feature_spaces.items()):
        nn = NearestNeighbors(n_neighbors=max_k).fit(features[valid_indices])
        _, indices = nn.kneighbors(features[query_idx:query_idx + 1])
        neighbor_idx = valid_indices[indices[0]]

        gt = ground_truth[neighbor_idx]
        pred_positive = predictions[neighbor_idx] >= threshold
        categories = {
            "TP": (gt == 1) & pred_positive,
            "FP": (gt == 0) & pred_positive,
            "FN": (gt == 1) & ~pred_positive,
            "TN": (gt == 0) & ~pred_positive,
        }

        positive_share = np.cumsum(pred_positive) / k
        agreement = np.cumsum(pred_positive == query_positive) / k

        results[method] = pd.DataFrame({
            "k": k,
            "positive_share": positive_share,
            "prediction_agreement": agreement,
            "knn_prediction": (positive_share > 0.5).astype(int),
            **{name: np.cumsum(mask) for name, mask in categories.items()},
        })

        # A: agreement with the query's prediction
        ax = axes[row, 0]
        ax.plot(k, agreement, color="royalblue", lw=2, label="Prediction agreement")
        ax.axhline(0.5, color="gray", ls=":", label="50% agreement")
        ax.set(title=f"{method} - Prediction Agreement Evolution",
               xlabel="Number of neighbors (k)",
               ylabel="Neighbors with same prediction (share)",
               ylim=(-0.05, 1.05))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

        # B: cumulative composition
        ax = axes[row, 1]
        bottom = np.zeros(max_k)
        for name, mask in categories.items():
            counts = np.cumsum(mask)
            ax.fill_between(k, bottom, bottom + counts, color=CLASSIFICATION_COLORS[name],
                            alpha=0.8, label=name)
            bottom += counts
        ax.set(title=f"{method} - Neighbor Composition",
               xlabel="Number of neighbors (k)",
               ylabel="Cumulative neighbor count",
               xlim=(1, max_k))
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)

    fig.suptitle(
        f"Neighborhood Evolution | Query {query_idx} | "
        f"GT: {ground_truth[query_idx]:.0f} | Model Score: {predictions[query_idx]:.3f}",
        fontsize=15,
    )
    if show:
        plt.show()
    results["figure"] = fig
    return results


# ---------------------------------------------------------------------------
# 8 Agreement across the whole dataset
# ---------------------------------------------------------------------------

def calculate_agreement_heatmap(
    feature_spaces: dict[str, np.ndarray],
    ground_truth: np.ndarray,
    predictions: np.ndarray,
    threshold: float = THRESHOLD,
    k_values: Sequence[int] = (10, 30, 100),
    batch_size: int = 128,
    verbose: bool = True,
) -> pd.DataFrame:
    """Mean share of k neighbors with the same model prediction, per TP/FP/FN/TN.

    Warning: on the Raw space this searches all N x N image pairs and is slow.
    """
    gt = np.asarray(ground_truth)
    pred = np.asarray(predictions)

    valid = np.isin(gt, [0, 1]) & np.isfinite(pred)
    valid_idx = np.flatnonzero(valid)
    max_k = max(k_values)
    if len(valid_idx) <= max_k:
        raise ValueError("Not enough valid samples for max(k).")

    positive = pred >= threshold
    groups = classification_masks(gt, pred, threshold)
    rows = []

    for method, features in feature_spaces.items():
        if verbose:
            print(f"Processing {method}...")

        X = np.asarray(features)[valid_idx]
        nn = NearestNeighbors(n_neighbors=max_k + 1).fit(X)
        agreement = np.empty((len(valid_idx), len(k_values)))

        for start in range(0, len(valid_idx), batch_size):
            end = min(start + batch_size, len(valid_idx))
            _, indices = nn.kneighbors(X[start:end])

            # Drop each query from its own neighbor list
            neighbor_indices = np.array([
                row[row != pos][:max_k]
                for row, pos in zip(indices, range(start, end))
            ])

            neighbor_pred = positive[valid_idx[neighbor_indices]]
            query_pred = positive[valid_idx[start:end], None]
            matches = np.cumsum(neighbor_pred == query_pred, axis=1)

            for j, k in enumerate(k_values):
                agreement[start:end, j] = matches[:, k - 1] / k

        for classification, mask in groups.items():
            group_mask = mask[valid_idx]
            for j, k in enumerate(k_values):
                rows.append({
                    "Method": method,
                    "Classification": classification,
                    "k": k,
                    "Agreement": agreement[group_mask, j].mean() if group_mask.any() else np.nan,
                    "N": int(group_mask.sum()),
                })

    if verbose:
        rate = positive[valid].mean()
        print(f"Predicted positive: {rate:.2%}")
        print(f"Predicted negative: {1 - rate:.2%}")

    return pd.DataFrame(rows)


def plot_agreement_heatmaps(results: pd.DataFrame, show: bool = True):
    k_values = sorted(results["k"].unique())
    methods = list(results["Method"].unique())
    labels = {"TP": "TP (Pred: +)", "FP": "FP (Pred: +)",
              "FN": "FN (Pred: -)", "TN": "TN (Pred: -)"}

    fig, axes = plt.subplots(1, len(k_values), figsize=(4 * len(k_values) + 2, 5),
                             squeeze=False, layout="constrained")

    im = None
    for ax, k in zip(axes.flat, k_values):
        matrix = (
            results[results["k"] == k]
            .pivot(index="Classification", columns="Method", values="Agreement")
            .reindex(index=list(labels), columns=methods)
        )
        im = _annotated_heatmap(ax, matrix.to_numpy(), methods,
                                [labels[c] for c in matrix.index],
                                cmap="RdYlGn", vmin=0, vmax=1, fmt=".1%")
        ax.set_title(f"k = {k}")
        ax.set_xlabel("Feature Space")
        ax.set_ylabel("Query Classification" if k == k_values[0] else "")

    fig.colorbar(im, ax=axes, label="Neighbors with same prediction", shrink=0.8)
    fig.suptitle("Neighborhood Prediction Agreement", fontsize=15)
    fig.supxlabel("Share of the k nearest neighbors classified the same as the query "
                  "(TP/FP: positive, FN/TN: negative)", fontsize=10)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 9 Neighbor analysis widget
# ---------------------------------------------------------------------------

def create_neighbor_widget(
    ctx: XRayContext,
    feature_spaces: Optional[dict[str, np.ndarray]] = None,
    n_neighbors: int = 10,
    k_values: Sequence[int] = (10, 30, 100),
    max_k: int = 100,
    seed: int = RANDOM_STATE,
    run_agreement_heatmap: bool = True,
):
    """Pick pathology, outcome class and threshold; plot a random query's neighbors.

    Feature spaces are built on first use and reused for every later click.
    """
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    state = {"spaces": feature_spaces}

    pathology_dropdown = widgets.Dropdown(
        options=list(ctx.label_indices_map), description="Pathology:",
        style={"description_width": "100px"}, layout=widgets.Layout(width="350px"))
    classification_dropdown = widgets.Dropdown(
        options=["FP", "TP", "FN", "TN"], value="FP", description="Classification:",
        style={"description_width": "100px"}, layout=widgets.Layout(width="250px"))
    threshold_slider = widgets.FloatSlider(
        value=ctx.threshold, min=0.0, max=1.0, step=0.05, description="Threshold:",
        readout_format=".2f", style={"description_width": "100px"},
        layout=widgets.Layout(width="350px"))
    agreement_checkbox = widgets.Checkbox(
        value=run_agreement_heatmap, description="Dataset-wide agreement (slow)")
    create_button = widgets.Button(
        description="Create comparison", button_style="primary", icon="refresh")
    output = widgets.Output()

    def on_click(_):
        with output:
            clear_output(wait=True)
            plt.close("all")

            pathology = pathology_dropdown.value
            classification = classification_dropdown.value
            threshold = threshold_slider.value

            idx = ctx.label_indices_map[pathology]
            ground_truth = ctx.labels[:, idx]
            predictions = ctx.scores[:, idx]

            masks = classification_masks(ground_truth, predictions, threshold)
            candidates = np.flatnonzero(masks[classification])
            if len(candidates) == 0:
                print(f"No {classification} images found for {pathology}.")
                return
            print(f"{pathology} | {classification} with threshold {threshold:.2f} | "
                  f"{len(candidates)} candidates")

            if state["spaces"] is None:
                state["spaces"] = build_neighbor_feature_spaces(
                    ctx.image_features, umap_n_neighbors=n_neighbors, seed=seed)
            spaces = state["spaces"]

            query_idx = select_query(candidates, seed)
            neighbors = find_neighbors(spaces, query_idx, n_neighbors)

            plot_neighbor_comparison(query_idx, neighbors, ctx.image_features,
                                     ground_truth, predictions, threshold)
            visualize_overlap(neighbors)
            plot_neighborhood_projections(query_idx, neighbors, spaces, ground_truth,
                                          k=n_neighbors)
            plot_knn_evolution(query_idx, spaces, ground_truth, predictions,
                               threshold, max_k=max_k)

            if agreement_checkbox.value:
                agreement = calculate_agreement_heatmap(spaces, ground_truth, predictions,
                                                        threshold, k_values)
                plot_agreement_heatmaps(agreement)

            valid = np.isin(ground_truth, [0, 1])
            print(f"\nClass distribution for {pathology}:")
            print(f"Positive: {np.mean(ground_truth[valid] == 1):.2%}")
            print(f"Negative: {np.mean(ground_truth[valid] == 0):.2%}")

    create_button.on_click(on_click)
    ui = widgets.VBox([pathology_dropdown, classification_dropdown, threshold_slider,
                       agreement_checkbox, create_button, output])
    display(ui)
    return ui


# ---------------------------------------------------------------------------
# 10 Augmentation of single images
# ---------------------------------------------------------------------------

def augment_xray(
    img,
    method: Optional[str],
    strength: float = 0.2,
    blur_kernel_size: int = 5,
) -> np.ndarray:
    """Apply one augmentation to an X-ray in torchxrayvision scale [-1024, 1024].

    ``method`` is one of ``AUGMENTATION_METHODS`` or ``None`` (no change).
    Strength meaning: brightness/contrast factor and gamma = 1 + strength,
    blur sigma = 5 * strength, resolution scale = 1 - strength.
    The output has the same shape as the input.
    """
    x = torch.as_tensor(np.asarray(img), dtype=torch.float32).clone()
    shape = x.shape
    x = x.reshape(1, *shape[-2:])                       # (1, H, W) for torchvision
    x = ((x - _XRV_MIN) / _XRV_RANGE).clamp(0, 1)

    match method:
        case None | "original":
            pass
        case "brightness":
            x = TF.adjust_brightness(x, 1 + strength)
        case "contrast":
            x = TF.adjust_contrast(x, 1 + strength)
        case "gamma":
            x = TF.adjust_gamma(x, 1 + strength)
        case "blur":
            x = TF.gaussian_blur(x, kernel_size=blur_kernel_size,
                                 sigma=max(0.1, strength * 5))
        case "resolution":
            h, w = x.shape[-2:]
            scale = max(0.1, 1 - strength)
            small = TF.resize(x, [max(1, int(h * scale)), max(1, int(w * scale))],
                              antialias=True)
            x = TF.resize(small, [h, w], antialias=True)
        case _:
            raise ValueError(f"Unknown augmentation: {method}")

    x = x.clamp(0, 1) * _XRV_RANGE + _XRV_MIN
    return x.reshape(shape).numpy()


def augment_data(img, augmentations: Sequence[str], strength: float = 0.2) -> dict[str, np.ndarray]:
    return {a: augment_xray(img, a, strength) for a in augmentations}


def predict_augmented(
    augmented_xrays: dict[str, np.ndarray],
    model,
    model_idx: int,
) -> dict[str, float]:
    """Model score for one pathology (index in model order) per augmented image."""
    methods = list(augmented_xrays)
    xrays = np.stack([np.asarray(augmented_xrays[m]).reshape(1, 224, 224) for m in methods])
    device = next(model.parameters()).device

    model.eval()
    with torch.inference_mode():
        scores = model(torch.as_tensor(xrays, dtype=torch.float32, device=device))
    scores = scores.cpu().numpy()
    return {m: float(s) for m, s in zip(methods, scores[:, model_idx])}


def plot_augmentation_comparison(
    img_idx: int,
    img,
    augmented_xrays: dict[str, np.ndarray],
    old_prediction: float,
    new_predictions: dict[str, float],
    ground_truth: float,
    pathology: str,
    show: bool = True,
):
    images = {"Original": img, **augmented_xrays}
    fig, axes = plt.subplots(1, len(images), figsize=(3.5 * len(images), 4.2),
                             squeeze=False, layout="constrained")

    for ax, (method, image) in zip(axes.flat, images.items()):
        ax.imshow(np.asarray(image).squeeze(), cmap="gray", vmin=-1024, vmax=1024)
        new_pred = old_prediction if method == "Original" else new_predictions[method]
        ax.set_title(f"{method.capitalize()}\n"
                     f"GT: {ground_truth:.0f}\n"
                     f"Old Pred: {old_prediction:.3f}\n"
                     f"New Pred: {new_pred:.3f} ({new_pred - old_prediction:+.3f})",
                     fontsize=10)
        ax.axis("off")

    fig.suptitle(f"Data Augmentation | {pathology} | Image {img_idx}", fontsize=14)
    if show:
        plt.show()
    return fig


def create_augmentation_widget(
    ctx: XRayContext,
    augmentation_methods: Sequence[str] = AUGMENTATION_METHODS,
):
    """Augment one image with every method and compare the model scores."""
    import ipywidgets as widgets
    from IPython.display import clear_output, display

    img_idx_input = widgets.BoundedIntText(
        value=0, min=0, max=len(ctx.image_features) - 1, description="Image Index:",
        style={"description_width": "110px"})
    pathology_dropdown = widgets.Dropdown(
        options=list(ctx.label_indices_map), description="Pathology:",
        style={"description_width": "110px"}, layout=widgets.Layout(width="350px"))
    strength_slider = widgets.FloatSlider(
        value=0.2, min=0.05, max=0.8, step=0.05, description="Strength:",
        style={"description_width": "110px"}, layout=widgets.Layout(width="350px"))
    augment_button = widgets.Button(
        description="Create augmentations", button_style="primary", icon="refresh")
    output = widgets.Output()

    def on_click(_):
        with output:
            clear_output(wait=True)
            plt.close("all")

            img_idx = img_idx_input.value
            pathology = pathology_dropdown.value
            strength = strength_slider.value

            dataset_idx = ctx.label_indices_map[pathology]
            model_idx = list(ctx.model.pathologies).index(pathology)

            img = ctx.image_features[img_idx]
            augmented = augment_data(img, augmentation_methods, strength)
            new_predictions = predict_augmented(augmented, ctx.model, model_idx)

            plot_augmentation_comparison(
                img_idx, img, augmented,
                old_prediction=float(ctx.scores[img_idx, dataset_idx]),
                new_predictions=new_predictions,
                ground_truth=float(ctx.labels[img_idx, dataset_idx]),
                pathology=pathology,
            )

    augment_button.on_click(on_click)
    ui = widgets.VBox([img_idx_input, pathology_dropdown, strength_slider,
                       augment_button, output])
    display(ui)
    return ui


# ---------------------------------------------------------------------------
# 11 Augmentation of the whole dataset
# ---------------------------------------------------------------------------

class AugmentedXRayDataset(Dataset):
    """Yields ``(1, 224, 224)`` tensors, augmented on the fly."""

    def __init__(self, images: np.ndarray, method: Optional[str] = None, strength: float = 0.2):
        self.images = images
        self.method = method
        self.strength = strength

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img = self.images[idx]
        if self.method is not None:
            img = augment_xray(img, self.method, self.strength)
        return torch.as_tensor(np.asarray(img), dtype=torch.float32).reshape(1, 224, 224)


def predict_dataset(
    dataset: Dataset,
    model,
    batch_size: int = 32,
    return_images: bool = False,
    num_workers: int = 0,
):
    """Raw model scores (model order) for every item; optionally also the images.

    Returns ``scores`` or ``(images, scores)`` when ``return_images=True``.
    Keeping the images costs about 2 GB for 10 000 samples.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    device = next(model.parameters()).device

    images = np.empty((len(dataset), 224, 224), dtype=np.float32) if return_images else None
    all_scores, offset = [], 0

    model.eval()
    with torch.inference_mode():
        for batch in loader:
            all_scores.append(model(batch.to(device)).cpu().numpy())
            if return_images:
                images[offset:offset + len(batch)] = batch.squeeze(1).numpy()
            offset += len(batch)

    scores = np.concatenate(all_scores, axis=0)
    return (images, scores) if return_images else scores


def compare_augmentations(
    ctx: XRayContext,
    augmentation_methods: Sequence[str] = AUGMENTATION_METHODS,
    strength: float = 0.6,
    batch_size: int = 32,
    include_original: bool = True,
    return_images: bool = False,
    verbose: bool = True,
) -> dict[str, dict]:
    """Run the model on every augmented copy of the dataset.

    Returns ``{method: {"predictions": (N, n_pathologies) in dataset order}}``,
    plus ``"features"`` (the augmented images) when ``return_images=True``.
    ``"Original"`` reuses ``ctx.scores`` instead of predicting again.
    Resource-heavy: save the result with ``joblib.dump`` and reload it.
    """
    results: dict[str, dict] = {}
    if include_original:
        results["Original"] = {"predictions": ctx.scores}
        if return_images:
            results["Original"]["features"] = ctx.image_features

    for method in augmentation_methods:
        if verbose:
            print(f"Processing: {method}")
        dataset = AugmentedXRayDataset(ctx.image_features, method, strength)
        out = predict_dataset(dataset, ctx.model, batch_size, return_images)
        images, raw = out if return_images else (None, out)

        results[method] = {
            "predictions": convert_to_dataset_label_list(
                raw, ctx.labels, ctx.dataset_to_model_indices_map)
        }
        if return_images:
            results[method]["features"] = images

    return results


def convert_results_to_dataset_order(results: dict[str, dict], ctx: XRayContext) -> dict[str, dict]:
    """Convert results saved by the old notebook (model order) to dataset order."""
    return {
        method: {
            **result,
            "predictions": convert_to_dataset_label_list(
                np.asarray(result["predictions"]), ctx.labels,
                ctx.dataset_to_model_indices_map),
        }
        for method, result in results.items()
    }


def compare_prediction_scores(
    results: dict[str, dict],
    label_indices_map: dict[str, int],
    baseline: str = "Original",
) -> pd.DataFrame:
    """Mean / absolute score change per pathology and augmentation."""
    original = np.asarray(results[baseline]["predictions"])
    rows = []
    for method, result in results.items():
        if method == baseline:
            continue
        predictions = np.asarray(result["predictions"])
        for pathology, idx in label_indices_map.items():
            delta = predictions[:, idx] - original[:, idx]
            rows.append({
                "Pathology": pathology,
                "Augmentation": method,
                "Mean Original": np.nanmean(original[:, idx]),
                "Mean Augmented": np.nanmean(predictions[:, idx]),
                "Mean Delta": np.nanmean(delta),
                "Mean Absolute Delta": np.nanmean(np.abs(delta)),
                "Max Absolute Delta": np.nanmax(np.abs(delta)),
            })
    return pd.DataFrame(rows)


def plot_prediction_sensitivity(
    score_comparison: pd.DataFrame,
    value: str = "Mean Absolute Delta",
    show: bool = True,
):
    pivot = score_comparison.pivot(index="Pathology", columns="Augmentation", values=value)
    fig, ax = plt.subplots(figsize=(1.6 * len(pivot.columns) + 4, 0.45 * len(pivot) + 2),
                           layout="constrained")
    im = _annotated_heatmap(ax, pivot.to_numpy(), list(pivot.columns), list(pivot.index),
                            cmap="Blues", vmin=0, vmax=None, fmt=".3f")
    fig.colorbar(im, ax=ax, label=value.replace("Delta", "prediction change"))
    ax.set_title("Prediction Sensitivity Across Pathologies")
    if show:
        plt.show()
    return fig


def get_classification_counts(gt, scores, threshold: float = THRESHOLD) -> dict[str, int]:
    return {name: int(mask.sum())
            for name, mask in classification_masks(gt, scores, threshold).items()}


def calculate_augmentation_changes(
    results: dict[str, dict],
    ctx: XRayContext,
    threshold: Optional[float] = None,
    baseline: str = "Original",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """TP/FP/FN/TN counts per (pathology, augmentation) and their change vs baseline."""
    threshold = ctx.threshold if threshold is None else threshold
    rows = []
    for method, result in results.items():
        predictions = np.asarray(result["predictions"])
        if len(predictions) != len(ctx.labels):
            raise ValueError(f"Dataset size mismatch for {method}")
        for pathology, idx in ctx.label_indices_map.items():
            rows.append({
                "Pathology": pathology,
                "Augmentation": method,
                **get_classification_counts(ctx.labels[:, idx], predictions[:, idx], threshold),
            })

    counts = pd.DataFrame(rows).set_index(["Pathology", "Augmentation"])
    base = counts.xs(baseline, level="Augmentation")
    delta = counts.sub(base, level="Pathology")
    delta = delta[delta.index.get_level_values("Augmentation") != baseline]
    return counts, delta


def plot_augmentation_heatmaps(delta: pd.DataFrame, show: bool = True):
    """Count change per pathology x augmentation, one panel per outcome.

    Blue = better (more TP/TN, fewer FP/FN), red = worse.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    fig.suptitle("Impact of Data Augmentation on Classification Outcomes",
                 fontsize=16, fontweight="bold")

    for ax, classification in zip(axes.flat, CLASSIFICATIONS):
        matrix = delta[classification].unstack("Augmentation")
        values = matrix.to_numpy(dtype=float)
        max_abs = max(np.nanmax(np.abs(values)), 1)

        im = _annotated_heatmap(
            ax, values, list(matrix.columns), list(matrix.index),
            cmap="RdBu" if classification in ("TP", "TN") else "RdBu_r",
            vmin=None, vmax=None, fmt="+.0f",
            norm=TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs),
        )
        ax.tick_params(axis="x", labelrotation=45)
        ax.set_title(f"Δ {classification}")
        fig.colorbar(im, ax=ax, shrink=0.8)

    if show:
        plt.show()
    return fig


def plot_augmentation_dashboard(
    results: dict[str, dict],
    ctx: XRayContext,
    delta: pd.DataFrame,
    pathologies: Optional[Sequence[str]] = None,
    baseline: str = "Original",
    show: bool = True,
):
    """Per pathology: Δ counts heatmap, ROC curves and PR curves for each augmentation."""
    methods = list(results)
    available = set(delta.index.get_level_values("Pathology"))
    pathologies = [p for p in (pathologies or ctx.label_indices_map) if p in available]
    scores = {m: np.asarray(results[m]["predictions"]) for m in methods}

    colors, j = {}, 0
    for m in methods:
        if m == baseline:
            colors[m] = "black"
        else:
            colors[m] = _METHOD_COLORS[j % len(_METHOD_COLORS)]
            j += 1

    max_abs = max(float(np.nanmax(np.abs(delta[list(CLASSIFICATIONS)].to_numpy()))), 1)
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0, vmax=max_abs)

    fig, axes = plt.subplots(
        len(pathologies), 3,
        figsize=(17, 4.2 * len(pathologies)),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.15, 1, 1]},
        layout="constrained",
    )

    im = None
    for row, pathology in enumerate(pathologies):
        ax_hm, ax_roc, ax_pr = axes[row]

        # Left: Δ counts, outcomes as rows
        changes = delta.xs(pathology, level="Pathology")
        augmentations = [m for m in methods if m in changes.index]
        matrix = changes.reindex(augmentations)[list(CLASSIFICATIONS)].T
        im = _annotated_heatmap(ax_hm, matrix.to_numpy(dtype=float), augmentations,
                                list(matrix.index), cmap="RdBu_r", vmin=None, vmax=None,
                                fmt="+.0f", norm=norm)
        ax_hm.tick_params(axis="x", labelrotation=40)
        ax_hm.set_title(f"{pathology} — Δ counts")

        # Same valid samples for every augmentation
        idx = ctx.label_indices_map[pathology]
        true = ctx.labels[:, idx]
        valid = np.isin(true, [0, 1])
        for m in methods:
            valid &= np.isfinite(scores[m][:, idx])

        if np.unique(true[valid]).size == 2:
            for m in methods:
                y, s = true[valid], scores[m][valid, idx]
                fpr, tpr, _ = roc_curve(y, s)
                precision, recall, _ = precision_recall_curve(y, s)
                style = dict(color=colors[m], lw=2.2 if m == baseline else 1.6,
                             ls="--" if m == baseline else "-")
                ax_roc.plot(fpr, tpr, label=f"{m} ({roc_auc_score(y, s):.3f})", **style)
                ax_pr.plot(recall, precision,
                           label=f"{m} ({average_precision_score(y, s):.3f})", **style)

            ax_roc.plot([0, 1], [0, 1], color="gray", ls=":", lw=1)
            ax_pr.axhline(true[valid].mean(), color="gray", ls=":", lw=1)
            ax_roc.legend(title="AUC", fontsize=8, title_fontsize=8, loc="lower right")
            ax_pr.legend(title="AP", fontsize=8, title_fontsize=8, loc="upper right")
        else:
            for ax in (ax_roc, ax_pr):
                ax.text(0.5, 0.5, "Only one class present", ha="center", va="center",
                        transform=ax.transAxes, color="gray")

        for ax, title, xlabel, ylabel in (
            (ax_roc, "ROC", "False Positive Rate", "True Positive Rate"),
            (ax_pr, "Precision–Recall", "Recall", "Precision"),
        ):
            ax.set(title=f"{pathology} — {title}", xlabel=xlabel, ylabel=ylabel,
                   xlim=(0, 1), ylim=(0, 1.02))
            ax.grid(alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)

    fig.colorbar(im, ax=axes[:, 0], label="Δ count", shrink=0.4, location="left")
    fig.suptitle("Augmentation comparison by pathology", fontsize=15)
    if show:
        plt.show()
    return fig
