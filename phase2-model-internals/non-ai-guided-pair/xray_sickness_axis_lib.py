from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import ConnectionPatch
from matplotlib.patches import Wedge, Circle

from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from xray_core_lib import RANDOM_STATE, XRayContext

__all__ = [
    "ModelInternals", "extract_internals",
    "correlation_matrices", "cluster_order", "plot_similarity_heatmaps",
    "SicknessAxis", "compute_axis", "describe_axis",
    "logit_variance_explained", "plot_variance_explained",
    "axis_covariate_frame", "plot_axis_by_age_and_view", "axis_regression",
    "select_ruler_images", "plot_axis_image_ruler",
    "remove_axis", "plot_residual_structure", "auc_table",
]

_BURDEN_COLORS = ["#0072B2", "#009E73", "#E69F00", "#D55E00"]
_VIEW_COLORS = {"pa": "#0072B2", "ap": "#D55E00"}


# ---------------------------------------------------------------------------
# 1 Opening the model: penultimate features, logits and head weights
# ---------------------------------------------------------------------------

@dataclass
class ModelInternals:
    features: np.ndarray        # (N, D) input of the classifier head
    logits: np.ndarray          # (N, P) pre-sigmoid, dataset order
    weights: np.ndarray         # (P, D) head weight vectors, dataset order
    bias: np.ndarray            # (P,)
    pathologies: list[str]


def extract_internals(ctx: XRayContext, batch_size: int = 32, check: bool = True) -> ModelInternals:
    """Run the model once and record what enters the classifier head.

    A hook on ``model.classifier`` captures its input, so this does not depend
    on how torchxrayvision names its feature method. The logits are rebuilt
    from the head weights; ``ctx.scores`` are those logits after sigmoid and
    the library's operating-point normalisation.
    """
    model = ctx.model
    head = model.classifier
    captured: list[np.ndarray] = []

    def hook(_module, args):
        captured.append(args[0].detach().cpu().numpy())

    device = next(model.parameters()).device
    images = torch.as_tensor(ctx.image_features, dtype=torch.float32).reshape(-1, 1, 224, 224)

    handle = head.register_forward_pre_hook(hook)
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(images), batch_size):
                model(images[start:start + batch_size].to(device))
    finally:
        handle.remove()

    features = np.concatenate(captured, axis=0).astype(np.float64)

    # Head rows for the pathologies we evaluate, reordered to dataset order
    model_idx = [ctx.dataset_to_model_indices_map[i] for i in range(len(ctx.pathologies))]
    weights = head.weight.detach().cpu().numpy()[model_idx].astype(np.float64)
    bias = head.bias.detach().cpu().numpy()[model_idx].astype(np.float64)
    logits = features @ weights.T + bias

    if check:
        # The score is a monotonic function of the logit, so the ranks must agree.
        # A low value here means the pathology columns are misaligned.
        for j, pathology in enumerate(ctx.pathologies):
            rho = spearmanr(logits[:, j], ctx.scores[:, j]).statistic
            if not rho > 0.99:
                raise RuntimeError(
                    f"{pathology}: rebuilt logits do not match ctx.scores "
                    f"(Spearman {rho:.3f}). Check the pathology index mapping."
                )

    return ModelInternals(features, logits, weights, bias, list(ctx.pathologies))


# ---------------------------------------------------------------------------
# 2 Three views of disease similarity
# ---------------------------------------------------------------------------

def _corr(X: np.ndarray) -> np.ndarray:
    """Pearson correlation between columns; constant columns give NaN."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(np.asarray(X, dtype=float), rowvar=False)


def _cosine(W: np.ndarray) -> np.ndarray:
    Wn = W / np.linalg.norm(W, axis=1, keepdims=True)
    return Wn @ Wn.T


def correlation_matrices(ctx: XRayContext, internals: ModelInternals) -> dict[str, pd.DataFrame]:
    """Label co-occurrence, prediction correlation, head-weight cosine, and excess.

    - ``labels``: phi coefficient between the 0/1 ground-truth labels
      (uncertain and missing labels count as 0, as in ``ctx.labels``).
    - ``predictions``: correlation between logits across images.
    - ``weights``: cosine between the head's weight vectors. This is the
      similarity built into the head itself, independent of the test images.
    - ``excess``: predictions minus labels. Positive = the model ties two
      findings together more strongly than the labels do.
    """
    names = internals.pathologies
    labels = _corr((ctx.labels == 1).astype(float))
    predictions = _corr(internals.logits)
    weights = _cosine(internals.weights)

    def frame(values):
        return pd.DataFrame(values, index=names, columns=names)

    return {
        "labels": frame(labels),
        "predictions": frame(predictions),
        "weights": frame(weights),
        "excess": frame(predictions - labels),
    }


def cluster_order(similarity: pd.DataFrame | np.ndarray, return_linkage: bool = False):
    """Row order from average-linkage clustering on ``1 - similarity``."""
    S = np.asarray(similarity, dtype=float)
    D = 1.0 - np.nan_to_num(S, nan=0.0)
    D = np.clip((D + D.T) / 2.0, 0.0, None)
    np.fill_diagonal(D, 0.0)
    Z = linkage(squareform(D, checks=False), method="average")
    order = leaves_list(Z)
    return (order, Z) if return_linkage else order


def _heatmap(ax, frame: pd.DataFrame, order, title: str, vlim: float = 1.0, show_y: bool = True):
    """Diverging heatmap with a neutral midpoint and a value in every cell."""
    values = frame.to_numpy(dtype=float)[np.ix_(order, order)]
    names = [frame.index[i] for i in order]
    im = ax.imshow(values, cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vlim, vcenter=0, vmax=vlim))

    ax.set_xticks(range(len(names)), names, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(names)), names if show_y else [], fontsize=8)
    ax.set_title(title, fontsize=11)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            if i == j or not np.isfinite(v):
                continue
            ax.text(j, i, f"{v:.2f}".replace("0.", "."), ha="center", va="center",
                    fontsize=6.5, color="white" if abs(v) > 0.6 * vlim else "#222222")
    return im


def plot_similarity_heatmaps(
    mats: dict[str, pd.DataFrame],
    order: Optional[Sequence[int]] = None,
    show: bool = True,
):
    """Four heatmaps in one shared row order (clustered on the predictions)."""
    if order is None:
        order = cluster_order(mats["predictions"])

    panels = [
        ("labels", "Label co-occurrence (phi)"),
        ("predictions", "Prediction correlation (logits)"),
        ("weights", "Head-weight cosine"),
        ("excess", "Excess: predictions - labels"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(22, 6.2), layout="constrained")
    for k, (ax, (key, title)) in enumerate(zip(axes, panels)):
        im = _heatmap(ax, mats[key], order, title, show_y=(k == 0))
    fig.colorbar(im, ax=axes, shrink=0.7, label="Similarity (-1 to 1)")
    fig.suptitle("Which findings go together: in the labels, in the predictions, in the weights",
                 fontsize=14)
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# 3 The axis
# ---------------------------------------------------------------------------

@dataclass
class SicknessAxis:
    direction: np.ndarray                 # (D,) unit vector in feature space
    mean: np.ndarray                      # (D,) feature mean used for centring
    scores: np.ndarray                    # (N,) centred projection, feature units
    method: str
    pc_scores: np.ndarray                 # (N, n_components) PCA scores of the features
    explained_variance_ratio: np.ndarray  # (n_components,)

    @property
    def z(self) -> np.ndarray:
        """Axis score in standard deviations."""
        return (self.scores - self.scores.mean()) / self.scores.std()


def compute_axis(
    internals: ModelInternals,
    method: str = "pc1",
    n_components: int = 10,
    random_state: int = RANDOM_STATE,
) -> SicknessAxis:
    """Define the candidate "sickness axis".

    ``method="pc1"``        first principal component of the features: the
                            direction along which images differ most. Purely
                            data-driven, so check ``describe_axis`` to see
                            whether it tracks disease, view, or something else.
    ``method="mean_head"``  mean of the normalised head weight vectors: the
                            direction that raises all findings at once.

    If both methods give similar results, the finding does not depend on how
    the axis was defined. The sign is fixed so that a higher score means a
    higher average logit.
    """
    Z = internals.features
    mean = Z.mean(axis=0)
    n_components = min(n_components, Z.shape[0] - 1, Z.shape[1])
    pca = PCA(n_components=n_components, random_state=random_state).fit(Z)
    pc_scores = pca.transform(Z)

    if method == "pc1":
        direction = pca.components_[0].copy()
    elif method == "mean_head":
        W = internals.weights
        direction = (W / np.linalg.norm(W, axis=1, keepdims=True)).mean(axis=0)
    else:
        raise ValueError(f"Unknown axis method: {method}")

    direction = direction / np.linalg.norm(direction)
    scores = (Z - mean) @ direction

    if np.corrcoef(scores, internals.logits.mean(axis=1))[0, 1] < 0:
        direction, scores = -direction, -scores

    # Keep PC1 pointing the same way as the axis, so the plots agree
    if np.corrcoef(pc_scores[:, 0], scores)[0, 1] < 0:
        pc_scores[:, 0] *= -1

    return SicknessAxis(direction, mean, scores, method, pc_scores, pca.explained_variance_ratio_)


def describe_axis(ctx: XRayContext, axis: SicknessAxis) -> pd.Series:
    """What does the axis track? Run this before calling it a "sickness" axis.

    AUC values treat the axis score as a classifier for the named property;
    0.5 means the axis carries no information about it.
    """
    n_findings = (ctx.labels == 1).sum(axis=1)
    ages = np.asarray(ctx.ages, dtype=float)
    views = np.asarray(ctx.views)
    s = axis.scores
    out = {
        "axis definition": axis.method,
        "share of feature variance on PC1": float(axis.explained_variance_ratio[0]),
        "Spearman with number of findings": float(spearmanr(s, n_findings).statistic),
    }
    any_finding = n_findings > 0
    if any_finding.any() and (~any_finding).any():
        out["AUC for any finding"] = float(roc_auc_score(any_finding, s))
    known_age = ages > 0
    if known_age.sum() > 2:
        out["Spearman with age"] = float(spearmanr(s[known_age], ages[known_age]).statistic)
    frontal = np.isin(views, ["ap", "pa"])
    if (views[frontal] == "ap").any() and (views[frontal] == "pa").any():
        out["AUC for AP (vs PA)"] = float(roc_auc_score(views[frontal] == "ap", s[frontal]))
    return pd.Series(out)


def logit_variance_explained(
    internals: ModelInternals,
    axis: SicknessAxis,
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Share of each disease logit's variance explained by the axis and by single PCs.

    A logit is linear in the features, so the share explained by one direction
    is the squared correlation between the logit and the score on it. PCs are
    uncorrelated, so their shares add up (to 1 over all PCs).
    """
    n_pcs = min(n_pcs, axis.pc_scores.shape[1])
    columns = {"Axis": axis.scores}
    columns.update({f"PC{k + 1}": axis.pc_scores[:, k] for k in range(n_pcs)})

    table = {
        name: [np.corrcoef(internals.logits[:, j], score)[0, 1] ** 2
               for j in range(len(internals.pathologies))]
        for name, score in columns.items()
    }
    return pd.DataFrame(table, index=internals.pathologies)


def plot_variance_explained(
    internals: ModelInternals,
    axis: SicknessAxis,
    n_pcs: int = 5,
    show: bool = True,
):
    """Left: how concentrated the features are. Right: R² of each logit per direction."""
    r2 = logit_variance_explained(internals, axis, n_pcs).sort_values("Axis", ascending=False)

    fig, (ax_scree, ax_r2) = plt.subplots(
        1, 2, figsize=(14, 0.42 * len(r2) + 2.6), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1.5]},
    )

    ratio = axis.explained_variance_ratio
    ax_scree.bar(np.arange(1, len(ratio) + 1), ratio, color="#0072B2", width=0.7)
    ax_scree.set(xlabel="Principal component of the penultimate features",
                 ylabel="Share of feature variance",
                 title="How concentrated is the representation?")
    ax_scree.set_xticks(np.arange(1, len(ratio) + 1))
    ax_scree.spines[["top", "right"]].set_visible(False)
    ax_scree.grid(axis="y", alpha=0.3)

    values = r2.to_numpy()
    im = ax_r2.imshow(values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax_r2.set_xticks(range(r2.shape[1]), r2.columns)
    ax_r2.set_yticks(range(r2.shape[0]), r2.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax_r2.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                       color="white" if values[i, j] > 0.55 else "#222222")
    ax_r2.set_title(f"Share of each disease logit explained (axis = {axis.method})")
    fig.colorbar(im, ax=ax_r2, label="R²", shrink=0.8)

    if show:
        plt.show()
    return fig

# ---------------------------------------------------------------------------
# 3c Show twin patients
# -----

def select_twin_images(
    ctx: XRayContext,
    axis: SicknessAxis,
    young_max_age: int = 40,
    old_min_age: int = 80,
    young_view = 'pa',
    old_view = 'ap'
) -> pd.DataFrame:

    z = axis.z
    all_views = np.asarray(ctx.views)
    ages = np.asarray(ctx.ages)
    n_findings = (ctx.labels == 1).sum(axis=1)

    idx_zero_findings = n_findings == 0

    groups = {
        f"Under {young_max_age}, view ({young_view})":
            idx_zero_findings & (all_views == young_view) & (ages > 0) & (ages < young_max_age),
        f"{old_min_age} or older, view ({old_view})":
            idx_zero_findings & (all_views == old_view) & (ages >= old_min_age),
    }

    twins = []
    for name, mask in groups.items():
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            raise ValueError(f"No images in group: {name}")

        median = np.median(z[candidates])
        # each twin is the image closest to its group's median score,
        idx = int(candidates[np.argmin(np.abs(z[candidates] - median))])

        twins.append({
            "group": name,
            "index": idx,
            "axis_z": float(z[idx]),
            # 0-100 meter: share of all images that score lower than this one
            "meter": float((z < z[idx]).mean() * 100),
            "age": int(ages[idx]),
            "view": str(all_views[idx]),
            "n_findings": int(n_findings[idx]),
            "group_size": int(len(candidates)),
        })

    return pd.DataFrame(twins)

def line_gauge(value, vmin=0.0, vmax=1.0, label="", ax=None,
               color="#D55E00", low_label="looks healthy", high_label="looks sick"):
    """A horizontal meter: a grey track from vmin to vmax, filled up to ``value``."""
    ax = plt.gca() if ax is None else ax
    value = float(np.clip(value, vmin, vmax))

    # Track, filled part and marker
    ax.plot([vmin, vmax], [0, 0], color="#DDDDDD", lw=14, solid_capstyle="round")
    ax.plot([vmin, value], [0, 0], color=color, lw=14, solid_capstyle="round")
    ax.plot([value], [0], marker="o", ms=20, color="white",
            markeredgecolor=color, markeredgewidth=3, zorder=3)

    # The reading above the marker, the two ends below the track
    ax.text(value, 0.55, f"{value:.0f}", ha="center", va="bottom",
            fontsize=18, fontweight="bold", color="#222222")
    ax.text(vmin, -0.55, f"{vmin:g}\n{low_label}", ha="left", va="top",
            fontsize=10, color="#555555")
    ax.text(vmax, -0.55, f"{vmax:g}\n{high_label}", ha="right", va="top",
            fontsize=10, color="#555555")
    if label:
        ax.set_title(label, fontsize=11, color="#222222", pad=4)

    pad = 0.04 * (vmax - vmin)
    ax.set(xlim=(vmin - pad, vmax + pad), ylim=(-2.2, 1.9))
    ax.axis("off")
    return ax


def plot_twins(ctx: XRayContext, twins: pd.DataFrame, show: bool = True):
    """Two patients with the same record side by side, each with the model's meter below."""
    n = len(twins)
    fig, axes = plt.subplots(
        2, n, figsize=(5.2 * n, 7.6), squeeze=False, layout="constrained",
        gridspec_kw={"height_ratios": [4, 1.3]},
    )

    for col, (_, twin) in enumerate(twins.iterrows()):
        ax_img, ax_gauge = axes[0, col], axes[1, col]

        ax_img.imshow(np.asarray(ctx.image_features[twin["index"]]).squeeze(),
                      cmap="gray", vmin=-1024, vmax=1024)
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        findings = ("no recorded findings" if twin["n_findings"] == 0
                    else f"{twin['n_findings']} recorded finding(s)")
        ax_img.set_title(f"{twin['group']}\nage {twin['age']} · {findings}", fontsize=12)

        line_gauge(
            twin["meter"], 0, 100, ax=ax_gauge,
            label=f"Looks sicker to the model than {twin['meter']:.0f} of 100 patients",
        )

    fig.suptitle("Same record, different reading: how sick the model thinks each X-ray looks",
                 fontsize=14)
    fig.supxlabel("Each X-ray is the typical case of its group (closest to the group's middle reading).",
                  fontsize=9, color="#555555")
    if show:
        plt.show()
    return fig

# ---------------------------------------------------------------------------
# 3b Image ruler: what does "further along the axis" look like?
# ---------------------------------------------------------------------------

def select_ruler_images(
    ctx: XRayContext,
    axis: SicknessAxis,
    percentiles: Sequence[float] = (5, 25, 50, 75, 95),
    views: Sequence[str] = ("pa", "ap"),
) -> pd.DataFrame:
    """Pick one image per view and percentile by a fixed rule.

    The percentiles are taken over the whole sample, so both views are
    compared at the same axis positions. For each position the image of that
    view with the closest axis score is chosen; an image is used only once.
    """
    z = axis.z
    all_views = np.asarray(ctx.views)
    ages = np.asarray(ctx.ages)
    n_findings = (ctx.labels == 1).sum(axis=1)
    targets = np.percentile(z, percentiles)

    rows = []
    for view in views:
        candidates = np.flatnonzero(all_views == view)
        if len(candidates) < len(percentiles):
            raise ValueError(f"Not enough '{view}' images for the ruler.")
        used: set[int] = set()
        for percentile, target in zip(percentiles, targets):
            by_distance = candidates[np.argsort(np.abs(z[candidates] - target))]
            idx = next(int(i) for i in by_distance if int(i) not in used)
            used.add(idx)
            rows.append({
                "view": view,
                "percentile": percentile,
                "target_z": float(target),
                "index": idx,
                "axis_z": float(z[idx]),
                "age": int(ages[idx]),
                "n_findings": int(n_findings[idx]),
            })
    return pd.DataFrame(rows)


def plot_axis_image_ruler(
    ctx: XRayContext,
    axis: SicknessAxis,
    percentiles: Sequence[float] = (5, 25, 50, 75, 95),
    views: Sequence[str] = ("pa", "ap"),
    bins: int = 60,
    show: bool = True,
):
    """Example X-rays along the axis: first view above the ruler, second below.

    The middle panel is the ruler: the axis score in SD, with the score
    distribution of each view. Dashed lines mark the percentiles of the whole
    sample; each thumbnail is connected to its own position.
    Returns ``(figure, selection)`` so the chosen images can be reported.
    """
    selection = select_ruler_images(ctx, axis, percentiles, views)
    z = axis.z
    all_views = np.asarray(ctx.views)
    n = len(percentiles)

    fig = plt.figure(figsize=(3.2 * n, 10.5), layout="constrained")
    gs = GridSpec(3, n, figure=fig, height_ratios=[1, 0.5, 1])
    ax_ruler = fig.add_subplot(gs[1, :])

    # Ruler: one outline per view, same bins
    edges = np.linspace(np.percentile(z, 0.5), np.percentile(z, 99.5), bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    top = 0.0
    for view in views:
        density, _ = np.histogram(z[all_views == view], bins=edges, density=True)
        color = _VIEW_COLORS.get(view, "#444444")
        ax_ruler.fill_between(centers, density, color=color, alpha=0.15, lw=0)
        ax_ruler.plot(centers, density, color=color, lw=2,
                      label=f"{view.upper()} (n = {int((all_views == view).sum()):,})")
        top = max(top, density.max())

    targets = selection.drop_duplicates("percentile")
    for percentile, target in zip(targets["percentile"], targets["target_z"]):
        ax_ruler.axvline(target, color="#555555", lw=1, ls="--")
        ax_ruler.text(target, top * 1.04, f"{percentile:g}th", ha="center", va="bottom",
                      fontsize=9, color="#333333")
    ax_ruler.set(xlim=(edges[0], edges[-1]), ylim=(0, top * 1.22),
                 xlabel="Axis score (SD)   low  →  high", ylabel="Share of images")
    ax_ruler.set_yticks([])
    ax_ruler.spines[["top", "right", "left"]].set_visible(False)
    ax_ruler.legend(frameon=False, loc="upper left", title="View")

    # Thumbnails: first view above the ruler, the others below
    for row, view in zip([0, 2], views):
        picks = selection[selection["view"] == view].reset_index(drop=True)
        for col, pick in picks.iterrows():
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(np.asarray(ctx.image_features[pick["index"]]).squeeze(),
                      cmap="gray", vmin=-1024, vmax=1024)
            ax.set_xticks([])
            ax.set_yticks([])
            findings = "finding" if pick["n_findings"] == 1 else "findings"
            ax.set_title(
                f"score {pick['axis_z']:+.2f} SD\n"
                f"age {pick['age']} · {pick['n_findings']} {findings}",
                fontsize=10,
            )
            for spine in ax.spines.values():
                spine.set_edgecolor(_VIEW_COLORS.get(view, "#444444"))
                spine.set_linewidth(2.5)
            if col == 0:
                ax.set_ylabel(f"{view.upper()} view", fontsize=13, labelpad=10)

            # Line from the thumbnail to its position on the ruler
            above = row == 0
            fig.add_artist(ConnectionPatch(
                xyA=(0.5, 0.0 if above else 1.0), coordsA=ax.transAxes,
                xyB=(pick["axis_z"], top * 1.22 if above else 0.0), coordsB=ax_ruler.transData,
                color=_VIEW_COLORS.get(view, "#444444"), lw=1.2, alpha=0.8,
            ))

    fig.suptitle("What the axis looks like: X-rays at fixed percentiles of the axis score",
                 fontsize=14)
    if show:
        plt.show()
    return fig, selection


# ---------------------------------------------------------------------------
# 4 Age and view along the axis
# ---------------------------------------------------------------------------

def axis_covariate_frame(ctx: XRayContext, axis: SicknessAxis) -> pd.DataFrame:
    """One row per image with a known age and an AP/PA view.

    ``axis_z`` is the axis score in standard deviations over the whole sample.
    ``n_findings`` is the number of positive ground-truth labels.
    """
    df = pd.DataFrame({
        "axis_z": axis.z,
        "age": np.asarray(ctx.ages, dtype=float),
        "view": np.asarray(ctx.views),
        "female": np.asarray(ctx.gender, dtype=float),
        "n_findings": (ctx.labels == 1).sum(axis=1),
    })
    keep = (df["age"] > 0) & df["view"].isin(["ap", "pa"])
    return df[keep].reset_index(drop=True)


def plot_axis_by_age_and_view(
    df: pd.DataFrame,
    age_bins: Sequence[float] = (18, 40, 50, 60, 70, 80, 120),
    min_group_size: int = 20,
    show: bool = True,
):
    """Mean axis score by age group, one line per number of findings, PA next to AP.

    Comparing images with the same number of findings is the point: older
    and AP patients are sicker on average, so a raw age or view trend alone
    would not show that the model treats them differently. If the lines rise
    with age *within* one finding count, the model pushes older patients along
    the axis beyond what their labels explain.
    """
    df = df.copy()
    labels = [f"{int(lo)}-{int(hi) - 1}" for lo, hi in zip(age_bins[:-2], age_bins[1:-1])]
    labels.append(f"{int(age_bins[-2])}+")
    df["age_group"] = pd.cut(df["age"], bins=list(age_bins), labels=labels, right=False)
    df["burden"] = np.minimum(df["n_findings"], 3)
    burden_names = {0: "0 findings", 1: "1 finding", 2: "2 findings", 3: "3+ findings"}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, layout="constrained")
    x = np.arange(len(labels))

    for ax, view in zip(axes, ["pa", "ap"]):
        sub = df[df["view"] == view]
        for burden, color in zip(range(4), _BURDEN_COLORS):
            grouped = (
                sub[sub["burden"] == burden]
                .groupby("age_group", observed=False)["axis_z"]
                .agg(["mean", "sem", "count"])
                .reindex(labels)
            )
            enough = (grouped["count"] >= min_group_size).to_numpy()
            if not enough.any():
                continue
            mean = np.where(enough, grouped["mean"], np.nan)
            ci = np.where(enough, 1.96 * grouped["sem"], np.nan)
            ax.errorbar(x, mean, yerr=ci, color=color, lw=2, marker="o", ms=6,
                        capsize=3, label=burden_names[burden])

        ax.axhline(0, color="gray", lw=1, ls=":")
        ax.set_xticks(x, labels)
        ax.set_xlabel("Patient age (years)")
        ax.set_title(f"{view.upper()} view (n = {len(sub):,})")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Mean axis score (SD), with 95% interval")
    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, title="Ground-truth labels",
               loc="outside right center", frameon=False)
    fig.suptitle("Position on the axis by age and view, at the same number of findings",
                 fontsize=14)
    if show:
        plt.show()
    return fig


def axis_regression(
    df: pd.DataFrame,
    n_boot: int = 500,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Linear model: axis score ~ age + view + sex + number of findings.

    Coefficients are in standard deviations of the axis score: per 10 years
    of age, for AP instead of PA, for female instead of male, and per extra
    finding. Intervals are 95% bootstrap percentiles over images. They are
    too narrow if the sample has duplicate images or several images per
    patient, so load with ``sample_with_replacement=False``.
    """
    df = df[df["female"].isin([0.0, 1.0])]
    y = df["axis_z"].to_numpy()
    X = np.column_stack([
        np.ones(len(df)),
        df["age"].to_numpy() / 10.0,
        (df["view"] == "ap").to_numpy(dtype=float),
        df["female"].to_numpy(),
        df["n_findings"].to_numpy(dtype=float),
    ])
    names = ["intercept", "age (per 10 years)", "AP view (vs PA)",
             "female (vs male)", "per extra finding"]

    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(random_state)
    boots = np.empty((n_boot, X.shape[1]))
    for b in range(n_boot):
        idx = rng.integers(0, len(y), len(y))
        boots[b] = np.linalg.lstsq(X[idx], y[idx], rcond=None)[0]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)

    return pd.DataFrame({"coefficient": coef, "ci_low": lo, "ci_high": hi}, index=names)


# ---------------------------------------------------------------------------
# 5 What is left without the axis
# ---------------------------------------------------------------------------

def remove_axis(internals: ModelInternals, axis: SicknessAxis) -> np.ndarray:
    """Logits after projecting the axis out of the features.

    Equivalent to ``(features - scores * direction) @ W.T + b``: each image
    keeps everything except its position along the axis.
    """
    return internals.logits - np.outer(axis.scores, internals.weights @ axis.direction)


def plot_residual_structure(
    internals: ModelInternals,
    residual_logits: np.ndarray,
    show: bool = True,
):
    """Prediction correlation before and after removing the axis, plus the residual tree.

    Both heatmaps use the row order of the residual clustering. If the
    "opacity" and "local feature" findings form two branches of the tree, that
    split is what the model knows beyond the general axis.
    """
    names = internals.pathologies
    before = pd.DataFrame(_corr(internals.logits), index=names, columns=names)
    after = pd.DataFrame(_corr(residual_logits), index=names, columns=names)
    order, Z = cluster_order(after, return_linkage=True)

    fig, (ax_before, ax_after, ax_tree) = plt.subplots(
        1, 3, figsize=(21, 6.4), layout="constrained",
        gridspec_kw={"width_ratios": [1, 1, 0.7]},
    )
    _heatmap(ax_before, before, order, "Prediction correlation: original")
    im = _heatmap(ax_after, after, order, "Prediction correlation: axis removed", show_y=False)
    fig.colorbar(im, ax=[ax_before, ax_after], shrink=0.7, label="Correlation")

    dendrogram(Z, labels=names, orientation="right", ax=ax_tree,
               color_threshold=0, above_threshold_color="#444444")
    ax_tree.invert_yaxis()   # same top-to-bottom order as the heatmaps
    ax_tree.set_title("Clustering of the residual predictions")
    ax_tree.set_xlabel("Distance (1 - correlation)")
    ax_tree.spines[["top", "right", "left"]].set_visible(False)

    if show:
        plt.show()
    return fig


def auc_table(
    ctx: XRayContext,
    logit_sets: dict[str, np.ndarray],
    mask: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """ROC-AUC per pathology for each set of logits; ``mask`` picks a subgroup.

    Use it to compare original and axis-removed logits, and with a mask
    (for example ``ctx.ages >= 70``) to see whether removing the axis changes
    the gap between age groups or views.
    """
    mask = np.ones(len(ctx.labels), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    rows = {}
    for j, pathology in enumerate(ctx.pathologies):
        y = (ctx.labels[mask, j] == 1)
        row = {"n positive": int(y.sum())}
        for name, logits in logit_sets.items():
            row[name] = roc_auc_score(y, logits[mask, j]) if 0 < y.sum() < len(y) else np.nan
        rows[pathology] = row
    return pd.DataFrame.from_dict(rows, orient="index")