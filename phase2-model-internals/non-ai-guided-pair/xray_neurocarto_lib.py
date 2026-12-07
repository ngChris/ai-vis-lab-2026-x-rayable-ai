"""NeuroCartography-style neuron summarisation for the torchxrayvision DenseNet.

Follows Park et al. 2021 (arXiv:2108.12931):

    1. build_atlas              one forward pass -> max activation of every neuron
                                (= channel) per image, and each neuron's top-k images
    2. cluster_neurons          neuron clustering
         stage 1: Jaccard similarity of the top-k image sets
         stage 2: IoU of the highly activated parts of the activation maps
    3. learn_neuron_embedding   neuron embedding from co-activation
       project_embedding        UMAP to 2D
    4. annotate_neurons         OUR ADDITION: describe every neuron by the age,
                                view and pathology labels of its top images
    5. plot_neuron_projection, show_neuron, show_cluster, nearest_neurons
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Optional, Sequence

import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import umap.umap_ as umap
from sklearn.cluster import AgglomerativeClustering

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import plotly.colors as pc
import plotly.graph_objects as go

from typing import Sequence

import ipywidgets as widgets

from xray_core_lib import DENSENET_LAYERS, DEVICE, RANDOM_STATE, XRayContext

__all__ = [
    "NeuronAtlas", "iter_activations", "build_atlas",
    "top_image_jaccard", "activation_map_iou", "cluster_neurons",
    "sample_coactivation_pairs", "learn_neuron_embedding", "project_embedding",
    "annotate_neurons", "summarize_clusters", "nearest_neurons",
    "plot_neuron_projection", "show_neuron", "show_cluster",
]


# ---------------------------------------------------------------------------
# 1 Activations and top-k images
# ---------------------------------------------------------------------------

@dataclass
class NeuronAtlas:
    """All neurons of the chosen layers, with a global neuron id 0..n_neurons-1."""
    layers: list[str]
    # (n_neurons,) index into ``layers``
    layer_of: np.ndarray
    # (n_neurons,) channel index inside its layer
    channel_of: np.ndarray
    # (n_images, n_neurons) max of the activation map
    max_act: np.ndarray
    # (n_neurons, k) image indices, strongest first
    top_images: np.ndarray

    @property
    def n_neurons(self) -> int:
        return len(self.layer_of)

    @property
    def k(self) -> int:
        return self.top_images.shape[1]

    def neurons_in(self, layer: str) -> np.ndarray:
        return np.flatnonzero(self.layer_of == self.layers.index(layer))

    def name(self, neuron: int) -> str:
        return f"{self.layers[self.layer_of[neuron]]}-{self.channel_of[neuron]}"


def iter_activations(
    model,
    image_features: np.ndarray,
    layers: Sequence[str],
    idx: Optional[np.ndarray] = None,
    batch_size: int = 32,
    device=DEVICE,
) -> Iterator[tuple[np.ndarray, dict[str, torch.Tensor]]]:
    """Yield ``(image_indices, {layer: activation[B, C, H, W]})`` per batch."""
    idx = np.arange(len(image_features)) if idx is None else np.asarray(idx)
    captured: dict[str, torch.Tensor] = {}
    hooks = [
        getattr(model.features, layer).register_forward_hook(
            lambda _m, _inp, out, layer=layer: captured.__setitem__(layer, out)
        )
        for layer in layers
    ]
    model.eval()
    try:
        for start in range(0, len(idx), batch_size):
            batch_idx = idx[start:start + batch_size]
            batch = torch.as_tensor(image_features[batch_idx], dtype=torch.float32)
            with torch.no_grad():
                model.features(batch.reshape(-1, 1, 224, 224).to(device))
            yield batch_idx, captured
    finally:
        for hook in hooks:
            hook.remove()

#  Preprocessing: Group Neurons Based on Common Preferred Images
def build_atlas(
    ctx: XRayContext,
    layers: Sequence[str] = DENSENET_LAYERS,
    k: int = 50,
    batch_size: int = 32,
    device=DEVICE,
) -> NeuronAtlas:
    """One pass over all images; keeps only the spatial max per neuron.

    ``k``: the paper uses 200 of 1.2M images. With ~10k images keep k at
    roughly 0.5-1 % of the data, otherwise all top sets start to overlap.
    """
    chunks: dict[str, list[np.ndarray]] = {layer: [] for layer in layers}
    for _idx, acts in iter_activations(ctx.model, ctx.image_features, layers,
                                       batch_size=batch_size, device=device):
        for layer in layers:
            chunks[layer].append(acts[layer].amax(dim=(2, 3)).cpu().numpy())

    per_layer = [np.concatenate(chunks[layer]) for layer in layers]
    # (n_images, n_neurons) max of the activation map (max pixel)
    max_act = np.concatenate(per_layer, axis=1).astype(np.float32)
    top_images = np.argsort(-max_act, axis=0)[:k].T
    return NeuronAtlas(
        layers=list(layers),
        layer_of=np.concatenate([np.full(a.shape[1], i) for i, a in enumerate(per_layer)]),
        channel_of=np.concatenate([np.arange(a.shape[1]) for a in per_layer]),
        max_act=max_act,
        top_images=np.ascontiguousarray(top_images),
    )


# ---------------------------------------------------------------------------
# 2 Neuron clustering (paper Sect. 6.1)
# ---------------------------------------------------------------------------

def top_image_jaccard(atlas: NeuronAtlas, neurons: np.ndarray) -> np.ndarray:
    """Stage 1, Eq. 1: Jaccard similarity of the top-k image sets (exact)."""
    member = np.zeros((len(neurons), atlas.max_act.shape[0]), dtype=np.float32)
    member[np.arange(len(neurons))[:, None], atlas.top_images[neurons]] = 1.0
    inter = member @ member.T
    return inter / (2 * atlas.k - inter)


def activation_map_iou(
    ctx: XRayContext,
    atlas: NeuronAtlas,
    layer: str,
    n_images: int = 100,
    rel_threshold: float = 0.5,
    batch_size: int = 32,
    device=DEVICE,
    random_state: int = RANDOM_STATE,
) -> np.ndarray:
    """Stage 2, Eq. 2: do two neurons light up at the same *locations*?

    Uses ``n_images`` sampled from the union of the layer's top images
    (paper: t = 100) and pools intersection / union over those images.
    """
    rng = np.random.default_rng(random_state)
    pool = np.unique(atlas.top_images[atlas.neurons_in(layer)])
    sample = rng.choice(pool, size=min(n_images, len(pool)), replace=False)

    inter = union = None
    for _idx, acts in iter_activations(ctx.model, ctx.image_features, [layer],
                                       idx=sample, batch_size=batch_size, device=device):
        z = acts[layer]
        peak = z.amax(dim=(2, 3), keepdim=True)
        q = ((z > 0) & (z >= rel_threshold * peak)).flatten(2).float()   # (B, C, H*W)
        batch_inter = torch.einsum("bcp,bdp->cd", q, q)
        area = q.sum(dim=(0, 2))
        batch_union = area[:, None] + area[None, :] - batch_inter
        inter = batch_inter if inter is None else inter + batch_inter
        union = batch_union if union is None else union + batch_union
    return (inter / union.clamp(min=1.0)).cpu().numpy()


def cluster_neurons(
    ctx: XRayContext,
    atlas: NeuronAtlas,
    min_top_jaccard: float = 0.05,
    min_map_iou: float = 0.5,
    **iou_kwargs,
) -> pd.DataFrame:
    """Cluster neurons within each layer; returns one row per neuron."""

    # Two neurons can only be merged if they share top images
    # (stage 1, ``min_top_jaccard``); among those, average-linkage clustering
    # merges groups whose mean activation-map IoU is >= ``min_map_iou`` (stage 2).

    cluster = np.empty(atlas.n_neurons, dtype=object)
    for layer in atlas.layers:
        neurons = atlas.neurons_in(layer)
        s_top = top_image_jaccard(atlas, neurons)
        s_map = activation_map_iou(ctx, atlas, layer, **iou_kwargs)
        sim = np.where(s_top >= min_top_jaccard, s_map, 0.0)
        np.fill_diagonal(sim, 1.0)
        labels = AgglomerativeClustering(
            n_clusters=None, metric="precomputed", linkage="average",
            distance_threshold=1.0 - min_map_iou,
        ).fit_predict(1.0 - sim)
        cluster[neurons] = [f"{layer}/c{label}" for label in labels]

    df = pd.DataFrame({
        "neuron": np.arange(atlas.n_neurons),
        "name": [atlas.name(i) for i in range(atlas.n_neurons)],
        "layer": np.asarray(atlas.layers)[atlas.layer_of],
        "channel": atlas.channel_of,
        "cluster": cluster,
    })
    df["cluster_size"] = df.groupby("cluster")["neuron"].transform("size")
    return df


# ---------------------------------------------------------------------------
# 3 Neuron embedding (paper Sect. 6.2)
# ---------------------------------------------------------------------------

# e.g. n_neurons = 4000, k = 50
def sample_coactivation_pairs(atlas: NeuronAtlas, rng: np.random.Generator) -> np.ndarray:
    # Pairs of neurons that share a top image (shuffle + sliding window of 2)

    # neuron_ids: (n_neurons * k)
    # e.g. [0, 0, 1, 1, 2, 2] for 3 neurons
    neuron_ids = np.repeat(np.arange(atlas.n_neurons), atlas.k)
    # image_ids: (n_neurons * k)
    image_ids = atlas.top_images.ravel()

    # sort by image, random order inside each image's neuron list
    # order: (n_neurons * k)
    order = np.lexsort((rng.random(len(image_ids)), image_ids))
    neuron_ids, image_ids = neuron_ids[order], image_ids[order]
    # Now each image is one contiguous block, and the neurons inside each block are shuffled.
    # same_image: ((n_neurons * k) - 1)
    same_image = image_ids[:-1] == image_ids[1:]

    return np.stack([neuron_ids[:-1][same_image], neuron_ids[1:][same_image]], axis=1)


def learn_neuron_embedding(
    atlas: NeuronAtlas,
    dim: int = 30,
    n_negative: int = 10,
    epochs: int = 30,
    lr: float = 0.01,
    batch_size: int = 2048,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
) -> np.ndarray:
    """ Applies word2vec.

    Returns ``(n_neurons, dim)``.
    """
    rng = np.random.default_rng(random_state)
    torch.manual_seed(random_state)

    sizes = np.bincount(atlas.layer_of, minlength=len(atlas.layers))
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    layer_start = torch.as_tensor(starts[atlas.layer_of])
    layer_size = torch.as_tensor(sizes[atlas.layer_of])

    # V: (n_neurons, dim)
    V = torch.nn.Parameter(0.1 * torch.randn(atlas.n_neurons, dim))
    optimizer = torch.optim.Adam([V], lr=lr)

    def negatives(anchor: torch.Tensor) -> torch.Tensor:
        u = torch.rand(len(anchor), n_negative)
        return layer_start[anchor, None] + (u * layer_size[anchor, None]).long()

    for epoch in range(epochs):
        # resampled every epoch
        # pairs: neuron_ids_pairs
        neuron_ids_pairs = torch.as_tensor(sample_coactivation_pairs(atlas, rng))
        neuron_ids_pairs = neuron_ids_pairs[torch.randperm(len(neuron_ids_pairs))]
        total = 0.0
        for start in range(0, len(neuron_ids_pairs), batch_size):
            i, j = neuron_ids_pairs[start:start + batch_size].T
            vi, vj = V[i], V[j]
            positive = F.logsigmoid((vi * vj).sum(-1))
            neg_i = F.logsigmoid(-(vi[:, None, :] * V[negatives(i)]).sum(-1)).sum(-1)
            neg_j = F.logsigmoid(-(vj[:, None, :] * V[negatives(j)]).sum(-1)).sum(-1)
            loss = -(positive + neg_i + neg_j).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(i)
        if verbose and (epoch % 5 == 0 or epoch == epochs - 1):
            print(f"epoch {epoch:3d}  loss {total / len(neuron_ids_pairs):.4f}")
    return V.detach().numpy()


def project_embedding(V: np.ndarray, random_state: int = RANDOM_STATE) -> np.ndarray:
    return umap.UMAP(
        n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine",
        random_state=random_state,
    ).fit_transform(V)


def nearest_neurons(V: np.ndarray, neuron: int, n: int = 10) -> np.ndarray:
    unit = V / np.linalg.norm(V, axis=1, keepdims=True)
    sims = unit @ unit[neuron]
    sims[neuron] = -np.inf
    return np.argsort(-sims)[:n]


# ---------------------------------------------------------------------------
# 4 Annotate neurons (age, view,...)
# ---------------------------------------------------------------------------

# Per neuron: how its top-k images differ from the whole dataset.
def annotate_neurons(ctx: XRayContext, atlas: NeuronAtlas) -> pd.DataFrame:

    # NOTE: Here you can add new annotations!

    # top: (n_neurons, k)
    top = atlas.top_images
    ages = np.asarray(ctx.ages, dtype=float)
    ages[ages < 0] = np.nan
    is_ap = np.asarray(ctx.views) == "ap"
    # use nanmean to counter nans
    out = pd.DataFrame({"neuron": np.arange(atlas.n_neurons)})
    #  mean age of top images - mean age overall (years)
    out["age_shift"] = np.nanmean(ages[top], axis=1) - np.nanmean(ages)
    # fraction AP among top images - fraction AP overall
    out["ap_shift"] = is_ap[top].mean(axis=1) - is_ap.mean()

    enrich = {}
    for j, pathology in enumerate(ctx.pathologies):
        positive = ctx.labels[:, j] == 1
        enrich[f"enrich_{pathology}"] = positive[top].mean(axis=1) - positive.mean()
    enrich = pd.DataFrame(enrich)
    out = pd.concat([out, enrich], axis=1)
    out["top_pathology"] = enrich.idxmax(axis=1).str.removeprefix("enrich_").to_numpy()
    return out


def summarize_clusters(neurons: pd.DataFrame, min_size: int = 2) -> pd.DataFrame:
    # Mean annotation per cluster (``neurons`` = cluster table merged with annotations).
    numeric = [c for c in neurons.columns
               if c in ("age_shift", "ap_shift") or c.startswith("enrich_")]
    grouped = neurons[neurons["cluster_size"] >= min_size].groupby("cluster")
    summary = grouped[numeric].mean()
    summary.insert(0, "size", grouped.size())
    summary.insert(0, "layer", grouped["layer"].first())
    return summary.sort_values("size", ascending=False)


# ---------------------------------------------------------------------------
# 5 Views
# ---------------------------------------------------------------------------

def plot_neuron_projection(
    neurons: pd.DataFrame,
    color: str = "layer",
    highlight: Optional[Sequence[int]] = None,
    ax=None,
):
    if ax is None:
        _, ax = plt.subplots(figsize=(9, 7), layout="constrained")
    values = neurons[color]

    if pd.api.types.is_numeric_dtype(values):
        limit = np.nanpercentile(np.abs(values), 99)
        points = ax.scatter(neurons["x"], neurons["y"], c=values, cmap="coolwarm",
                            vmin=-limit, vmax=limit, s=10, linewidths=0, rasterized=True)
        ax.figure.colorbar(points, ax=ax, label=color, shrink=0.75)
    else:
        categories = list(dict.fromkeys(values))
        cmap = plt.get_cmap("tab20" if len(categories) > 10 else "tab10")
        for n, category in enumerate(categories):
            mask = values == category
            ax.scatter(neurons.loc[mask, "x"], neurons.loc[mask, "y"], s=10, linewidths=0,
                       color=cmap(n % cmap.N), label=category, rasterized=True)
        ax.legend(title=color, frameon=False, markerscale=2.5,
                  loc="upper left", bbox_to_anchor=(1.0, 1.0))
    if highlight is not None:
        chosen = neurons.set_index("neuron").loc[list(highlight)]
        ax.scatter(chosen["x"], chosen["y"], s=70, facecolors="none",
                   edgecolors="black", linewidths=1.2)
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.set_title(f"Neuron projection coloured by {color}")
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def show_neuron(ctx: XRayContext, atlas: NeuronAtlas, neuron: int, n: int = 6,
                axes=None, device=DEVICE):
    layer = atlas.layers[atlas.layer_of[neuron]]
    channel = atlas.channel_of[neuron]
    idx = atlas.top_images[neuron, :n]
    (_, acts), = iter_activations(ctx.model, ctx.image_features, [layer], idx=idx,
                                  batch_size=n, device=device)
    maps = F.interpolate(acts[layer][:, channel:channel + 1], size=224,
                         mode="bilinear", align_corners=False)[:, 0].clamp(min=0).cpu().numpy()

    if axes is None:
        _, axes = plt.subplots(1, n, figsize=(2.4 * n, 2.8), layout="constrained")
    for ax, image_idx, heat in zip(axes, idx, maps):
        ax.imshow(ctx.image_features[image_idx], cmap="gray")
        ax.imshow(heat, cmap="inferno", alpha=0.45)
        age = int(ctx.ages[image_idx])
        ax.set_title(f"{str(ctx.views[image_idx]).upper()}, age {age}", fontsize=8)
        ax.axis("off")
    axes[0].text(0.02, 0.02, atlas.name(neuron), transform=axes[0].transAxes,
                 color="white", fontsize=8, va="bottom")
    return axes


def show_cluster(ctx: XRayContext, atlas: NeuronAtlas, neurons: pd.DataFrame,
                 cluster: str, max_neurons: int = 6, n: int = 6):
    members = neurons.loc[neurons["cluster"] == cluster, "neuron"].to_numpy()[:max_neurons]
    fig, axes = plt.subplots(len(members), n, squeeze=False,
                             figsize=(2.4 * n, 2.7 * len(members)), layout="constrained")
    for row, neuron in zip(axes, members):
        show_neuron(ctx, atlas, int(neuron), n=n, axes=row)
    fig.suptitle(cluster)
    return fig

# ---------------------------------------------------------------------------
# 5 Interactive NeuroCartography-style explorer
# ---------------------------------------------------------------------------

_CATEGORICAL = ("layer", "top_pathology")
# fixed trace positions
_MAIN, _MEMBERS, _NEIGHBORS, _SELECTED = range(4)

# {neuron: heatmaps[n, 224, 224]} for each neuron's top-n images
def top_image_heatmaps(
    ctx: XRayContext, atlas: NeuronAtlas,
    neuron_ids: Sequence[int],
    # top-n images
    n: int = 6, device=DEVICE,
) -> dict[int, np.ndarray]:
    # prepare data
    wanted = {int(nid): atlas.top_images[nid, :n] for nid in neuron_ids}
    layers = sorted({atlas.layers[atlas.layer_of[nid]] for nid in wanted})
    images = np.unique(np.concatenate(list(wanted.values())))
    out = {nid: np.zeros((n, 224, 224), dtype=np.float32) for nid in wanted}

    for batch_idx, acts in iter_activations(ctx.model, ctx.image_features, layers,
                                            idx=images, device=device):
        position = {int(img): p for p, img in enumerate(batch_idx)}
        for nid, top in wanted.items():
            layer = atlas.layers[atlas.layer_of[nid]]
            channel = atlas.channel_of[nid]
            for slot, img in enumerate(top):
                p = position.get(int(img))
                if p is None:
                    continue
                z = acts[layer][p, channel][None, None]
                z = F.interpolate(z, size=224, mode="bilinear", align_corners=False)
                out[nid][slot] = z[0, 0].clamp(min=0).cpu().numpy()
    return out


class NeuronExplorer:
    def __init__(
        self,
        ctx: XRayContext,
        atlas: NeuronAtlas,
        neurons: pd.DataFrame,
        # learned neuron embedding
        V: np.ndarray,
        n_images: int = 6,
        n_neighbors: int = 8,
        max_cluster_rows: int = 8,
        device=DEVICE,
        show_neighbors=False
    ):
        self.ctx, self.atlas, self.V = ctx, atlas, V
        self.neurons = neurons.set_index("neuron", drop=False).sort_index()
        self.n_images, self.n_neighbors = n_images, n_neighbors
        self.max_cluster_rows = max_cluster_rows
        self.device = device
        self.selected: int | None = None
        self.enrich_columns = [c for c in self.neurons.columns if c.startswith("enrich_")]
        self.show_neighbors = show_neighbors
        self._build()
        self._refresh_points()

    # -- construction -------------------------------------------------------

    def _build(self):
        numeric = [c for c in ("age_shift", "ap_shift", "cluster_size") if c in self.neurons]
        self.color_dropdown = widgets.Dropdown(
            options=[*_CATEGORICAL, *numeric, *self.enrich_columns],
            value="layer", description="Colour:",
        )
        self.layer_dropdown = widgets.Dropdown(
            options=["all layers", *self.atlas.layers], description="Layer:",
        )
        self.size_slider = widgets.IntSlider(
            value=1, min=1, max=20, description="Min cluster:", continuous_update=False,
        )
        for control in (self.color_dropdown, self.layer_dropdown, self.size_slider):
            control.observe(lambda _change: self._refresh_points(), names="value")

        self.fig = go.FigureWidget()
        self.fig.add_scattergl(mode="markers", marker=dict(size=5), hoverinfo="text",
                               showlegend=False)
        if self.show_neighbors:
            self.fig.add_scattergl(mode="markers", name="same cluster", hoverinfo="skip",
                                   marker=dict(size=12, symbol="circle-open", color="black",
                                               line=dict(width=2)))
            self.fig.add_scattergl(mode="markers", name="nearest neighbours", hoverinfo="skip",
                                   marker=dict(size=12, symbol="diamond-open", color="#D55E00",
                                               line=dict(width=2)))
        self.fig.add_scattergl(mode="markers", name="selected", hoverinfo="skip",
                               marker=dict(size=16, symbol="star", color="black"))

        # First part - scatter plot of the neuron embedings ( downprojected )
        self.fig.update_layout(
            width=1000, height=800, template="plotly_white",
            margin=dict(l=10, r=10, t=40, b=10),
            xaxis_title="UMAP 1", yaxis_title="UMAP 2",
            legend=dict(itemsizing="constant"),
        )
        self.fig.data[_MAIN].on_click(self._on_click)

        # Second part - Show prevalence
        self.profile = go.FigureWidget()
        self.profile.add_bar(name="neuron")
        self.profile.add_bar(name="cluster mean")
        self.profile.update_layout(
            width=1000, height=800, template="plotly_white", barmode="group",
            margin=dict(l=10, r=10, t=40, b=10),
            yaxis_title="prevalence in top images − overall",
            title_text="Click a neuron",
            legend=dict(orientation="h", y=1.15, x=1, xanchor="right"),
        )

        self.status = widgets.HTML("<i>Click a neuron in the projection.</i>")
        self.images = [widgets.Image(format="png", layout=widgets.Layout(width="560px"))
                       for _ in range(3)]
        self.tabs = widgets.Tab(children=self.images)
        for i, title in enumerate(["Selected neuron", "Same cluster", "Nearest neighbours"]):
            self.tabs.set_title(i, title)

        left = widgets.VBox([
            widgets.HBox([self.color_dropdown, self.layer_dropdown]),
            self.size_slider, self.fig,
        ])
        right = widgets.VBox([self.status, self.profile, self.tabs])
        self.ui = widgets.VBox([left, right])

    #projection

    def _visible(self) -> pd.DataFrame:
        df = self.neurons
        if self.layer_dropdown.value != "all layers":
            df = df[df["layer"] == self.layer_dropdown.value]
        return df[df["cluster_size"] >= self.size_slider.value]

    def _hover_text(self, df: pd.DataFrame) -> list[str]:
        return [
            f"<b>{r.name}</b><br>cluster {r.cluster} ({r.cluster_size} neurons)"
            f"<br>top pathology: {r.top_pathology}"
            f"<br>age shift: {r.age_shift:+.1f} y<br>AP shift: {r.ap_shift:+.2f}"
            for r in df.itertuples(index=False)
        ]

    def _refresh_points(self):
        df = self._visible()
        column = self.color_dropdown.value
        legend_traces = []

        if column in _CATEGORICAL:
            order = self.atlas.layers if column == "layer" else sorted(self.neurons[column].unique())
            palette = pc.qualitative.Safe if len(order) <= 11 else pc.qualitative.Alphabet
            lookup = {cat: palette[i % len(palette)] for i, cat in enumerate(order)}
            marker = dict(size=5, color=df[column].map(lookup).tolist(), showscale=False)
            legend_traces = [
                go.Scattergl(x=[None], y=[None], mode="markers", name=str(cat),
                             marker=dict(size=8, color=color))
                for cat, color in lookup.items()
            ]
        else:
            diverging = column != "cluster_size"
            marker = dict(
                size=5, color=df[column].to_numpy(), showscale=True,
                colorscale="RdBu_r" if diverging else "Viridis",
                cmid=0 if diverging else None,
                colorbar=dict(title=dict(text=column, side="right"), thickness=12),
            )

        with self.fig.batch_update():
            # drop old legend entries
            self.fig.data = self.fig.data[:4]
            main = self.fig.data[_MAIN]
            main.x, main.y = df["x"].to_numpy(), df["y"].to_numpy()
            main.customdata = df["neuron"].to_numpy()
            main.text = self._hover_text(df)
            main.marker = marker
            self.fig.layout.title.text = f"{len(df)} neurons, coloured by {column}"
        if legend_traces:
            self.fig.add_traces(legend_traces)

    def _on_click(self, trace, points, _state):
        if points.point_inds:
            self.select(int(trace.customdata[points.point_inds[0]]))

    # -- selection ----------------------------------------------------------

    def select(self, neuron: int):
        """Select a neuron (same as clicking it); also usable from code."""
        self.selected = neuron
        row = self.neurons.loc[neuron]
        members = self.neurons[self.neurons["cluster"] == row["cluster"]]
        neighbors = self.neurons.loc[nearest_neurons(self.V, neuron, self.n_neighbors)]

        with self.fig.batch_update():
            others = members[members["neuron"] != neuron]
            self.fig.data[_MEMBERS].update(x=others["x"].to_numpy(), y=others["y"].to_numpy())
            self.fig.data[_NEIGHBORS].update(x=neighbors["x"].to_numpy(), y=neighbors["y"].to_numpy())
            self.fig.data[_SELECTED].update(x=[row["x"]], y=[row["y"]])

        labels = [c.removeprefix("enrich_") for c in self.enrich_columns]
        with self.profile.batch_update():
            self.profile.data[0].update(x=labels, y=row[self.enrich_columns].to_numpy(dtype=float))
            self.profile.data[1].update(x=labels, y=members[self.enrich_columns].mean().to_numpy())
            self.profile.layout.title.text = (
                f"{row['name']}: age {row['age_shift']:+.1f} y, AP {row['ap_shift']:+.2f}"
            )

        same_layer = int((neighbors["layer"] == row["layer"]).sum())
        self.status.value = (
            f"<b>{row['name']}</b> in cluster <b>{row['cluster']}</b> "
            f"({len(members)} neurons). {same_layer} of {len(neighbors)} nearest "
            f"neighbours are in the same layer."
        )

        member_ids = members["neuron"].tolist()[:self.max_cluster_rows]
        neighbor_ids = neighbors["neuron"].tolist()
        heat = top_image_heatmaps(self.ctx, self.atlas,
                                  {neuron, *member_ids, *neighbor_ids},
                                  n=self.n_images, device=self.device)
        for image, ids in zip(self.images, ([neuron], member_ids, neighbor_ids)):
            image.value = self._render_rows(ids, heat)

    def _render_rows(self, neuron_ids: Sequence[int], heat: dict[int, np.ndarray]) -> bytes:
        #PNG with one row of top images per neuron, activation map overlaid.
        n = self.n_images
        fig = Figure(figsize=(1.55 * n, 1.8 * len(neuron_ids)), dpi=90, layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(len(neuron_ids), n, squeeze=False)
        for row_axes, nid in zip(axes, neuron_ids):
            info = self.neurons.loc[nid]
            for col, (ax, image_idx) in enumerate(zip(row_axes, self.atlas.top_images[nid, :n])):
                ax.imshow(self.ctx.image_features[image_idx], cmap="gray")
                ax.imshow(heat[nid][col], cmap="inferno", alpha=0.45)
                ax.set_title(f"{str(self.ctx.views[image_idx]).upper()}, "
                             f"age {int(self.ctx.ages[image_idx])}", fontsize=7, pad=2)
                ax.axis("off")
            row_axes[0].text(
                0.03, 0.03, f"{info['name']}\n{info['top_pathology']}",
                transform=row_axes[0].transAxes, color="white", fontsize=7, va="bottom",
                bbox=dict(facecolor="black", alpha=0.55, pad=1.5, linewidth=0),
            )
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png")
        return buffer.getvalue()


def create_neuron_explorer(ctx, atlas, neurons, V, show: bool = True, **kwargs) -> NeuronExplorer:
    explorer = NeuronExplorer(ctx, atlas, neurons, V, **kwargs)
    if show:
        from IPython.display import display
        display(explorer.ui)
    return explorer