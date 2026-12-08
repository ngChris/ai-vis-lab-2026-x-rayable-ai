"""phase 2 base code for gradcam analysis with implemented caching"""

import copy
import hashlib
from itertools import combinations
from io import BytesIO
import base64
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.metrics.pairwise import cosine_similarity
from phase1_base import (CACHE_DIR, DENSENET121_RES244_CHEX_MODEL, XRAY_IMAGE_FEATURES,
                   XRAY_DATASET_INDICES, XRAY_LABELS_LIST, DATASET_PATHOLOGIES,
                   MODEL_SCORE_PREDICTIONS_CONVERTED, get_classification_indices,
                   get_cache_path)
from pytorch_grad_cam.utils.image import show_cam_on_image

CAM_CACHE_DIR = CACHE_DIR / "gradcam"
_cam_model = None


def _get_cam_model():
    global _cam_model
    if _cam_model is None:
        _cam_model = copy.deepcopy(DENSENET121_RES244_CHEX_MODEL)
        _cam_model.op_threshs = None
        _cam_model.apply_sigmoid = False
        _cam_model.eval()
    return _cam_model


def get_gradcams(indices, pathology, batch_size=32):

    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    cam_model = _get_cam_model()
    target_layers = [cam_model.features[-1]]

    pathology_idx = cam_model.pathologies.index(pathology)
    device = next(cam_model.parameters()).device

    all_cams = []

    with GradCAM(model=cam_model, target_layers=target_layers) as cam:

        for start_idx in range(0, len(indices), batch_size):

            batch_indices = indices[start_idx:start_idx + batch_size]

            input_tensor = torch.as_tensor(XRAY_IMAGE_FEATURES[batch_indices],
                                           dtype=torch.float32,
                                           device=device).reshape(-1, 1, 224, 224)

            input_tensor.requires_grad_(True)

            targets = [ClassifierOutputTarget(pathology_idx) for _ in batch_indices]

            grayscale_cams = cam(input_tensor=input_tensor,
                                 targets=targets)

            all_cams.append(grayscale_cams)

    if not all_cams:
        return np.empty((0, 224, 224), dtype=np.float32)

    return np.concatenate(all_cams, axis=0)


def get_gradcam_cache_path(pathology):
    #one extendable v2 cache per pathology and model configuration
    config = (f"{get_cache_path().stem}|{pathology}|"
              "GradCAM|features[-1]|logits|v2")
    digest = hashlib.sha256(config.encode())
    return CAM_CACHE_DIR / f"{pathology}_{digest.hexdigest()[:20]}.npz"


def _validate_cam_cache(indices, cams, pathology, path):
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or cams.shape != (len(indices), 224, 224)
            or not np.issubdtype(cams.dtype, np.floating)
            or np.any(indices < 0) or np.any(indices >= len(XRAY_DATASET_INDICES))):
        raise ValueError(f"Invalid CAM cache for {pathology}: {path}")


def _read_cam_cache(path, pathology, unique=True):
    with np.load(path, allow_pickle=False) as cache:
        indices = cache["indices"]
        cams = cache["cams"]
        if "pathology" in cache and str(cache["pathology"].item()) != pathology:
            raise ValueError(f"Pathology mismatch: {path}")
    _validate_cam_cache(indices, cams, pathology, path)
    if unique and len(np.unique(indices)) != len(indices):
        raise ValueError(f"Duplicate indices in v2 cache: {path}")
    return indices.astype(np.int64, copy=False), cams.astype(np.float32, copy=False)


def _write_cam_cache(path, indices, cams, pathology):
    """Replace the cache only after the new archive has been written."""
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp.npz", delete=False) as f:
        from pathlib import Path
        temp_path = Path(f.name)
    try:
        np.savez_compressed(temp_path, indices=indices, cams=cams, pathology=pathology)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_or_calculate_gradcams(indices, pathology, batch_size=32):
    """Load requested CAMs in input order; calculate and store only missing indices.

    Run cache-writing operations from a single process to avoid lost updates.
    """

    indices = np.asarray(indices, dtype=np.int64)
    if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(XRAY_DATASET_INDICES)):
        raise ValueError("Invalid image indices")
    if not len(indices):
        return np.empty((0, 224, 224), dtype=np.float32)
    cache_path = get_gradcam_cache_path(pathology)
    if cache_path.exists():
        cached_indices, cached_cams = _read_cam_cache(cache_path, pathology)
    else:
        cached_indices = np.empty(0, dtype=np.int64)
        cached_cams = np.empty((0, 224, 224), dtype=np.float32)
    missing = np.setdiff1d(indices, cached_indices)
    if len(missing):
        print(f"Calculating {len(missing)} new CAMs: {pathology}")
        new_cams = np.asarray(get_gradcams(missing, pathology, batch_size=batch_size), dtype=np.float32)
        _validate_cam_cache(missing, new_cams, pathology, cache_path)
        cached_indices = np.concatenate([cached_indices, missing])
        cached_cams = np.concatenate([cached_cams, new_cams], axis=0)
        _write_cam_cache(cache_path, cached_indices, cached_cams, pathology)
    index_map = {int(idx): pos for pos, idx in enumerate(cached_indices)}
    positions = [index_map[int(idx)] for idx in indices]
    print(f"{pathology}: returning {len(indices)} CAMs ({len(missing)} newly calculated).")
    return cached_cams[positions]


# TODO: evaluate whether this is necessary since no of indices == no of unique indices
def get_unique_indices(indices):
    original_indices = XRAY_DATASET_INDICES[indices]

    _, unique_positions = np.unique(original_indices,
                                    return_index=True)

    return indices[np.sort(unique_positions)]


def load_or_calculate_mean_xray():

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"mean_xray_{get_cache_path().stem}.npy"

    if cache_path.exists():
        print("Loaded mean X-ray from cache.")
        return np.load(cache_path)

    unique_indices = get_unique_indices(np.arange(len(XRAY_IMAGE_FEATURES)))
    mean_xray = np.zeros((224, 224), dtype=np.float64)

    for img_idx in unique_indices:
        mean_xray += XRAY_IMAGE_FEATURES[img_idx]

    mean_xray /= len(unique_indices)
    mean_xray = mean_xray.astype(np.float32)

    np.save(cache_path, mean_xray)
    print(f"Saved mean X-ray (N={len(unique_indices)})")

    return mean_xray


def get_frequency_map(cams, top_fraction=0.2):

    thresholds = np.quantile(cams,
                             1 - top_fraction,
                             axis=(1, 2),
                             keepdims=True)

    masks = (cams >= thresholds) & (cams > 0)
    return np.mean(masks, axis=0)


def aggregate_gradcams(cams, top_fraction=0.2):

    valid = (np.isfinite(cams).all(axis=(1, 2)) & (np.ptp(cams, axis=(1, 2)) > 0))
    valid_cams = cams[valid]

    if len(valid_cams) == 0:
        raise ValueError("No valid Grad-CAMs available.")

    return {"mean": np.mean(valid_cams, axis=0),
            "std": np.std(valid_cams, axis=0),
            "frequency": get_frequency_map(valid_cams, top_fraction),
            "n_valid": len(valid_cams),
            "n_invalid": len(cams) - len(valid_cams)}


def calculate_cam_similarity(aggregated_cams, metric="mean"):
    pathologies = list(aggregated_cams.keys())
    vectors = np.stack([aggregated_cams[pathology][metric].flatten() for pathology in pathologies])
    similarity = cosine_similarity(vectors)

    # exclude empty maps
    invalid = np.linalg.norm(vectors, axis=1) == 0
    similarity[invalid, :] = np.nan
    similarity[:, invalid] = np.nan

    return pd.DataFrame(similarity, index=pathologies, columns=pathologies)


def hotspot_overlap(cam_a, cam_b, top_fraction=0.2):

    mask_a = ((cam_a >= np.quantile(cam_a, 1 - top_fraction)) & (cam_a > 0))
    mask_b = ((cam_b >= np.quantile(cam_b, 1 - top_fraction)) & (cam_b > 0))

    intersection = mask_a & mask_b
    union = mask_a | mask_b

    iou = intersection.sum() / union.sum() if union.any() else np.nan
    overlap = mask_a.astype(int) + 2 * mask_b.astype(int)

    return iou, overlap


def within_image_similarity(cams_a, cams_b):

    valid_a = (np.isfinite(cams_a).all(axis=(1, 2)) & (np.ptp(cams_a, axis=(1, 2)) > 0))
    valid_b = (np.isfinite(cams_b).all(axis=(1, 2)) & (np.ptp(cams_b, axis=(1, 2)) > 0))
    valid = valid_a & valid_b

    a = cams_a[valid].reshape(-1, 224 * 224)
    b = cams_b[valid].reshape(-1, 224 * 224)

    numerator = np.sum(a * b, axis=1)
    denominator = (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))

    return np.clip(numerator / denominator, 0, 1)



def select_classification_indices(outcome="TP", threshold=None, pathologies=None, unique=True, single_label=False):
    
    if outcome not in {"TP", "FP", "TN", "FN"}:
        raise ValueError("outcome must be TP, FP, TN or FN")
    pathologies = DATASET_PATHOLOGIES if pathologies is None else pathologies
    result = {}
    for pathology in pathologies:
        indices = get_classification_indices(pathology, threshold=threshold)[outcome]
        if unique:
            indices = get_unique_indices(indices)

        # single_label means exactly one recorded positive label
        if single_label:
            indices = indices[(XRAY_LABELS_LIST[indices] == 1).sum(axis=1) == 1]
        # retrun pathology -> subset indices
        result[pathology] = indices
    return result


def aggregate_by_pathology(indices_by_pathology, map_loader=load_or_calculate_gradcams,
                           top_fraction=0.2, reference_indices=None):
    """
    Load maps in index order
    map_loader(indices, pathology) must return aligned nonnegative spatial maps
    """
    results = {}
    for pathology, indices in indices_by_pathology.items():
        if not len(indices):
            continue
        reference = indices if reference_indices is None else reference_indices[pathology]
        maps = map_loader(reference, pathology)
        if len(maps) != len(reference):
            raise ValueError("Map/index alignment mismatch")
        if reference_indices is not None:
            positions = {idx: pos for pos, idx in enumerate(reference)}
            maps = maps[[positions[idx] for idx in indices]]
        try:
            results[pathology] = aggregate_gradcams(maps, top_fraction)
        except ValueError as exc:
            print(f"Skipping {pathology}: {exc}")
    return results


def get_prediction_correlation(pathologies, unique=False):
    """Default preserves the original notebook's full-cache correlation."""
    scores = MODEL_SCORE_PREDICTIONS_CONVERTED
    if unique:
        scores = scores[get_unique_indices(np.arange(len(scores)))]
    return pd.DataFrame(scores, columns=DATASET_PATHOLOGIES)[list(pathologies)].corr()


def build_comparison_df(prediction_correlation, mean_similarity, frequency_similarity):
    pathologies = list(mean_similarity.index)
    prediction_correlation = prediction_correlation.loc[pathologies, pathologies]
    frequency_similarity = frequency_similarity.loc[pathologies, pathologies]
    rows, cols = np.triu_indices(len(pathologies), k=1)

    comparison_df = pd.DataFrame({"Pathology A": np.array(pathologies)[rows],
                                  "Pathology B": np.array(pathologies)[cols],
                                  "Prediction Correlation": prediction_correlation.to_numpy()[rows, cols],
                                  "Mean Similarity": mean_similarity.to_numpy()[rows, cols],
                                  "Frequency Similarity": frequency_similarity.to_numpy()[rows, cols]})
    return comparison_df



def compare_within_images(indices_by_pathology, map_loader=load_or_calculate_gradcams,
                          pathologies=None):
    """Compare maps of different targets on the same subset image IDs."""
    pathologies = list(indices_by_pathology) if pathologies is None else list(pathologies)
    within_image_mean = pd.DataFrame(np.nan, index=pathologies, columns=pathologies)
    within_image_std = within_image_mean.copy()

    within_image_count = pd.DataFrame(0, index=pathologies, columns=pathologies)

    within_image_distributions = {}
    for pathology_a, pathology_b in combinations(pathologies, 2):

        common_indices, positions_a, positions_b = np.intersect1d(indices_by_pathology[pathology_a],
                                                                  indices_by_pathology[pathology_b],
                                                                  return_indices=True)

        if len(common_indices) == 0:
            continue

        cams_a = map_loader(indices_by_pathology[pathology_a], pathology_a)
        cams_b = map_loader(indices_by_pathology[pathology_b], pathology_b)

        similarities = within_image_similarity(cams_a[positions_a],
                                               cams_b[positions_b])

        if len(similarities) == 0:
            continue

        within_image_distributions[(pathology_a, pathology_b)] = similarities

        for a, b in [(pathology_a, pathology_b),
                     (pathology_b, pathology_a)]:

            within_image_mean.loc[a, b] = np.mean(similarities)
            within_image_std.loc[a, b] = np.std(similarities)
            within_image_count.loc[a, b] = len(similarities)

        del cams_a, cams_b
    return within_image_mean, within_image_std, within_image_count, within_image_distributions



from matplotlib.colors import ListedColormap

overlap_cmap = ListedColormap(["#222222",
                               "#377eb8",
                               "#e69f00",
                               "#984ea3"])

def cam_to_base64(cam, cmap="jet", vmin=0, vmax=1, background=None):

    buffer = BytesIO()

    if background is not None:

        background = background.astype(np.float32)
        background = plt.Normalize()(background).astype(np.float32)
        background = np.repeat(background[..., None], 3, axis=-1)

        overlay = show_cam_on_image(background, cam, use_rgb=True)

        plt.imsave(buffer, overlay, format="png")

    else:
        plt.imsave(buffer,
                   cam,
                   cmap=cmap,
                   vmin=vmin,
                   vmax=vmax,
                   format="png")

    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")

    return f"data:image/png;base64,{encoded}"


def get_tooltips(metric, outcome="TP"):

    map_name = {"mean": "Mean CAM", "frequency": "Frequency Map"}[metric]

    return f"""
    <div style="padding: 10px;">

        <b style="font-size: 15px;">
            @{{Pathology A}} – @{{Pathology B}}
        </b>

        <hr>

        Prediction Correlation:
            @{{Prediction Correlation}}{{0.000}}<br>

        Mean Cosine Similarity:
            @{{Mean Similarity}}{{0.000}}<br>

        Frequency Cosine Similarity:
            @{{Frequency Similarity}}{{0.000}}<br>

        Mean Hotspot IoU: @mean_iou{{0.000}}<br>
        Frequency Hotspot IoU: @frequency_iou{{0.000}}

        <hr>

        <b>{map_name} – All {outcome}</b>

        <div style="display: flex; gap: 8px; margin-top: 8px;">

            <div style="text-align: center; width: 130px;">
                <b>@{{Pathology A}}</b><br>
                <img src="@{metric}_cam_1" width="130">
            </div>

            <div style="text-align: center; width: 130px;">
                <b>@{{Pathology B}}</b><br>
                <img src="@{metric}_cam_2" width="130">
            </div>

            <div style="text-align: center; width: 130px;">
                <b>Hotspot Overlap</b><br>
                <img src="@{metric}_overlap" width="130">
            </div>

        </div>

        <div style="font-size: 11px; margin-top: 8px;">
            Top 20% attribution regions<br>

            <span style="color:#377eb8;">&#9632;</span>
            Pathology 1

            <span style="color:#e69f00;">&#9632;</span>
            Pathology 2

            <span style="color:#984ea3;">&#9632;</span>
            Shared
        </div>

    </div>
    """

def build_interactive_df(comparison_df, aggregated_cams, top_fraction=0.2, background=None):
    interactive_df = comparison_df.copy()

    for metric in ["mean", "frequency"]:

        cam_images = {pathology: cam_to_base64(result[metric], background=background) for pathology, result in aggregated_cams.items()}

        interactive_df[f"{metric}_cam_1"] = (interactive_df["Pathology A"].map(cam_images))

        interactive_df[f"{metric}_cam_2"] = (interactive_df["Pathology B"].map(cam_images))

        iou_values = []
        overlap_images = []

        for _, pair in interactive_df.iterrows():

            cam_a = aggregated_cams[pair["Pathology A"]][metric]
            cam_b = aggregated_cams[pair["Pathology B"]][metric]

            iou, overlap = hotspot_overlap(cam_a, cam_b, top_fraction)

            iou_values.append(iou)

            overlap_images.append(cam_to_base64(overlap,
                                                cmap=overlap_cmap,
                                                vmin=0,
                                                vmax=3))

        interactive_df[f"{metric}_iou"] = iou_values
        interactive_df[f"{metric}_overlap"] = overlap_images
    return interactive_df

def create_similarity_explorer(interactive_df, outcome="TP"):
    from bokeh.plotting import figure
    from bokeh.layouts import row, column
    from bokeh.models import ColumnDataSource, HoverTool, Legend, LegendItem, CustomJS
    from bokeh.events import MouseLeave
    from bokeh.transform import factor_cmap
    from bokeh.palettes import Viridis4

    interactive_df = interactive_df.copy()
    interactive_df["predcorr_quantile"], predcorr_bins = pd.qcut(interactive_df["Prediction Correlation"], q=4, labels=["Q1", "Q2", "Q3", "Q4"], retbins=True)

    interactive_df["predcorr_quantile"] = (interactive_df["predcorr_quantile"].astype(str))

    source = ColumnDataSource(interactive_df)
    hover_callback = CustomJS(args=dict(source=source),code="""source.selected.indices = cb_data.index.indices.slice();""")

    clear_hover = CustomJS(args=dict(source=source), code="""source.selected.indices = [];""")


    def create_interactive_scatter(metric, title, y_label, map_type="mean", x_metric="Prediction Correlation"):
        p = figure(title=title,
                   x_axis_label=x_metric,
                   y_axis_label=y_label,
                   width=600,
                   height=450,
                   min_border_top=50,
                   min_border_bottom=50,
                   y_range=(0, 1.05),
                   tools="pan,wheel_zoom,box_zoom,reset,save")

        colors = factor_cmap("predcorr_quantile",
                             palette=Viridis4,
                             factors=["Q1", "Q2", "Q3", "Q4"])

        # single renderer for all quantiles
        scatter = p.scatter(x=x_metric,
                            y=metric,
                            source=source,
                            size=9,
                            fill_color=colors,
                            fill_alpha=0.85,
                            line_color="black",
                            line_width=0.5,

                            # hover styling
                            hover_fill_color=colors,
                            hover_line_color="red",
                            hover_line_width=2.5,

                            # linked selection styling
                            selection_fill_color=colors,
                            selection_fill_alpha=1,
                            selection_line_color="red",
                            selection_line_width=2.5,

                            # keep remaining points unchanged
                            nonselection_fill_color=colors,
                            nonselection_fill_alpha=0.85,
                            nonselection_line_color="black",
                            nonselection_line_width=0.5)

        p.add_tools(HoverTool(renderers=[scatter], tooltips=get_tooltips(map_type, outcome), attachment="horizontal", callback=hover_callback))

        p.js_on_event(MouseLeave, clear_hover)

        # ordered legend using the same renderer
        legend_items = []

        for quantile in ["Q1", "Q2", "Q3", "Q4"]:

            positions = np.flatnonzero(interactive_df["predcorr_quantile"].to_numpy() == quantile)

            if len(positions) > 0:
                legend_items.append(LegendItem(label=quantile,
                                               renderers=[scatter],
                                               index=int(positions[0])))

        legend = Legend(items=legend_items,
                        orientation="horizontal",
                        location="center",
                        label_text_font_size="10px",
                        spacing=15,
                        padding=2,
                        margin=2,
                        border_line_alpha=0)

        p.add_layout(legend, "below")
        p.grid.grid_line_alpha = 0.2

        return p


    
    p1 = create_interactive_scatter("Mean Similarity",
                                    "Prediction Correlation vs. Mean Similarity",
                                    "Mean Similarity",
                                    map_type="mean")

    p2 = create_interactive_scatter("Frequency Similarity",
                                    "Prediction Correlation vs. Frequency Similarity",
                                    "Frequency Similarity",
                                    map_type="frequency")

    p3 = create_interactive_scatter("mean_iou",
                                    "Prediction Correlation vs. Mean Hotspot IoU",
                                    "Mean Hotspot IoU",
                                    map_type="mean")

    p4 = create_interactive_scatter("frequency_iou",
                                    "Prediction Correlation vs. Frequency Hotspot IoU",
                                    "Frequency Hotspot IoU",
                                    map_type="frequency")

    # link axes
    p2.x_range = p1.x_range
    p3.x_range = p1.x_range
    p4.x_range = p1.x_range

    # display in browser
    p5 = create_interactive_scatter("mean_iou", "Mean Cosine Similarity vs. Hotspot IoU", "Mean Hotspot IoU", map_type="mean", x_metric="Mean Similarity")
    p6 = create_interactive_scatter("frequency_iou", "Frequency Cosine Similarity vs. Hotspot IoU", "Frequency Hotspot IoU", map_type="frequency", x_metric="Frequency Similarity")
    return column(row(p1, p2, spacing=5), row(p3, p4, spacing=5), row(p5, p6, spacing=5), spacing=0), predcorr_bins
