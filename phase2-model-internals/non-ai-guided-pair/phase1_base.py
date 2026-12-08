"""Refactored base code from phase 1 with implemented caching
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
import torchxrayvision as xrv
import torch.nn.functional as F


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RANDOM_STATE = 42
# from the 65 000 images we only load a subset
MAX_NUMBER_OF_DATA = 10000
THRESHOLD = 0.7
MODEL_NAME = "densenet121-res224-chex"
DATASET_IMAGE_PATH = r"..\ai-vis-lab-2026-x-rayable-ai\phase1-model-behavior\ai-guided-pair\chest_data"
#DATASET_IMAGE_PATH = './nih_data_small'

#xrv.datasets.NIH_Dataset
#xrv.datasets.NIH_Google_Dataset
DATASET_XRAYTORCH_CLASS = xrv.datasets.CheX_Dataset
#DATASET_XRAYTORCH_CLASS = xrv.datasets.NIH_Google_Dataset
RNG = np.random.default_rng(RANDOM_STATE)
CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_VERSION = 1  # Increase when preprocessing or prediction logic changes.
BATCH_SIZE = 32

def load_model(model_weights: str = "densenet121-res224-chex"):
    model = xrv.models.DenseNet(weights=model_weights)
    model.eval()
    return model.to(DEVICE)


DENSENET121_RES244_CHEX_MODEL = load_model(model_weights=MODEL_NAME)
MODEL_PATHOLOGIES = [str(path) for path in DENSENET121_RES244_CHEX_MODEL.pathologies if path != '']


# DATSET LOADING AND LABEL ALIGNMENT

def load_dataset(image_path: str = './chest_data', datasetClass = xrv.datasets.CheX_Dataset, unique_patiens = True):
    transform = torchvision.transforms.Compose([xrv.datasets.XRayCenterCrop(),
                                                xrv.datasets.XRayResizer(224)])
    d_nih = datasetClass(imgpath=image_path, transform=transform, views=["PA", "AP"], unique_patients=unique_patiens)
    print(f'found {len(d_nih)} images')
    return d_nih


XRAY_DATASET = load_dataset(DATASET_IMAGE_PATH, DATASET_XRAYTORCH_CLASS)
# we filter out pathologies which are not predicted by the model
DATASET_PATHOLOGIES = [str(path) for path in XRAY_DATASET.pathologies if path in MODEL_PATHOLOGIES]

# Align datasets to use the same pathologies
xrv.datasets.relabel_dataset(DATASET_PATHOLOGIES, XRAY_DATASET)
# Create a subset using indices
n = min(MAX_NUMBER_OF_DATA, len(XRAY_DATASET))
XRAY_DATASET_INDICES = RNG.choice(len(XRAY_DATASET), size=n, replace=True)
XRAY_DATASET = xrv.datasets.SubsetDataset(XRAY_DATASET, idxs=XRAY_DATASET_INDICES)
DATASET_LABEL_INDICES_MAP = {name: DATASET_PATHOLOGIES.index(name) for name in DATASET_PATHOLOGIES}
DATASET_INDICES_LABEL_MAP = {DATASET_LABEL_INDICES_MAP[l]:l for l in DATASET_LABEL_INDICES_MAP}
print(f'Selected {len(XRAY_DATASET)} images (lazy loading)')
print(f'There are now {len(XRAY_DATASET.pathologies)} pathologies.')


def get_patient_gender(dataset):
    metadata = getattr(dataset, "csv", None)

    def normalize_gender(value):
        value = str(value).strip().lower()

        if value == 'm' or value == 'male':
            return 0.0
        if value == 'f' or value == 'female':
            return 1.0
        return 2.0
    metadata_name = "Sex" if "Sex" in metadata else "Patient Gender"
    return metadata[metadata_name].map(normalize_gender).to_numpy()


XRAY_GENDER_LIST = get_patient_gender(XRAY_DATASET)


def get_patient_age(dataset):
    metadata = getattr(dataset, "csv", None)

    def parse_age(value):
        value = str(value).strip().lower()

        try:
            return int(float(value))
        except ValueError:
            # TODO: handle proberly
            return -1
    metadata_name = "Age" if "Age" in metadata else "Patient Age"
    return metadata[metadata_name].map(parse_age).to_numpy()


XRAY_AGE_LIST = get_patient_age(XRAY_DATASET)


def get_dataset_views(dataset):
    metadata = getattr(dataset, "csv", None)

    def parse_age(value):
        value = str(value).strip().lower()

        try:
            return value
        except ValueError:
            # TODO: handle proberly
            return -1
    metadata_name = "AP/PA" if "AP/PA" in metadata else "View Position"
    return metadata[metadata_name].map(parse_age).to_numpy()


XRAY_VIEW_LIST = get_dataset_views(XRAY_DATASET)


def get_image(img_idx):
    return np.asarray(XRAY_DATASET[int(img_idx)]["img"], dtype=np.float32).squeeze()


class LazyImageFeatures:
    """Indexable image collection; only requested images are loaded."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.shape = (len(dataset), 224, 224)
        self.dtype = np.dtype(np.float32)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        if isinstance(index, (int, np.integer)):
            index = int(index)
            if index < 0:
                index += len(self)
            if not 0 <= index < len(self):
                raise IndexError(index)
            return np.asarray(self.dataset[index]["img"], dtype=np.float32).squeeze()

        indices = np.arange(len(self))[index]
        if len(indices) == 0:
            return np.empty((0, 224, 224), dtype=np.float32)
        return np.stack([self[i] for i in indices])


XRAY_IMAGE_FEATURES = LazyImageFeatures(XRAY_DATASET)


def get_dataset_labels(dataset):
    """Read aligned ground truth from metadata without decoding images."""
    # Preserve Phase 1's NaN-to-zero convention; uncertain (-1) labels remain -1.
    return np.nan_to_num(np.asarray(dataset.labels)).copy()


def create_image_feature_space_and_label(dataset):
    """Explicitly materialize all images if a legacy analysis requires them."""
    return LazyImageFeatures(dataset)[:], get_dataset_labels(dataset)


XRAY_LABELS_LIST = get_dataset_labels(XRAY_DATASET)


def get_model_to_dataset_indices(model = DENSENET121_RES244_CHEX_MODEL, dataset_label_indices_map=DATASET_LABEL_INDICES_MAP):
    return {
        model_idx: dataset_label_indices_map[pathology]
        for model_idx, pathology in enumerate(model.pathologies)
        if pathology in dataset_label_indices_map
    }


MODEL_TO_DATASET_INDICES_MAP = get_model_to_dataset_indices()
DATASET_TO_MODEL_INDICES_MAP = {MODEL_TO_DATASET_INDICES_MAP[key]:key for key in MODEL_TO_DATASET_INDICES_MAP}


def print_dataset_stats(dataset=XRAY_DATASET, pathologies=DATASET_PATHOLOGIES, labels_list = XRAY_LABELS_LIST):
    print("Dataset statistics")
    print("=" * 50)

    print(f"Total number of samples: {len(dataset)}")
    print(f"Number of pathologies: {len(pathologies)}")
    print()

    for i, pathology in enumerate(pathologies):
        labels = labels_list[:, i]

        n_positive = np.sum(labels == 1)
        n_negative = np.sum(labels == 0)
        n_uncertain = np.sum(labels == -1)

        print(f"{pathology:25s} "
              f"positive: {n_positive:5d} | "
              f"negative: {n_negative:5d} | "
              f"uncertain: {n_uncertain:5d}")


# PREDICTIONS AND LABLE ALIGNMENT

# make sure model predictions align with dataset 
def convert_to_dataset_label_list(model_prediction_score, dataset_labels_list=XRAY_LABELS_LIST,
                                  dataset_to_model_indices_map=DATASET_TO_MODEL_INDICES_MAP):
    new_prection_list = np.zeros_like(dataset_labels_list, dtype=np.float32)
    for selectedDatasetIndex in dataset_to_model_indices_map:
        selectedModelIndex = dataset_to_model_indices_map[selectedDatasetIndex]
        new_prection_list[:, selectedDatasetIndex] = model_prediction_score[:, selectedModelIndex]
    return new_prection_list


def calculate_model_predictions_score(feature_space, model, batch_size=32):
    model.eval()

    all_outputs = []

    with torch.no_grad():
        for start_idx in range(0, len(feature_space), batch_size):
            end_idx = start_idx + batch_size

            batch = torch.as_tensor(feature_space[start_idx:end_idx], dtype=torch.float32)
            batch = batch.reshape(-1, 1, 224, 224).to(DEVICE)
            batch_outputs = model(batch)
            batch_outputs = batch_outputs.cpu().numpy()
            all_outputs.append(batch_outputs)

    # Combine all batches
    selected_outputs = np.concatenate(all_outputs, axis=0)
    return selected_outputs


# ========================================================================
# Prediction cache and sample selection
# ========================================================================

def get_cache_path():
    """Fingerprint configuration, ordered sample metadata and labels."""
    config = {"version": CACHE_VERSION, "model": MODEL_NAME,
              "dataset": DATASET_XRAYTORCH_CLASS.__name__,
              "image_path": str(Path(DATASET_IMAGE_PATH).resolve()),
              "seed": RANDOM_STATE, "pathologies": DATASET_PATHOLOGIES,
              "model_pathologies": list(DENSENET121_RES244_CHEX_MODEL.pathologies),
              "xrv_version": getattr(xrv, "__version__", "unknown"),
              "preprocessing": "center_crop_resize_224_PA_AP_unique_patients"}
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    digest.update(XRAY_DATASET_INDICES.tobytes())
    digest.update(XRAY_DATASET.csv.to_csv(index=False).encode())
    digest.update(XRAY_LABELS_LIST.tobytes())
    return CACHE_DIR / f"predictions_{digest.hexdigest()[:20]}.npz"


def load_or_calculate_predictions():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = get_cache_path()

    if cache_path.exists():
        try:
            with np.load(cache_path, allow_pickle=False) as cache:
                labels = cache["labels"]
                scores = cache["scores"]
                indices = cache["indices"]

                if (np.array_equal(indices, XRAY_DATASET_INDICES)
                        and np.array_equal(labels, XRAY_LABELS_LIST)
                        and scores.shape == labels.shape):
                    print(f"Loaded prediction cache: {cache_path.name}")
                    return labels, scores
        except (OSError, ValueError, KeyError) as exc:
            print(f"Invalid prediction cache: {exc}")

    print("Creating prediction cache (batchwise image loading)...")
    scores = calculate_model_predictions_score(XRAY_IMAGE_FEATURES,
                                               DENSENET121_RES244_CHEX_MODEL,
                                               batch_size=BATCH_SIZE)
    scores = convert_to_dataset_label_list(scores)

    # Write atomically so an interrupted run does not leave a partial cache.
    temp_path = cache_path.with_suffix(".tmp.npz")
    np.savez_compressed(temp_path, labels=XRAY_LABELS_LIST, scores=scores,
                        indices=XRAY_DATASET_INDICES)
    temp_path.replace(cache_path)
    print(f"Saved prediction cache: {cache_path.name}")
    return XRAY_LABELS_LIST, scores


XRAY_LABELS_LIST, MODEL_SCORE_PREDICTIONS_CONVERTED = load_or_calculate_predictions()
MODEL_PREDICTIONS = (MODEL_SCORE_PREDICTIONS_CONVERTED >= THRESHOLD).astype(int)


def get_classification_indices(dataset_idx, threshold=None):
    """Return subset indices for each outcome; exclude uncertain ground truth."""
    if isinstance(dataset_idx, str):
        dataset_idx = DATASET_LABEL_INDICES_MAP[dataset_idx]
    if threshold is None:
        threshold = THRESHOLD

    gt = XRAY_LABELS_LIST[:, dataset_idx]
    scores = MODEL_SCORE_PREDICTIONS_CONVERTED[:, dataset_idx]
    positive = np.isfinite(scores) & (scores >= threshold)
    negative = np.isfinite(scores) & (scores < threshold)

    return {"TP": np.flatnonzero((gt == 1) & positive),
            "FP": np.flatnonzero((gt == 0) & positive),
            "TN": np.flatnonzero((gt == 0) & negative),
            "FN": np.flatnonzero((gt == 1) & negative)}
