from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from mean_experiment_utils import (
    build_common_parser,
    estimate_stage_channel_quantiles,
    evaluate_stage_intervention,
    extract_stage_feature_map,
    extract_sample_stage_map,
    load_image_and_mask,
    make_concept_masks,
    parse_stage_spec,
    prepare_experiment,
    save_case_figure,
    split_stage_unit_key,
    stage_unit_key,
    write_json,
    write_method_bundle,
)
from model_utils import run_model_forward
from analysis_runtime_utils import save_bar_plot, save_csv


DESCRIPTOR_GRID_SIZE = 6
SEMANTIC_KEYS = [
    "foreground_mean",
    "background_mean",
    "boundary_mean",
    "boundary_gradient_energy",
    "high_response_ratio",
    "low_response_ratio",
    "centroid_x",
    "centroid_y",
    "dispersion",
]


def parse_args():
    parser = build_common_parser(
        description="Approximate MCD/HU-MCD clustering plus cluster zeroing.",
        default_output_dir="out_3",
    )
    parser.add_argument(
        "--graph-neighbors",
        type=int,
        default=8,
        help="How many nearest neighbors to use when building the channel similarity graph.",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=2,
        help="Merge clusters smaller than this size into the nearest larger cluster.",
    )
    return parser.parse_args()


@torch.no_grad()
def compute_channel_descriptors(
    model: torch.nn.Module,
    loader,
    stage_names: Sequence[str],
    device: torch.device,
    boundary_width: int,
    low_thresholds_by_stage: Dict[str, np.ndarray],
    high_thresholds_by_stage: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    pooled_sum: Dict[str, np.ndarray] = {}
    accumulators: Dict[str, Dict[str, np.ndarray]] = {}
    sample_count = 0
    eps = 1e-7

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        _, encoder_features, decoder_features = run_model_forward(model, images)
        stage_feature_map = extract_stage_feature_map(encoder_features, decoder_features, stage_names)
        concepts = make_concept_masks(masks, boundary_width)

        height, width = int(masks.shape[-2]), int(masks.shape[-1])
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(0.0, 1.0, height, device=device),
            torch.linspace(0.0, 1.0, width, device=device),
            indexing="ij",
        )
        grid_x = grid_x.unsqueeze(0)
        grid_y = grid_y.unsqueeze(0)

        for batch_index in range(int(images.shape[0])):
            foreground = concepts["foreground"][batch_index, 0].float()
            background = concepts["background"][batch_index, 0].float()
            boundary = concepts["boundary"][batch_index, 0].float()
            fg_pixels = foreground.sum().clamp_min(eps)
            bg_pixels = background.sum().clamp_min(eps)
            boundary_pixels = boundary.sum().clamp_min(eps)
            for stage_name in stage_names:
                activation = F.interpolate(
                    stage_feature_map[stage_name][batch_index : batch_index + 1],
                    size=masks.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )[0]
                absolute = activation.abs()
                pooled = F.adaptive_avg_pool2d(activation.unsqueeze(0), output_size=(DESCRIPTOR_GRID_SIZE, DESCRIPTOR_GRID_SIZE))[0]

                if stage_name not in pooled_sum:
                    channel_count = int(activation.shape[0])
                    pooled_sum[stage_name] = np.zeros((channel_count, DESCRIPTOR_GRID_SIZE * DESCRIPTOR_GRID_SIZE), dtype=np.float64)
                    accumulators[stage_name] = {key: np.zeros(channel_count, dtype=np.float64) for key in SEMANTIC_KEYS}
                pooled_sum[stage_name] += pooled.flatten(1).detach().cpu().numpy()

                low_thresholds = torch.from_numpy(low_thresholds_by_stage[stage_name]).to(device).view(-1, 1, 1)
                high_thresholds = torch.from_numpy(high_thresholds_by_stage[stage_name]).to(device).view(-1, 1, 1)

                gx = F.pad(activation[:, :, 1:] - activation[:, :, :-1], (0, 1, 0, 0))
                gy = F.pad(activation[:, 1:, :] - activation[:, :-1, :], (0, 0, 0, 1))
                gradient_energy = torch.sqrt(gx**2 + gy**2 + eps)

                high_ratio = (activation >= high_thresholds).float().mean(dim=(1, 2))
                low_ratio = (activation <= low_thresholds).float().mean(dim=(1, 2))
                energy = absolute.sum(dim=(1, 2)).clamp_min(eps)
                centroid_x = (absolute * grid_x).sum(dim=(1, 2)) / energy
                centroid_y = (absolute * grid_y).sum(dim=(1, 2)) / energy
                dispersion = (
                    absolute
                    * ((grid_x - centroid_x.view(-1, 1, 1)) ** 2 + (grid_y - centroid_y.view(-1, 1, 1)) ** 2)
                ).sum(dim=(1, 2)) / energy

                accumulator_values = {
                    "foreground_mean": (activation * foreground.unsqueeze(0)).sum(dim=(1, 2)) / fg_pixels,
                    "background_mean": (activation * background.unsqueeze(0)).sum(dim=(1, 2)) / bg_pixels,
                    "boundary_mean": (activation * boundary.unsqueeze(0)).sum(dim=(1, 2)) / boundary_pixels,
                    "boundary_gradient_energy": (gradient_energy * boundary.unsqueeze(0)).sum(dim=(1, 2)) / boundary_pixels,
                    "high_response_ratio": high_ratio,
                    "low_response_ratio": low_ratio,
                    "centroid_x": centroid_x,
                    "centroid_y": centroid_y,
                    "dispersion": dispersion,
                }
                for key, value in accumulator_values.items():
                    accumulators[stage_name][key] += value.detach().cpu().numpy()
            sample_count += 1

    rows: List[Dict[str, object]] = []
    for stage_name in stage_names:
        pooled_mean = pooled_sum[stage_name] / max(sample_count, 1)
        for channel_index in range(pooled_mean.shape[0]):
            row = {
                "stage_name": str(stage_name),
                "unit_key": stage_unit_key(stage_name, channel_index),
                "channel_index_zero_based": int(channel_index),
                "channel_index_one_based": int(channel_index + 1),
            }
            for pooled_index, pooled_value in enumerate(pooled_mean[channel_index].tolist()):
                row[f"pooled_map_{pooled_index:02d}"] = float(pooled_value)
            for key in SEMANTIC_KEYS:
                row[key] = float(accumulators[stage_name][key][channel_index] / max(sample_count, 1))
            rows.append(row)
    return rows


def build_feature_matrix(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    feature_keys = [f"pooled_map_{index:02d}" for index in range(DESCRIPTOR_GRID_SIZE * DESCRIPTOR_GRID_SIZE)] + SEMANTIC_KEYS
    return np.asarray([[float(row[key]) for key in feature_keys] for row in rows], dtype=np.float32)


def normalize_scores(values: Sequence[float], higher_is_better: bool) -> List[float]:
    array = np.asarray(list(values), dtype=np.float32)
    if array.size == 0:
        return []
    value_min = float(array.min())
    value_max = float(array.max())
    if value_max - value_min < 1e-8:
        return [0.5 for _ in array.tolist()]
    if higher_is_better:
        normalized = (array - value_min) / (value_max - value_min)
    else:
        normalized = (value_max - array) / (value_max - value_min)
    return normalized.tolist()


def build_affinity_matrix(features: np.ndarray, neighbor_count: int) -> np.ndarray:
    channel_count = int(features.shape[0])
    neighbor_count = max(2, min(int(neighbor_count), channel_count - 1))
    neighbors = NearestNeighbors(n_neighbors=neighbor_count, metric="cosine")
    neighbors.fit(features)
    distances, indices = neighbors.kneighbors(features)

    semantic_slice = slice(DESCRIPTOR_GRID_SIZE * DESCRIPTOR_GRID_SIZE, None)
    semantic_features = features[:, semantic_slice]

    affinity = np.eye(channel_count, dtype=np.float32)
    for source_index in range(channel_count):
        for distance, target_index in zip(distances[source_index], indices[source_index]):
            if source_index == int(target_index):
                continue
            graph_similarity = float(np.exp(-(distance**2) / 0.25))
            semantic_distance = float(np.linalg.norm(semantic_features[source_index] - semantic_features[int(target_index)]))
            semantic_similarity = float(np.exp(-(semantic_distance**2) / max(semantic_features.shape[1], 1)))
            weight = 0.75 * graph_similarity + 0.25 * semantic_similarity
            affinity[source_index, int(target_index)] = max(affinity[source_index, int(target_index)], weight)
            affinity[int(target_index), source_index] = max(affinity[int(target_index), source_index], weight)
    return affinity


def merge_tiny_clusters(labels: np.ndarray, features: np.ndarray, min_cluster_size: int) -> np.ndarray:
    labels = labels.astype(np.int64).copy()
    unique_labels = sorted(int(value) for value in np.unique(labels).tolist())
    while True:
        cluster_sizes = {cluster_id: int(np.sum(labels == cluster_id)) for cluster_id in unique_labels}
        tiny_clusters = [cluster_id for cluster_id, size in cluster_sizes.items() if size < min_cluster_size]
        if not tiny_clusters:
            break
        large_clusters = [cluster_id for cluster_id, size in cluster_sizes.items() if size >= min_cluster_size]
        if not large_clusters:
            break
        centroids = {cluster_id: features[labels == cluster_id].mean(axis=0) for cluster_id in unique_labels}
        for tiny_cluster in tiny_clusters:
            candidate_large = min(
                large_clusters,
                key=lambda cluster_id: float(np.linalg.norm(centroids[tiny_cluster] - centroids[cluster_id])),
            )
            labels[labels == tiny_cluster] = int(candidate_large)
        remapped = {old_label: new_label for new_label, old_label in enumerate(sorted(int(value) for value in np.unique(labels).tolist()))}
        labels = np.asarray([remapped[int(label)] for label in labels.tolist()], dtype=np.int64)
        unique_labels = sorted(int(value) for value in np.unique(labels).tolist())
    return labels


def select_graph_clusters(
    feature_matrix: np.ndarray,
    seed: int,
    num_clusters: int,
    min_clusters: int,
    max_clusters: int,
    neighbor_count: int,
    min_cluster_size: int,
) -> Tuple[np.ndarray, Dict[str, object], np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_matrix)
    affinity = build_affinity_matrix(scaled, neighbor_count)
    channel_count = int(feature_matrix.shape[0])

    if num_clusters is not None:
        spectral = SpectralClustering(
            n_clusters=max(1, min(channel_count, int(num_clusters))),
            affinity="precomputed",
            random_state=seed,
            assign_labels="kmeans",
        )
        labels = spectral.fit_predict(affinity).astype(np.int64)
        labels = merge_tiny_clusters(labels, scaled, min_cluster_size)
        return labels, {"selected_num_clusters": int(np.unique(labels).shape[0]), "candidate_scores": []}, scaled, affinity

    candidates: List[Dict[str, object]] = []
    search_max = min(int(max_clusters), channel_count - 1)
    for cluster_count in range(max(2, int(min_clusters)), search_max + 1):
        spectral = SpectralClustering(
            n_clusters=cluster_count,
            affinity="precomputed",
            random_state=seed,
            assign_labels="kmeans",
        )
        labels = spectral.fit_predict(affinity).astype(np.int64)
        labels = merge_tiny_clusters(labels, scaled, min_cluster_size)
        if np.unique(labels).shape[0] < 2:
            continue
        candidates.append(
            {
                "num_clusters": int(np.unique(labels).shape[0]),
                "labels": labels,
                "silhouette": float(silhouette_score(scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
            }
        )

    if not candidates:
        labels = np.zeros(channel_count, dtype=np.int64)
        return labels, {"selected_num_clusters": 1, "candidate_scores": []}, scaled, affinity

    sil_scores = normalize_scores([row["silhouette"] for row in candidates], higher_is_better=True)
    ch_scores = normalize_scores([row["calinski_harabasz"] for row in candidates], higher_is_better=True)
    db_scores = normalize_scores([row["davies_bouldin"] for row in candidates], higher_is_better=False)

    best_index = 0
    best_score = None
    for index, candidate in enumerate(candidates):
        combined = 0.4 * sil_scores[index] + 0.35 * ch_scores[index] + 0.25 * db_scores[index]
        candidate["combined_score"] = float(combined)
        if best_score is None or combined > best_score:
            best_score = combined
            best_index = index

    best_candidate = candidates[best_index]
    summary = {
        "selected_num_clusters": int(best_candidate["num_clusters"]),
        "selected_silhouette": float(best_candidate["silhouette"]),
        "selected_calinski_harabasz": float(best_candidate["calinski_harabasz"]),
        "selected_davies_bouldin": float(best_candidate["davies_bouldin"]),
        "selected_combined_score": float(best_candidate["combined_score"]),
        "candidate_scores": [
            {
                "num_clusters": int(row["num_clusters"]),
                "silhouette": float(row["silhouette"]),
                "calinski_harabasz": float(row["calinski_harabasz"]),
                "davies_bouldin": float(row["davies_bouldin"]),
                "combined_score": float(row["combined_score"]),
            }
            for row in candidates
        ],
    }
    return best_candidate["labels"], summary, scaled, affinity


def cluster_role(summary_row: Dict[str, object]) -> str:
    foreground = float(summary_row["mean_foreground_mean"])
    background = float(summary_row["mean_background_mean"])
    boundary = float(summary_row["mean_boundary_mean"])
    gradient = float(summary_row["mean_boundary_gradient_energy"])
    if boundary >= max(foreground, background) and gradient > 0.05:
        return "boundary-like"
    if foreground > background * 1.05 and foreground > boundary * 1.02:
        return "foreground-like"
    if background > foreground * 1.05 and background >= boundary:
        return "background-like"
    return "mixed"


def summarize_clusters(
    rows: Sequence[Dict[str, object]],
    labels: np.ndarray,
    scaled_features: np.ndarray,
) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    for cluster_id in sorted(int(value) for value in np.unique(labels).tolist()):
        member_indices = [index for index, label in enumerate(labels.tolist()) if int(label) == cluster_id]
        member_rows = [rows[index] for index in member_indices]
        member_features = scaled_features[member_indices]
        centroid = member_features.mean(axis=0)
        medoid_index = member_indices[int(np.argmin(np.sqrt(np.sum((member_features - centroid[None, :]) ** 2, axis=1))))]
        summary = {
            "cluster_id": int(cluster_id),
            "channel_count": int(len(member_indices)),
            "unit_keys": [str(rows[index]["unit_key"]) for index in member_indices],
            "stage_names": sorted({str(rows[index]["stage_name"]) for index in member_indices}),
            "representative_channel_zero_based": int(rows[medoid_index]["channel_index_zero_based"]),
            "representative_channel_one_based": int(rows[medoid_index]["channel_index_one_based"]),
            "representative_stage_name": str(rows[medoid_index]["stage_name"]),
        }
        stage_channel_map: Dict[str, List[int]] = {}
        for index in member_indices:
            stage_name = str(rows[index]["stage_name"])
            stage_channel_map.setdefault(stage_name, []).append(int(rows[index]["channel_index_zero_based"]))
        summary["stage_channel_map"] = {key: sorted(values) for key, values in stage_channel_map.items()}
        for key in SEMANTIC_KEYS:
            summary[f"mean_{key}"] = float(np.mean([row[key] for row in member_rows]))
        summary["cluster_role"] = cluster_role(summary)
        summaries.append(summary)
    return summaries


def save_descriptor_projection(
    feature_matrix: np.ndarray,
    labels: np.ndarray,
    save_path: Path,
) -> None:
    pca = PCA(n_components=2, random_state=0)
    projected = pca.fit_transform(feature_matrix)
    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(projected[:, 0], projected[:, 1], c=labels, cmap="tab10", s=45, edgecolors="black", linewidths=0.3)
    ax.set_title("Descriptor projection (display only)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linestyle="--", alpha=0.3)
    fig.colorbar(scatter, ax=ax, label="cluster")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def export_representative_channels(
    cluster_summaries: Sequence[Dict[str, object]],
    image_dir: str,
    mask_dir: str,
    reference_name: str,
    model: torch.nn.Module,
    device: torch.device,
    save_dir: Path,
) -> None:
    image_path = Path(image_dir) / reference_name
    mask_path = Path(mask_dir) / reference_name
    image_array, mask_array = load_image_and_mask(image_path, mask_path)
    for summary in cluster_summaries:
        stage_name = str(summary["representative_stage_name"])
        stage_map = extract_sample_stage_map(model, image_path, stage_name, device)
        channel_index = int(summary["representative_channel_zero_based"])
        save_path = save_dir / f"cluster_{int(summary['cluster_id'])}_{stage_name}_channel_{channel_index}.png"
        save_case_figure(
            image_array=image_array,
            mask_array=mask_array,
            activation_map=stage_map[channel_index].numpy(),
            save_path=save_path,
            title=f"cluster {int(summary['cluster_id'])} | {summary['cluster_role']} | {stage_name} c{channel_index}",
        )


def main():
    args = parse_args()
    prepared = prepare_experiment(args)

    checkpoint_path = prepared["checkpoint_path"]
    output_root = prepared["output_root"]
    device = prepared["device"]
    model = prepared["model"]
    probe_dataset = prepared["probe_dataset"]
    eval_dataset = prepared["eval_dataset"]
    probe_loader = prepared["probe_loader"]
    eval_loader = prepared["eval_loader"]
    eval_filenames = prepared["eval_filenames"]
    stage_names = prepared["stage_names"]

    quantiles = estimate_stage_channel_quantiles(
        model=model,
        loader=probe_loader,
        stage_spec=args.stage,
        device=device,
        quantiles=[args.tail_prob, 1.0 - args.tail_prob],
        samples_per_image=args.threshold_samples_per_image,
        seed=args.seed,
    )
    descriptor_rows = compute_channel_descriptors(
        model=model,
        loader=probe_loader,
        stage_names=stage_names,
        device=device,
        boundary_width=args.boundary_width,
        low_thresholds_by_stage=quantiles[args.tail_prob],
        high_thresholds_by_stage=quantiles[1.0 - args.tail_prob],
    )
    feature_matrix = build_feature_matrix(descriptor_rows)
    labels, clustering_summary, scaled_features, affinity = select_graph_clusters(
        feature_matrix=feature_matrix,
        seed=args.seed,
        num_clusters=args.num_clusters,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
        neighbor_count=args.graph_neighbors,
        min_cluster_size=args.min_cluster_size,
    )
    cluster_summaries = summarize_clusters(descriptor_rows, labels, scaled_features)

    assignments_rows = []
    for row, cluster_id in zip(descriptor_rows, labels.tolist()):
        assignments_rows.append(
            {
                "stage_name": str(row["stage_name"]),
                "channel_index_zero_based": int(row["channel_index_zero_based"]),
                "channel_index_one_based": int(row["channel_index_one_based"]),
                "cluster_id": int(cluster_id),
            }
        )

    baseline_metrics, baseline_per_sample = evaluate_stage_intervention(
        model=model,
        loader=eval_loader,
        filenames=eval_filenames,
        device=device,
        threshold=args.threshold,
    )
    baseline_by_name = {str(row["sample_name"]): row for row in baseline_per_sample}

    ablation_rows: List[Dict[str, object]] = []
    per_sample_rows: List[Dict[str, object]] = []
    for summary in cluster_summaries:
        cluster_id = int(summary["cluster_id"])
        ablated_metrics, ablated_per_sample = evaluate_stage_intervention(
            model=model,
            loader=eval_loader,
            filenames=eval_filenames,
            device=device,
            threshold=args.threshold,
            zero_channels_by_stage=summary["stage_channel_map"],
        )
        ablation_rows.append(
            {
                "cluster_id": cluster_id,
                "cluster_role": str(summary["cluster_role"]),
                "channel_count": int(summary["channel_count"]),
                "stage_channel_map": summary["stage_channel_map"],
                "stage_names": summary["stage_names"],
                "representative_channel_zero_based": int(summary["representative_channel_zero_based"]),
                "representative_stage_name": str(summary["representative_stage_name"]),
                "baseline_mean_iou": float(baseline_metrics["mean_iou"]),
                "ablated_mean_iou": float(ablated_metrics["mean_iou"]),
                "delta_mean_iou": float(baseline_metrics["mean_iou"] - ablated_metrics["mean_iou"]),
                "baseline_foreground_iou": float(baseline_metrics["foreground_iou"]),
                "ablated_foreground_iou": float(ablated_metrics["foreground_iou"]),
                "delta_foreground_iou": float(
                    baseline_metrics["foreground_iou"] - ablated_metrics["foreground_iou"]
                ),
            }
        )
        for sample_row in ablated_per_sample:
            sample_name = str(sample_row["sample_name"])
            baseline_row = baseline_by_name[sample_name]
            per_sample_rows.append(
                {
                    "cluster_id": cluster_id,
                    "sample_name": sample_name,
                    "baseline_mean_iou": float(baseline_row["mean_iou"]),
                    "ablated_mean_iou": float(sample_row["mean_iou"]),
                    "delta_mean_iou": float(baseline_row["mean_iou"] - sample_row["mean_iou"]),
                    "baseline_foreground_iou": float(baseline_row["foreground_iou"]),
                    "ablated_foreground_iou": float(sample_row["foreground_iou"]),
                    "delta_foreground_iou": float(
                        baseline_row["foreground_iou"] - sample_row["foreground_iou"]
                    ),
                }
            )

    reference_name = eval_filenames[0]
    representative_dir = output_root / "representative_channels"
    export_representative_channels(
        cluster_summaries=cluster_summaries,
        image_dir=args.eval_image_dir,
        mask_dir=args.eval_mask_dir,
        reference_name=reference_name,
        model=model,
        device=device,
        save_dir=representative_dir,
    )

    descriptor_csv = output_root / "channel_descriptors.csv"
    assignments_csv = output_root / "cluster_assignments.csv"
    role_csv = output_root / "cluster_role_summary.csv"
    ablation_csv = output_root / "cluster_ablation_metrics.csv"
    per_sample_csv = output_root / "per_sample_metrics.csv"
    projection_png = output_root / "descriptor_projection.png"
    plot_path = output_root / "cluster_ablation_metrics.png"
    summary_json = output_root / "summary.json"

    save_csv(descriptor_rows, descriptor_csv)
    save_csv(assignments_rows, assignments_csv)
    save_csv(cluster_summaries, role_csv)
    save_csv(ablation_rows, ablation_csv)
    save_csv(per_sample_rows, per_sample_csv)
    save_bar_plot(ablation_rows, plot_path, title=f"{args.stage} approximate MCD cluster ablation")
    save_descriptor_projection(feature_matrix, labels, projection_png)

    method_name = "Method 3: approximate MCD / HU-MCD clustering"
    principle_lines = [
        "Describe each channel by a multi-dimensional region descriptor instead of a single centroid-like summary.",
        "Build a channel similarity graph and run spectral clustering in the full descriptor space, which is an engineering approximation of MCD-style concept-region discovery rather than plain KMeans.",
        "Keep the evaluation protocol consistent by zeroing one discovered cluster at a time and measuring the resulting IoU drop.",
    ]
    write_json(
        summary_json,
        {
            "method_name": method_name,
            "checkpoint": str(checkpoint_path.resolve()),
            "stage": args.stage,
            "stage_names": stage_names,
            "approximation_note": "This is an approximate MCD/HU-MCD implementation: graph-aware descriptors plus spectral clustering, not a full sparse subspace clustering solver.",
            "probe_dataset": {
                "image_dir": str(args.probe_image_dir),
                "mask_dir": str(args.probe_mask_dir),
                "split": str(args.probe_split),
                "split_seed": int(args.split_seed),
                "train_ratio": float(args.train_ratio),
                "sample_count": int(len(probe_dataset)),
                "filenames": list(prepared["probe_filenames"]),
            },
            "evaluation_dataset": {
                "image_dir": str(args.eval_image_dir),
                "mask_dir": str(args.eval_mask_dir),
                "split": str(args.eval_split),
                "split_seed": int(args.split_seed),
                "train_ratio": float(args.train_ratio),
                "sample_count": int(len(eval_dataset)),
                "filenames": list(eval_filenames),
            },
            "baseline_metrics": baseline_metrics,
            "clustering_summary": clustering_summary,
            "cluster_summaries": cluster_summaries,
            "key_outputs": {
                "channel_descriptors_csv": str(descriptor_csv.resolve()),
                "cluster_assignments_csv": str(assignments_csv.resolve()),
                "cluster_role_summary_csv": str(role_csv.resolve()),
                "cluster_ablation_metrics_csv": str(ablation_csv.resolve()),
                "per_sample_metrics_csv": str(per_sample_csv.resolve()),
                "descriptor_projection_png": str(projection_png.resolve()),
                "representative_channels_dir": str(representative_dir.resolve()),
            },
        },
    )
    write_method_bundle(
        output_dir=args.output_dir,
        method_name=method_name,
        principle_lines=principle_lines,
        summary_json=summary_json,
        extra_outputs={
            "wrapper_script": str(Path(__file__).resolve()),
            "representative_channels_dir": str(representative_dir.resolve()),
        },
    )


if __name__ == "__main__":
    main()
