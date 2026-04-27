from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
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


CHANNEL_FEATURE_KEYS = [
    "foreground_similarity",
    "background_similarity",
    "proto_advantage",
    "sa_iou",
    "sa_dice",
    "boundary_response",
    "region_purity",
    "boundary_purity",
    "high_response_ratio",
    "dispersion",
    "centroid_x",
    "centroid_y",
]


def parse_args():
    parser = build_common_parser(
        description="ProtoSeg-style SA-score clustering plus cluster zeroing.",
        default_output_dir="out_2",
    )
    return parser.parse_args()


@torch.no_grad()
def compute_channel_prototypes(
    model: torch.nn.Module,
    loader,
    stage_names: Sequence[str],
    device: torch.device,
    boundary_width: int,
) -> Dict[str, Dict[str, np.ndarray]]:
    fg_sum: Dict[str, np.ndarray] = {}
    bg_sum: Dict[str, np.ndarray] = {}
    boundary_sum: Dict[str, np.ndarray] = {}
    fg_pixels = 0.0
    bg_pixels = 0.0
    boundary_pixels = 0.0

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        _, encoder_features, decoder_features = run_model_forward(model, images)
        stage_feature_map = extract_stage_feature_map(encoder_features, decoder_features, stage_names)
        concepts = make_concept_masks(masks, boundary_width)

        foreground = concepts["foreground"].float()
        background = concepts["background"].float()
        boundary = concepts["boundary"].float()

        for stage_name in stage_names:
            upsampled = F.interpolate(stage_feature_map[stage_name], size=masks.shape[-2:], mode="bilinear", align_corners=False)
            if stage_name not in fg_sum:
                channel_count = int(upsampled.shape[1])
                fg_sum[stage_name] = np.zeros(channel_count, dtype=np.float64)
                bg_sum[stage_name] = np.zeros(channel_count, dtype=np.float64)
                boundary_sum[stage_name] = np.zeros(channel_count, dtype=np.float64)
            fg_sum[stage_name] += (upsampled * foreground).sum(dim=(0, 2, 3)).detach().cpu().numpy()
            bg_sum[stage_name] += (upsampled * background).sum(dim=(0, 2, 3)).detach().cpu().numpy()
            boundary_sum[stage_name] += (upsampled * boundary).sum(dim=(0, 2, 3)).detach().cpu().numpy()
        fg_pixels += float(foreground.sum().item())
        bg_pixels += float(background.sum().item())
        boundary_pixels += float(boundary.sum().item())

    eps = 1e-7
    result: Dict[str, Dict[str, np.ndarray]] = {}
    for stage_name in stage_names:
        result[stage_name] = {
            "foreground": (fg_sum[stage_name] / max(fg_pixels, eps)).astype(np.float32),
            "background": (bg_sum[stage_name] / max(bg_pixels, eps)).astype(np.float32),
            "boundary": (boundary_sum[stage_name] / max(boundary_pixels, eps)).astype(np.float32),
        }
    return result


@torch.no_grad()
def compute_channel_sa_rows(
    model: torch.nn.Module,
    loader,
    stage_names: Sequence[str],
    device: torch.device,
    boundary_width: int,
    prototypes_by_stage: Dict[str, Dict[str, np.ndarray]],
    high_thresholds_by_stage: Dict[str, np.ndarray],
) -> List[Dict[str, object]]:
    channel_accumulators: Dict[str, Dict[str, np.ndarray]] = {}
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
            foreground = concepts["foreground"][batch_index, 0]
            background = concepts["background"][batch_index, 0]
            boundary = concepts["boundary"][batch_index, 0]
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
                foreground_proto = torch.from_numpy(prototypes_by_stage[stage_name]["foreground"]).to(device).view(-1, 1, 1)
                background_proto = torch.from_numpy(prototypes_by_stage[stage_name]["background"]).to(device).view(-1, 1, 1)
                high_thresholds = torch.from_numpy(high_thresholds_by_stage[stage_name]).to(device).view(-1, 1, 1)

                if stage_name not in channel_accumulators:
                    channel_count = int(activation.shape[0])
                    channel_accumulators[stage_name] = {key: np.zeros(channel_count, dtype=np.float64) for key in CHANNEL_FEATURE_KEYS}

                fg_distance = (activation - foreground_proto).abs()
                bg_distance = (activation - background_proto).abs()
                predicted_foreground = fg_distance <= bg_distance

                intersection = (predicted_foreground & foreground.unsqueeze(0)).sum(dim=(1, 2)).float()
                union = (predicted_foreground | foreground.unsqueeze(0)).sum(dim=(1, 2)).float().clamp_min(eps)
                predicted_pixels = predicted_foreground.sum(dim=(1, 2)).float().clamp_min(eps)

                foreground_similarity = (-(fg_distance) * foreground.float().unsqueeze(0)).sum(dim=(1, 2)) / fg_pixels
                background_similarity = (-(bg_distance) * background.float().unsqueeze(0)).sum(dim=(1, 2)) / bg_pixels
                proto_advantage = foreground_similarity - background_similarity
                sa_iou = intersection / union
                sa_dice = 2.0 * intersection / (predicted_pixels + fg_pixels)

                positive = (activation >= high_thresholds).float()
                positive_pixels = positive.sum(dim=(1, 2)).clamp_min(eps)
                region_purity = (positive * foreground.float().unsqueeze(0)).sum(dim=(1, 2)) / positive_pixels
                boundary_purity = (positive * boundary.float().unsqueeze(0)).sum(dim=(1, 2)) / positive_pixels
                high_response_ratio = positive.mean(dim=(1, 2))
                boundary_response = (absolute * boundary.float().unsqueeze(0)).sum(dim=(1, 2)) / boundary_pixels

                energy = absolute.sum(dim=(1, 2)).clamp_min(eps)
                centroid_x = (absolute * grid_x).sum(dim=(1, 2)) / energy
                centroid_y = (absolute * grid_y).sum(dim=(1, 2)) / energy
                dispersion = (
                    absolute
                    * ((grid_x - centroid_x.view(-1, 1, 1)) ** 2 + (grid_y - centroid_y.view(-1, 1, 1)) ** 2)
                ).sum(dim=(1, 2)) / energy

                for key, values in {
                    "foreground_similarity": foreground_similarity,
                    "background_similarity": background_similarity,
                    "proto_advantage": proto_advantage,
                    "sa_iou": sa_iou,
                    "sa_dice": sa_dice,
                    "boundary_response": boundary_response,
                    "region_purity": region_purity,
                    "boundary_purity": boundary_purity,
                    "high_response_ratio": high_response_ratio,
                    "dispersion": dispersion,
                    "centroid_x": centroid_x,
                    "centroid_y": centroid_y,
                }.items():
                    channel_accumulators[stage_name][key] += values.detach().cpu().numpy()
            sample_count += 1

    rows: List[Dict[str, object]] = []
    for stage_name in stage_names:
        for channel_index in range(len(channel_accumulators[stage_name]["sa_iou"])):
            row = {
                "stage_name": str(stage_name),
                "unit_key": stage_unit_key(stage_name, channel_index),
                "channel_index_zero_based": int(channel_index),
                "channel_index_one_based": int(channel_index + 1),
            }
            for key in CHANNEL_FEATURE_KEYS:
                row[key] = float(channel_accumulators[stage_name][key][channel_index] / max(sample_count, 1))
            rows.append(row)
    return rows


def build_feature_matrix(channel_rows: Sequence[Dict[str, object]]) -> np.ndarray:
    return np.asarray([[float(row[key]) for key in CHANNEL_FEATURE_KEYS] for row in channel_rows], dtype=np.float32)


def normalized_scores(values: Sequence[float], higher_is_better: bool) -> List[float]:
    array = np.asarray(list(values), dtype=np.float32)
    if array.size == 0:
        return []
    low = float(array.min())
    high = float(array.max())
    if high - low < 1e-8:
        return [0.5 for _ in array.tolist()]
    if higher_is_better:
        normalized = (array - low) / (high - low)
    else:
        normalized = (high - array) / (high - low)
    return normalized.tolist()


def select_sa_clusters(
    feature_matrix: np.ndarray,
    seed: int,
    num_clusters: int,
    min_clusters: int,
    max_clusters: int,
) -> Tuple[np.ndarray, Dict[str, object], np.ndarray]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(feature_matrix)
    channel_count = int(feature_matrix.shape[0])

    if num_clusters is not None:
        kmeans = KMeans(n_clusters=max(1, min(channel_count, int(num_clusters))), random_state=seed, n_init=20)
        labels = kmeans.fit_predict(scaled)
        summary = {"selected_num_clusters": int(np.unique(labels).shape[0]), "candidate_scores": []}
        return labels.astype(np.int64), summary, scaled

    candidates: List[Dict[str, object]] = []
    search_max = min(int(max_clusters), channel_count - 1)
    for cluster_count in range(max(2, int(min_clusters)), search_max + 1):
        kmeans = KMeans(n_clusters=cluster_count, random_state=seed, n_init=20)
        labels = kmeans.fit_predict(scaled)
        if np.unique(labels).shape[0] < 2:
            continue
        candidates.append(
            {
                "num_clusters": int(cluster_count),
                "labels": labels.astype(np.int64),
                "silhouette": float(silhouette_score(scaled, labels)),
                "calinski_harabasz": float(calinski_harabasz_score(scaled, labels)),
                "davies_bouldin": float(davies_bouldin_score(scaled, labels)),
            }
        )

    if not candidates:
        labels = np.zeros(channel_count, dtype=np.int64)
        return labels, {"selected_num_clusters": 1, "candidate_scores": []}, scaled

    sil_scores = normalized_scores([row["silhouette"] for row in candidates], higher_is_better=True)
    ch_scores = normalized_scores([row["calinski_harabasz"] for row in candidates], higher_is_better=True)
    db_scores = normalized_scores([row["davies_bouldin"] for row in candidates], higher_is_better=False)

    best_index = 0
    best_total = None
    for index, candidate in enumerate(candidates):
        total = 0.4 * sil_scores[index] + 0.35 * ch_scores[index] + 0.25 * db_scores[index]
        candidate["combined_score"] = float(total)
        if best_total is None or total > best_total:
            best_total = total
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
    return best_candidate["labels"], summary, scaled


def cluster_role(summary_row: Dict[str, object]) -> str:
    proto_advantage = float(summary_row["mean_proto_advantage"])
    boundary_response = float(summary_row["mean_boundary_response"])
    region_purity = float(summary_row["mean_region_purity"])
    boundary_purity = float(summary_row["mean_boundary_purity"])
    if boundary_response > 0.1 and boundary_purity > max(0.1, region_purity * 0.5):
        return "boundary-like"
    if proto_advantage > 0.01 and region_purity >= 0.45:
        return "foreground-like"
    if proto_advantage < -0.01 and region_purity < 0.45:
        return "background-like"
    return "mixed"


def summarize_clusters(
    channel_rows: Sequence[Dict[str, object]],
    labels: np.ndarray,
    scaled_features: np.ndarray,
) -> List[Dict[str, object]]:
    summaries: List[Dict[str, object]] = []
    unique_cluster_ids = sorted(int(value) for value in np.unique(labels).tolist())
    for cluster_id in unique_cluster_ids:
        member_indices = [index for index, label in enumerate(labels.tolist()) if int(label) == cluster_id]
        member_rows = [channel_rows[index] for index in member_indices]
        member_features = scaled_features[member_indices]
        centroid = member_features.mean(axis=0)
        medoid_index = member_indices[int(np.argmin(np.sqrt(np.sum((member_features - centroid[None, :]) ** 2, axis=1))))]
        summary = {
            "cluster_id": int(cluster_id),
            "channel_count": int(len(member_indices)),
            "unit_keys": [str(channel_rows[index]["unit_key"]) for index in member_indices],
            "stage_names": sorted({str(channel_rows[index]["stage_name"]) for index in member_indices}),
            "representative_channel_zero_based": int(channel_rows[medoid_index]["channel_index_zero_based"]),
            "representative_channel_one_based": int(channel_rows[medoid_index]["channel_index_one_based"]),
            "representative_stage_name": str(channel_rows[medoid_index]["stage_name"]),
        }
        stage_channel_map: Dict[str, List[int]] = {}
        for index in member_indices:
            stage_name = str(channel_rows[index]["stage_name"])
            stage_channel_map.setdefault(stage_name, []).append(int(channel_rows[index]["channel_index_zero_based"]))
        summary["stage_channel_map"] = {key: sorted(values) for key, values in stage_channel_map.items()}
        for key in CHANNEL_FEATURE_KEYS:
            summary[f"mean_{key}"] = float(np.mean([row[key] for row in member_rows]))
        summary["cluster_role"] = cluster_role(summary)
        summaries.append(summary)
    return summaries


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
    probe_loader = prepared["probe_loader"]
    eval_loader = prepared["eval_loader"]
    eval_filenames = prepared["eval_filenames"]
    stage_names = prepared["stage_names"]

    prototypes_by_stage = compute_channel_prototypes(
        model=model,
        loader=probe_loader,
        stage_names=stage_names,
        device=device,
        boundary_width=args.boundary_width,
    )
    high_thresholds_by_stage = estimate_stage_channel_quantiles(
        model=model,
        loader=probe_loader,
        stage_spec=args.stage,
        device=device,
        quantiles=[1.0 - args.tail_prob],
        samples_per_image=args.threshold_samples_per_image,
        seed=args.seed,
    )[1.0 - args.tail_prob]

    channel_rows = compute_channel_sa_rows(
        model=model,
        loader=probe_loader,
        stage_names=stage_names,
        device=device,
        boundary_width=args.boundary_width,
        prototypes_by_stage=prototypes_by_stage,
        high_thresholds_by_stage=high_thresholds_by_stage,
    )
    feature_matrix = build_feature_matrix(channel_rows)
    labels, clustering_summary, scaled_features = select_sa_clusters(
        feature_matrix=feature_matrix,
        seed=args.seed,
        num_clusters=args.num_clusters,
        min_clusters=args.min_clusters,
        max_clusters=args.max_clusters,
    )
    cluster_summaries = summarize_clusters(channel_rows, labels, scaled_features)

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

    conclusion_lines = [
        f"Cluster {int(row['cluster_id'])}: {row['cluster_role']}, "
        f"delta_mean_iou={float(row['delta_mean_iou']):.4f}, "
        f"delta_foreground_iou={float(row['delta_foreground_iou']):.4f}"
        for row in sorted(ablation_rows, key=lambda item: float(item["delta_mean_iou"]), reverse=True)
    ]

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

    channel_csv = output_root / "channel_sa_scores.csv"
    cluster_csv = output_root / "cluster_summary.csv"
    ablation_csv = output_root / "ablation_metrics.csv"
    per_sample_csv = output_root / "per_sample_metrics.csv"
    conclusion_md = output_root / "conclusion.md"
    plot_path = output_root / "cluster_ablation_metrics.png"
    summary_json = output_root / "summary.json"

    save_csv(channel_rows, channel_csv)
    save_csv(cluster_summaries, cluster_csv)
    save_csv(ablation_rows, ablation_csv)
    save_csv(per_sample_rows, per_sample_csv)
    save_bar_plot(ablation_rows, plot_path, title=f"{args.stage} ProtoSeg-SA cluster ablation")
    conclusion_md.write_text("# ProtoSeg-SA conclusion\n\n" + "\n".join(f"- {line}" for line in conclusion_lines) + "\n", encoding="utf-8")

    method_name = "Method 2: ProtoSeg-style SA-score clustering"
    principle_lines = [
        "First score each channel by how well a foreground-vs-background prototype comparison can segment the mask.",
        "Then cluster channels in the SA feature space, so clustering is driven by segmentation ability rather than only raw activation averages.",
        "Finally zero each cluster at the target stage and compare IoU drops to measure cluster-level contribution.",
    ]
    write_json(
        summary_json,
        {
            "method_name": method_name,
            "checkpoint": str(checkpoint_path.resolve()),
            "stage": args.stage,
            "stage_names": stage_names,
            "prototypes": {
                stage_name: {
                    "foreground": stage_proto["foreground"].tolist(),
                    "background": stage_proto["background"].tolist(),
                    "boundary": stage_proto["boundary"].tolist(),
                }
                for stage_name, stage_proto in prototypes_by_stage.items()
            },
            "baseline_metrics": baseline_metrics,
            "clustering_summary": clustering_summary,
            "cluster_summaries": cluster_summaries,
            "key_outputs": {
                "channel_sa_scores_csv": str(channel_csv.resolve()),
                "cluster_summary_csv": str(cluster_csv.resolve()),
                "ablation_metrics_csv": str(ablation_csv.resolve()),
                "per_sample_metrics_csv": str(per_sample_csv.resolve()),
                "representative_channels_dir": str(representative_dir.resolve()),
                "conclusion_md": str(conclusion_md.resolve()),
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
