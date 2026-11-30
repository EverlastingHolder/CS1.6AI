"""Behavior-clone movement and camera deltas from native-resolution POV frames.

Each ``.npz`` shard must contain ``frames`` (uint8 N×1440×2560×3 RGB),
``movement`` (N×2 class indices) and ``aim`` (N×2 yaw/pitch deltas in degrees).
Movement classes are backward/idle/forward and left/idle/right. The policy
consumes one frame and predicts the action for the next roughly 100 ms; it has
no shooting head or attack output.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


FRAME_HEIGHT = 1440
FRAME_WIDTH = 2560
MODEL_VERSION = 1


class _Block(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, stride: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=5, stride=stride,
                      padding=2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class _PovPolicy(nn.Module):
    """Small learned-stride vision trunk; spatial pooling preserves layout."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _Block(3, 8, 8),
            _Block(8, 12, 2),
            _Block(12, 16, 2),
            _Block(16, 24, 2),
            nn.SiLU(inplace=True),
            # A fixed pool works with DirectML and retains coarse spatial cues.
            nn.AvgPool2d(kernel_size=(4, 8), stride=(4, 8)),
        )
        self.shared = nn.Sequential(nn.Flatten(), nn.Linear(24 * 5 * 5, 96), nn.SiLU())
        self.movement = nn.Linear(96, 6)
        self.aim = nn.Linear(96, 2)

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.shared(self.features(images))
        return self.movement(features).reshape(-1, 2, 3), self.aim(features)


def _paths(directory: Path) -> list[Path]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"Нет .npz-шардов в {directory}")
    return paths


def _capture_players(directory: Path, shards: list[Path]) -> set[str]:
    reports = sorted(directory.glob("*-capture.json"))
    if not reports:
        raise ValueError(f"{directory}: нужны отчёты захвата для проверки разделения игроков")
    players = {json.loads(path.read_text(encoding="utf-8"))["player"].casefold() for path in reports}
    sources = {path.stem.rsplit("-", 1)[0].casefold() for path in shards}
    if players != sources:
        raise ValueError(f"{directory}: отчёты захвата не соответствуют игрокам в шардах")
    return players


def _training_paths(directories: list[Path]) -> tuple[list[Path], set[str]]:
    paths: list[Path] = []
    players: set[str] = set()
    for directory in directories:
        shards = _paths(directory)
        directory_players = _capture_players(directory, shards)
        players.update(directory_players)
        paths.extend(shards)
    return paths, players


def _class_weights(paths: list[Path], exponent: float,
                   mirror_training: bool = False) -> torch.Tensor | None:
    if exponent == 0:
        return None
    counts = np.zeros((2, 3), dtype=np.float64)
    for path in paths:
        _, movement, _ = _read_shard(path)
        for axis in range(2):
            counts[axis] += np.bincount(movement[:, axis], minlength=3)
    if mirror_training:
        counts[1, [0, 2]] = (counts[1, 0] + counts[1, 2]) / 2
    weights = np.ones((2, 3), dtype=np.float32)
    for axis in range(2):
        nonzero = counts[axis] > 0
        weights[axis, nonzero] = (counts[axis, nonzero].sum() / counts[axis, nonzero]) ** exponent
        weights[axis, nonzero] /= weights[axis, nonzero].mean()
    return torch.from_numpy(weights)


def _read_shard(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Materialize one shard at a time to bound RAM usage with native frames.
    with np.load(path, allow_pickle=False) as shard:
        missing = {"frames", "movement", "aim"} - set(shard.files)
        if missing:
            raise ValueError(f"{path}: отсутствуют массивы {sorted(missing)}")
        frames = shard["frames"]
        movement = shard["movement"]
        aim = shard["aim"]
    if (frames.ndim != 4 or frames.shape[1:] != (FRAME_HEIGHT, FRAME_WIDTH, 3)
            or frames.dtype != np.uint8):
        raise ValueError(f"{path}: frames должны быть uint8 N×1440×2560×3 RGB")
    if movement.shape != (len(frames), 2) or movement.dtype.kind not in "iu":
        raise ValueError(f"{path}: movement должен быть N×2 целочисленных классов")
    if np.any((movement < 0) | (movement > 2)):
        raise ValueError(f"{path}: допустимые классы movement — 0, 1, 2")
    if aim.shape != (len(frames), 2) or aim.dtype.kind not in "fi":
        raise ValueError(f"{path}: aim должен содержать N×2 yaw/pitch в градусах")
    if not np.isfinite(aim).all():
        raise ValueError(f"{path}: aim содержит NaN или бесконечность")
    return frames, movement.astype(np.int64, copy=False), aim.astype(np.float32, copy=False)


def _cpu_batch(frames: np.ndarray, indexes: np.ndarray,
               mask_box: tuple[int, int, int, int] | None) -> torch.Tensor:
    # Convert to model layout and normalize on CPU before copying to DirectML.
    batch = torch.from_numpy(np.ascontiguousarray(frames[indexes]))
    batch = (batch.permute(0, 3, 1, 2).to(torch.float32).div_(255.0)
             .contiguous(memory_format=torch.channels_last))
    if mask_box is not None:
        left, top, right, bottom = mask_box
        batch[:, :, top:bottom, left:right] = 0.0
    return batch


def _device(name: str, adapter: int) -> tuple[torch.device, str]:
    if name == "cpu":
        return torch.device("cpu"), "cpu"
    if name == "directml":
        try:
            import torch_directml
        except ImportError as exc:
            raise RuntimeError("DirectML не найден; используйте work/visual-policy-gpu-tools/venv") from exc
        device = torch_directml.device(adapter)
        return device, f"directml:{torch_directml.device_name(adapter).rstrip(chr(0))}"
    try:
        import torch_directml

        return torch_directml.device(adapter), f"directml:{torch_directml.device_name(adapter).rstrip(chr(0))}"
    except ImportError:
        return torch.device("cpu"), "cpu (DirectML недоступен)"


def _iter_shard_batches(path: Path, batch_size: int, *, shuffle: bool,
                        rng: np.random.Generator,
                        mask_box: tuple[int, int, int, int] | None,
                        mirror_training: bool = False):
    frames, movement, aim = _read_shard(path)
    indexes = np.arange(len(frames))
    if shuffle:
        rng.shuffle(indexes)
    for start in range(0, len(indexes), batch_size):
        rows = indexes[start:start + batch_size]
        images = _cpu_batch(frames, rows, mask_box)
        movements, angles = movement[rows], aim[rows]
        if mirror_training:
            # Mask the HUD marker before mirroring so it cannot leak into the input.
            mirrored = rng.random(len(rows)) < 0.5
            if mirrored.any():
                selected = torch.from_numpy(mirrored)
                images[selected] = images[selected].flip(-1)
                movements[mirrored, 1] = 2 - movements[mirrored, 1]
                angles[mirrored, 0] *= -1.0
        yield images, movements, angles


def _metrics(model: _PovPolicy, paths: list[Path], device: torch.device,
             batch_size: int, mask_box: tuple[int, int, int, int] | None,
             active_yaw_threshold: float = 1.5) -> dict[str, object]:
    model.eval()
    correct = np.zeros(2, dtype=np.int64)
    total = np.zeros(2, dtype=np.int64)
    aim_abs_error = 0.0
    samples = 0
    aim_abs_sum = np.zeros(2, dtype=np.float64)
    stationary_correct = np.zeros(2, dtype=np.int64)
    zero_aim_abs_sum = np.zeros(2, dtype=np.float64)
    active_aim_abs_sum = np.zeros(2, dtype=np.float64)
    active_aim_samples = 0
    active_yaw_abs_sum = 0.0
    active_yaw_samples = 0
    active_correct = np.zeros(2, dtype=np.int64)
    active_total = np.zeros(2, dtype=np.int64)
    class_counts = np.zeros((2, 3), dtype=np.int64)
    movement_confusion = np.zeros((2, 3, 3), dtype=np.int64)
    with torch.no_grad():
        for path in paths:
            for images, movement, aim in _iter_shard_batches(
                    path, batch_size, shuffle=False, rng=np.random.default_rng(0),
                    mask_box=mask_box):
                logits, predicted_aim = model(images.to(device))
                logits = logits.cpu()
                predicted_aim = predicted_aim.cpu().numpy()
                expected = torch.from_numpy(movement)
                predicted = logits.argmax(dim=-1)
                correct += (predicted == expected).sum(dim=0).numpy()
                total += len(movement)
                stationary_correct += (expected == 1).sum(dim=0).numpy()
                for axis in range(2):
                    class_counts[axis] += np.bincount(movement[:, axis], minlength=3)
                    np.add.at(movement_confusion[axis], (movement[:, axis], predicted[:, axis].numpy()), 1)
                    active = expected[:, axis] != 1
                    active_total[axis] += int(active.sum())
                    active_correct[axis] += int(((predicted[:, axis] == expected[:, axis]) & active).sum())
                aim_abs_sum += np.abs(predicted_aim - aim).sum(axis=0)
                zero_aim_abs_sum += np.abs(aim).sum(axis=0)
                active_aim = np.linalg.norm(aim, axis=1) >= 1.0
                active_aim_abs_sum += np.abs(predicted_aim[active_aim] - aim[active_aim]).sum(axis=0)
                active_aim_samples += int(active_aim.sum())
                active_yaw = np.abs(aim[:, 0]) >= active_yaw_threshold
                active_yaw_abs_sum += np.abs(predicted_aim[active_yaw, 0] - aim[active_yaw, 0]).sum()
                active_yaw_samples += int(active_yaw.sum())
                samples += len(movement)
    model.train()
    if not samples:
        raise ValueError("Валидационные шарды пусты")
    return {
        "samples": samples,
        "movement_accuracy": {
            "back_forward": float(correct[0] / max(1, total[0])),
            "left_right": float(correct[1] / max(1, total[1])),
        },
        "stationary_baseline_accuracy": {
            "back_forward": float(stationary_correct[0] / max(1, total[0])),
            "left_right": float(stationary_correct[1] / max(1, total[1])),
        },
        "active_movement_accuracy": {
            "back_forward": (float(active_correct[0] / active_total[0]) if active_total[0] else None),
            "left_right": (float(active_correct[1] / active_total[1]) if active_total[1] else None),
            "active_labels_per_axis": active_total.tolist(),
            "class_counts_per_axis_0_1_2": class_counts.tolist(),
        },
        "movement_confusion_true_by_predicted": {
            "back_idle_forward": movement_confusion[0].tolist(),
            "left_idle_right": movement_confusion[1].tolist(),
        },
        "aim_mae_degrees": {
            "yaw": float(aim_abs_sum[0] / samples),
            "pitch": float(aim_abs_sum[1] / samples),
        },
        "zero_aim_baseline_mae_degrees": {
            "yaw": float(zero_aim_abs_sum[0] / samples),
            "pitch": float(zero_aim_abs_sum[1] / samples),
        },
        "active_aim_threshold_degrees": 1.0,
        "active_aim_samples": active_aim_samples,
        "active_aim_mae_degrees": ({
            "yaw": float(active_aim_abs_sum[0] / active_aim_samples),
            "pitch": float(active_aim_abs_sum[1] / active_aim_samples),
        } if active_aim_samples else {"yaw": None, "pitch": None}),
        "active_yaw_threshold_degrees": active_yaw_threshold,
        "active_yaw_samples": active_yaw_samples,
        "active_yaw_mae_degrees": (
            float(active_yaw_abs_sum / active_yaw_samples) if active_yaw_samples else None),
    }


def train(args: argparse.Namespace) -> None:
    train_paths, train_players = _training_paths(args.train)
    validation_paths = _paths(args.validation)
    overlap = {path.resolve() for path in train_paths} & {path.resolve() for path in validation_paths}
    if overlap:
        raise ValueError(f"Шард не может быть одновременно train и validation: {next(iter(overlap))}")
    validation_players = _capture_players(args.validation, validation_paths)
    if train_players & validation_players:
        raise ValueError("По отчётам захвата один игрок попал и в обучение, и в проверку")
    device, device_name = _device(args.device, args.adapter)
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_interop_threads(max(1, min(args.threads, 4)))
    mask_box = tuple(args.mask_box) if args.mask_box else None
    initial_checkpoint = None
    if args.init_checkpoint:
        initial_checkpoint = torch.load(args.init_checkpoint, map_location="cpu", weights_only=True)
        expected_shape = [1, 3, FRAME_HEIGHT, FRAME_WIDTH]
        if initial_checkpoint.get("model_version") != MODEL_VERSION:
            raise ValueError("Начальный чекпойнт имеет несовместимую версию модели")
        if initial_checkpoint.get("input_shape") != expected_shape:
            raise ValueError("Начальный чекпойнт должен принимать native 2560×1440 RGB")
        saved_mask = initial_checkpoint.get("mask_box_native_pixels")
        normalized_saved_mask = tuple(saved_mask) if saved_mask is not None else None
        if normalized_saved_mask != mask_box:
            raise ValueError("Маска начального чекпойнта должна совпадать с --mask-box")
    model = _PovPolicy()
    if initial_checkpoint is not None:
        model.load_state_dict(initial_checkpoint["state_dict"], strict=True)
    model = model.to(device)
    baseline_metrics = None
    if args.report_baseline:
        baseline_metrics = _metrics(model, validation_paths, device, args.batch_size, mask_box,
                                    args.active_yaw_threshold)
        print(json.dumps({"event": "baseline", "source": (
            str(args.init_checkpoint) if args.init_checkpoint else "random initialization"),
            "validation": baseline_metrics}), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, foreach=False)
    side_class_weights = _class_weights(
        train_paths, args.side_class_weight_exponent, args.mirror_training)
    aim_axis_weights = torch.tensor(args.yaw_pitch_weights).view(1, 2)
    print(json.dumps({"event": "start", "device": device_name, "train_players": sorted(train_players),
                      "validation_players": sorted(validation_players), "epochs": args.epochs}), flush=True)
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    sample_count = 0
    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_batch_norm_stats:
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        loss_sum = 0.0
        epoch_samples = 0
        shuffled_paths = list(train_paths)
        rng.shuffle(shuffled_paths)
        for path in shuffled_paths:
            for images, movement, aim in _iter_shard_batches(
                    path, args.batch_size, shuffle=True, rng=rng,
                    mask_box=mask_box, mirror_training=args.mirror_training):
                images = images.to(device)
                # Keep loss computation on CPU for DirectML compatibility. A
                # differentiable copy preserves gradients through logits.cpu().
                movement_logits, aim_prediction = model(images)
                movement_logits_cpu = movement_logits.cpu()
                aim_prediction_cpu = aim_prediction.cpu()
                movement_target = torch.from_numpy(movement)
                aim_target = torch.from_numpy(aim)
                forward_loss = F.cross_entropy(movement_logits_cpu[:, 0], movement_target[:, 0])
                side_target = movement_target[:, 1]
                side_losses = F.cross_entropy(
                    movement_logits_cpu[:, 1], side_target,
                    weight=side_class_weights[1] if side_class_weights is not None else None,
                    reduction="none")
                right_weight = torch.where(
                    side_target == 2, args.side_right_weight, 1.0)
                side_class_weight = (
                    side_class_weights[1][side_target]
                    if side_class_weights is not None else torch.ones_like(side_losses))
                side_loss = (side_losses * right_weight).sum() / side_class_weight.sum()
                movement_loss = (forward_loss + args.side_movement_weight * side_loss) / (
                    1 + args.side_movement_weight)
                aim_errors = F.smooth_l1_loss(
                    aim_prediction_cpu / args.aim_scale, aim_target / args.aim_scale,
                    reduction="none")
                active_aim_weight = torch.where(
                    aim_target.norm(dim=1, keepdim=True) >= args.active_aim_threshold,
                    args.active_aim_weight, 1.0)
                aim_weights = active_aim_weight * aim_axis_weights
                yaw_is_active = aim_target[:, :1].abs() >= args.active_yaw_threshold
                yaw_weights = torch.where(
                    yaw_is_active, args.active_yaw_weight, 1.0)
                yaw_weights = torch.cat((yaw_weights, torch.ones_like(yaw_weights)), dim=1)
                aim_loss = (aim_errors * aim_weights * yaw_weights).sum() / aim_weights.sum().clamp_min(1)
                loss = movement_loss + args.aim_loss_weight * aim_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if epoch == 0 and epoch_samples == 0:
                    print(json.dumps({"event": "first_update", "loss": float(loss.detach())}), flush=True)
                count = len(movement)
                loss_sum += float(loss.detach()) * count
                epoch_samples += count
        sample_count = epoch_samples
        history.append({"epoch": epoch + 1, "loss": loss_sum / max(1, epoch_samples),
                        "samples": epoch_samples})
        print(json.dumps({"event": "epoch", **history[-1]}), flush=True)
    metrics = _metrics(model, validation_paths, device, args.batch_size, mask_box,
                       args.active_yaw_threshold)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "pov_movement_aim.pt"
    torch.save({"model_version": MODEL_VERSION,
                "input_shape": [1, 3, FRAME_HEIGHT, FRAME_WIDTH],
                "movement_classes": ["backward", "idle", "forward", "left", "idle", "right"],
                "aim_horizon_ms": 100,
                "mask_box_native_pixels": mask_box,
                "state_dict": {name: value.detach().cpu() for name, value in model.state_dict().items()}},
               checkpoint)
    report = {
        "model_version": MODEL_VERSION,
        "device": device_name,
        "input": {"shape": [FRAME_HEIGHT, FRAME_WIDTH, 3], "dtype": "uint8 RGB",
                  "external_resize": False, "frames_per_sample": 1, "aim_horizon_ms": 100},
        "actions": ["backward/idle/forward", "left/idle/right", "yaw/pitch delta degrees"],
        "shooting_output": False,
        "mask_box_native_pixels": mask_box,
        "train_shards": [str(path) for path in train_paths],
        "validation_shards": [str(path) for path in validation_paths],
        "train_players": sorted(train_players),
        "validation_players": sorted(validation_players),
        "train_samples_last_epoch": sample_count,
        "epochs": history,
        "baseline_validation": baseline_metrics,
        "validation": metrics,
        "checkpoint": str(checkpoint),
        "elapsed_seconds": time.perf_counter() - started,
        "settings": {"epochs": args.epochs, "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate, "seed": args.seed,
                     "freeze_batch_norm_stats": args.freeze_batch_norm_stats,
                     "mirror_training": args.mirror_training,
                     "aim_scale": args.aim_scale, "aim_loss_weight": args.aim_loss_weight,
                     "init_checkpoint": str(args.init_checkpoint) if args.init_checkpoint else None,
                     "side_movement_weight": args.side_movement_weight,
                     "side_class_weight_exponent": args.side_class_weight_exponent,
                     "side_right_weight": args.side_right_weight,
                     "side_class_weights_left_idle_right": (
                         side_class_weights[1].tolist() if side_class_weights is not None else None),
                     "active_aim_weight": args.active_aim_weight,
                     "active_aim_threshold": args.active_aim_threshold,
                     "active_yaw_weight": args.active_yaw_weight,
                     "active_yaw_threshold": args.active_yaw_threshold,
                     "yaw_pitch_weights": args.yaw_pitch_weights},
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"event": "complete", "device": device_name,
                      "checkpoint": str(checkpoint), "validation": metrics},
                     ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Clone movement and aim from native-resolution POV frame shards")
    parser.add_argument("--train", type=Path, nargs="+", required=True,
                        help="one or more disjoint-player directories with train .npz shards")
    parser.add_argument("--validation", type=Path, required=True, help="separate held-out shard directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "directml"), default="auto")
    parser.add_argument("--adapter", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=max(1, min(os.cpu_count() or 1, 8)))
    parser.add_argument("--learning-rate", type=float, default=0.0003)
    parser.add_argument("--aim-scale", type=float, default=5.0)
    parser.add_argument("--aim-loss-weight", type=float, default=1.0)
    parser.add_argument("--init-checkpoint", type=Path, help="continue from a compatible POV checkpoint")
    parser.add_argument("--freeze-batch-norm-stats", action="store_true",
                        help="preserve running statistics from the initial checkpoint")
    parser.add_argument("--mirror-training", action="store_true",
                        help="reflect half of training frames and invert strafe class and yaw sign")
    parser.add_argument("--report-baseline", action="store_true",
                        help="measure validation metrics before the first training update")
    parser.add_argument("--side-movement-weight", type=float, default=1.0,
                        help="relative contribution of left/right movement loss")
    parser.add_argument("--side-class-weight-exponent", type=float, default=0.0,
                        help="inverse-frequency exponent for left/idle/right classes, computed from train labels")
    parser.add_argument("--side-right-weight", type=float, default=1.0,
                        help="extra multiplier for right-step loss after train-only class weighting")
    parser.add_argument("--active-aim-weight", type=float, default=1.0,
                        help="relative weight for samples whose aim delta exceeds threshold")
    parser.add_argument("--active-aim-threshold", type=float, default=1.0,
                        help="degrees of yaw/pitch norm defining an active camera turn")
    parser.add_argument("--yaw-pitch-weights", type=float, nargs=2, default=(1.0, 1.0),
                        metavar=("YAW", "PITCH"))
    parser.add_argument("--active-yaw-weight", type=float, default=1.0,
                        help="extra multiplier for yaw loss when abs(target yaw) reaches threshold")
    parser.add_argument("--active-yaw-threshold", type=float, default=1.5,
                        help="degrees of absolute yaw delta defining a targeted active turn")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--mask-box", type=int, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
                        help="zero this native-pixel rectangle before model input")
    args = parser.parse_args()
    if (min(args.epochs, args.batch_size, args.threads) < 1 or args.aim_scale <= 0
            or args.side_movement_weight < 0 or args.side_class_weight_exponent < 0
            or args.active_aim_weight <= 0 or args.active_aim_threshold < 0
            or args.side_right_weight <= 0 or args.active_yaw_weight <= 0
            or args.active_yaw_threshold < 0
            or min(args.yaw_pitch_weights) <= 0):
        parser.error("Параметры обучения и веса должны быть положительными")
    if args.freeze_batch_norm_stats and args.init_checkpoint is None:
        parser.error("--freeze-batch-norm-stats требует --init-checkpoint")
    if args.mask_box:
        left, top, right, bottom = args.mask_box
        if not (0 <= left < right <= FRAME_WIDTH and 0 <= top < bottom <= FRAME_HEIGHT):
            parser.error("mask-box должен лежать внутри кадра 2560×1440")
    train(args)


if __name__ == "__main__":
    main()
