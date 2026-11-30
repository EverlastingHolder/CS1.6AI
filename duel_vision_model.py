"""Train and run a compact visual target detector for local CS 1.6 frames."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


INPUT_WIDTH = 320
INPUT_HEIGHT = 240
OUTPUT_STRIDE = 4
MODEL_VERSION = 2


@dataclass(frozen=True)
class Detection:
    x: float
    y: float
    width: float
    height: float
    confidence: float


class _ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, *, stride: int = 1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class _TargetNetwork(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _ConvBlock(3, 16, stride=2),
            _ConvBlock(16, 24, stride=2),
            _ConvBlock(24, 32),
            _ConvBlock(32, 48),
            _ConvBlock(48, 48),
        )
        self.presence = nn.Conv2d(48, 1, kernel_size=1)
        self.geometry = nn.Conv2d(48, 4, kernel_size=1)
        with torch.no_grad():
            self.presence.bias.fill_(-3.0)
            self.geometry.bias[2:].copy_(torch.tensor([math.log(0.024), math.log(0.085)]))

    def forward(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(images)
        return self.presence(features), self.geometry(features)


def _load_shards(directory: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"No .npz training shards found in {directory}")
    frames: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            if set(("frames", "targets")) - set(shard.files):
                raise ValueError(f"{path} must contain frames and targets arrays")
            shard_frames = shard["frames"]
            shard_targets = shard["targets"]
        if shard_frames.ndim != 4 or shard_frames.shape[-1] != 3 or shard_frames.dtype != np.uint8:
            raise ValueError(f"{path}: frames must be uint8 N×H×W×3 RGB")
        if shard_targets.shape != (len(shard_frames), 4) or shard_targets.dtype.kind != "f":
            raise ValueError(f"{path}: targets must be floating point N×4 [cx, cy, width, height]")
        valid_rows = np.isfinite(shard_targets).all(axis=1)
        invisible_rows = np.isnan(shard_targets).all(axis=1)
        if np.any(~valid_rows & ~invisible_rows):
            raise ValueError(f"{path}: each invisible target row must be all NaN")
        valid_targets = shard_targets[valid_rows]
        if len(valid_targets) and (np.any(valid_targets < 0) or np.any(valid_targets > 1)):
            raise ValueError(f"{path}: visible target coordinates must be normalized to [0, 1]")
        if len(valid_targets) and (np.any(valid_targets[:, 2:] <= 0)):
            raise ValueError(f"{path}: visible targets must have positive width and height")
        resized_shard = shard_frames
        if shard_frames.shape[1:3] != (height, width):
            resized_shard = np.empty((len(shard_frames), height, width, 3), dtype=np.uint8)
            for start in range(0, len(shard_frames), 32):
                end = min(start + 32, len(shard_frames))
                image_batch = torch.from_numpy(shard_frames[start:end]).permute(0, 3, 1, 2).float().div_(255.0)
                resized = F.interpolate(image_batch, size=(height, width), mode="bilinear",
                                        align_corners=False, antialias=True)
                resized_shard[start:end] = resized.mul(255).round().clamp_(0, 255).byte().permute(0, 2, 3, 1).numpy()
        frames.append(resized_shard)
        targets.append(np.ascontiguousarray(shard_targets, dtype=np.float32))
    return np.concatenate(frames), np.concatenate(targets)


def _prepare_frame(frame: torch.Tensor, width: int = INPUT_WIDTH, height: int = INPUT_HEIGHT) -> torch.Tensor:
    if frame.shape[-2:] == (height, width):
        return frame.contiguous(memory_format=torch.channels_last)
    return F.interpolate(
        frame,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
        antialias=True,
    ).contiguous(memory_format=torch.channels_last)


def _gaussian_heatmaps(
    targets: torch.Tensor,
    height: int,
    width: int,
    *,
    sigma: float = 1.35,
) -> torch.Tensor:
    batch_size = targets.shape[0]
    device = targets.device
    ys = torch.arange(height, device=device, dtype=torch.float32)[None, :, None]
    xs = torch.arange(width, device=device, dtype=torch.float32)[None, None, :]
    heatmap = torch.zeros((batch_size, height, width), device=device, dtype=torch.float32)
    visible = torch.isfinite(targets[:, 0])
    if not visible.any():
        return heatmap
    centers_x = targets[:, 0] * width - 0.5
    centers_y = targets[:, 1] * height - 0.5
    distance = (xs - centers_x[:, None, None]).square() + (ys - centers_y[:, None, None]).square()
    generated = torch.exp(-distance / (2.0 * sigma * sigma))
    heatmap[visible] = generated[visible]
    peak_x = (targets[:, 0] * width).long().clamp(0, width - 1)
    peak_y = (targets[:, 1] * height).long().clamp(0, height - 1)
    heatmap[visible, peak_y[visible], peak_x[visible]] = 1.0
    return heatmap


def _training_batch(
    frames: torch.Tensor,
    targets: torch.Tensor,
    indices: torch.Tensor,
    *,
    augment: bool,
    width: int = INPUT_WIDTH,
    height: int = INPUT_HEIGHT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images = frames[indices].permute(0, 3, 1, 2).float().div_(255.0)
    labels = targets[indices].clone()
    if augment:
        flipped = torch.rand(len(indices)) < 0.5
        images[flipped] = images[flipped].flip(-1)
        labels[flipped, 0] = 1.0 - labels[flipped, 0]
        brightness = torch.empty((len(indices), 1, 1, 1)).uniform_(0.8, 1.2)
        contrast = torch.empty((len(indices), 1, 1, 1)).uniform_(0.8, 1.2)
        images = ((images - 0.5) * contrast + 0.5) * brightness
    heatmaps_height, heatmaps_width = height // OUTPUT_STRIDE, width // OUTPUT_STRIDE
    heatmaps = _gaussian_heatmaps(labels, heatmaps_height, heatmaps_width)
    visible = torch.isfinite(labels[:, 0])
    centers = torch.zeros((len(indices), 2, heatmaps_height, heatmaps_width), dtype=torch.float32)
    boxes = torch.zeros_like(centers)
    for row in visible.nonzero(as_tuple=False).flatten().tolist():
        cell_x = min(heatmaps_width - 1, max(0, int(float(labels[row, 0]) * heatmaps_width)))
        cell_y = min(heatmaps_height - 1, max(0, int(float(labels[row, 1]) * heatmaps_height)))
        centers[row, 0, cell_y, cell_x] = float(labels[row, 0]) * heatmaps_width - cell_x
        centers[row, 1, cell_y, cell_x] = float(labels[row, 1]) * heatmaps_height - cell_y
        boxes[row, 0, cell_y, cell_x] = float(labels[row, 2])
        boxes[row, 1, cell_y, cell_x] = float(labels[row, 3])
    images = _prepare_frame(images, width, height).clamp_(0.0, 1.0)
    return images, heatmaps[:, None], centers, boxes, visible


def _loss(
    predictions: tuple[torch.Tensor, torch.Tensor],
    heatmaps: torch.Tensor,
    centers: torch.Tensor,
    boxes: torch.Tensor,
    visible: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    logits, geometry_logits = predictions
    probabilities = logits.sigmoid()
    positive = heatmaps.eq(1.0)
    negative = heatmaps.lt(1.0)
    positive_loss = -((1.0 - probabilities).square() * F.logsigmoid(logits) * positive).sum()
    negative_weights = (1.0 - heatmaps).pow(4)
    negative_loss = -(probabilities.square() * F.logsigmoid(-logits) * negative_weights * negative).sum()
    positives_per_image = positive.flatten(1).sum(1).clamp_min(1.0)
    presence_loss = (positive_loss + negative_loss) / positives_per_image.sum()
    geometry_mask = positive.expand(-1, 2, -1, -1)
    offsets = geometry_logits[:, :2].sigmoid()
    center_loss = F.smooth_l1_loss(offsets * geometry_mask, centers * geometry_mask, reduction="sum")
    box_loss = F.smooth_l1_loss(
        geometry_logits[:, 2:] * geometry_mask,
        boxes.clamp_min(1e-6).log() * geometry_mask,
        reduction="sum",
    )
    geometry_denominator = (visible.sum() * 2).clamp_min_(1)
    center_loss = center_loss / geometry_denominator
    box_loss = box_loss / geometry_denominator
    total = presence_loss + center_loss + 0.35 * box_loss
    return total, {
        "presence_loss": float(presence_loss.detach()),
        "center_loss": float(center_loss.detach()),
        "box_loss": float(box_loss.detach()),
    }


def _validate_model(
    model: _TargetNetwork,
    frames: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    *,
    confidence_threshold: float,
    width: int,
    height: int,
    center_tolerance: float = 0.035,
    batch_size: int = 16,
) -> dict[str, float | int | None]:
    model.eval()
    detections: list[tuple[int, float, np.ndarray | None]] = []
    with torch.no_grad():
        for start in range(0, len(frames), batch_size):
            end = min(start + batch_size, len(frames))
            batch = torch.from_numpy(frames[start:end]).permute(0, 3, 1, 2).float().div_(255.0)
            logits, geometry_logits = model(_prepare_frame(batch, width, height).to(device))
            logits, geometry_logits = logits.cpu(), geometry_logits.cpu()
            heatmaps = logits[:, 0].sigmoid()
            offsets = geometry_logits[:, :2].sigmoid()
            sizes = geometry_logits[:, 2:].clamp(-12.0, 0.0).exp()
            for index, offset in enumerate(range(start, end)):
                flat_index = int(heatmaps[index].flatten().argmax())
                score = float(heatmaps[index].flatten()[flat_index])
                cell_y, cell_x = divmod(flat_index, heatmaps.shape[-1])
                prediction = None
                if score >= confidence_threshold:
                    prediction = np.asarray([
                        (cell_x + float(offsets[index, 0, cell_y, cell_x])) / heatmaps.shape[-1],
                        (cell_y + float(offsets[index, 1, cell_y, cell_x])) / heatmaps.shape[-2],
                        float(sizes[index, 0, cell_y, cell_x]),
                        float(sizes[index, 1, cell_y, cell_x]),
                    ])
                detections.append((offset, score, prediction))
    visible = np.isfinite(targets[:, 0])
    predicted = np.asarray([item[2] is not None for item in detections])
    normalized_center_errors = np.full(len(targets), np.nan, dtype=np.float32)
    pixel_center_errors = np.full(len(targets), np.nan, dtype=np.float32)
    for index in range(len(targets)):
        if predicted[index] and visible[index]:
            delta = detections[index][2][:2] - targets[index, :2]
            normalized_center_errors[index] = float(np.linalg.norm(delta))
            pixel_center_errors[index] = float(np.linalg.norm(delta * np.asarray([width, height])))
    matched = predicted & visible & (normalized_center_errors <= center_tolerance)
    precision = float(matched.sum() / max(1, predicted.sum()))
    recall = float(matched.sum() / max(1, visible.sum()))
    visible_center_errors = pixel_center_errors[matched]
    accurately_centered = np.zeros(len(targets), dtype=bool)
    for index in np.flatnonzero(matched):
        displacement = np.abs(detections[index][2][:2] - targets[index, :2])
        accurately_centered[index] = np.all(displacement <= targets[index, 2:] * np.asarray([0.26, 0.20]))
    return {
        "frames": len(frames),
        "visible_frames": int(visible.sum()),
        "matched_visible_targets": int(matched.sum()),
        "accurately_centered": int(accurately_centered.sum()),
        "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "center_tolerance_normalized": center_tolerance,
        "median_center_error_pixels_on_matches": (
            float(np.median(visible_center_errors))
            if len(visible_center_errors) else None
        ),
        "confidence_threshold": confidence_threshold,
    }


def fit(args: argparse.Namespace) -> None:
    if args.width < 64 or args.height < 64 or args.width % OUTPUT_STRIDE or args.height % OUTPUT_STRIDE:
        raise ValueError(f"Image width and height must be at least 64 and divisible by {OUTPUT_STRIDE}")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device == "directml":
        import torch_directml

        device = torch_directml.device()
    else:
        device = torch.device("cpu")
    model = _TargetNetwork().to(memory_format=torch.channels_last)
    if args.init_from is not None:
        if args.model.resolve() == args.init_from.resolve():
            raise ValueError("Use a separate output path when initializing from a checkpoint")
        checkpoint = torch.load(args.init_from, map_location="cpu", weights_only=True)
        if checkpoint.get("version") != MODEL_VERSION:
            raise ValueError(f"Unsupported vision model version: {checkpoint.get('version')!r}")
        model.load_state_dict(checkpoint["weights"])
    train_frames, train_targets = _load_shards(args.train, args.width, args.height)
    validation_frames, validation_targets = _load_shards(args.validation, args.width, args.height)
    if len(train_frames) == 0 or len(validation_frames) == 0:
        raise ValueError("Training and validation directories must each contain frames")
    if not np.isfinite(train_targets).any(axis=1).any() or not np.isfinite(validation_targets).any(axis=1).any():
        raise ValueError("Training and validation sets must each contain at least one visible target")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4,
        foreach=False if args.device == "directml" else None,
    )
    training_logs = []
    best_score = (-1, -1.0, -1.0)
    best_weights = None
    best_epoch = 0
    batch_size = args.batch_size
    for epoch in range(args.epochs):
        model.train()
        if args.freeze_batch_norm:
            for layer in model.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        order = torch.randperm(len(train_frames))
        epoch_losses: list[float] = []
        for indices in order.split(batch_size):
            images, heatmaps, centers, boxes, visible = _training_batch(
                torch.from_numpy(train_frames),
                torch.from_numpy(train_targets),
                indices,
                augment=True,
                width=args.width,
                height=args.height,
            )
            logits, geometry_logits = model(images.to(device))
            # DirectML lacks a working log-sigmoid path for this loss.
            # Copy the small output maps while keeping gradients connected.
            loss, _ = _loss((logits.cpu(), geometry_logits.cpu()), heatmaps, centers, boxes, visible)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        metrics = _validate_model(
            model,
            validation_frames,
            validation_targets,
            device,
            confidence_threshold=args.confidence,
            width=args.width,
            height=args.height,
            batch_size=min(16, batch_size),
        )
        training_logs.append({
            "epoch": epoch + 1,
            "mean_training_loss": float(np.mean(epoch_losses)),
            "validation": metrics,
        })
        print(json.dumps(training_logs[-1]), flush=True)
        score = (metrics["accurately_centered"], metrics["precision_at_threshold"], metrics["recall_at_threshold"])
        if score > best_score:
            best_score = score
            best_weights = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_epoch = epoch + 1
    args.model.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "version": MODEL_VERSION,
        "input_width": args.width,
        "input_height": args.height,
        "output_stride": OUTPUT_STRIDE,
        "weights": best_weights,
        "training": {
            "seed": args.seed,
            "device": args.device,
            "freeze_batch_norm": args.freeze_batch_norm,
            "epochs": args.epochs,
            "selected_epoch": best_epoch,
            "batch_size": batch_size,
            "init_from": str(args.init_from) if args.init_from is not None else None,
            "train_frames": len(train_frames),
            "validation_frames": len(validation_frames),
            "logs": training_logs,
        },
    }, args.model)
    print(json.dumps({
        "model": str(args.model),
        "train_frames": len(train_frames),
        "validation_frames": len(validation_frames),
        "selected_epoch": best_epoch,
        "selected_validation": training_logs[best_epoch - 1]["validation"],
        "training_loss": training_logs[-1]["mean_training_loss"],
    }, indent=2))


class VisionDetector:
    def __init__(self, weights: str | Path, device: str = "cpu", *, confidence_threshold: float = 0.5):
        self.device = torch.device(device)
        if self.device.type != "cpu" and not torch.cuda.is_available():
            raise RuntimeError(f"Requested device {device!r} is unavailable")
        data = torch.load(weights, map_location="cpu", weights_only=True)
        if data.get("version") != MODEL_VERSION:
            raise ValueError(f"Unsupported vision model version: {data.get('version')!r}")
        self.model = _TargetNetwork().to(self.device, memory_format=torch.channels_last)
        self.model.load_state_dict(data["weights"])
        self.model.eval()
        self.confidence_threshold = float(confidence_threshold)
        self.input_width = int(data["input_width"])
        self.input_height = int(data["input_height"])
        self._lock_inference_threads()

    @staticmethod
    def _lock_inference_threads() -> None:
        if torch.get_num_threads() > 4:
            torch.set_num_threads(4)

    def predict(self, frame: np.ndarray) -> Detection | None:
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("frame must be an H×W×3 uint8 RGB image")
        if image.shape[0] < 8 or image.shape[1] < 8:
            raise ValueError("frame dimensions must be at least 8×8")
        if image.shape[:2] != (self.input_height, self.input_width):
            resized = Image.fromarray(image).resize((self.input_width, self.input_height),
                                                   Image.Resampling.BILINEAR, reducing_gap=2.0)
            image = np.array(resized)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(self.device, dtype=torch.float32).div_(255.0)
        tensor = _prepare_frame(tensor, self.input_width, self.input_height)
        with torch.inference_mode():
            logits, geometry_logits = self.model(tensor)
            heatmap = logits[0, 0].sigmoid()
            flat_index = int(heatmap.flatten().argmax())
            confidence = float(heatmap.flatten()[flat_index])
            if confidence < self.confidence_threshold:
                return None
            cell_y, cell_x = divmod(flat_index, heatmap.shape[-1])
            offset = geometry_logits[0, :2, cell_y, cell_x].sigmoid()
            size = geometry_logits[0, 2:, cell_y, cell_x].clamp(-12.0, 0.0).exp()
            x = (cell_x + float(offset[0])) / heatmap.shape[-1]
            y = (cell_y + float(offset[1])) / heatmap.shape[-2]
            width, height = map(float, size)
        return Detection(
            x=float(np.clip(x, 0.0, 1.0)),
            y=float(np.clip(y, 0.0, 1.0)),
            width=float(np.clip(width, 0.0, 1.0)),
            height=float(np.clip(height, 0.0, 1.0)),
            confidence=confidence,
        )


def _compact_onnx_output(graph, cells: int) -> None:
    from onnx import TensorProto, helper

    graph.initializer.extend([
        helper.make_tensor("compact_heat_shape", TensorProto.INT64, [1], [cells]),
        helper.make_tensor("compact_geom_shape", TensorProto.INT64, [2], [4, cells]),
        helper.make_tensor("compact_cell_shape", TensorProto.INT64, [1], [4]),
        helper.make_tensor("compact_output_shape", TensorProto.INT64, [2], [1, 6]),
    ])
    graph.node.extend([
        helper.make_node("Reshape", ["heatmap", "compact_heat_shape"], ["compact_heat"]),
        helper.make_node("ArgMax", ["compact_heat"], ["compact_index"],
                         axis=0, keepdims=1, select_last_index=1),
        helper.make_node("Gather", ["compact_heat", "compact_index"], ["compact_logit"], axis=0),
        helper.make_node("Reshape", ["geometry", "compact_geom_shape"], ["compact_geom"]),
        helper.make_node("Gather", ["compact_geom", "compact_index"], ["compact_cell"], axis=1),
        helper.make_node("Reshape", ["compact_cell", "compact_cell_shape"], ["compact_offsets"]),
        helper.make_node("Cast", ["compact_index"], ["compact_index_float"], to=TensorProto.FLOAT),
        helper.make_node("Concat", ["compact_index_float", "compact_logit", "compact_offsets"],
                         ["compact_result"], axis=0),
        helper.make_node("Reshape", ["compact_result", "compact_output_shape"], ["detection"]),
    ])
    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info("detection", TensorProto.FLOAT, [1, 6]))


def export_onnx(args: argparse.Namespace) -> None:
    import onnx

    data = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if data.get("version") != MODEL_VERSION:
        raise ValueError(f"Unsupported vision model version: {data.get('version')!r}")
    width = args.width if args.width is not None else data["input_width"]
    height = args.height if args.height is not None else data["input_height"]
    if min(width, height) < 64 or width % OUTPUT_STRIDE or height % OUTPUT_STRIDE:
        raise ValueError(f"ONNX dimensions must be at least 64 and divisible by {OUTPUT_STRIDE}")
    torch.set_num_threads(4)
    model = _TargetNetwork()
    model.load_state_dict(data["weights"])
    model.eval()
    with torch.inference_mode():
        torch.onnx.export(
            model, (torch.zeros(1, 3, height, width),), str(args.output),
            opset_version=17, dynamo=False, input_names=["image"],
            output_names=["heatmap", "geometry"],
        )
    if args.compact_output:
        compact_model = onnx.load(args.output)
        _compact_onnx_output(compact_model.graph, (width // OUTPUT_STRIDE) * (height // OUTPUT_STRIDE))
        onnx.save(compact_model, args.output)
    onnx.checker.check_model(str(args.output), full_check=True)
    print(json.dumps({"model": str(args.output), "width": width, "height": height, "opset": 17}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("fit")
    training.add_argument("model", type=Path)
    training.add_argument("--train", type=Path, required=True)
    training.add_argument("--validation", type=Path, required=True)
    training.add_argument("--init-from", type=Path, help="Initialize weights from an existing detector checkpoint")
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--batch-size", type=int, default=16)
    training.add_argument("--learning-rate", type=float, default=0.001)
    training.add_argument("--confidence", type=float, default=0.5)
    training.add_argument("--width", type=int, default=INPUT_WIDTH)
    training.add_argument("--height", type=int, default=INPUT_HEIGHT)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--threads", type=int, default=4)
    training.add_argument("--device", choices=("cpu", "directml"), default="cpu")
    training.add_argument("--freeze-batch-norm", action="store_true",
                          help="Keep the checkpoint's running normalization statistics during fine-tuning")
    training.set_defaults(handler=fit)
    export = commands.add_parser("export-onnx")
    export.add_argument("checkpoint", type=Path)
    export.add_argument("output", type=Path)
    export.add_argument("--width", type=int)
    export.add_argument("--height", type=int)
    export.add_argument("--compact-output", action="store_true", help="Return the peak index, logit and geometry only")
    export.set_defaults(handler=export_onnx)
    args = parser.parse_args()
    if args.command == "export-onnx":
        if (args.width is None) != (args.height is None):
            parser.error("ONNX export requires both --width and --height to override the checkpoint size")
        args.handler(args)
        return
    if args.epochs < 1 or args.batch_size < 1 or args.threads < 1:
        parser.error("epochs, batch size and thread count must all be positive")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be a positive finite number")
    if not math.isfinite(args.confidence) or not 0 < args.confidence < 1:
        parser.error("confidence threshold must be between 0 and 1")
    args.handler(args)


if __name__ == "__main__":
    main()
