"""Train image-only lateral clearance estimates and attach them to the GPU detector."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH, HEIGHT = 2560, 1440
TILE = 32
MIN_CLEARANCE = 0.50
MIN_MARGIN = 0.25


class CoverHead(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 12, 5, stride=2, padding=2),
            nn.ReLU(),
            nn.Conv2d(12, 16, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.AvgPool2d((2, 4)),
            nn.Flatten(),
            nn.Linear(16 * 4 * 5, 32),
            nn.ReLU(),
            nn.Linear(32, 2),
            nn.Sigmoid(),
        )

    def forward(self, image):
        # Remove the HUD bands after pooling the native frame. The remaining
        # cells retain spatial order for the separate left/right predictions.
        return super().forward(image[:, :, 6:38, :])


class NativeCover(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, image):
        return self.head(F.avg_pool2d(image, TILE))


def load_split(directory):
    paths = sorted(directory.glob("*.npz"))
    if not paths:
        raise ValueError(f"No cover scenarios in {directory}")
    features, labels = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            frames = shard["frames"]
            target = shard["clearance"]
            if (frames.ndim != 4 or frames.shape[1:] != (HEIGHT, WIDTH, 3)
                    or frames.dtype != np.uint8 or not len(frames)):
                raise ValueError(f"{path}: expected a non-empty native 2560x1440 RGB8 shard")
            if (target.shape != (len(frames), 2) or not np.isfinite(target).all()
                    or np.any(target < 0) or np.any(target > 1)):
                raise ValueError(f"{path}: expected finite left/right clearance in [0,1]")
            tiled = frames.reshape((len(frames), HEIGHT // TILE, TILE, WIDTH // TILE, TILE, 3))
            pooled = tiled.mean(axis=(2, 4), dtype=np.float32).transpose(0, 3, 1, 2)
            features.append(pooled / np.float32(255.0))
            labels.append(target.astype(np.float32))
    return (torch.from_numpy(np.concatenate(features)),
            torch.from_numpy(np.concatenate(labels)),
            [p.stem for p in paths])


def fit(x, y, epochs, seed):
    torch.manual_seed(seed)
    model = CoverHead()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.005)
    generator = torch.Generator().manual_seed(seed)
    # Mirrored inputs have mirrored movement affordances. The model cannot use
    # a dataset-level preference for left or right as a shortcut.
    x = torch.cat((x, x.flip(-1)))
    y = torch.cat((y, y.flip(1)))
    for _ in range(epochs):
        for indices in torch.randperm(len(x), generator=generator).split(32):
            target = y[indices]
            weight = 1 + 3 * (target[:, 0] - target[:, 1]).abs()
            predicted = model(x[indices])
            loss = (F.smooth_l1_loss(predicted, target, reduction="none").mean(1) * weight).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    return model.eval()


def metrics(prediction, target):
    predicted_side = prediction.argmax(1)
    primary_side = target.argmax(1)
    predicted_margin = prediction.max(1) - prediction.min(1)
    true_margin = target.max(1) - target.min(1)
    disposition = (prediction.max(1) >= MIN_CLEARANCE) & (predicted_margin >= MIN_MARGIN)
    clear_side = (target.max(1) >= MIN_CLEARANCE) & (true_margin >= MIN_MARGIN)
    chosen_is_clear = target[np.arange(len(target)), predicted_side] >= MIN_CLEARANCE
    return {
        "frames": len(target),
        "mae": (np.abs(prediction - target).mean(axis=0)).tolist(),
        "asymmetric_frames": int(clear_side.sum()),
        "asymmetric_correct": int((clear_side & (predicted_side == primary_side)).sum()),
        "left_preferred": int((clear_side & (primary_side == 0)).sum()),
        "right_preferred": int((clear_side & (primary_side == 1)).sum()),
        "issued_choices": int(disposition.sum()),
        "choices_with_usable_clearance": int((disposition & chosen_is_clear).sum()),
        "choices_on_asymmetric_frames": int((disposition & clear_side).sum()),
        "correct_choices_on_asymmetric_frames": int(
            (disposition & clear_side & (predicted_side == primary_side)).sum()),
    }


def append_cover(detector_path, head, destination):
    import onnx
    from onnx import compose

    detector = onnx.load(detector_path)
    graph = detector.graph
    if len(graph.input) != 1 or [o.name for o in graph.output] != ["detection"]:
        raise ValueError("Expected the compact detector-only model")
    if [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim] != [1, 3, HEIGHT, WIDTH]:
        raise ValueError("Detector input must be native [1,3,1440,2560]")
    opset = next(item.version for item in detector.opset_import if not item.domain)
    if any(node.name.startswith("cover/") for node in graph.node):
        raise ValueError("The base detector already has cover nodes")
    output = io.BytesIO()
    torch.onnx.export(
        NativeCover(head), torch.zeros(1, 3, HEIGHT, WIDTH), output,
        input_names=["rgb"], output_names=["cover_scores"], opset_version=opset, dynamo=False,
    )
    exported = onnx.load_from_string(output.getvalue())
    for item in exported.opset_import:
        if not any(existing.domain == item.domain and existing.version == item.version
                   for existing in detector.opset_import):
            raise ValueError(f"Unsupported additional cover opset: {item.domain} {item.version}")
    cover = compose.add_prefix(exported, "cover/").graph
    rename = {cover.input[0].name: graph.input[0].name, cover.output[0].name: "cover_scores"}
    for node in cover.node:
        for names in (node.input, node.output):
            for i, name in enumerate(names):
                names[i] = rename.get(name, name)
    cover.output[0].name = "cover_scores"
    graph.node.extend(cover.node)
    graph.initializer.extend(cover.initializer)
    graph.output.extend(cover.output)
    onnx.checker.check_model(detector)
    onnx.save(detector, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("epochs must be positive")
    torch.set_num_threads(4)
    x, y, train = load_split(args.train)
    test_x, test_y, validation = load_split(args.validation)
    if set(train) & set(validation):
        raise ValueError("Cover scenarios must be disjoint")
    head = fit(x, y, args.epochs, args.seed)
    with torch.no_grad():
        prediction = head(test_x).numpy()
    baseline = np.broadcast_to(y.mean(0).numpy(), prediction.shape)
    report = {
        "native_input": [1, 3, HEIGHT, WIDTH], "internal_tile_pixels": TILE,
        "train": {"frames": len(x), "scenarios": train},
        "validation_scenarios": validation, "model": metrics(prediction, test_y.numpy()),
        "constant_baseline": metrics(baseline, test_y.numpy()),
        "clearance_threshold": MIN_CLEARANCE, "margin_threshold": MIN_MARGIN,
        "epochs": args.epochs, "seed": args.seed,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save({"head": head.state_dict(), "native_input": report["native_input"]},
               args.output / "cover-head.pt")
    append_cover(args.detector, head, args.output / "detector-cover.onnx")
    payload = json.dumps(report, indent=2, allow_nan=False)
    (args.output / "report.json").write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
