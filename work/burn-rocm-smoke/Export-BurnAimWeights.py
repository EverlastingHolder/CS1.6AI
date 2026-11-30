#!/usr/bin/env python3
"""Export the verified 01388 PyTorch PPO policy as Burn JSON + parity vectors."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from counterstrafe_policy import CounterStrafePolicy

DEFAULT_INPUT = ROOT / "work/cs16/aim-ppo-backbuffer-verified-20261129084640/checkpoint-01388.pt"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "aim-ppo-01388-burn.json"


def make_frames() -> np.ndarray:
    y, x = np.indices((720, 1280), dtype=np.uint32)
    frames = []
    for frame in range(2):
        base = (frame * 19 + y * 7 + x * 13) & 255
        bgra = np.stack(((base + 31) & 255, (base + 73) & 255,
                         (base + 127) & 255, np.full_like(base, 255)), axis=-1)
        frames.append(bgra.astype(np.uint8))
    return np.stack(frames)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    raw = torch.load(args.input, map_location="cpu", weights_only=False)
    if not isinstance(raw, dict) or "state_dict" not in raw:
        raise ValueError("checkpoint must contain state_dict")
    update = int(raw.get("update", raw.get("num_updates", 1388)))
    action_values = tuple(int(x) for x in raw.get("action_values", range(9)))
    if len(action_values) != 9:
        raise ValueError(f"expected 9 actions in checkpoint, got {action_values}")
    model = CounterStrafePolicy(device="cpu", action_values=action_values)
    model.load_state_dict(raw["state_dict"], strict=True)
    model.eval()

    frames = torch.from_numpy(make_frames())[:, None]
    previous = torch.tensor([[0], [3]], dtype=torch.long)
    with torch.no_grad():
        logits, values, hidden = model(frames, previous)

    state = model.state_dict()
    tensors = {
        key: {"shape": list(tensor.shape), "data": tensor.detach().cpu().contiguous().view(-1).tolist()}
        for key, tensor in state.items()
    }
    checkpoint = {
        "update": update,
        "tensors": tensors,
        "parity": {
            "previous": [0, 3],
            "logits": logits[:, 0].contiguous().view(-1).tolist(),
            "values": values[:, 0].contiguous().view(-1).tolist(),
            "hidden": hidden[0, 0].contiguous().view(-1).tolist(),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(checkpoint, separators=(",", ":")), encoding="utf-8")
    print(f"exported update={update} tensors={len(tensors)} parity_frames=2 output={args.output}")


if __name__ == "__main__":
    main()
