from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from duel_bridge import ShootingStats, State
from duel_pursuit import Trial, model_setup, play


def state(step, *, visible=False, on_target=False, shots=0):
    return State(
        round_id="1", scenario_id="test", step_index=step, x=float(step), y=0.0, z=0.0,
        pitch=0.0, yaw=0.0, health=100, clip=30 - shots, reserve=90,
        opponent_visible=visible, elapsed=step / 10,
        aim_on_opponent=on_target, aim_screen_distance=0.0 if on_target else 1.0,
        shooting=ShootingStats(shots_fired=shots),
    )


class PursuitTrialTest(unittest.TestCase):
    def test_measures_reacquisition_and_penalizes_terminal_loss_of_sight(self):
        trial = Trial()
        for sample in (state(0, visible=True), state(1, visible=True, on_target=True),
                       state(2), state(3, visible=True), state(4), state(7)):
            trial.observe(sample)
        result = trial.result(state(7))
        self.assertEqual(result["visible"], 2)
        self.assertEqual(result["on_target"], 1)
        self.assertEqual(result["first_sight_s"], 0.0)
        self.assertAlmostEqual(result["reacquired_s"][0], 0.1)
        self.assertAlmostEqual(result["longest_hidden_s"], 0.3)
        self.assertEqual(result["path_units"], 7.0)

    def test_rejects_any_confirmed_shot(self):
        with self.assertRaisesRegex(RuntimeError, "ammo invariant"):
            Trial().observe(state(1, shots=1))

    def test_rollout_enforces_requested_provider_and_vram_path(self):
        initial = state(0, visible=True)
        timeout = replace(state(25, visible=True, on_target=True), outcome="timeout")
        bridge = SimpleNamespace(reset=lambda _: initial, step=lambda _: timeout)
        metrics = {
            "provider": "CPU", "frames_in_vram": False, "fire_requests": 0,
            "frames": 50, "elapsed_s": 2.5, "mouse_command_count": 20, "capture_api": "GDI BitBlt",
        }
        with (patch("duel_pursuit.send_runtime"),
              patch("duel_pursuit.read_runtime", return_value=metrics)):
            self.assertEqual(play(None, bridge, "test", "CPU", "GDI BitBlt")["shots"], 0)
            with self.assertRaisesRegex(RuntimeError, "did not use DXGI"):
                play(None, bridge, "test", "CPU", "DXGI")
            with self.assertRaisesRegex(RuntimeError, "DirectML rollout"):
                play(None, bridge, "test", "DirectML")
            metrics["fire_requests"] = 1
            with self.assertRaisesRegex(RuntimeError, "zero-shot CPU rollout"):
                play(None, bridge, "test", "CPU")

    def test_resume_settings_detect_replacement_at_same_model_path(self):
        with TemporaryDirectory() as temp:
            model = Path(temp) / "detector.onnx"
            runtime = Path(temp) / "duel-vision.exe"
            ort_dll = Path(temp) / "onnxruntime.dll"
            for path in (model, runtime, ort_dll):
                path.write_bytes(b"original")
            args = SimpleNamespace(
                model=model, runtime=runtime, ort_dll=ort_dll, port=29016,
                scenarios=["train"], check=["test"], seed=31, candidates=1, generations=1,
                confidence=0.52, min_width=0.008, mouse_yaw=0.01276, mouse_pitch=0.01276,
                focal=2/3, adapter=0,
            )
            original = model_setup(args)
            model.write_bytes(b"replacement")
            updated = model_setup(args)
        self.assertEqual(original["files"]["model"]["path"], updated["files"]["model"]["path"])
        self.assertNotEqual(original["files"]["model"]["sha256"], updated["files"]["model"]["sha256"])
