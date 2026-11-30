import csv
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
import torch

from duel_bridge import ShootingStats
from duel_env import AIM_CONTACT_REWARDS, AIM_HEAD_REWARDS, AIM_PRECISION_REWARDS, DuelEnv
from test_duel_env import FakeBridge, make_state


def serve_one_step_duels(port):
    deadline = monotonic() + 8
    while True:
        try:
            client = socket.create_connection(("127.0.0.1", port), timeout=0.3)
            break
        except (ConnectionRefusedError, TimeoutError):
            if monotonic() >= deadline:
                raise
            sleep(0.02)

    client.settimeout(10)
    with client, client.makefile("rwb") as stream:
        round_id = 0
        for line in stream:
            request, command, value = line.decode("ascii").split()
            if command == "reset":
                round_id += 1
                scenario = value
                state = "0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing 0"
            elif command == "step":
                state = "1 0 0 0 0 0 100 29 60 0 0 0 0.1 win 100"
            else:
                raise AssertionError(command)
            stream.write(f"{request} ok state {round_id} {scenario} {state}\n".encode("ascii"))
            stream.flush()


class PPOTrainTest(unittest.TestCase):
    def test_round_budget_counts_completed_episodes_and_saves_final_checkpoint(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = lambda scenario: make_state(scenario_id=scenario)
        episode_steps = [make_state(step_index=index, outcome="ongoing") for index in range(1, 32)]
        episode_steps.append(make_state(step_index=32, outcome="win"))
        training_bridge = FakeBridge([initial] * 3, episode_steps * 2)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "round-budget"
            with patch.object(
                ppo_train, "DuelEnv", side_effect=lambda **options: DuelEnv(bridge=training_bridge, **options),
            ):
                report = ppo_train.train(
                    run_dir, rounds=1, steps_per_checkpoint=128, rollout_steps=64,
                )

            self.assertEqual(report["rounds_requested"], 1)
            self.assertEqual(report["rounds_trained"], 2)
            self.assertEqual(report["steps_trained"], 64)
            self.assertEqual(report["checkpoints"][-1], {"file": "checkpoint-64.zip", "steps": 64})
            saved = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["rounds_requested"], 1)
            self.assertEqual(saved["rounds_trained"], 2)
            self.assertEqual(len(training_bridge.step_calls), 64)

    def test_round_budget_counts_completed_episodes_in_block_collection(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = lambda scenario: make_state(scenario_id=scenario)
        episode_steps = [make_state(step_index=index, outcome="ongoing") for index in range(1, 32)]
        episode_steps.append(make_state(step_index=32, outcome="win"))
        training_bridge = FakeBridge([initial] * 3, episode_steps * 2)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "block-round-budget"
            with patch.object(
                ppo_train, "DuelEnv", side_effect=lambda **options: DuelEnv(bridge=training_bridge, **options),
            ), patch.object(
                ppo_train, "SubprocVecEnv", side_effect=lambda workers, start_method: DummyVecEnv(workers),
            ):
                report = ppo_train.train(
                    run_dir, rounds=2, steps_per_checkpoint=128, rollout_steps=64, block_rollouts=True,
                )

            self.assertEqual(report["rounds_trained"], 2)
            self.assertEqual(report["steps_trained"], 64)
            self.assertEqual(len(training_bridge.step_calls), 64)

    def test_rounds_and_duration_are_mutually_exclusive(self):
        import ppo_train

        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                ppo_train.train(Path(tmp) / "invalid", rounds=1, duration_seconds=1.0)
            with self.assertRaisesRegex(ValueError, "positive integer"):
                ppo_train.train(Path(tmp) / "zero", rounds=0)

    def test_cli_passes_round_budget(self):
        import ppo_train

        argv = ["ppo_train.py", "train", "run", "--rounds", "3"]
        with patch.object(sys, "argv", argv), \
             patch.object(ppo_train, "train", return_value={"rounds_requested": 3}) as mocked_train, \
             redirect_stdout(io.StringIO()):
            ppo_train.main()
        self.assertEqual(mocked_train.call_args.kwargs["rounds"], 3)

    def test_selected_scenario_is_saved_reused_for_evaluation_and_block_workers(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        def reset(scenario):
            return make_state(scenario_id=scenario)

        win = make_state(scenario_id="aim01", outcome="win")
        training_bridge = FakeBridge([reset] * 129, [win] * 128)
        evaluation_bridge = FakeBridge([reset] * 2, [win] * 2)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(
                ppo_train, "DuelEnv",
                side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts),
            ):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=128, scenario_id="aim01",
                )
            self.assertEqual(report["scenario_id"], "aim01")
            self.assertEqual(report["train_scenarios"], ["aim01"])
            with (run_dir / "episodes.monitor.csv").open(encoding="utf-8", newline="") as stream:
                next(stream)
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 128)
            self.assertTrue(all(row["scenario_id"] == "aim01" for row in rows))

            with patch.object(
                ppo_train, "DuelEnv",
                side_effect=lambda **opts: DuelEnv(bridge=evaluation_bridge, **opts),
            ):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertEqual(evaluated["schedule"], ["aim01"])
            self.assertEqual(set(evaluated["models"][1]["by_scenario"]), {"aim01"})
            self.assertEqual(evaluation_bridge.reset_calls, ["aim01"] * 2)
            self.assertTrue(training_bridge.closed and evaluation_bridge.closed)

    def test_aim_tracking_selects_alignment_instead_of_wins(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        aiming = make_state(
            opponent_visible=True, shooting=ShootingStats(), aim_on_opponent=True, aim_screen_distance=0.0,
        )
        offscreen = make_state(shooting=ShootingStats(), aim_on_opponent=False, aim_screen_distance=1.0)
        win = make_state(outcome="win", shooting=ShootingStats(), aim_on_opponent=False, aim_screen_distance=1.0)
        timeout = make_state(
            outcome="timeout", shooting=ShootingStats(), aim_on_opponent=False, aim_screen_distance=1.0,
        )
        training_bridge = FakeBridge([aiming] * 65, [aiming, timeout] * 64)
        evaluation_steps = [offscreen, timeout] * 2 + [offscreen, win] * 2 + [aiming, timeout] * 2
        evaluation_bridge = FakeBridge([aiming] * 6, evaluation_steps)
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts)):
                report = ppo_train.train(
                    run_dir, checkpoints=2, steps_per_checkpoint=64, rollout_steps=64, aim_tracking_rewards=True,
                )
            self.assertEqual(report["reward_mode"], "aim_tracking")
            self.assertFalse(report["aim_precision"])
            self.assertEqual(report["gamma"], 1.0)
            self.assertEqual(report["aim_tracking_rewards"], {
                "on_target": 1.0, "halfway": 0.0, "hidden": -1.0, "terminal": 0.0,
            })
            with (run_dir / "episodes.monitor.csv").open(encoding="utf-8", newline="") as stream:
                next(stream)
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 64)
            self.assertTrue(all(row["r"] == "1.0" and row["aim_on_opponent_steps"] == "1" for row in rows))

            legacy_training = json.loads((run_dir / "training.json").read_text(encoding="utf-8"))
            legacy_training.pop("aim_precision")
            legacy_training.pop("aim_continuous", None)
            (run_dir / "training.json").write_text(json.dumps(legacy_training), encoding="utf-8")
            evaluation_options = []

            def create_legacy_evaluation_env(**options):
                evaluation_options.append(options)
                return DuelEnv(bridge=evaluation_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_legacy_evaluation_env):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertFalse(evaluation_options[0]["aim_precision"])
            self.assertFalse(evaluation_options[0]["aim_continuous"])
            self.assertEqual(evaluation_options[0]["aim_hold_penalty"], 0.0)
            self.assertEqual(evaluated["models"][1]["win_rate"], 1.0)
            self.assertEqual(evaluated["selected"]["steps"], 128)
            self.assertEqual(evaluated["selected"]["aim_on_opponent_rate"], 1.0)
            self.assertTrue(all(row["reward"] == 0.0 and row["terminated"] for row in evaluated["duels"]))

    def test_aim_precision_metadata_and_evaluation_use_same_precise_space(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0,
        )
        training_bridge = FakeBridge([initial] * 65, [initial] * 64)
        off_target = make_state(
            step_index=1, shooting=ShootingStats(), opponent_visible=True,
            aim_on_opponent=False, aim_screen_distance=0.5,
        )
        on_target = make_state(
            step_index=1, shooting=ShootingStats(), opponent_visible=True,
            aim_on_opponent=True, aim_screen_distance=0.0,
        )
        baseline_win = make_state(
            step_index=2, outcome="win", shooting=ShootingStats(), aim_on_opponent=False,
        )
        precise_loss = make_state(
            step_index=2, outcome="loss", shooting=ShootingStats(), aim_on_opponent=False,
        )
        evaluation_bridge = FakeBridge(
            [initial] * 4,
            [off_target, baseline_win, off_target, baseline_win, on_target, precise_loss, on_target, precise_loss],
        )
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            training_options = []

            def create_training_env(**options):
                training_options.append(options)
                return DuelEnv(bridge=training_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_training_env):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=64, rollout_steps=64,
                    aim_tracking_rewards=True, aim_precision=True,
                )
            self.assertTrue(training_options[0]["aim_precision"])
            self.assertEqual(report["reward_mode"], "aim_tracking")
            self.assertTrue(report["aim_precision"])
            self.assertEqual(report["aim_tracking_rewards"], AIM_PRECISION_REWARDS)
            trained = PPO.load(run_dir / "checkpoint-64.zip", device="cpu")
            self.assertEqual((trained.action_space.n, trained.observation_space.shape), (9, (9,)))

            evaluation_options = []

            def create_evaluation_env(**options):
                evaluation_options.append(options)
                return DuelEnv(bridge=evaluation_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_evaluation_env):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertTrue(evaluation_options[0]["aim_precision"])
            self.assertEqual(evaluated["selected"]["file"], "checkpoint-64.zip")
            self.assertEqual(evaluated["selected"]["aim_on_opponent_rate"], 1.0)
            self.assertEqual(evaluated["models"][1]["win_rate"], 0.0)

            resumed_dir = Path(tmp) / "resumed"
            resumed_bridge = FakeBridge([initial], [initial] * 128)
            source = run_dir / "checkpoint-64.zip"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=resumed_bridge, **opts)):
                resumed = ppo_train.train(
                    resumed_dir, checkpoints=2, steps_per_checkpoint=64, rollout_steps=64,
                    aim_tracking_rewards=True, aim_precision=True, aim_contact_only=True, resume_from=source,
                    scenario_id="aim01",
                )
            self.assertEqual(resumed["initial"], {"file": "initial.zip", "steps": 64})
            self.assertEqual((resumed["steps"], resumed["steps_trained"]), (192, 128))
            self.assertEqual([checkpoint["steps"] for checkpoint in resumed["checkpoints"]], [128, 192])
            self.assertEqual(resumed["resume_from"], str(source.resolve()))
            self.assertEqual(resumed["aim_tracking_rewards"], AIM_CONTACT_REWARDS)
            self.assertTrue(resumed["aim_contact_only"])
            start = PPO.load(resumed_dir / "initial.zip", device="cpu")
            finish = PPO.load(resumed_dir / "checkpoint-192.zip", device="cpu")
            self.assertTrue(all(torch.equal(before, now) for before, now in zip(
                trained.policy.parameters(), start.policy.parameters(),
            )))
            self.assertTrue(any(not torch.equal(before, now) for before, now in zip(
                start.policy.parameters(), finish.policy.parameters(),
            )))
            resumed_evaluation_bridge = FakeBridge([initial] * 3, [off_target, precise_loss] * 3)
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=resumed_evaluation_bridge, **opts)):
                resumed_evaluation = ppo_train.evaluate(resumed_dir, duels_per_scenario=1)
            self.assertEqual(resumed_evaluation["schedule"], ["aim01"])

    def test_aim_axes_training_checkpoint_and_evaluation_keep_native_action_shape(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0,
        )
        training_bridge = FakeBridge([initial] * 65, [initial] * 64)
        evaluation_bridge = FakeBridge(
            [initial] * 4,
            [make_state(step_index=1, outcome="timeout", shooting=ShootingStats(),
                        opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0)] * 4,
        )
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "axes"
            training_options = []

            def create_training_env(**options):
                training_options.append(options)
                return DuelEnv(bridge=training_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_training_env):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=64, rollout_steps=64,
                    aim_tracking_rewards=True, aim_precision=True, aim_axes=True,
                )

            self.assertTrue(training_options[0]["aim_axes"])
            self.assertTrue(report["aim_axes"])
            self.assertIsNone(report["scenario_id"])
            self.assertEqual(report["train_scenarios"], [f"train{i:02d}" for i in range(1, 9)])
            trained = PPO.load(run_dir / "checkpoint-64.zip", device="cpu")
            np.testing.assert_array_equal(trained.action_space.nvec, [5, 5])

            evaluation_options = []

            def create_evaluation_env(**options):
                evaluation_options.append(options)
                return DuelEnv(bridge=evaluation_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_evaluation_env):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)

            self.assertTrue(evaluation_options[0]["aim_axes"])
            self.assertEqual(evaluated["schedule"], ["check01", "check02"])
            self.assertEqual(len(evaluation_bridge.step_calls), 4)
            self.assertTrue(all(call.startswith("aim_") and len(call) == 6 for call in evaluation_bridge.step_calls))

    def test_aim_continuous_training_checkpoint_and_evaluation_keep_box_actions(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0,
        )
        training_bridge = FakeBridge([initial] * 65, [initial] * 64)
        evaluation_bridge = FakeBridge(
            [initial] * 4,
            [make_state(step_index=1, outcome="timeout", shooting=ShootingStats(),
                        opponent_visible=True, aim_on_opponent=True, aim_screen_distance=0.0)] * 4,
        )
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "continuous"
            training_options = []

            def create_training_env(**options):
                training_options.append(options)
                return DuelEnv(bridge=training_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_training_env):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=64, rollout_steps=64,
                    aim_tracking_rewards=True, aim_precision=True, aim_continuous=True,
                    aim_hold_penalty=0.25,
                )

            self.assertTrue(training_options[0]["aim_continuous"])
            self.assertEqual(training_options[0]["aim_hold_penalty"], 0.25)
            self.assertTrue(report["aim_continuous"])
            self.assertEqual(report["aim_hold_penalty"], 0.25)
            self.assertFalse(report["aim_axes"])
            self.assertIsNone(report["scenario_id"])
            self.assertEqual(report["train_scenarios"], [f"train{i:02d}" for i in range(1, 9)])
            trained = PPO.load(run_dir / "checkpoint-64.zip", device="cpu")
            self.assertEqual(trained.action_space.shape, (2,))
            np.testing.assert_array_equal(trained.action_space.low, [-1.0, -1.0])
            np.testing.assert_array_equal(trained.action_space.high, [1.0, 1.0])

            evaluation_options = []

            def create_evaluation_env(**options):
                evaluation_options.append(options)
                return DuelEnv(bridge=evaluation_bridge, **options)

            with patch.object(ppo_train, "DuelEnv", side_effect=create_evaluation_env):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)

            self.assertTrue(evaluation_options[0]["aim_continuous"])
            self.assertEqual(evaluation_options[0]["aim_hold_penalty"], 0.25)
            self.assertEqual(evaluated["schedule"], ["check01", "check02"])
            self.assertEqual(len(evaluation_bridge.step_calls), 4)

    def test_cli_passes_aim_continuous(self):
        import ppo_train

        argv = [
            "ppo_train.py", "train", "run", "--aim-tracking-rewards", "--aim-precision", "--aim-continuous",
            "--aim-hold-penalty", "0.25",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(ppo_train, "train", return_value={"reward_mode": "aim_tracking"}) as mocked_train, \
             redirect_stdout(io.StringIO()):
            ppo_train.main()
        self.assertTrue(mocked_train.call_args.kwargs["aim_continuous"])
        self.assertEqual(mocked_train.call_args.kwargs["aim_hold_penalty"], 0.25)

    def test_aim_axes_and_continuous_are_mutually_exclusive(self):
        import ppo_train

        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                ppo_train.train(
                    Path(tmp) / "invalid", aim_tracking_rewards=True, aim_precision=True,
                    aim_axes=True, aim_continuous=True,
                )

    def test_continuous_option_reaches_each_block_worker(self):
        import ppo_train

        observed = []

        class StubDuel:
            def close(self):
                pass

        class StubVectorEnv:
            def __init__(self, workers, start_method):
                self.workers = [worker() for worker in workers]

            def close(self):
                for worker in self.workers:
                    worker.close()

        def connected(port, **options):
            observed.append((port, options))
            return StubDuel()

        with TemporaryDirectory() as tmp, \
             patch.object(ppo_train, "connected_duel", side_effect=connected), \
             patch.object(ppo_train, "BlockMonitor", side_effect=lambda duel, **kwargs: duel), \
             patch.object(ppo_train, "SubprocVecEnv", side_effect=StubVectorEnv):
            with ppo_train.training_environment(
                Path(tmp), [27016, 27018], False, True,
                False, False, False, True, True, None, aim_continuous=True,
                aim_hold_penalty=0.25,
            ):
                pass

        self.assertEqual([port for port, _ in observed], [27016, 27018])
        self.assertTrue(all(options["aim_continuous"] for _, options in observed))
        self.assertTrue(all(options["aim_hold_penalty"] == 0.25 for _, options in observed))

    def test_aim_hold_penalty_requires_continuous_aim_and_valid_range(self):
        import ppo_train

        with TemporaryDirectory() as tmp:
            for value in (-0.01, 0.5001, float("nan"), float("inf")):
                with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite and between"):
                    ppo_train.train(Path(tmp) / f"invalid-{value}", aim_hold_penalty=value)
            with self.assertRaisesRegex(ValueError, "requires aim_continuous"):
                ppo_train.train(Path(tmp) / "without-continuous", aim_hold_penalty=0.1)

    def test_cli_passes_aim_axes(self):
        import ppo_train

        argv = [
            "ppo_train.py", "train", "run", "--aim-tracking-rewards", "--aim-precision", "--aim-axes",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(ppo_train, "train", return_value={"reward_mode": "aim_tracking"}) as mocked_train, \
             redirect_stdout(io.StringIO()):
            ppo_train.main()
        self.assertTrue(mocked_train.call_args.kwargs["aim_axes"])

    def test_head_bonus_reaches_each_of_four_block_workers(self):
        import ppo_train

        observed = []

        class StubDuel:
            def close(self):
                pass

        class StubVectorEnv:
            def __init__(self, workers, start_method):
                self.workers = [worker() for worker in workers]

            def close(self):
                for worker in self.workers:
                    worker.close()

        def connected(port, **options):
            observed.append((port, options))
            return StubDuel()

        with TemporaryDirectory() as tmp, \
             patch.object(ppo_train, "connected_duel", side_effect=connected), \
             patch.object(ppo_train, "BlockMonitor", side_effect=lambda duel, **kwargs: duel), \
             patch.object(ppo_train, "SubprocVecEnv", side_effect=StubVectorEnv):
            with ppo_train.training_environment(
                Path(tmp), [27016, 27018, 27020, 27022], False, True,
                False, False, False, True, True, None,
                aim_contact_only=True, aim_head_bonus=True, aim_axes=True,
            ):
                pass

        self.assertEqual([port for port, _ in observed], [27016, 27018, 27020, 27022])
        self.assertTrue(all(options["aim_tracking_rewards"] for _, options in observed))
        self.assertTrue(all(options["aim_precision"] for _, options in observed))
        self.assertTrue(all(options["aim_contact_only"] and options["aim_head_bonus"] for _, options in observed))
        self.assertTrue(all(options["aim_axes"] for _, options in observed))

    def test_head_bonus_evaluation_selects_head_rate_over_body_contact(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        body = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=True, aim_on_head=False,
        )
        head = make_state(
            shooting=ShootingStats(), opponent_visible=True, aim_on_opponent=True, aim_on_head=True,
        )
        hidden = make_state(shooting=ShootingStats(), aim_on_opponent=False, aim_on_head=False)
        timeout = make_state(outcome="timeout", shooting=ShootingStats(), aim_on_opponent=False, aim_on_head=False)
        training_bridge = FakeBridge([body], [body] * 128)
        evaluation_bridge = FakeBridge([body] * 3, [body, body, timeout] * 2 + [head, hidden, timeout])
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "head"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts)):
                report = ppo_train.train(
                    run_dir, checkpoints=2, steps_per_checkpoint=64, rollout_steps=64, scenario_id="aim01",
                    aim_tracking_rewards=True, aim_precision=True, aim_contact_only=True, aim_head_bonus=True,
                )
            self.assertEqual(report["aim_tracking_rewards"], AIM_HEAD_REWARDS)
            self.assertTrue(report["aim_head_bonus"])
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=evaluation_bridge, **opts)):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertEqual(evaluated["models"][1]["aim_on_opponent_rate"], 1.0)
            self.assertEqual(evaluated["models"][1]["aim_on_head_rate"], 0.0)
            self.assertEqual(evaluated["selected"]["file"], "checkpoint-128.zip")
            self.assertEqual(evaluated["selected"]["aim_on_head_rate"], 0.5)

    def test_cli_passes_head_bonus_with_aim_tracking(self):
        import ppo_train

        argv = [
            "ppo_train.py", "train", "run", "--aim-tracking-rewards", "--aim-precision",
            "--aim-contact-only", "--aim-head-bonus",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(ppo_train, "train", return_value={"reward_mode": "aim_tracking"}) as mocked_train, \
             redirect_stdout(io.StringIO()):
            ppo_train.main()
        self.assertTrue(mocked_train.call_args.kwargs["aim_tracking_rewards"])
        self.assertTrue(mocked_train.call_args.kwargs["aim_precision"])
        self.assertTrue(mocked_train.call_args.kwargs["aim_contact_only"])
        self.assertTrue(mocked_train.call_args.kwargs["aim_head_bonus"])

    def test_kill_only_training_uses_terminal_rewards_logs_shooting_and_evaluates_same_shape(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        def reset(scenario):
            return make_state(
                scenario_id=scenario, damage_dealt=0, shooting=ShootingStats(),
                agent_killed_allen=False,
            )

        win = make_state(
            damage_dealt=100, outcome="win", shooting=ShootingStats(3, 1, 1, 1, 1, 3),
            agent_killed_allen=True,
        )
        training_bridge = FakeBridge([reset] * 129, [win] * 128)
        uncredited = make_state(outcome="win", shooting=ShootingStats(), agent_killed_allen=False)
        timeout = make_state(outcome="timeout", shooting=ShootingStats(), agent_killed_allen=False)
        check_bridge = FakeBridge([reset] * 4, [win, uncredited, timeout, win])
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(
                ppo_train, "DuelEnv",
                side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts),
            ):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=128, kill_only_rewards=True, ent_coef=0.01,
                )

            self.assertEqual(report["reward_mode"], "kill_only")
            self.assertEqual(report["gamma"], 1.0)
            self.assertEqual(report["ent_coef"], 0.01)
            self.assertEqual(report["damage_reward_per_hp"], 0.0)
            with (run_dir / "episodes.monitor.csv").open(encoding="utf-8", newline="") as stream:
                next(stream)
                reader = csv.DictReader(stream)
                self.assertTrue(set((
                    "shots_fired", "shots_hit", "head_hits", "head_aimed_shots",
                    "excess_spray_misses", "longest_burst",
                )).issubset(reader.fieldnames))
                rows = list(reader)
            self.assertEqual(len(rows), 128)
            self.assertTrue(all(row["r"] == "1.0" for row in rows))
            self.assertTrue(all(row["shots_fired"] == "3" for row in rows))
            model = PPO.load(run_dir / "checkpoint-128.zip", device="cpu")
            self.assertEqual((model.action_space.n, model.observation_space.shape, model.gamma), (14, (9,), 1.0))
            self.assertEqual(model.ent_coef, 0.01)

            with patch.object(
                ppo_train, "DuelEnv",
                side_effect=lambda **opts: DuelEnv(bridge=check_bridge, **opts),
            ):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertEqual(
                [(duel["outcome"], duel["reward"], duel["shots_fired"]) for duel in evaluated["duels"]],
                [("win", 1.0, 3), ("loss", -1.0, 0), ("timeout", -1.0, 0), ("win", 1.0, 3)],
            )
            self.assertTrue(all(duel["terminated"] and not duel["truncated"] for duel in evaluated["duels"]))
            self.assertTrue(training_bridge.closed and check_bridge.closed)

    def test_combined_training_saves_both_reward_components_and_evaluates_confirmed_kills(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        initial = make_state(damage_dealt=0, shooting=ShootingStats(), agent_killed_allen=False)
        win = make_state(
            health=90, damage_dealt=100, outcome="win",
            shooting=ShootingStats(1, 1, 1, 1, 0, 1), agent_killed_allen=True,
        )
        timeout = make_state(outcome="timeout", shooting=ShootingStats(), agent_killed_allen=False)
        uncredited = make_state(outcome="win", shooting=ShootingStats(), agent_killed_allen=False)
        training_bridge = FakeBridge([initial] * 129, [win] * 128)
        checking_bridge = FakeBridge([initial] * 4, [win, timeout, uncredited, win])
        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=training_bridge, **opts)):
                report = ppo_train.train(
                    run_dir, checkpoints=1, steps_per_checkpoint=128,
                    kill_only_rewards=True, marksmanship_rewards=True, aim_practice_rewards=True,
                )
            self.assertEqual(report["reward_mode"], "kill_only_marksmanship")
            self.assertEqual(report["gamma"], 1.0)
            self.assertEqual(report["damage_reward_per_hp"], 0.0025)
            self.assertEqual(report["marksmanship_rewards"]["head_hit"], 0.03)
            self.assertEqual(report["aim_practice_rewards"]["miss_penalty"], 0.01)
            with (run_dir / "episodes.monitor.csv").open(encoding="utf-8", newline="") as stream:
                next(stream)
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 128)
            self.assertTrue(all(row["r"] == "1.465" and row["head_hits"] == "1" for row in rows))

            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **opts: DuelEnv(bridge=checking_bridge, **opts)):
                evaluation = ppo_train.evaluate(run_dir, duels_per_scenario=1)
            self.assertEqual(
                [(duel["outcome"], duel["reward"]) for duel in evaluation["duels"]],
                [("win", 1.0), ("timeout", -1.0), ("loss", -1.0), ("win", 1.0)],
            )
            self.assertTrue(all(d["terminated"] and not d["truncated"] for d in evaluation["duels"]))

    def test_cli_passes_combined_reward_flags_and_entropy(self):
        import ppo_train

        argv = [
            "ppo_train.py", "train", "run", "--kill-only-rewards", "--marksmanship-rewards",
            "--aim-practice-rewards", "--ent-coef", "0.01", "--bridge-ports", "27016", "27018",
            "--scenario", "aim01",
        ]
        with patch.object(sys, "argv", argv), \
             patch.object(ppo_train, "train", return_value={"reward_mode": "kill_only_marksmanship"}) as mocked_train, \
             redirect_stdout(io.StringIO()):
            ppo_train.main()
        self.assertTrue(mocked_train.call_args.kwargs["kill_only_rewards"])
        self.assertTrue(mocked_train.call_args.kwargs["marksmanship_rewards"])
        self.assertTrue(mocked_train.call_args.kwargs["aim_practice_rewards"])
        self.assertEqual(mocked_train.call_args.kwargs["ent_coef"], 0.01)
        self.assertEqual(mocked_train.call_args.kwargs["bridge_ports"], [27016, 27018])
        self.assertEqual(mocked_train.call_args.kwargs["scenario_id"], "aim01")

    def test_block_collector_keeps_advantages_on_each_trajectory(self):
        from ppo_train import BlockPPO

        def create_env():
            return DuelEnv(bridge=FakeBridge([make_state()], []))

        def block(marker, rewards, starts, dones, last_value):
            return SimpleNamespace(
                observations=np.full((2, 8), marker, dtype=np.float32),
                actions=np.array([0, 1]), rewards=np.array(rewards, dtype=np.float32),
                episode_starts=np.array(starts), dones=np.array(dones),
                values=np.zeros(2, dtype=np.float32), log_probs=np.zeros(2, dtype=np.float32),
                infos=[{}, {}], last_observation=np.full(8, marker, dtype=np.float32), last_value=last_value,
            )

        env = DummyVecEnv([create_env, create_env])
        self.addCleanup(env.close)
        model = BlockPPO("MlpPolicy", env, device="cpu", n_steps=2, batch_size=4, gamma=0.5, gae_lambda=1)
        _, callback = model._setup_learn(4)
        worker_blocks = [
            block(0.1, [1, 2], [True, False], [False, True], 99),
            block(0.2, [7, 8], [True, True], [True, False], 4),
        ]
        with patch.object(env, "env_method", return_value=worker_blocks):
            self.assertTrue(model.collect_rollouts(env, callback, model.rollout_buffer, 2))
        np.testing.assert_allclose(model.rollout_buffer.returns, [[2, 7], [2, 10]])
        np.testing.assert_allclose(model.rollout_buffer.observations[:, :, 0], [[0.1, 0.2], [0.1, 0.2]])
        self.assertEqual(model.num_timesteps, 4)

    def test_block_collector_keeps_both_multidiscrete_action_axes(self):
        from gymnasium.spaces import MultiDiscrete
        from ppo_train import BlockPPO

        def create_env():
            env = DuelEnv(bridge=FakeBridge([make_state()], []))
            env.action_space = MultiDiscrete([5, 5])
            return env

        env = DummyVecEnv([create_env])
        self.addCleanup(env.close)
        model = BlockPPO("MlpPolicy", env, device="cpu", n_steps=2, batch_size=2)
        _, callback = model._setup_learn(2)
        worker_block = SimpleNamespace(
            observations=np.zeros((2, 8), dtype=np.float32),
            actions=np.asarray([[1, 2], [3, 4]], dtype=np.int64),
            rewards=np.zeros(2, dtype=np.float32),
            episode_starts=np.asarray([True, False]), dones=np.asarray([False, False]),
            values=np.zeros(2, dtype=np.float32), log_probs=np.zeros(2, dtype=np.float32),
            infos=[{}, {}], last_observation=np.zeros(8, dtype=np.float32), last_value=0.0,
        )
        with patch.object(env, "env_method", return_value=[worker_block]):
            self.assertTrue(model.collect_rollouts(env, callback, model.rollout_buffer, 2))

        np.testing.assert_array_equal(model.rollout_buffer.actions[:, 0, :], [[1, 2], [3, 4]])

    def test_block_collector_stores_original_float_box_actions(self):
        from gymnasium.spaces import Box
        from ppo_train import BlockPPO

        def create_env():
            env = DuelEnv(bridge=FakeBridge([make_state()], []))
            env.action_space = Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
            return env

        env = DummyVecEnv([create_env])
        self.addCleanup(env.close)
        model = BlockPPO("MlpPolicy", env, device="cpu", n_steps=2, batch_size=2)
        _, callback = model._setup_learn(2)
        sampled_actions = np.asarray([[1.5, -2.5], [3.25, 4.5]], dtype=np.float32)
        worker_block = SimpleNamespace(
            observations=np.zeros((2, 8), dtype=np.float32), actions=sampled_actions,
            rewards=np.zeros(2, dtype=np.float32),
            episode_starts=np.asarray([True, False]), dones=np.asarray([False, False]),
            values=np.zeros(2, dtype=np.float32), log_probs=np.zeros(2, dtype=np.float32),
            infos=[{}, {}], last_observation=np.zeros(8, dtype=np.float32), last_value=0.0,
        )
        with patch.object(env, "env_method", return_value=[worker_block]):
            self.assertTrue(model.collect_rollouts(env, callback, model.rollout_buffer, 2))

        self.assertEqual(model.rollout_buffer.actions.dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(model.rollout_buffer.actions[:, 0, :], sampled_actions)

    def test_parallel_workers_feed_one_checkpoint_in_both_collection_modes(self):
        import ppo_train

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)
        for mode in ("step", "block"):
            with self.subTest(mode=mode):
                with socket.socket() as first, socket.socket() as second:
                    first.bind(("127.0.0.1", 0))
                    second.bind(("127.0.0.1", 0))
                    ports = [first.getsockname()[1], second.getsockname()[1]]

                options = {"block_rollouts": True} if mode == "block" else {}
                with TemporaryDirectory() as tmp, ThreadPoolExecutor(max_workers=2) as peers:
                    run_dir = Path(tmp) / "run"
                    servers = [peers.submit(serve_one_step_duels, port) for port in ports]
                    result = ppo_train.train(
                        run_dir, checkpoints=1, steps_per_checkpoint=128, bridge_ports=ports,
                        rollout_steps=64, damage_rewards=True, scenario_id="aim01", **options,
                    )
                    for server in servers:
                        server.result()
                    self.assertEqual(result["collection_mode"], mode)
                    self.assertEqual(result["bridge_ports"], ports)
                    self.assertEqual(result["rollout_steps"], 64)
                    self.assertEqual(result["rollout_size"], 128)
                    self.assertEqual(result["scenario_id"], "aim01")
                    self.assertEqual(result["train_scenarios"], ["aim01"])
                    self.assertGreater(result["optimization_seconds"], 0)
                    trained = PPO.load(run_dir / "checkpoint-128.zip", device="cpu")
                    self.assertEqual((trained.n_envs, trained.num_timesteps), (2, 128))
                    for port in ports:
                        csv_path = run_dir / f"episodes-{port}.monitor.csv"
                        with csv_path.open(encoding="utf-8", newline="") as stream:
                            next(stream)
                            rows = list(csv.DictReader(stream))
                        self.assertEqual(len(rows), 64)
                        self.assertTrue(all(row["outcome"] == "win" for row in rows))
                        self.assertTrue(all(row["scenario_id"] == "aim01" for row in rows))

    def test_rejects_checkpoint_that_splits_a_parallel_rollout(self):
        import ppo_train

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with self.assertRaisesRegex(ValueError, "multiple of 256"):
                ppo_train.train(run_dir, steps_per_checkpoint=128, bridge_ports=[27016, 27018])
            self.assertFalse(run_dir.exists())

    def test_saves_trained_checkpoints_and_selects_by_held_out_wins(self):
        import ppo_train

        def reset(scenario):
            return make_state(scenario_id=scenario, damage_dealt=0)

        def result(outcome, scenario):
            return make_state(scenario_id=scenario, step_index=1, elapsed=0.1, outcome=outcome,
                              damage_dealt=100 if outcome == "win" else 0)

        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        training_bridge = FakeBridge([reset] * 257, [result("win", "train01")] * 256)
        schedule = ["check01", "check02", "check01", "check02"]
        outcomes = [
            "win", "win", "win", "timeout",
            "win", "loss", "timeout", "win",
            "loss", "win", "win", "draw",
        ]
        check_bridge = FakeBridge(
            [reset] * 12, [result(outcome, scenario) for outcome, scenario in zip(outcomes, schedule * 3)]
        )

        with TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            with patch.object(ppo_train, "DuelEnv", side_effect=lambda **kwargs: DuelEnv(bridge=training_bridge, **kwargs)):
                report = ppo_train.train(run_dir, checkpoints=2, steps_per_checkpoint=128, damage_rewards=True)
            self.assertEqual(report["reward_mode"], "damage")
            monitor = (run_dir / "episodes.monitor.csv").read_text(encoding="utf-8").splitlines()
            self.assertIn("damage_dealt,damage_taken", monitor[1])
            self.assertEqual(monitor[2].split(",")[0], "1.25")
            models = [
                PPO.load(run_dir / name, device="cpu")
                for name in ("initial.zip", "checkpoint-128.zip", "checkpoint-256.zip")
            ]
            with patch.object(ppo_train, "DuelEnv", return_value=DuelEnv(bridge=check_bridge)):
                evaluated = ppo_train.evaluate(run_dir, duels_per_scenario=2)
            self.assertEqual(json.loads((run_dir / "evaluation.json").read_text(encoding="utf-8")), evaluated)

        self.assertEqual([model.num_timesteps for model in models], [0, 128, 256])
        for before, after in zip(models, models[1:]):
            self.assertTrue(any(
                not torch.equal(weights, after.policy.state_dict()[name])
                for name, weights in before.policy.state_dict().items()
            ))
        self.assertEqual(len(training_bridge.step_calls), 256)
        self.assertEqual(set(training_bridge.reset_calls), {f"train{i:02d}" for i in range(1, 9)})
        self.assertEqual(check_bridge.reset_calls, schedule * 3)
        self.assertTrue(training_bridge.closed and check_bridge.closed)
        self.assertEqual([duel["outcome"] for duel in evaluated["duels"]], outcomes)
        self.assertEqual([row["win_rate"] for row in evaluated["models"]], [0.75, 0.5, 0.5])
        self.assertEqual(evaluated["models"][1]["by_scenario"]["check01"], {
            "win": 1, "loss": 0, "draw": 0, "timeout": 1,
        })
        self.assertEqual(evaluated["selected"]["file"], "checkpoint-128.zip")
