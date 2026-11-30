"""Check Gymnasium and record a short series on the local bridge server."""

from collections import Counter
import json
from pathlib import Path
import unittest

from gymnasium.utils.env_checker import check_env

from duel_bridge import ACTIONS, BridgeError
from duel_env import DuelEnv, OBSERVATION_NAMES


LOG_PATH = Path(__file__).resolve().parents[1] / "work" / "cs16" / "duel-env-smoke.jsonl"


def choose_action(observation, step_index):
    visible, bearing = observation[5:7]
    if visible:
        if abs(bearing) <= 7.5 / 180:
            return "fire"
        return "turn_left" if bearing > 0 else "turn_right"
    return "turn_right" if step_index % 3 == 2 else "forward"


def write_step(log, observation, info, action=None, reward=None, *, terminated=False, truncated=False):
    record = {
        **info,
        "action": action,
        "observation": dict(zip(OBSERVATION_NAMES, observation.tolist(), strict=True)),
        "reward": reward,
        "terminated": terminated,
        "truncated": truncated,
    }
    print(json.dumps(record), file=log, flush=True)


class LiveDuelEnvTest(unittest.TestCase):
    def test_gymnasium_checker(self):
        with DuelEnv() as env:
            # The separate HLDS server is connected to one bridge at a time.
            check_env(env, skip_render_check=True, skip_close_check=True)

    def test_scripted_duels(self):
        scores = {"win": 1.0, "loss": -1.0, "draw": 0.0, "timeout": 0.0}
        outcomes = Counter()
        rounds = set()
        saw_opponent = False
        with DuelEnv() as env, LOG_PATH.open("w", encoding="utf-8") as log:
            for scenario in ("train01", "train02", "train03", "train04"):
                observation, info = env.reset(options={"scenario_id": scenario})
                self.assertEqual((info["scenario_id"], info["step_index"], info["elapsed"]), (scenario, 0, 0))
                self.assertNotIn(info["round_id"], rounds)
                rounds.add(info["round_id"])
                saw_opponent |= bool(observation[5])
                write_step(log, observation, info)

                for step_index in range(1, 321):
                    action = choose_action(observation, info["step_index"])
                    observation, reward, terminated, truncated, info = env.step(ACTIONS.index(action))
                    write_step(log, observation, info, action, reward, terminated=terminated, truncated=truncated)
                    self.assertTrue(env.observation_space.contains(observation))
                    self.assertEqual(info["step_index"], step_index)
                    saw_opponent |= bool(observation[5])
                    if terminated or truncated:
                        outcome = info["outcome"]
                        self.assertEqual(reward, scores[outcome])
                        self.assertEqual(truncated, outcome == "timeout")
                        self.assertGreater(info["elapsed"], 0)
                        with self.assertRaisesRegex(BridgeError, "reset"):
                            env.step(ACTIONS.index("wait"))
                        outcomes[outcome] += 1
                        break
                    self.assertEqual((info["outcome"], reward), ("ongoing", 0.0))
                else:
                    self.fail(f"{scenario} did not end within 320 steps")

        self.assertTrue(saw_opponent, "Allen did not appear in any observation")
        print(f"Duel outcomes: {dict(outcomes)}")


if __name__ == "__main__":
    unittest.main()
