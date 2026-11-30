import socket
import threading
import unittest

from duel_bridge import BridgeError, DuelBridge, ServerError, State


class DuelBridgeTests(unittest.TestCase):
    def make_bridge(self, timeout=1.0):
        bridge = DuelBridge(timeout=timeout, port=0)
        self.addCleanup(bridge.close)
        return bridge

    def connect_to_bridge(self, bridge):
        client = socket.create_connection(("127.0.0.1", bridge.port), timeout=1)
        client.settimeout(1)
        return client

    @staticmethod
    def start_call(method, *args):
        result = {}

        def run():
            try:
                result["value"] = method(*args)
            except BaseException as exc:
                result["error"] = exc

        thread = threading.Thread(target=run)
        thread.start()
        return thread, result

    @staticmethod
    def finish_call(thread, result):
        thread.join(timeout=2)
        if thread.is_alive():
            raise AssertionError("bridge call did not finish")
        if "error" in result:
            raise result["error"]
        return result.get("value")

    @staticmethod
    def read_line(sock):
        data = bytearray()
        while not data.endswith(b"\n"):
            part = sock.recv(1)
            if not part:
                raise ConnectionError("bridge closed connection")
            data.extend(part)
        return data.decode("ascii").rstrip("\n")

    def test_ping_reset_and_step_use_numbered_requests_and_return_state(self):
        bridge = self.make_bridge()
        with bridge:
            client = self.connect_to_bridge(bridge)
            with client:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(client), "1 ping")
                client.sendall(b"1 ok pong\n")
                self.assertIsNone(self.finish_call(call, result))

                call, result = self.start_call(bridge.reset, "B")
                self.assertEqual(self.read_line(client), "2 reset B")
                client.sendall(b"2 ok state r1 B 0 1.5 2 3 -4 90 100 30 90 0 0 0 0 ongoing\n")
                initial = self.finish_call(call, result)
                self.assertEqual(initial, State("r1", "B", 0, 1.5, 2.0, 3.0, -4.0, 90.0, 100, 30, 90))
                self.assertIsNone(initial.damage_dealt)

                call, result = self.start_call(bridge.step, "turn_left")
                self.assertEqual(self.read_line(client), "3 step turn_left")
                client.sendall(b"3 ok state r1 B 1 1.5 2 3 -4 95 100 30 90 1 -30.5 249.2 0.1 ongoing\n")
                after_step = self.finish_call(call, result)
                self.assertEqual(after_step.round_id, "r1")
                self.assertEqual(after_step.step_index, 1)
                self.assertTrue(after_step.opponent_visible)
                self.assertEqual((after_step.opponent_yaw, after_step.opponent_distance), (-30.5, 249.2))
                self.assertEqual((after_step.elapsed, after_step.outcome), (0.1, "ongoing"))

    def test_damage_dealt_is_parsed_after_outcome_even_when_opponent_is_hidden(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing 0\n")
            initial = self.finish_call(call, result)
            self.assertEqual(initial.damage_dealt, 0)

            call, result = self.start_call(bridge.step, "fire")
            self.assertEqual(self.read_line(client), "2 step fire")
            client.sendall(b"2 ok state r1 B 1 0 0 0 0 0 100 29 60 0 0 0 0.1 ongoing 37\n")
            damaged = self.finish_call(call, result)
            self.assertFalse(damaged.opponent_visible)
            self.assertEqual(damaged.damage_dealt, 37)

    def test_joint_aim_sends_one_numbered_step(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing\n")
            self.finish_call(call, result)

            with self.assertRaises(ValueError):
                bridge.step("aim_3 2")
            call, result = self.start_call(bridge.step, "aim_32")
            self.assertEqual(self.read_line(client), "2 step aim_32")
            client.sendall(b"2 ok state r1 B 1 0 0 0 5 1 100 30 60 0 0 0 0.1 ongoing\n")
            after_step = self.finish_call(call, result)
            self.assertEqual((after_step.step_index, after_step.yaw, after_step.pitch), (1, 1, 5))

    def test_continuous_aim_validates_bounds_before_sending(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing\n")
            self.finish_call(call, result)

            for invalid in (
                "aimf_15000001_0", "aimf_0_-5000001", "aimf_0_0 extra", "aimf_0_nan",
                "aims_15000001_0_1", "aims_0_-5000001_0", "aims_0_0_2", "aims_0_0",
                "aimm_15000001_0_0_1", "aimm_0_0_2_0", "aimm_0_0_0_5", "aimm_0_0_0",
            ):
                with self.assertRaises(ValueError):
                    bridge.step(invalid)
            call, result = self.start_call(bridge.step, "aimf_1875000_-3125000")
            self.assertEqual(self.read_line(client), "2 step aimf_1875000_-3125000")
            client.sendall(b"2 ok state r1 B 1 0 0 0 -3.125 1.875 100 30 60 0 0 0 0.1 ongoing\n")
            after_step = self.finish_call(call, result)
            self.assertEqual((after_step.step_index, after_step.yaw, after_step.pitch), (1, 1.875, -3.125))

            call, result = self.start_call(bridge.step, "aims_-15000000_5000000_1")
            self.assertEqual(self.read_line(client), "3 step aims_-15000000_5000000_1")
            client.sendall(b"3 ok state r1 B 2 0 0 0 1.875 -13.125 100 29 60 0 0 0 0.2 ongoing\n")
            after_shot = self.finish_call(call, result)
            self.assertEqual((after_shot.step_index, after_shot.yaw, after_shot.pitch, after_shot.clip), (2, -13.125, 1.875, 29))

            call, result = self.start_call(bridge.step, "aimm_1250000_0_0_4")
            self.assertEqual(self.read_line(client), "4 step aimm_1250000_0_0_4")
            client.sendall(b"4 ok state r1 B 3 5 -10 0 1.875 -11.875 100 29 60 0 0 0 0.3 ongoing\n")
            after_move = self.finish_call(call, result)
            self.assertEqual((after_move.step_index, after_move.x, after_move.y, after_move.yaw), (3, 5, -10, -11.875))

    def test_damage_dealt_rejects_values_outside_hit_points(self):
        bridge = self.make_bridge()
        response = [
            "ok", "state", "r1", "B", "0", "0", "0", "0", "0", "0",
            "100", "30", "60", "0", "0", "0", "0", "ongoing", "101",
        ]
        with self.assertRaisesRegex(BridgeError, "between 0 and 100"):
            bridge._parse_state_response(response)

        response[-1] = "-1"
        with self.assertRaisesRegex(BridgeError, "between 0 and 100"):
            bridge._parse_state_response(response)

        response[-1] = "1.5"
        with self.assertRaisesRegex(BridgeError, "invalid field"):
            bridge._parse_state_response(response)

    def test_fragmented_response_is_read_as_one_frame(self):
        bridge = self.make_bridge()
        with bridge:
            client = self.connect_to_bridge(bridge)
            with client:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(client), "1 ping")
                for fragment in (b"1 ok", b" pong", b"\n"):
                    client.sendall(fragment)
                self.assertIsNone(self.finish_call(call, result))

    def test_second_bridge_cannot_bind_the_same_port(self):
        with self.make_bridge() as bridge:
            with self.assertRaises(OSError):
                with DuelBridge(port=bridge.port):
                    pass

    def test_timeout_invalidates_connection_and_allows_reconnect(self):
        bridge = self.make_bridge(timeout=0.1)
        with bridge:
            first = self.connect_to_bridge(bridge)
            call, result = self.start_call(bridge.ping)
            self.assertEqual(self.read_line(first), "1 ping")
            call.join(timeout=2)
            self.assertIsInstance(result.get("error"), BridgeError)
            first.close()

            second = self.connect_to_bridge(bridge)
            with second:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(second), "2 ping")
                second.sendall(b"2 ok pong\n")
                self.assertIsNone(self.finish_call(call, result))

    def test_disconnect_raises_and_next_ping_can_reconnect(self):
        bridge = self.make_bridge()
        with bridge:
            first = self.connect_to_bridge(bridge)
            call, result = self.start_call(bridge.ping)
            self.assertEqual(self.read_line(first), "1 ping")
            first.close()
            call.join(timeout=2)
            self.assertIsInstance(result.get("error"), BridgeError)

            second = self.connect_to_bridge(bridge)
            with second:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(second), "2 ping")
                second.sendall(b"2 ok pong\n")
                self.assertIsNone(self.finish_call(call, result))

    def test_mismatched_response_id_invalidates_connection(self):
        bridge = self.make_bridge()
        with bridge:
            first = self.connect_to_bridge(bridge)
            with first:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(first), "1 ping")
                first.sendall(b"2 ok pong\n")
                call.join(timeout=2)
                self.assertIsInstance(result.get("error"), BridgeError)

            second = self.connect_to_bridge(bridge)
            with second:
                call, result = self.start_call(bridge.ping)
                self.assertEqual(self.read_line(second), "2 ping")
                second.sendall(b"2 ok pong\n")
                self.assertIsNone(self.finish_call(call, result))

    def test_step_rejects_mismatched_round_and_invalidates_active_round(self):
        bridge = self.make_bridge()
        with bridge:
            client = self.connect_to_bridge(bridge)
            with client:
                call, result = self.start_call(bridge.reset, "B")
                self.assertEqual(self.read_line(client), "1 reset B")
                client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 90 0 0 0 0 ongoing\n")
                self.finish_call(call, result)

                call, result = self.start_call(bridge.step, "wait")
                self.assertEqual(self.read_line(client), "2 step wait")
                client.sendall(b"2 ok state r2 B 1 0 0 0 0 0 100 30 90 0 0 0 0.1 ongoing\n")
                call.join(timeout=2)
                self.assertIsInstance(result.get("error"), BridgeError)
                with self.assertRaises(BridgeError):
                    bridge.step("wait")

    def test_server_reset_required_invalidates_round_without_closing_connection(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing\n")
            self.finish_call(call, result)

            call, result = self.start_call(bridge.step, "wait")
            self.assertEqual(self.read_line(client), "2 step wait")
            client.sendall(b"2 error reset_required\n")
            with self.assertRaisesRegex(ServerError, "reset_required"):
                self.finish_call(call, result)
            with self.assertRaisesRegex(BridgeError, "call reset first"):
                bridge.step("wait")

            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "3 reset B")
            client.sendall(b"3 ok state r2 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing\n")
            self.assertEqual(self.finish_call(call, result).round_id, "r2")

    def test_terminal_state_requires_reset_before_next_step(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 0 0 0 ongoing\n")
            self.finish_call(call, result)

            call, result = self.start_call(bridge.step, "wait")
            self.assertEqual(self.read_line(client), "2 step wait")
            client.sendall(b"2 ok state r1 B 1 0 0 0 0 0 0 0 0 0 0 0 2.7 loss\n")
            terminal = self.finish_call(call, result)
            self.assertEqual((terminal.outcome, terminal.health, terminal.elapsed), ("loss", 0, 2.7))
            with self.assertRaisesRegex(BridgeError, "call reset first"):
                bridge.step("wait")

    def test_hidden_opponent_cannot_have_a_bearing_or_distance(self):
        with self.make_bridge() as bridge, self.connect_to_bridge(bridge) as client:
            call, result = self.start_call(bridge.reset, "B")
            self.assertEqual(self.read_line(client), "1 reset B")
            client.sendall(b"1 ok state r1 B 0 0 0 0 0 0 100 30 60 0 -30 250 0 ongoing\n")
            with self.assertRaisesRegex(BridgeError, "hidden opponent"):
                self.finish_call(call, result)


if __name__ == "__main__":
    unittest.main()
