"""Synchronous TCP client for the local CS 1.6 Pawn duel bridge."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
import socket
import threading
import time


ACTIONS = (
    "wait", "forward", "backward", "left", "right", "turn_left", "turn_right", "fire",
    "look_up", "look_down",
)
FINE_AIM_ACTIONS = ("turn_left_fine", "turn_right_fine", "look_up_fine", "look_down_fine")
_JOINT_AIM_ACTION = re.compile(r"aim_[0-4]{2}")
AIM_MAX_YAW_MICRODEGREES = 15_000_000
AIM_MAX_PITCH_MICRODEGREES = 5_000_000
_CONTINUOUS_AIM_ACTION = re.compile(r"aimf_(-?[0-9]{1,8})_(-?[0-9]{1,8})")
_AIM_TAP_ACTION = re.compile(r"aims_(-?[0-9]{1,8})_(-?[0-9]{1,8})_([01])")
_MOVING_AIM_ACTION = re.compile(r"aimm_(-?[0-9]{1,8})_(-?[0-9]{1,8})_([01])_([0-4])")
_OUTCOMES = frozenset({"ongoing", "win", "loss", "draw", "timeout"})


class BridgeError(Exception):
    """Base exception for transport and protocol failures."""


class BridgeTimeout(BridgeError):
    """A complete request could not finish before its deadline."""


class BridgeDisconnected(BridgeError):
    """The peer disconnected while a request was in progress."""


class BridgeProtocolError(BridgeError):
    """The peer returned a malformed or out-of-sequence frame."""


class ServerError(BridgeError):
    """The bridge explicitly rejected a request."""

    def __init__(self, code: str):
        self.code = code
        super().__init__(f"server error: {code}")


SHOOTING_COUNTERS = (
    "shots_fired", "shots_hit", "head_hits", "head_aimed_shots",
    "excess_spray_misses", "longest_burst",
)


def _is_continuous_aim_action(action: str) -> bool:
    match = (
        _CONTINUOUS_AIM_ACTION.fullmatch(action)
        or _AIM_TAP_ACTION.fullmatch(action)
        or _MOVING_AIM_ACTION.fullmatch(action)
    )
    return bool(
        match and abs(int(match[1])) <= AIM_MAX_YAW_MICRODEGREES
        and abs(int(match[2])) <= AIM_MAX_PITCH_MICRODEGREES
    )


@dataclass(frozen=True, slots=True)
class ShootingStats:
    shots_fired: int = 0
    shots_hit: int = 0
    head_hits: int = 0
    head_aimed_shots: int = 0
    excess_spray_misses: int = 0
    longest_burst: int = 0
    opponent_head_pitch: float = 0.0

    def counters(self) -> dict[str, int]:
        return {name: getattr(self, name) for name in SHOOTING_COUNTERS}


@dataclass(frozen=True, slots=True)
class State:
    round_id: str
    scenario_id: str
    step_index: int
    x: float
    y: float
    z: float
    pitch: float
    yaw: float
    health: int
    clip: int
    reserve: int
    opponent_visible: bool = False
    opponent_yaw: float = 0.0
    opponent_distance: float = 0.0
    elapsed: float = 0.0
    outcome: str = "ongoing"
    damage_dealt: int | None = None
    shooting: ShootingStats | None = None
    agent_killed_allen: bool | None = None
    aim_on_opponent: bool | None = None
    aim_screen_distance: float | None = None
    aim_on_head: bool | None = None


class DuelBridge:
    """Listen on loopback for the Pawn plugin and exchange one request at a time."""

    _MAX_FRAME = 4096
    def __init__(self, timeout: float = 10.0, port: int = 27016):
        if not isinstance(timeout, (int, float)) or timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be a positive finite number")
        if not isinstance(port, int) or not 0 <= port <= 65535:
            raise ValueError("port must be an integer from 0 to 65535")

        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            bind_option = getattr(socket, "SO_EXCLUSIVEADDRUSE", socket.SO_REUSEADDR)
            listener.setsockopt(socket.SOL_SOCKET, bind_option, 1)
            listener.bind(("127.0.0.1", port))
            listener.listen(1)
        except BaseException:
            listener.close()
            raise

        self._listener = listener
        self.host, self.port = listener.getsockname()
        self.timeout = float(timeout)
        self._connection: socket.socket | None = None
        self._receive_buffer = bytearray()
        self._sequence = 0
        self._round: State | None = None
        self._closed = False
        self._request_lock = threading.Lock()

    def __enter__(self) -> DuelBridge:
        if self._closed:
            raise BridgeError("bridge is closed")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()

    def close(self) -> None:
        with self._request_lock:
            if self._closed:
                return
            self._closed = True
            self._invalidate_connection()
            self._listener.close()

    def ping(self) -> None:
        with self._request_lock:
            response = self._exchange("ping")
            if response != ["ok", "pong"]:
                self._protocol_failure("expected pong response")

    def reset(self, scenario_id: str) -> State:
        if (
            not isinstance(scenario_id, str)
            or not 1 <= len(scenario_id) <= 31
            or not scenario_id.isascii()
            or any(not (char.isalnum() or char in "_-") for char in scenario_id)
        ):
            raise ValueError("scenario_id must be 1–31 ASCII letters, digits, underscores or hyphens")
        with self._request_lock:
            self._round = None
            response = self._exchange(f"reset {scenario_id}")
            state = self._parse_state_response(response)
            if state.scenario_id != scenario_id:
                self._protocol_failure("reset returned a different scenario")
            if state.step_index != 0 or state.elapsed != 0 or state.outcome != "ongoing":
                self._protocol_failure("reset must start an ongoing round at step index 0 and elapsed time 0")
            self._round = state
            return state

    def step(self, action: str) -> State:
        if not isinstance(action, str) or (
            action not in ACTIONS + FINE_AIM_ACTIONS
            and not _JOINT_AIM_ACTION.fullmatch(action)
            and not _is_continuous_aim_action(action)
        ):
            raise ValueError(f"unsupported action: {action!r}")

        with self._request_lock:
            previous = self._round
            if previous is None:
                raise BridgeError("step requires a valid round; call reset first")
            response = self._exchange(f"step {action}")
            state = self._parse_state_response(response)
            if state.round_id != previous.round_id:
                self._protocol_failure("step returned a different round")
            if state.scenario_id != previous.scenario_id:
                self._protocol_failure("step returned a different scenario")
            if state.step_index != previous.step_index + 1:
                self._protocol_failure("step index did not increase by one")
            if state.elapsed < previous.elapsed:
                self._protocol_failure("elapsed time went backwards")
            self._round = state if state.outcome == "ongoing" else None
            return state

    @staticmethod
    def _validate_token(value: str, label: str) -> str:
        if not DuelBridge._is_token(value):
            raise ValueError(f"{label} must be a non-empty printable ASCII token")
        return value

    def _exchange(self, command: str) -> list[str]:
        if self._closed:
            raise BridgeError("bridge is closed")
        self._sequence += 1
        request_id = self._sequence
        deadline = time.monotonic() + self.timeout
        try:
            connection = self._ensure_connection(deadline)
            self._set_remaining_timeout(connection, deadline)
            frame = f"{request_id} {command}\n".encode("ascii")
            connection.sendall(frame)
            tokens = self._read_response(connection, deadline)
            if not tokens or tokens[0] != str(request_id):
                raise BridgeProtocolError("response request id does not match")
            if len(tokens) >= 2 and tokens[1] == "error":
                if len(tokens) != 3 or not self._is_token(tokens[2]):
                    raise BridgeProtocolError("malformed server error response")
                if tokens[2] == "reset_required":
                    self._round = None
                raise ServerError(tokens[2])
            return tokens[1:]
        except TimeoutError as exc:
            self._invalidate_connection()
            raise BridgeTimeout("bridge request timed out") from exc
        except BridgeDisconnected:
            self._invalidate_connection()
            raise
        except OSError as exc:
            self._invalidate_connection()
            raise BridgeDisconnected("bridge connection failed") from exc
        except BridgeProtocolError:
            self._invalidate_connection()
            raise

    def _ensure_connection(self, deadline: float) -> socket.socket:
        if self._connection is not None:
            return self._connection
        try:
            self._set_remaining_timeout(self._listener, deadline)
            connection, address = self._listener.accept()
        except socket.timeout as exc:
            raise BridgeTimeout("timed out waiting for Pawn connection") from exc
        if address[0] != "127.0.0.1":
            connection.close()
            raise BridgeProtocolError("only IPv4 loopback connections are accepted")
        self._connection = connection
        self._receive_buffer.clear()
        return connection

    @staticmethod
    def _set_remaining_timeout(sock: socket.socket, deadline: float) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise socket.timeout("request deadline expired")
        sock.settimeout(remaining)

    def _read_response(self, connection: socket.socket, deadline: float) -> list[str]:
        while True:
            newline = self._receive_buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self._receive_buffer[:newline])
                del self._receive_buffer[: newline + 1]
                if len(raw) > self._MAX_FRAME:
                    raise BridgeProtocolError("response frame is too large")
                try:
                    line = raw.decode("ascii")
                except UnicodeDecodeError as exc:
                    raise BridgeProtocolError("response is not ASCII") from exc
                tokens = line.split()
                if not tokens or " ".join(tokens) != line:
                    raise BridgeProtocolError("malformed response framing")
                return tokens

            if len(self._receive_buffer) > self._MAX_FRAME:
                raise BridgeProtocolError("response frame is too large")
            self._set_remaining_timeout(connection, deadline)
            chunk = connection.recv(min(1024, self._MAX_FRAME + 1 - len(self._receive_buffer)))
            if not chunk:
                raise BridgeDisconnected("peer closed the connection")
            self._receive_buffer.extend(chunk)

    def _parse_state_response(self, response: list[str]) -> State:
        if len(response) not in {18, 19, 26, 27, 28, 29, 30} or response[:2] != ["ok", "state"]:
            self._protocol_failure("expected state response")
        fields = response[2:]
        try:
            round_id = self._validate_token(fields[0], "round_id")
            scenario_id = self._validate_token(fields[1], "scenario_id")
            step_index = int(fields[2], 10)
            coords_and_angles = [float(value) for value in fields[3:8]]
            health, clip, reserve = (int(value, 10) for value in fields[8:11])
            visible = fields[11]
            opponent_yaw, opponent_distance, elapsed = (float(value) for value in fields[12:15])
            outcome = fields[15]
            damage_dealt = int(fields[16], 10) if len(fields) >= 17 else None
            shooting = (
                ShootingStats(*(int(value, 10) for value in fields[17:23]), float(fields[23]))
                if len(fields) >= 24 else None
            )
            killed = fields[24] if len(fields) >= 25 else None
            aim_on_opponent = fields[25] if len(fields) >= 26 else None
            aim_screen_distance = float(fields[26]) if len(fields) >= 27 else None
            aim_on_head = fields[27] if len(fields) == 28 else None
        except (ValueError, OverflowError) as exc:
            self._protocol_failure("state contains an invalid field", cause=exc)
        if step_index < 0 or any(not math.isfinite(value) for value in coords_and_angles):
            self._protocol_failure("state contains an out-of-range field")
        if min(health, clip, reserve) < 0:
            self._protocol_failure("health and ammunition cannot be negative")
        if damage_dealt is not None and not 0 <= damage_dealt <= 100:
            self._protocol_failure("damage_dealt must be between 0 and 100")
        if (
            visible not in {"0", "1"}
            or outcome not in _OUTCOMES
            or not all(math.isfinite(value) for value in (opponent_yaw, opponent_distance, elapsed))
            or not -180 <= opponent_yaw <= 180
            or min(opponent_distance, elapsed) < 0
        ):
            self._protocol_failure("duel contains an invalid field")
        if visible == "0" and (opponent_yaw != 0 or opponent_distance != 0):
            self._protocol_failure("hidden opponent cannot have a bearing or distance")
        if killed is not None and (
            killed not in {"0", "1"} or (killed == "1" and outcome not in {"win", "draw"})
        ):
            self._protocol_failure("invalid kill attribution")
        if aim_on_opponent is not None and (
            aim_on_opponent not in {"0", "1"} or (aim_on_opponent == "1" and visible != "1")
        ):
            self._protocol_failure("invalid crosshair contact")
        if aim_screen_distance is not None and (
            not 0.0 <= aim_screen_distance <= 1.0
            or (visible == "0" and aim_screen_distance != 1.0)
            or (aim_on_opponent == "1" and aim_screen_distance != 0.0)
        ):
            self._protocol_failure("invalid aim screen distance")
        if aim_on_head is not None and (aim_on_head not in {"0", "1"} or (aim_on_head == "1" and aim_on_opponent != "1")):
            self._protocol_failure("invalid head contact")
        if shooting is not None and (
            min(shooting.counters().values()) < 0
            or shooting.shots_fired > 90
            or shooting.shots_hit > shooting.shots_fired
            or shooting.head_hits > shooting.shots_hit
            or shooting.head_aimed_shots > shooting.shots_fired
            or shooting.excess_spray_misses > shooting.shots_fired - shooting.shots_hit
            or shooting.longest_burst > min(30, shooting.shots_fired)
            or not -180 <= shooting.opponent_head_pitch <= 180
            or (visible == "0" and shooting.opponent_head_pitch != 0)
        ):
            self._protocol_failure("shooting telemetry contains an out-of-range field")
        return State(
            round_id,
            scenario_id,
            step_index,
            *coords_and_angles,
            health,
            clip,
            reserve,
            visible == "1",
            opponent_yaw,
            opponent_distance,
            elapsed,
            outcome,
            damage_dealt,
            shooting,
            killed == "1" if killed is not None else None,
            aim_on_opponent == "1" if aim_on_opponent is not None else None,
            aim_screen_distance,
            aim_on_head == "1" if aim_on_head is not None else None,
        )

    @staticmethod
    def _is_token(value: str) -> bool:
        return bool(value) and all(0x21 <= ord(char) <= 0x7E for char in value)

    def _protocol_failure(self, message: str, cause: Exception | None = None):
        self._invalidate_connection()
        error = BridgeProtocolError(message)
        if cause is not None:
            raise error from cause
        raise error

    def _invalidate_connection(self) -> None:
        connection, self._connection = self._connection, None
        self._receive_buffer.clear()
        self._round = None
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            connection.close()


__all__ = [
    "ACTIONS",
    "AIM_MAX_PITCH_MICRODEGREES",
    "AIM_MAX_YAW_MICRODEGREES",
    "BridgeDisconnected",
    "BridgeError",
    "BridgeProtocolError",
    "BridgeTimeout",
    "DuelBridge",
    "FINE_AIM_ACTIONS",
    "SHOOTING_COUNTERS",
    "ServerError",
    "ShootingStats",
    "State",
]
