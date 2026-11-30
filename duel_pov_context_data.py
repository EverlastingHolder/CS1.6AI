"""Build history-conditioned action targets from synchronized POV frame shards."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np

from duel_pov_demo import ATTACK_BUTTONS, Packet, angle_delta, move_class, parse_packets


MIN_HISTORY_SECONDS = 0.08
MAX_HISTORY_SECONDS = 0.32
MAX_PACKET_GAP_SECONDS = 0.05
MAX_PACKET_STEP_UNITS = 64.0
MAX_OUTCOME_DISTANCE_UNITS = 128.0


def _source_packets(labels_path: Path, expected_player: str) -> tuple[dict, list[Packet], dict[int, int]]:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    source_path = Path(labels["source_file"])
    source = source_path.read_bytes()
    digest = hashlib.sha256(source).hexdigest()
    if digest != labels["source_sha256"]:
        raise ValueError(f"{source_path}: исходная демка не совпадает с SHA256 меток")
    if labels["demo"].casefold() != expected_player.casefold():
        raise ValueError(f"{labels_path}: демка {labels['demo']} не относится к игроку {expected_player}")

    packets, _, _, _ = parse_packets(source)
    indexed = [
        (packet.network_time, packet)
        for packet in packets
        if packet.kind == 1 and packet.network_time is not None
    ]
    indexed.sort(key=lambda item: item[0])
    network_packets = [packet for _, packet in indexed]
    frame_indexes: dict[int, list[int]] = {}
    for index, packet in enumerate(network_packets):
        frame_indexes.setdefault(packet.frame, []).append(index)
        # RefParams starts four bytes into the network metadata at packet.offset + 9.
        params = packet.offset + 13
        simorg = struct.unpack_from("<3f", source, params + 100)
        if not all(math.isfinite(value) for value in simorg):
            raise ValueError(f"{source_path}: нечисловая позиция камеры в кадре {packet.frame}")
        setattr(packet, "simorg", simorg)
    return labels, network_packets, frame_indexes


def _angle_pitch(packet: Packet) -> tuple[float, float]:
    # POV packet.yaw and packet.pitch are serialized RefParams viewangles.
    return packet.yaw, packet.pitch


def _safe_interval(
    packets: list[Packet],
    start_index: int,
    end_index: int,
) -> bool:
    if end_index <= start_index:
        return False
    interval = packets[start_index:end_index + 1]
    valid = all(
        packet.active
        and not packet.buttons & ATTACK_BUTTONS
        and hasattr(packet, "simorg")
        for packet in interval
    )
    return valid and all(
        0 <= current.network_time - previous.network_time <= MAX_PACKET_GAP_SECONDS
        and math.dist(previous.simorg, current.simorg) <= MAX_PACKET_STEP_UNITS
        for previous, current in zip(interval, interval[1:])
    )


def _future_index(packets: list[Packet], current_index: int, horizon: float) -> int | None:
    current_time = packets[current_index].network_time
    if current_time is None:
        return None
    target_time = current_time + horizon
    for index in range(current_index + 1, len(packets)):
        packet_time = packets[index].network_time
        if packet_time is None:
            continue
        if packet_time >= target_time:
            if packet_time - target_time > 0.05:
                return None
            return index
    return None


def _matches_source_label(
    packets: list[Packet],
    index: int,
    label: dict,
) -> bool:
    packet = packets[index]
    if packet.buttons != int(label["source_buttons"]):
        return False
    expected_horizon = float(label["horizon_seconds"])
    future_index = _label_future_index(packets, index, expected_horizon)
    if future_index is None:
        return False
    interval = packets[index:future_index + 1]
    forward = sum(item.forward for item in interval) / len(interval)
    side = sum(item.side for item in interval) / len(interval)
    if [move_class(forward), move_class(side)] != [
        int(label["movement_class"]["forward"]), int(label["movement_class"]["side"])
    ]:
        return False
    future = packets[future_index]
    view_delta = (
        angle_delta(packet.yaw, future.yaw),
        angle_delta(packet.pitch, future.pitch),
    )
    expected_delta = label["camera_delta_deg"]
    return (
        math.isclose(view_delta[0], float(expected_delta["yaw"]), abs_tol=1e-4)
        and math.isclose(view_delta[1], float(expected_delta["pitch"]), abs_tol=1e-4)
    )


def _label_future_index(
    packets: list[Packet],
    current_index: int,
    expected_horizon: float,
) -> int | None:
    current_time = packets[current_index].network_time
    if current_time is None:
        return None
    for index in range(current_index + 1, len(packets)):
        packet_time = packets[index].network_time
        if packet_time is None:
            continue
        delta = packet_time - current_time
        if delta > expected_horizon + 1e-6:
            return None
        if math.isclose(delta, expected_horizon, abs_tol=1e-6):
            return index
    return None


def _outcome(packets: list[Packet], current_index: int, future_index: int) -> np.ndarray | None:
    current = packets[current_index]
    future = packets[future_index]
    x0, y0, z0 = current.simorg
    x1, y1, z1 = future.simorg

    previous_position = current.simorg
    for packet in packets[current_index + 1:future_index + 1]:
        position = packet.simorg
        if math.dist(previous_position, position) > MAX_PACKET_STEP_UNITS:
            return None
        previous_position = position

    dx, dy = x1 - x0, y1 - y0
    distance = math.hypot(dx, dy)
    if distance > MAX_OUTCOME_DISTANCE_UNITS:
        return None

    yaw0, pitch0 = _angle_pitch(current)
    yaw1, pitch1 = _angle_pitch(future)
    radians = math.radians(yaw0)
    # GoldSrc yaw 0 looks along +X and its right vector points toward -Y.
    forward = dx * math.cos(radians) + dy * math.sin(radians)
    right = dx * math.sin(radians) - dy * math.cos(radians)
    result = np.asarray(
        (forward, right, angle_delta(yaw0, yaw1), angle_delta(pitch0, pitch1)),
        dtype=np.float32,
    )
    return result if np.isfinite(result).all() else None


def prepare_episode(
    shards: list[Path],
    labels_path: Path,
    horizon: float = 0.30,
) -> dict[str, np.ndarray]:
    """Align captured history pairs with attack-free GoldSrc movement and view deltas.

    Shards must belong to one player and one uninterrupted capture of one POV demo.
    Frame indexes in the returned arrays address the concatenation of those shards
    in lexicographic path order.
    """
    if not shards:
        raise ValueError("Нужно передать хотя бы один кадр-шард")
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon должен быть положительным конечным числом")

    shard_paths = sorted((Path(path) for path in shards), key=lambda path: path.name.casefold())
    for left, right in zip(shard_paths, shard_paths[1:]):
        if left.parent.resolve() != right.parent.resolve():
            raise ValueError("Все шарды одного эпизода должны находиться в одной папке захвата")

    report_paths = sorted(shard_paths[0].parent.glob("*-capture.json"))
    reports = [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in report_paths
    ]
    shard_players = {path.stem.split("-", 1)[0].casefold() for path in shard_paths}
    if len(shard_players) != 1:
        raise ValueError(f"{shard_paths[0].parent}: укажите шарды одного игрока/фрагмента")
    player = next(iter(shard_players))
    matched_reports = [
        (path, report)
        for path, report in reports
        if isinstance(report.get("player"), str)
        and report["player"].casefold() == player
    ]
    if len(matched_reports) != 1:
        raise ValueError(f"{shard_paths[0].parent}: ожидается один отчёт захвата для {player}")
    report_path, report = matched_reports[0]
    if not isinstance(player, str) or not player:
        raise ValueError(f"{report_path}: в отчёте не указан игрок")
    if report.get("native_size") != [2560, 1440]:
        raise ValueError(f"{report_path}: ожидаются исходные кадры 2560×1440")

    labels, packets, frame_indexes = _source_packets(labels_path, player)
    expected_demo = str(labels["demo"]).casefold()
    if report_path.stem.removesuffix("-capture").casefold() != expected_demo:
        raise ValueError(f"{report_path}: отчёт не совпадает с игроком из labels")
    label_rows = labels["labels"]

    captured_ids = report.get("confirmed_markers", [])
    if not isinstance(captured_ids, list) or not captured_ids:
        raise ValueError(f"{report_path}: отчёт не содержит подтверждённых меток")
    captured_markers = set(captured_ids)
    seen_markers: set[int] = set()
    source_rows: list[tuple[float, int, int, int]] = []
    global_index = 0
    for shard_path in shard_paths:
        with np.load(shard_path, allow_pickle=False) as shard:
            required = {"frames", "marker_id", "demo_time_s"}
            missing = required - set(shard.files)
            if missing:
                raise ValueError(f"{shard_path}: отсутствуют массивы {sorted(missing)}")
            frames = shard["frames"]
            marker_ids = shard["marker_id"]
            source_times = shard["demo_time_s"]
            if (frames.ndim != 4 or frames.shape[1:] != (1440, 2560, 3)
                    or frames.dtype != np.uint8):
                raise ValueError(f"{shard_path}: ожидаются кадры uint8 RGB 2560×1440")
            if marker_ids.shape != (len(frames),) or marker_ids.dtype.kind not in "iu":
                raise ValueError(f"{shard_path}: marker_id должен содержать один integer на кадр")
            if source_times.shape != (len(frames),) or source_times.dtype.kind not in "fi":
                raise ValueError(f"{shard_path}: demo_time_s должен содержать время каждого кадра")
            for offset, (marker_id, source_time) in enumerate(zip(marker_ids, source_times, strict=True)):
                marker = int(marker_id)
                if marker in seen_markers:
                    raise ValueError(f"{shard_path}: метка {marker} захвачена повторно")
                seen_markers.add(marker)
                label = label_rows.get(str(marker))
                if label is None:
                    raise ValueError(f"{shard_path}: отсутствует label для метки {marker}")
                if not math.isclose(float(source_time), float(label["source_time"]), abs_tol=1e-6):
                    raise ValueError(f"{shard_path}: время кадра {marker} расходится с labels")
                candidate_indexes = frame_indexes.get(int(label["source_frame"]), [])
                matching_indexes = [
                    index for index in candidate_indexes
                    if packets[index].network_time is not None
                    and math.isclose(float(source_time), packets[index].network_time, abs_tol=1e-6)
                    and _matches_source_label(packets, index, label)
                ]
                if not matching_indexes:
                    raise ValueError(f"{shard_path}: метка {marker} не совпала с source_frame и действиями")
                if len(matching_indexes) > 1:
                    first = packets[matching_indexes[0]]
                    first_position = first.simorg
                    label_horizon = float(label["horizon_seconds"])
                    first_future = _label_future_index(
                        packets, matching_indexes[0], label_horizon
                    )
                    if first_future is None:
                        raise ValueError(f"{shard_path}: метка {marker} не имеет будущего пакета")
                    first_result = _outcome(packets, matching_indexes[0], first_future)
                    for index in matching_indexes[1:]:
                        future_index = _label_future_index(packets, index, label_horizon)
                        if (future_index is None or packets[index].simorg != first_position
                                or not np.array_equal(
                                    _outcome(packets, index, future_index), first_result
                                )):
                            raise ValueError(
                                f"{shard_path}: повторный source_frame метки {marker} имеет разные состояния"
                            )
                packet_index = matching_indexes[0]
                source_rows.append((float(source_time), marker, packet_index, global_index + offset))
            global_index += len(frames)

    if seen_markers != captured_markers:
        absent = sorted(captured_markers - seen_markers)
        extra = sorted(seen_markers - captured_markers)
        raise ValueError(f"{report_path}: состав shard меток расходится с отчётом, absent={absent[:8]}, extra={extra[:8]}")
    source_rows.sort(key=lambda row: (row[0], row[1]))

    current_indexes: list[int] = []
    previous_indexes: list[int] = []
    intervals: list[float] = []
    outcomes: list[np.ndarray] = []
    current_times: list[float] = []
    for previous, current in zip(source_rows, source_rows[1:]):
        previous_time, _, previous_packet_index, previous_image_index = previous
        current_time, _, current_packet_index, current_image_index = current
        delta = current_time - previous_time
        if not (MIN_HISTORY_SECONDS <= delta <= MAX_HISTORY_SECONDS):
            continue

        future_index = _future_index(packets, current_packet_index, horizon)
        if future_index is None or not _safe_interval(
            packets, previous_packet_index, future_index
        ):
            continue
        outcome = _outcome(packets, current_packet_index, future_index)
        if outcome is None:
            continue
        current_indexes.append(current_image_index)
        previous_indexes.append(previous_image_index)
        intervals.append(delta)
        outcomes.append(outcome)
        current_times.append(current_time)

    if not current_indexes:
        raise ValueError(f"{labels_path}: не удалось собрать безопасные пары с заданным горизонтом")

    return {
        "current": np.asarray(current_indexes, dtype=np.int64),
        "previous": np.asarray(previous_indexes, dtype=np.int64),
        "dt": np.asarray(intervals, dtype=np.float32),
        "outcome": np.stack(outcomes).astype(np.float32, copy=False),
        "demo_time_s": np.asarray(current_times, dtype=np.float64),
    }
