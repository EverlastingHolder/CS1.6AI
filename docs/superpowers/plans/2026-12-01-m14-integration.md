# M−1.4.4 — интеграция и подготовка приёмки

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Выполнять задачи с проверяемыми результатами; игровой стенд запускает только основной агент.

**Goal:** Подключить утверждённый контракт к новому opt-in плагину и Rust, подтвердить на Windows и подготовить M−1.4.5 к пользовательской приёмке.

**Architecture:** Один Pawn/AMXX-плагин. Engine сохраняет проверенные размещение, трассировку и контроль; episode владеет фазой и временем; exercise — начислением; telemetry хранит канонический SNAP; transport обслуживает ограниченный TCP line protocol. Rust выбирает v2 явно и сохраняет отдельный legacy-путь.

**Tech Stack:** Pawn/AMXX 1.10, Rust MSVC, PowerShell, локальный HLDS/CS 1.6, существующий D3D12/HIP.

**Spec:** docs/ENVIRONMENT-TELEMETRY.md, docs/ENVIRONMENT-PLAN.md, D-009–D-011.

## Global Constraints

- Работать в существующей `architecture-v2` по прямому указанию пользователя.
- Не менять `aim_hall.sma`, правила начисления, карты, SHM и GPU/HIP-контракт.
- Новый плагин только через `-ModularAimTraining`; никаких изменений default.
- Terminal: первый валидный PostThink при elapsed >= 3200 мс, полный последний интервал; >100 мс не начислять.
- M−1.4 остаётся открытым, M−1.5 не начинать; пользовательская приёмка отдельно.

## Review Focus

- Потеря/повторное использование сущности между reset и PostThink: abort, без старого SNAP.
- Частичный TCP ввод/вывод, EOF, oversized/invalid ASCII, trailing tokens: ограниченные буферы и явный отказ.
- Повторная версия/Terminal: неизменный payload, без обновления elapsed при SAMPLE.
- Отсутствие PostThink: watchdog abort, без искусственного terminal.
- Ошибка bridge при удержании SHM: аварийная нейтраль и действующая аренда; FRAME-only не обещает синхронный stop.

## Task 1: Серверный v2 и контрактные пробы

**Files:** `environment/server/training_environment.sma`, `environment/server/training/*.inc`, `environment/server/training_contract_probe.sma`, новый TCP/game probe в `scripts/`.
**Interfaces:** greeting `READY 2`, `HELLO <32hex>`/`HELLO_OK <32hex>`; команды и 20 токенов SNAP строго по Spec. STATUS/PREPARE возвращают `STATUS <phase> <entities_ready> <episode> <reason>`; STOP/QUIT — `OK STOP`/`OK QUIT`; ошибки `ERR <code> <phase> <episode>`.

- [x] Зафиксировать baseline и воспроизвести отсутствие v2 тестом handshake.
- [x] Подключить engine, episode, exercise и telemetry через composition; reset подтверждать identity/позиция/циклический угол + следующий CmdStart/PostThink.
- [x] Реализовать handshake/framing/strict parse, session/frame limits, watchdog, invalidate и отдельную диагностику.
- [x] Запустить `scripts/Test-TrainingContract.ps1`, compile и TCP/game fault probe; исправить реальные ошибки.

## Task 2: Rust bridge и минимальная интеграция consumer

**Files:** `environment/bridge/**`, `capture/receiver/src/main.rs`, `capture/hip/src/bin/hip-smoke.rs`, `scripts/Test-Capture.ps1`.
**Interfaces:** явный `CS16_TRAINING_PROTOCOL=2`; AimBridge сохраняет legacy API, добавляет `start_if_ready()`, `is_v2()`, `is_terminal(&AimState)`, `snapshot_json()`. Legacy consumer команды адаптируются в явно отделённой ветке, START отправляется до первого действия; terminal определяется фазой v2.

- [x] Добавить сначала Rust tests для SNAP, последовательности, неизменности, strict framing и handshake.
- [x] Реализовать токен из системного RNG, bounded reader, status/prepare/reset/start/control/sample/stop/quit и отдельную совместимость legacy consumer.
- [x] Подключить opt-in флаг запуска и минимальные изменения receiver; GPU операции не менять.
- [x] Выполнить `cargo test --locked`, release build и GPU/HIP smoke для legacy/v2.

## Task 3: Игровая матрица, сравнение и локальные коммиты

**Files:** проверочные scripts, `docs/ENVIRONMENT-TELEMETRY.md`, `docs/ENVIRONMENT-PLAN.md`, `docs/ROADMAP.md`, `README.md`; результаты в `work/v2/`.
**Interfaces:** одинаковые параметры legacy/v2, отдельные каталоги каждого запуска; game-time, QPC и CPU wall time обозначать раздельно.

- [x] Проверить NORMAL/HEAD/HEADX, сценарии 0–12, reset/START/terminal/repeat/STOP, invalid requests, disconnect/reconnect, no PostThink и потерю сущностей.
- [x] Сравнить удержание/реверс/чередование/нейтраль при FPS 100/60/30 и серверном пониженном профиле; записать p50/p95/p99/max, overshoot, ошибки, пропуски и нагрузку.
- [x] Независимое Luna-ревью стабильного diff; исправить существенные находки и повторить относящиеся проверки.
- [x] Обновить отчёт только фактическими результатами, оставить M−1.4 открытым; создать локальные коммиты проверенных изменений.

## Итог выполнения

- База: `architecture-v2`, `3e8830c`. Реализация: локальный коммит `7a4a24c`.
- D-009–D-011 реализованы в одном Pawn/AMXX-плагине; старый плагин сохранён отдельно.
- Luna выполнила независимые аудит сервера/стенда, реализацию bridge и Pawn, ревью. Основной агент интегрировал, исправил замечания и один запускал игровой стенд.
- Native/Rust release build PASS; workspace 26 tests + doc-tests PASS; AMXX contract 86 assertions PASS; TCP protocol 38 assertions PASS.
- Игровая матрица 54 assertions, fault lifecycle 33 assertions, новый клиент на том же HLDS, удержание SHM до Terminal и точное повторение финального SNAP — PASS.
- Частичные отправки 3+1+4 байта проверены изолированным ядром; публикация нейтрали до terminal reply и соответствующий APPLIED проверяются отдельным обязательным verifier.
- Сравнение на итоговом исходнике: `work/v2/m14/release-comparison.json`, четыре пары профилей по 12 проб; 3995 уникальных SNAP без нарушения инвариантов. 4378 публикаций SHM, 4377 READ/APPLIED, все 872 изменения подтверждены; один дублирующий heartbeat замещён следующим состоянием.
- BGRA8/HIP сверки обоих плагинов и SHM movement прошли. Прежний blob aim_hall.sma: `dbbd7889484706e78c6a566ec8b95b20bd585ecc`.
- Часы StartFrame и PostThink проверяются отдельно. Исчерпание числового временного домена закрывает сеанс до сброса времени; история снимков и новый action_id не вводились.
- Детали, команды, измеренные затраты reset/CPU и ограничения: [ENVIRONMENT-M14-RESULTS.md](../../ENVIRONMENT-M14-RESULTS.md).
- M−1.4.4 завершён технически. M−1.4.5 ожидает пользователя; M−1.4 открыт, default legacy, M−1.5 не начат.
