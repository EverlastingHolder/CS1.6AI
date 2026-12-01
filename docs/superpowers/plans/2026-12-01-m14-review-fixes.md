# M−1.4.4 — исправления архитектурного ревью

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Игровой стенд запускает только основной агент; помощники не создают субагентов и не публикуют коммиты.

**Goal:** Проверить четыре замечания к `7ea0d7c`, исправить подтверждённые дефекты и подготовить повторную пользовательскую приёмку M−1.4.5.

**Architecture:** Существующие Pawn/AMXX-компоненты и явный Rust v2 остаются на месте. Terminal блокирует новые команды управления до успешного RESET. Только точный отказ CONTROL из-за Terminal того же эпизода допускает восстановление через SAMPLE. Engine и Telemetry изменяют собственное состояние через предметные операции; координатор задаёт порядок. Отказ Exercise прерывает обновление до публикации и до фиксации Terminal.

**Tech Stack:** Rust MSVC, Pawn/AMXX, PowerShell, локальный HLDS/CS 1.6, существующий SHM и D3D12/HIP.

**Spec:** AGENTS.md; D-009–D-011; docs/ENVIRONMENT-TELEMETRY.md; замечания пользователя от 01.12.2026.

## Ограничения и выбор решения

- Существующая `architecture-v2`, без смены ветки/default, старого `aim_hall.sma`, GPU/SHM-транспорта, правил начисления и перехода к M−1.5.
- Подтверждены оба дефекта Rust. Luna независимо подтвердил прямой доступ composition к Engine/Telemetry и игнорирование false от Exercise. Достижимость отказа Exercise в штатной игре не доказана: регрессия использует явно обозначенную искусственную рассинхронизацию.
- Ошибка вместо любого действия после Terminal безопасна, но завершала бы receiver. Выбран штатный возврат финального снимка с запретом локальной публикации ввода.
- Повтор CONTROL после отказа создавал бы лишнее действие. Выбран один SAMPLE после строго распознанного `ERR CONTROL TERMINAL <тот же episode>`; требуются Terminal и прежний episode, остальные ошибки не маскируются.
- Для отказа Exercise на границе лимита простого invalidate после episode_advance недостаточно: фаза уже Terminal. Выбрана проверка будущего elapsed в Episode, затем начисление, затем обычный advance. Расчёт времени общий, опубликованный Terminal остаётся неизменным.
- Без общего event bus, универсальных адаптеров и набора setter для каждого поля. Координаторские frame/reason/callback clocks имеют явно указанного владельца; reset/control barriers и игровой sample остаются за Engine.

## Task 1: Rust — Terminal и гонка CONTROL

**Ownership:** environment/bridge/src/lib.rs, capture/receiver/src/main.rs.

- [x] Loopback-регрессии: повторный STEP/CONTROL/START после известного Terminal, отказ RESET не снимает блокировку, успешный RESET снимает её.
- [x] Регрессия `ERR CONTROL TERMINAL` между последним Running и командой: финальный SAMPLE, продолжение сессии, отрицательные случаи (другой episode/phase/code, SAMPLE не Terminal).
- [x] Зафиксировать ожидаемый RED до исправления, затем GREEN.
- [x] Receiver не публикует ненулевой STEP/INPUT после известного Terminal; legacy сохраняется.
- [x] Полный cargo test --locked --workspace на Windows.

## Task 2: Pawn — владение и отказ начисления

**Ownership:** environment/server/training/{composition,engine,telemetry,episode}.inc; contract/composition probe и его локальный запуск при необходимости.

- [x] Предметные интерфейсы Engine для session/reset/control/sample; composition не читает и не пишет его внутренние globals; ёмкость Telemetry проверяется её интерфейсом.
- [x] Регрессия настоящего пути координатора: отказ начисления с формально допустимыми старыми counters не создаёт SNAP, даёт Aborted и нейтраль, в том числе при crossing Terminal.
- [x] RED→GREEN на собственном HLDS; проверить валидное накопление, полный последний интервал, >100 ms, неизменность Terminal и восстановление RESET.
- [x] Собрать новый плагин и probes без новых warnings.

## Task 3: Интеграция, независимое ревью и результаты

**Ownership:** capture/hip/src/bin/hip-smoke/training_probe.rs; scripts/Test-TrainingTerminalNeutral.ps1; документация и локальные артефакты проверок.

- [x] Игровая регрессия: после Terminal повторные STEP/STATE STEP/STATE CONTROL/START возвращают тот же снимок; SHM не содержит ненулевых публикаций до RESET; после RESET управление снова применяется.
- [x] Игровая гонка: после START дождаться серверного окончания без SAMPLE, затем CONTROL получает финальный снимок, receiver продолжает работать.
- [x] Build-Capture, contract/protocol probes, game acceptance+faults/rejoin, SHM terminal/movement, legacy smoke и VerifyPixels; не заявлять повторные замеры там, где их не было.
- [x] Независимый Luna review стабильного diff; исправить существенные находки и повторить относящиеся проверки.
- [x] Обновить отчёт с RED/GREEN, командами, числами и ограничениями; локальные коммиты, чистое дерево, default legacy.

## Приёмка и фокус ревью

Ни одного ненулевого SHM publish после известного Terminal до успешного RESET. Только подтверждённая гонка текущего эпизода восстанавливается через SAMPLE; malformed/чужие ошибки остаются ошибками. При false Exercise нет новой версии или старого доступного SNAP, в том числе на terminal crossing. Composition не управляет private Engine/Telemetry state. Ранее принятые reset barriers, clocks, timeout/abort, TCP framing/partial writes, lifecycle, SHM lease и GPU/HIP продолжают проходить проверки. M−1.4 остаётся открытым.

## Результат независимого ревью

Luna `server_audit` проверил стабильный diff read-only. Дополнительные malformed CONTROL и stale Running cache после неудачного подтверждения Terminal воспроизведены тестами (RED) и исправлены основным агентом (полная suite31 GREEN). Остаточное чтение ready-флага в transport переведено на существующий интерфейс Engine. Первый новый reviewer не запустился из-за usage-limit; его проверка не засчитывается. Подробные результаты и ограничения — docs/ENVIRONMENT-M14-REVIEW-FIXES.md.

Реализация зафиксирована локально: `4a336e7`. Финальные проверки после находок ревью: Rust31, composition44, TCP38, game65 при SHM30 + VerifyPixels, legacy40. Default legacy восстановлен; M−1.4 не закрыт.
