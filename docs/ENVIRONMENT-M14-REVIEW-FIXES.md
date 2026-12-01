# M−1.4.4 — исправления архитектурного ревью

База ревью: `7ea0d7cde76af235b0c47afa3d86cbf67a650373`, исправления: `4a336e7`, ветка `architecture-v2`. D-009–D-011 и правила упражнения сохранены. Этот документ дополняет [первичные результаты](ENVIRONMENT-M14-RESULTS.md); прежние успешные проверки не покрывали приведённые ниже дефекты. M−1.4 остаётся открытым до пользовательской приёмки M−1.4.5, M−1.5 не начат, default — старый плагин.

## Независимая проверка замечаний

| Замечание | Вывод по исходникам базы | Исправление |
| --- | --- | --- |
| P1: управление после Terminal | Подтверждено основным агентом: `start_if_ready` возвращал успех для Terminal; receiver затем публиковал ненулевой STEP/INPUT и только после SAMPLE снова нейтрализовал ввод. | Разрешение на публикацию возвращается явно. Известный Terminal блокирует ввод до успешно подтверждённого RESET; повторные команды возвращают финальный снимок. |
| P1: CONTROL пересекается с Terminal | Подтверждено основным агентом: сервер штатно отвечает `ERR CONTROL TERMINAL <episode>`, а `receive` превращал любой ERR в ошибку до рассмотрения фазы. | Только точный отказ текущего кешированного Running-эпизода восстанавливается одним SAMPLE. Требуется Terminal того же эпизода; остальные отказы не маскируются. |
| P2: владение Engine/Telemetry | Независимо подтверждено Luna по исходникам: composition меняла pending/barrier/action/session state Engine и читала sequence Telemetry. | Предметные операции существующих модулей; frame/reason/callback clocks принадлежат координатору. Не вводятся event bus, OOP или универсальные адаптеры. |
| P2: отказ Exercise | Независимо подтверждено Luna: false игнорировался; старые счётчики могли пройти Telemetry и стать новым семантически неверным SNAP. Штатная последовательность, вызывающая такой отказ, не установлена. | Проверка кандидатного elapsed без изменения Episode; успешное начисление перед фиксацией новой фазы. При отказе — Aborted, инвалидация, нейтраль и завершение ожидающего запроса ошибкой; новый SNAP не публикуется. |

На границе лимита простого abort после старого `episode_advance` недостаточно: тот уже устанавливал Terminal. Новый порядок не снимает заморозку ранее опубликованного Terminal и не меняет полный последний интервал, правило >100 мс или категорию предыдущей трассировки.

## Проверки

План и критерии: [план исправлений](superpowers/plans/2026-12-01-m14-review-fixes.md). Локальные логи и сырые трассы — `work/v2/m14_review/`; это данные конкретного Windows-стенда, в Git не включаются.

- Исходная полная Rust suite: 26 тестов PASS. После исправлений: **31** (16 bridge + 15 receiver), без падений. Loopback проверяет блокировку Terminal, неудачный RESET, восстановление, оба алиаса CONTROL, Terminal из STATUS без кеша, неверный code/phase/episode, неподтверждённый или malformed SAMPLE. Известный Terminal фиксируется до запроса SAMPLE; неудача SAMPLE не снимает блокировку.
- RED для последующих защит зафиксирован в `rust-terminal-followup-red.log`: старый обход валидации пропускал `STEP abc` после Terminal; отказ после неподтверждённого SAMPLE вновь разрешал старт. GREEN — `rust-terminal-followup-green.log`, полная suite — `rust-workspace-green.log`.
- `Build-Capture.ps1` собирает native x86 и release Rust. Остались прежние dead-code warnings в нетронутом `gpu_preprocess.rs`; `rustfmt` в локальном toolchain отсутствует.
- `Test-TrainingTerminalNeutralVerifier.ps1`: **7 случаев PASS**, включая отрицательные STEP/INPUT-публикации после Terminal, отсутствие нейтрали/APPLIED и отсутствие восстановления ввода после RESET.
- Игровой SHM-прогон `shm_acceptance_fixed`: **65 логических проверок PASS**, все 39 reset mode/scenario, повторные STEP/STATE STEP/STATE CONTROL/START/INPUT после Terminal, восстановление RESET и гонка CONTROL после окончания без SAMPLE. **635** уникальных снимков, **49** эпизодов, нарушений инвариантов **0**. После известного Terminal до ответа успешного RESET — **0 ненулевых публикаций**, после RESET — matching APPLIED.
- В том же прогоне финальный Terminal — **3202 мс**, нейтраль опубликована до ответа STEP, matching APPLIED через **4.3739 мс**. `VerifyPixels`: 24 кадра, совпадение всех байтов BGRA8 между D3D12 и HIP, hash `9ce65b0994f5d4cf`. Диагностическое чтение пикселей — 7 372 800 байт; это не утверждение о нулевых CPU-чтениях в проверочном режиме.

Первая попытка `shm_acceptance` остановилась после успешного CONTROL/Terminal на ошибке нового теста: `STATE STEP 2` недопустим в direct/SHM. Тест исправлен на допустимый нейтральный `STATE STEP 0`; ограничения production-ввода не расширены. Неудачный прогон сохранён и не считается PASS.

## Воспроизведение и дополнительные регрессии

```powershell
. ./work/v2/tooling/Enter-M1.ps1
$env:TEMP = (Resolve-Path work/v2/tmp).Path
$env:TMP = $env:TEMP
cargo test --locked --workspace --target-dir work/v2/target
./scripts/Build-Capture.ps1
./scripts/Test-TrainingContract.ps1
./scripts/Test-TrainingComposition.ps1
./scripts/Test-TrainingProtocol.ps1
./scripts/Test-TrainingTerminalNeutralVerifier.ps1
$game = 'C:/Program Files (x86)/Steam/steamapps/common/Half-Life/hl.exe'
# Каталоги профиля должны быть новыми/пустыми.
./scripts/Test-Capture.ps1 -GamePath $game -Frames 24 -ModularAimTraining -TrainingAcceptance -TrainingFaults -ProfileDirectory work/v2/recheck_faults
./scripts/Test-Capture.ps1 -GamePath $game -Frames 24 -ModularAimTraining -TrainingAcceptance -ControlMatrix shm -DirectMovement -ControlRepeats 1 -VerifyPixels -ProfileDirectory work/v2/recheck_shm
./scripts/Test-Capture.ps1 -GamePath $game -Frames 24 -ModularAimTraining -TrainingAcceptance -ControlMatrix shm -DiagnosticFps 30 -ControlRepeats 1 -ProfileDirectory work/v2/recheck_shm30
```

AMXX 1.10.0.5490: production, contract probe и composition probe собираются **без warnings**. На собственном HLDS выполнены **89** контрактных, **44** координаторских и **38** протокольных проверок. Composition probe включает настоящие production-модули, но не регистрирует игровые хуки и не открывает TCP. Он вводит искусственное опережение Exercise-clock с допустимыми нулевыми counters, проверяет отказ до/при пересечении лимита, invalid hitgroup, нейтраль удержанного действия, ошибку ожидающему CONTROL, инвалидацию, восстановление RESET, полный последний интервал, >100 мс и freeze. Внутренние fixture-поля доступны только тесту; production-координатор их не использует.

Mutation-check `composition-red-server.log`: игнорирование false действительно довело старые показатели до `TERMINAL elapsed_ms=3312`, после чего probe отверг обновление. После восстановления guard — **44 PASS**. `shm_unsafe_mutation` с безусловным локальным publish прошёл игровые команды, но verifier отверг реальные ненулевые публикации между известным Terminal и RESET. Исходники и release receiver восстановлены в `finally`; затем выполнены полная Rust suite и отдельный успешный SHM30-прогон.

`server_acceptance_faults`: **64** игровых проверки и **33** lifecycle-проверки PASS, включая NO_POSTTHINK, паузу HLDS/таймаут, reconnect, потерю цели/клиента, pending CONTROL у Terminal и возвращение нового клиента на тот же сервер. `client_return/passed.txt` подтверждает rejoin; процессами управляет прежний ownership manifest, user-focus не меняется.

| Профиль | Условия | Контрольные trials | Фактический render FPS | Результат |
| --- | --- | --- | --- | --- |
| `v2_server50` | server control, tickrate 50, yaw/pitch 210/225 | 4 | 100.50 | PASS |
| `v2_client30` | client relay, ограничение FPS 30 | 4 | 29.75 | PASS |
| `v2_direct` | CFG direct + 64 игровых проверки | 4 | 100.50 | PASS |
| `v2_shm30` | SHM + 64 игровых проверки, FPS 30 | 4 | 29.78 | PASS |
| `legacy_server50` | старый плагин, tickrate 50, 40 legacy-проверок | 4 | 100.49 | PASS |

Во всех пяти профилях reset-reject/off-target = 0, foreground usercmd = 0. Это функциональные регрессии с четырьмя trials на профиль, не новая оценка производительности большой выборкой. Параметры упражнения и default не изменены.

SHM30 после восстановления: **0** ненулевых публикаций между Terminal и успешным RESET, нейтраль до ответа, APPLIED через **21.5275 мс**, `terminal_ms=3220`; восстановленный STEP также имеет matching APPLIED. Разница 4.37/21.53 мс — факты этих двух запусков, не гарантированная верхняя граница.

В `shm_acceptance_fixed` сохранены movement/reconnect/burst/writer-crash проверки: release через **182.3422 мс** после последней публикации и **167.0562 мс** после выхода writer, fallback и foreground отсутствуют. Из 276 публикаций 273 имеют APPLIED: seq152 — заменённый повтор mask0; seq273/274 — преднамеренный burst 16→32→0, где применяется последнее состояние. Это не доставка каждой публикации; критические terminal-neutral и восстановленный ввод подтверждены отдельно.

В шести выбранных успешных v2-профилях (`regression-comparison.json`) — **2751 уникальный SNAP**, нарушений инвариантов **0**. Неудачный тест и обе mutation-проверки в это число не включены. Точная временная привязка картинки/SHM к серверному действию, FRAME-only stop и длительный endurance остаются прежними границами M−1.4; новые гарантии M−1.5 не вводятся.

## Независимое ревью и приёмка

Первый запуск нового Luna reviewer не выполнил ревью из-за сервисного usage-limit. Повторное независимое read-only ревью выполнил существующий Luna `server_audit`, не участвовавший в реализации. Он проверял исходники и стабильный diff; сборки/игровые результаты независимо не запускал. Серверное владение и обработку отказа Exercise подтвердил, существенных регрессий reset/barriers/clocks/scoring не нашёл. Получены и проверены две дополнительные находки Rust:

- Malformed `CONTROL` после Terminal обходил parse и возвращал финальный кеш. Регрессия действительно упала на `CONTROL abc` (`reviewer-control-red.log`). Теперь обе ветки STEP/CONTROL валидируют десятичное действие 0…8 до проверки latch; `abc`, trailing tokens, `+1` и выход за диапазон остаются ошибками.
- После точного Terminal-отказа с неподтверждённым SAMPLE старый Running-кеш оставался доступным повторным STEP/CONTROL/START. В receiver ввод уже был запрещён, но API мог вернуть устаревший результат как успех. Регрессия упала на `STEP 0` (`reviewer-stale-red.log`). Теперь такой кеш не выдаётся ни как успешное состояние, ни как SNAP metadata; разрешены последующий подтверждённый финальный SAMPLE либо успешный RESET. Получение READY внутри RESET отделено от публичного чтения снимка, поэтому блокировка снимается только после его проверки.

Кроме того, `transport_status` использует существующий `engine_is_prepared()` вместо прямого чтения Engine-флага. Обе находки воспроизведены и исправлены основным агентом; полная suite после них — **31 PASS**, release build и TCP — **38 PASS**. Повторное независимое ревью после этих правок не заявляется: они закрыты регрессиями RED→GREEN и интеграционными проверками основного агента. Неисправленных существенных замечаний из полученного отчёта не оставлено.

Финальная проверка после устранения находок: `composition-final.log` — **44 PASS**; `final_shm30` — **65** игровых проверок, **288** уникальных SNAP без нарушений, шесть заблокированных повторных команд, **0** ненулевых публикаций до RESET. Terminal — **3212 мс**, нейтраль опубликована до ответа и применена через **21.4863 мс**, восстановленный STEP подтверждён APPLIED. Повторный `VerifyPixels` — 24 кадра, совпадение байтов, hash `9402bd6c06d2726a`. Movement writer-crash release — **187.3827 мс** после последней публикации и **130.9391 мс** после выхода writer; foreground отсутствует. `final_legacy` — **40** legacy-проверок и GPU smoke PASS. Остальные профили выше проверены до этих локальных защит ошибок Rust; после них повторены общие серверный/TCP/SHM/GPU пути, а не заново вся сравнительная матрица.

Старый `aim_hall.sma` по-прежнему имеет blob `dbbd7889484706e78c6a566ec8b95b20bd585ecc`. Native capture, SHM transport, GPU preprocess, HIP import/fences и D-009–D-011 не менялись. Ветка — `architecture-v2`; после проверок игровой клиент и принадлежащие тестам HLDS остановлены, `plugins.ini` снова выбирает `counterstrafe-27033.amxx`. M−1.4 открыт до пользовательской приёмки.
