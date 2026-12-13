# Архитектура асинхронной среды V2

Статус: проект M−1.5.3, итерация 5a — доработка после независимого ревью (R1–R4). Начат 03.12.2026, дополнен 13.12.2026. Направление D-014 сохраняется. [Ревью Astra](ENVIRONMENT-ARCHITECTURE-REVIEW.md) — исторический срез b76b0a1; R1–R4 уточнены в §§10.2–10.6, 11.6–11.8 и 12.6–12.7. R5–R14 и повторное ревью остаются открытыми. Не разрешение на реализацию.
D-014 утверждает направление E (модульная bounded async среда с регулируемой глубиной pipeline), не конкретную физическую топологию и не разрешение на production-реализацию. Исследования и альтернативы: [ENVIRONMENT-CONTRACT.md](ENVIRONMENT-CONTRACT.md). Сохраняются [D-007–D-014](DECISIONS.md), [серверный контракт v2](ENVIRONMENT-TELEMETRY.md) и [действующий GPU-транспорт](CAPTURE.md). База исследований c5e8492606353f0be654a68662f371ecf91b8b86. Ниже предлагаемые семантические контракты; Rust-псевдотипы иллюстративны, не код и не wire ABI.

## 1. Назначение и границы

Среда — непрерывно работающая локальная игра, а не управляемый дискретный симулятор. Наблюдение не обещает результат последнего действия. Управление, наблюдения, телеметрия и lifecycle имеют независимые частоты. Политика в будущем получает только визуальные данные и допустимые собственные действия/метаданные наблюдения; серверные углы, hitgroup, counters, diagnostic marker и privileged SNAP не вход политики. Управляющий lifecycle может использовать фазу сервера; разделить это от доступа политики к SNAP.

Нынешний M−1 не реализует inference, learner, replay, reward, orchestration нескольких игр, ML runtime. Но контракты не должны требовать их будущей перестройки. Начальная физическая конфигурация может иметь один экспортируемый GPU-слот и одну среду. Число workers, способ async I/O, IPC, transport topology, deadlines и depth выбираются отдельно. Не изменять серверный scoring, native input ABI, GPU-путь без отдельного согласования и проверки.

## 2. Модель идентичности

| Тип | Область уникальности / смысл |
| --- | --- |
| EnvId | Логическая среда внутри управляющего runtime. Не PID, не порт, не номер GPU. Один EnvId может пережить restart. |
| RunId | Уникальная инкарнация подключения/runtime данной среды. Новый при перезапуске или смене server/capture session; не повторять старый ключ. |
| Epoch | Монотонная локальная область допустимости работы внутри RunId. Инкремент при начале RESET и других инвалидациях; не совпадает с server episode_id. |
| ServerEpisodeKey | Существующий (server_session_id, episode_id); сервер выдаёт идентичность фактического эпизода только после подтверждения. |
| SnapshotKey | Существующий (server_session_id, episode_id, snapshot_id). frame_id и game_time_s — отдельные поля SNAP. |
| ActionId | Монотонный номер логического намерения, назначенный единственным ingress данной области при принятии; heartbeat не увеличивает его. |
| InputPublicationKey | Существующий (shm_session, generation, seq). Не ActionId; watchdog/generation release могут относиться к прежнему seq. |
| FrameKey | (capture_session, native_sequence). Native sequence не глобальный и может сбрасываться при restart. |
| ObservationId | Монотонный номер выданного визуального наблюдения в RunId, связываемый с FrameKey; один frame не выдаётся как несколько новых наблюдений. |
| FrameLeaseKey | (run, slot_id, slot_generation, observation_id). Уникальное право чтения ресурса, не идентичность игрового кадра. |
| RequestId | Корреляция команды с ответом на consumer interface. Не ActionId, не номер игрового кадра. |

Состав Scope = EnvId + RunId + Epoch. Любой асинхронный результат с привязкой к эпизоду несёт исходный Scope, захваченный при постановке работы, а не текущий при завершении. ServerEpisodeKey является отдельным подтверждённым соответствием локальной области, допускается отсутствие при reset/error. Старый результат не активирует новый epoch. При начале RESET новый epoch выделяется ДО любых ожиданий/сетевых вызовов; при повторном отказе снова закрыть область. START в том же READY epoch, не создаёт новый эпизод. STOP/hard expiry закрывает текущую ревизию, не возобновлять её по heartbeat. Мягкое intent expiry снимает только право конкретного намерения и создаёт neutral obligation (§11.6.1), без нового Epoch.

FrameLeaseKey сохраняет исходный Scope как provenance, но право освобождения не зависит от того, является ли этот epoch текущим. Старый release должен освободить именно соответствующий старый slot/generation после фактического завершения доступа, а не отклоняться только из-за reset. Старый release не может освободить уже переиспользованный slot. При переполнении любого монотонного счётчика — управляемая инвалидация/новая сессия; не допускать rollover с повторным ключом. Типы не использовать взаимозаменяемо даже если представлены одинаковым числом. Точное кодирование токенов, размеры полей и wire format — следующий инкремент.

## 3. Время и происхождение

- HostQpc: счётчик Windows и frequency в области одного запуска ОС; монотонные интервалы на текущем локальном стенде. Сохранять clock-domain identity; не сравнивать между хостами/перезапусками без синхронизации.
- ServerGameTime: существующий get_gametime в домене server session, не QPC. ElapsedMs — время упражнения, не host wall time.
- Deadlines: монотонные локальные абсолютные сроки (Instant/QPC с согласованным преобразованием). UTC только для логов. Не считать timeout каждого read абсолютным deadline всей операции.
- Публикация SHM, начало опроса READ, исполнение маркера APPLIED, observation in CL_CreateMove, наблюдаемая визуальная реакция — разные события. E1 даёт точное наблюдение marker key на обеих границах callback, но не server acceptance.
- ready_qpc — публикация native backbuffer, не начало render. selected/delivered — отдельные стадии receiver; hip_read_completed — только подтверждённое завершение доступа, не факт отправки команды D2D. Если нет completion timestamp от consumer, сохранять host QPC получения release как верхнюю границу, не выдавать его за точное время GPU completion.
- SNAP: payload неизменяем, receive_qpc относится к получению конкретного ответа. Повтор того же SnapshotKey может обновить last successful receive, но не время прогресса. Возраст с момента получения — не возраст серверного состояния. При новом epoch кэш не наследуется.

Качество каждой конкретной связи (не глобальная метка всего observation):
```rust
enum Association<T> {
    Exact { key: T, evidence: EvidenceKind },
    Approximate { candidate: T, method: MethodId },
    Unknown { reason: UnknownReason },
}
```
Exact применяется только к заявленному отношению, которое доказано: например, frame transport identity, не причинность frame/action. Approximate хранит способ, окно/границы если измерены; не изобретать confidence. Unknown — штатный результат, не исключение. Идентификатор входного наблюдения у ActionIntent фиксирует происхождение решения, не визуальный эффект действия. В рабочем API не нужны все диагностические associations; сохранять их в отдельно включаемых bounded traces.

## 4. Основные типы данных

```rust
// Псевдокод интерфейсов, не окончательные Rust ABI.
struct Scope { env: EnvId, run: RunId, epoch: Epoch }

struct ActionRequest {
    scope: Scope,
    request_id: RequestId,
    source_observation: Option<ObservationId>,
    desired: InputMask,
    valid_for: Duration, // ограничено конфигурацией
}
struct ActionIntent {
    scope: Scope,
    id: ActionId,
    source_observation: Option<ObservationId>,
    desired: InputMask,
    accepted_at: HostQpc,
    expires_at: HostQpc,
}
struct InputPublication {
    scope: Scope,
    key: InputPublicationKey,
    origin: PublicationOrigin, // Intent(id), Heartbeat(id), SafetyNeutral(reason)
    mask: InputMask,
    published_at: HostQpc,
}
struct ObservationMeta {
    scope: Scope,
    id: ObservationId,
    frame: FrameKey,
    published_at: HostQpc,
    delivered_at: HostQpc,
    geometry: FrameGeometry, // 1280x720 BGRA8 currently
    gap: FrameGap,
}
struct FrameLease {
    key: FrameLeaseKey,
    meta: ObservationMeta,
    // opaque resource reference, never raw mutable pointer in metadata
}
struct TelemetryObservation {
    scope: Scope,
    snapshot: Snapshot, // existing validated v2 fields, key
    received_at: HostQpc,
}
struct LifecycleView {
    scope: Scope,
    episode: Option<ServerEpisodeKey>,
    server_status: ServerStatusKnowledge,
    local_gate: GateState,
    reason: Option<StopReason>,
}
```

ActionRequest accepted_at/expires_at назначает runtime, но при будущем внешнем inference результат может устареть ещё до приёма. Поэтому проверяется происхождение: если задан source_observation, он выдан в текущем scope, не неизвестен/просрочен согласно согласованному observation age policy. Нельзя бесконечно продлевать старое решение переотправкой request_id; повтор/renew и новое намерение различаются. Для M−1 диагностический генератор может не указывать наблюдение (явная provenance). Решение о сроках от observation/decision/receipt, replay/dedup window и order policy — следующий инкремент. Не принимать поздний результат только потому, что он последним пришёл: при будущих concurrent inference нужен согласованный producer decision order; пока один logical action producer, результаты приходят последовательно.

SHM InputMask сохраняет принятый десятибитный level-triggered ввод. Acceptance означает принятое намерение, не публикацию и не применение. Отдельно различать Rejected(reason), ReplacedBeforePublish, Published(key), ObservedRead, ObservedAppliedMarker, Unresolved. Не считать отсутствующий ACK доказательством отсутствия применения; known skipped только при доказанном пропуске, не по исчезновению из кольца. Отчёт не обязан бесконечно хранить каждое намерение; ограниченный bookkeeping, query expired/unknown и счётчики потерь. Heartbeat продлевает транспортную аренду только в пределах актуального intent и разрешения lifecycle, не продлевает сам intent. SafetyNeutral не новый action агента. Дискретные/одноразовые события будущей игры требуют отдельного контракта, не использовать latest-mask для гарантированного delivery.

ObservationMeta не включает SNAP, privileged geometry/angles или гарантированный applied action. FrameGap учитывает только известные потери: native sequence gaps, пропуски swap если измерены, пропущенная выдача/замещение. При недостатке данных причина unknown; не объявлять каждый swap новым доступным кадром. ObservationScope означает принадлежность локальной области доставки, не доказательство визуального соответствия серверному эпизоду. После reset не переименовывать захваченный ранее кадр новым epoch. Первый допустимый кадр требует freshness barrier, но даже это не доказывает обновление камеры; точная семантика visual readiness отдельно.

TelemetryObservation доступен environment diagnostics/будущему разрешённому сборщику опыта, не visual policy. SNAP payload повторной версии не меняется. При недоступности состояния — явный Unknown/Unavailable и закрытие разрешения по согласованному deadline; не выдавать последний Running как актуальный. Terminal/Aborted и invalidation — sticky lifecycle evidence до подтверждённого перехода/закрытия области. Не считать последний SAMPLE очередью всех игровых событий. Будущие дискретные reward/event факты потребуют отдельного bounded reliable канала и loss detection.

## 5. Компоненты и владельцы

| Компонент | Единственная ответственность / изменяемое состояние | Не делает |
| --- | --- | --- |
| Environment Runtime | Composition root, configuration, EnvId/RunId, подключение handles, порядок старта/teardown | Не принимает решение политики, не считает reward |
| Lifecycle Coordinator | Epoch, подтверждённая привязка episode, локальное разрешение ввода, sticky terminal/fault, сериализация переходов | Не владеет server scoring, GPU texture и TCP socket |
| Action Controller | Валидация ActionRequest, атомарное acceptance через PermissionRecord, единственный SHM writer, expiry/neutral/heartbeat, reader health и ACK | Не ждёт кадр; не делает сетевой START по ненулевой маске |
| Telemetry / Server Bridge | Единственный владелец TCP v2, one RPC in flight, parse/validation/cache, deadline | Не владеет gate или SHM; не запускает параллельные RPC |
| Observation Provider | Native capture, GPU preprocessing, publication/selection, ObservationId | Не ждёт плановый SAMPLE и не определяет server phase |
| GPU Lease Manager | Slot identity/generation, free/writing/ready/in-use/retired, completion/release | Не освобождает по таймауту без завершения чтения; не хранит историю обучения |
| Consumer Interface | Correlation, bounded request/response, независимые control/observation операции, ownership connection | Не выдаёт общую блокировку на время GPU wait/TCP; не дублирует domain logic |
| Diagnostics | Bounded metrics/traces, provenance/joins, counters/drops | Не блокирует control и не влияет на scoring |

Это логические владельцы, не обязательные отдельные классы, crates или потоки. В начальной конфигурации Runtime может использовать текущие crate capture/receiver, capture/hip и environment/bridge, без дробления на множество пакетов. Lease Manager может быть небольшим внутренним модулем Observation Provider. Supervisor — возможная композиция Lifecycle + Action + Telemetry, но их взаимные контракты должны позволять независимость при блокирующих вызовах. Один authoritative gate, не несколько расходящихся булевых terminal flags; server truth и local permission остаются разными понятиями.

```mermaid
flowchart TD
    C[Consumer Interface] --> A[Action Controller]
    C --> O[Observation Provider]
    C --> L[Lifecycle Coordinator]
    L --> T[Server Bridge]
    T --> L
    L --> A
    L --> O
    A --> S[SHM writer]
    T --> H[HLDS v2]
    O --> P[GPU Lease Manager]
    P --> C
    A -. metrics .-> D[Diagnostics]
    T -. metrics .-> D
    O -. metrics .-> D
```

Стрелки означают контрактные взаимодействия, не синхронные вызовы под lock. Lifecycle не ждёт GPU для закрытия gate; для разрешения нового epoch может потребоваться barrier/release. Отмена/инвалидация имеют приоритет над очередным intent. Публикация nonzero и проверка разрешения должны иметь определённую точку линеаризации, не check-then-act с незащищённым промежутком. Если операция уже committed до инвалидации, она может быть исполнена позже; это in-flight transport факт, не обещание мгновенного stop. Правила согласования gate, SHM mutex и deadlines — §10.3. Не держать общую блокировку в ожидании I/O/GPU.

## 6. Семантические интерфейсы (не wire format)

| Операция | Результат / контракт |
| --- | --- |
| prepare | Подготовка доступности среды, без автоматического начала эпизода |
| reset(spec, expected_scope) | Инвалидация прежней области, neutral/barriers, подтверждённый новый Ready либо явный fault. Не конкурентен с другим переходом. |
| start(expected_scope) | Подтверждённый сервером Running; нет неявного START от действия. |
| submit_action(request) | Принятие/отказ намерения; не ждёт capture или плановый SAMPLE. |
| acquire_observation(scope, freshness) | Один lease готового наблюдения, либо stale/unavailable/busy/terminal/cancelled по определённой семантике. Не требует действия. |
| release_observation(lease, completion) | Освобождение конкретного права после GPU completion; stale epoch release допустим для своего slot. |
| read_lifecycle | Последняя неизменяемая локальная view, sticky переходы, source freshness; не RPC на каждый вызов. |
| read_telemetry | Последний валидный SNAP с received_at или unavailable; privileged interface. |
| stop / shutdown | Линеаризованное закрытие gate без ожидания внешних операций, нейтраль и отдельный результат подтверждения; teardown только после доказанного завершения зависимостей. |

Нельзя считать независимость backend достаточной, если потребитель заблокирован одной командой FRAME на единственном синхронном RPC. Физический consumer IPC с независимой отправкой control и ожиданием observation, cancellation/request ids, bounded framing и shutdown — следующая итерация. Существующий STEP/FRAME/STATE сохраняется как контроль/адаптер, не объявлять STEP строгой симуляцией. Без смены server wire contract: RESET/START/SAMPLE/STOP/QUIT по-прежнему последовательно.

## 7. Правила обмена и ограничение памяти

| Данные | Начальная ёмкость / перегрузка |
| --- | --- |
| Desired intent | Один authoritative accepted latest intent в PermissionRecord; замена при acceptance, wake worker; отдельная sticky neutral obligation и явный disposition |
| Lifecycle request | Один переход in-flight; второй busy/reject. STOP/fault не ждёт заполненного канала |
| Telemetry cache | Один immutable SNAP/status текущей области; sticky final evidence до согласованного reset/close |
| Observation leases | Configurable bounded depth; начать 1 export slot; не переиспользовать leased resource |
| Unclaimed frames | Latest eligible, пропуск старых с измеримыми gaps, не FIFO без границы |
| Request/ACK bookkeeping | Конечный размер и срок хранения; expired/unknown явно |
| Diagnostics | Ограниченный буфер/поток на диск, dropped counters; не неограниченный Vec при длительной работе |

Все очереди и объёмы имеют предел. Не создавать общий event bus для всех типов данных. В будущем ordered experience collector отделён от reactive latest-frame path: он не может незаметно заменять уже принятые переходы. Для обучения предусмотрены идентичность среды/эпизода, наблюдения, происхождение действия, реальные интервалы, пропуски и явные окончания; конкретные transition/reward/policy_version/discount/rollout contracts относятся к M0–M2. Несколько сред используют собственные Scope/gate/lease pools и справедливое распределение общих ресурсов; не строить orchestration сейчас.

## 8. Инварианты и проверяемые контрпримеры

1. Старый inference/action после RESET не принимается даже если mask и episode number совпадают в новой server session.
2. Heartbeat имеет собственный transport seq, не новый ActionId; просроченный intent не продлевается при живом supervisor.
3. APPLIED не означает visual effect; один usercmd может наблюдать ключ многих кадров/одной публикации без строгого causal join.
4. Повторный SNAP не считается новым progress; время получения не выдаётся за server age.
5. Кадр из старой области, который завершился поздно, не становится observation нового epoch. Release такого кадра остаётся допустимым только для собственного lease.
6. Поздний duplicate release старого slot generation не освобождает новый slot.
7. Потеря consumer/зависание capture/telemetry не вызывает бесконечных renew. При недоступном клиенте нельзя гарантировать физическое отпускание; различать gate closed, neutral requested/published/APPLIED, neutral observed.
8. Не скрывать Terminal как latest Running; invalid state не выдаёт корректную telemetry. Stop не подменяет server Terminal, локальный fault не фабрикует финальный SNAP.
9. Нет передачи privileged SNAP в visual policy; нет скрытого изменения scoring и GPU transport.
10. Пропуски, ошибки и переполнение не маскируются успешно завершённой операцией; bounded memory и no pixel CPU transfer сохраняются.

## 9. Дальнейшие итерации M−1.5.3

1. Модель данных/границы (этот документ, проект).
2. Модель конкурентности и consumer interface: сравнить blocking dedicated owners, async TCP/select + bounded SHM, возможное физическое разделение; определить gate linearization, IPC/framing/correlation и порядок deadlines.
3. Lifecycle state machine: startup, ready/start, running, stop/rearm, terminal, fault, reset, drain/close; server truth vs permission; out-of-order results, stop priority, freshness barriers, partial network failure. Уточнить связь server session и локального RunId.
4. GPU lease protocol: import/export lifetime, initial depth=1, slot generation/retire, release proof, bounded failure/teardown, прототип caller-owned HIP buffers depth 2/3 по результатам измерений; не менять production GPU-тракт заранее.
5. Независимая критика, проверочные сценарии, критерии принятия и план инкрементов. Утвердить точные интерфейсы, deadlines/ёмкости и физическую конфигурацию перед M−1.5.4.

Открытые вопросы не являются разрешением Codex выбирать архитектуру самостоятельно. Новых игровых замеров и независимого Luna-ревью на этой итерации не выполнено. Изменения только в документации. M−1.5.3 остаётся открыт.


## 10. Модель конкурентности и IPC — итерация 2 (13.12.2026)

Проект для согласования, не утверждённые параметры реализации. База исходников dc67606465e3ead519afcf1de3892f2971cc0b77. Существующий Cargo workspace использует std TCP, windows, serde_json; Tokio пока отсутствует. D-014 утверждает направление E, а не runtime. Сравнение ниже уточняет начальную физическую конфигурацию, не меняет Pawn wire contract, SHM ABI и GPU transport.

### 10.1. Сравнение реализации runtime

| Вариант | Плюсы | Минусы | Роль |
| --- | --- | --- | --- |
| Dedicated std workers + blocking sockets с абсолютными deadlines | Минимум новых зависимостей, легко переиспользовать текущий bridge, простые owners | Ручной multiplex, timers, cancellation, дополнительные reader/writer threads, сложнее много consumer connections | Контрольный вариант; может быть достаточен при одном env |
| Tokio I/O + dedicated Action и Capture workers | Независимые TCP read/write и timers, bounded channels, масштабирование числа соединений без thread-per-socket; GPU/SHM изолированы | Новая зависимость, async cancellation, bridging async↔sync, fairness, сложность частичных ответов | Предпочтительная стартовая конфигурация |
| Всё на Tokio tasks / spawn_blocking | Унифицированный интерфейс await | Блокирующие вызовы нельзя безопасно прервать; task-per-frame создаёт scheduling/queue overhead и проблемы resource lifetime; started spawn_blocking не отменяется | Не использовать для постоянных GPU/SHM owners |
| Полный native async GPU pipeline | Потенциальное перекрытие GPU этапов, меньшая зависимость от CPU waits | Меняет принятую схему fences/interop и ownership; требует Windows проверки | Отдельный эксперимент после измерения bottleneck, не условие внедрения async API |

Рекомендуется Tokio current-thread runtime в receiver (сетевой I/O, lifecycle, timers) плюс два долгоживущих специализированных OS workers. Это три основных потока прикладной работы receiver, не обещание общего числа OS threads (драйвер, библиотеки, consumer и HLDS имеют собственные). Не использовать отдельный Tokio runtime на env. При росте числа сред можно измерить multi-thread runtime, scheduling budget и worker topology. Не определять будущий learner или inference executor этим решением. Tokio version/features/lockfile и Windows compatibility проверить при согласовании реализации; не добавлять зависимость в этом коммите.

Ссылки на свойства API: [select cancellation safety](https://docs.rs/tokio/latest/tokio/macro.select.html), [spawn_blocking](https://docs.rs/tokio/latest/tokio/task/fn.spawn_blocking.html), [watch](https://docs.rs/tokio/latest/tokio/sync/watch/), [bounded mpsc](https://docs.rs/tokio/latest/tokio/sync/mpsc/). select сам по себе не даёт CPU-параллелизма; watch хранит последнее значение и может пропускать версии; незавершённый write_all/read_exact нельзя безусловно отменить и продолжить тот же framing. Это основания дизайна, не результаты нашего стенда.

### 10.2. Физические владельцы и выполнение

```mermaid
flowchart LR
    subgraph Consumer["Consumer process"]
        CI["Control client"]
        VI["Observation client / HIP"]
    end
    subgraph R["Receiver process"]
        subgraph IO["Tokio I/O runtime"]
            C["Control ingress + response writer"]
            V["Observation ingress + response writer"]
            L["Lifecycle / deadlines"]
            T["Server Bridge task"]
        end
        G["Short shared permission state"]
        A["Action worker / SHM"]
        P["Capture worker / GPU leases"]
    end
    CI <-->|"Control TCP"| C
    VI <-->|"Observation TCP"| V
    C --> L
    C -->|"latest intent"| A
    L --> G
    G --> A
    L --> T
    T --> L
    V -->|"bounded acquire"| P
    L -->|"invalidate / barrier"| P
    P -->|"lease metadata"| V
    C -->|"release receipt"| P
    T <-->|"one RPC"| H["HLDS v2"]
    A --> S["GoldSrc SHM"]
    P -.->|"shared GPU resource"| VI
```

- Runtime: принимает/валидирует ограниченные control/observation requests, ведёт lifecycle, absolute deadlines, выполняет I/O tasks и публикует неизменяемые views. Никогда не выполняет D3D/HIP/Win32 SHM mutex wait, длительный parsing/logging, sync файловую запись, blocking join. Каждое чтение/запись имеет ограниченный объём за poll; не крутить busy loop или endlessly drain ready work. Внутренние задачи раздельны, одно ожидающее RPC не удерживает весь executor.
- Server Bridge task: единственный владелец connection к HLDS, handshake/parser/offset и локальной истории для проверки SNAP. Разбирает ответ вне gate lock; окончательную проверку принадлежности текущему RPC и применение evidence выполняет синхронно с coordinator до передачи результата, cache notification или yield (§10.3). Не отделять признание текущего Terminal от закрытия gate асинхронной очередью. Конкурентный запрос к Pawn запрещён. Ни одного второго server TCP connection.
- Action worker: создаёт ShmControl внутри собственного потока, владеет transport seq, публикациями/ACK, проверкой прогресса SHM и обработкой neutral obligations. Единственный принятый intent и его identity находятся в permission record; wake/уведомление не передаёт отдельное право. Просыпается по изменению gate/intent или ближайшему monotonic deadline; не spin. Не требует готовности кадра, не обращается к TCP. Нейтраль и expiry проверяет раньше ordinary intent/ACK collection; ACK считывать небольшими ограниченными порциями; JSON/file IO вне критического пути, bounded diagnostic sink. Нынешние commands/acks Vec без границ требуют устранения для live режима. Не переносить raw mapped pointer через unsafe Send/Sync.
- Capture worker: единственный исполнитель GPU-вызовов и управления slot state, но не единственная точка удержания ресурсов при ошибке работы. GPU session owner находится во внешнем scope того же долгоживущего потока (§12.6); рабочая функция заимствует его и не уничтожает при выходе. Начально demand-driven (один запрос кадра), не произвольный free-running ring. GPU waits могут зависнуть, но не держат управление/телеметрию. Готовые metadata передаются только после verified producer completion; никаких CPU pixels. Проверка актуальности Scope при выборе, после preprocessing и при grant commit. HIP allocation/streams принадлежат consumer process.
- Gate: один авторитетный PermissionRecord. Только coordinator разрешает/переоткрывает работу; любой зарегистрированный источник отказа может синхронно latch необратимый запрет текущей ревизии по проверенной identity, но не изменить lifecycle phase или открыть разрешение. Bridge применяет server evidence синхронно через coordinator. Action и Capture проверяют record при commit. Immutable views — для уведомлений, не разрешения. Sticky fault/terminal evidence, lease release и диагностический stop результат не теряются при latest coalescing.
- Workers возвращают обычные результаты через bounded channels/slots. Отрицательный health/evidence сначала синхронно блокирует текущую ревизию (§10.3), затем уведомляет coordinator. Completion/control operations получают собственные места. При task panic/worker exit/connection EOF закрыть gate при обнаружении, не ждать очереди. Если runtime перестал планироваться, Action worker проверяет все действующие hard deadlines сам; native lease — последний резерв. Пауза потока под gate lock или полная остановка OS/client не имеет доказанного bounded срока реакции.

### 10.3. Единая линеаризация разрешения, evidence, expiry и commit (R1/R4)

В текущем ShmControl::publish_now (shm_control.rs:240–263) ожидание named mutex до 100 мс предшествует записи. Проверка gate перед ожиданием недостаточна. Требуется guarded commit без изменения SHM ABI. Следующие правила нормативны для проекта начального профиля G1; физический выбор runtime остаётся предметом сравнения.

**PermissionRecord** (короткий локальный mutex, bounded values): current Scope и revision; authorization для nonzero и frame grant (разные права); sticky hard inhibit с origin/reason; identity активной server attempt и ожидаемого RPC; hard absolute deadlines; единственный принятый intent (ActionId/Scope/mask/expiry); neutral obligation id/state; permit snapshot для acquire deadline. Coordinator единственный разрешает новую ревизию, регистрирует transition/RPC и меняет local phase. Любой owner при достоверной ошибке своей текущей ревизии может только latch запрет/пометить причину, а не переоткрыть gate. Hard inhibit блокирует новые nonzero и grants; release, neutral, cleanup и чтение evidence разрешены. Мягкое истечение intent не блокирует кадры и не завершает Running.

**Одна точка признания evidence.** Bridge читает/разбирает bytes и проверяет wire/history вне lock. Без yield/отправки cache/очереди вызывает синхронный coordinator apply_server_evidence: под тем же gate lock проверяются run/session/episode/RPC identity и прежние deadlines; если достоверный Terminal/Aborted/invalid current response — записать evidence и latch запрет до возврата. Validated candidate до этой точки не опубликован как принятый ответ. Coordinator может оформить фазу и историческую запись позднее, но запрет уже действует. Устаревший результат не закрывает здоровую новую ревизию, сохраняется только как относящийся к своей попытке. Не обещать отсутствие публикаций после фактического серверного terminal до локального признания. Измерять byte receive, parse completion, gate recognition/closure и subsequent wake отдельно; не скрывать задержку ожидания lock.

**Единое правило advance(now)**: вызывается под gate lock перед ЛЮБЫМ обновлением сроков/health, acceptance intent, SHM commit, grant commit, разрешающим transition и при таймере. Сначала проверить все активные прежние hard deadlines (server receipt F, observed progress W, SHM poll/read/apply progress, consumer health, worker/acquire/transition deadlines по текущей фазе), при now >= deadline — latch hard inhibit. Лишь затем рассматривать обновления: истёкший hard срок не оживает от запоздалого Running, нового ACK, healthy view или пропущенного таймера. Если ресурсный/transport fault и Terminal одновременно — оба факта сохраняются, локальное разрешение закрывается один раз на ревизию. Причина hard fault не исчезает из-за последующего Terminal. Повтор same revision closure идемпотентен; новая область только по разрешённому lifecycle переходу. Затем при истечении intent прекратить право на nonzero, создать sticky neutral obligation по §11.6. Не путать отсутствие intent с просрочкой hard deadlines. Для READY проверять applicable health/phase/freshness, не требовать Running или active intent для frame grant. Для Running без intent hard deadlines продолжают действовать.

**Acceptance**: после полной проверки входа и резервирования response credit под gate lock выполнить advance(now), проверить Scope/phase/health/expiry, атомарно присвоить ActionId и заменить разрешённую identity A на B до отправки Accepted(B). Notification worker лишь wake, не второй pending authority. A больше не может commit/renew после acceptance B; ранее committed publication A остаётся in-flight, не переименовывается B. Accepted не означает Published, READ или APPLIED. Если neutral obligation ещё pending, B может быть принято в latest slot, но nonzero commit запрещён до её успешной публикации. До фактической acceptance запрос только in-flight request, не action.

**Commit SHM**:
1. Выбрать candidate identity, получить named mutex с ограниченным remaining budget БЕЗ gate lock. При failure latch запрет текущей ревизии, сообщить fault; не ждать GPU/TCP. Не держать mutex при длительном сборе ACK/логов.
2. Проверить header/session/generation/health под SHM mutex. Взять gate lock, advance(now), проверить current Scope, intent identity, deadlines, отсутствие hard inhibit/neutral obligation. В том же коротком участке непосредственно перед commit снять QPC, проверить срок и записать generation/seq/publish_qpc/mask. Не unlock между проверкой и записью. Safety neutral разрешена при закрытом gate, имеет отдельную obligation/transition identity. Seq и QPC принадлежат фактической публикации.
3. Отпустить gate и SHM mutex; diagnostics вне обоих. Если commit был первым, клиент может обработать уже поставленную команду позже. Если запрет был первым — новых nonzero нет. Истечение во время системной паузы после проверки не даёт hard realtime: измерять lock hold/wait, не обещать физический worst-case.
4. Grant commit использует тот же advance и gate/revision; проверка и перевод slot Ready→Granted линейризованы до передачи ответа writer. При запрете до commit не выдавать; ранее committed grant может прийти позже с исходным Scope, обязательство release сохраняется.

Lock ordering: только Action worker может удерживать named SHM mutex и затем gate; обратный порядок запрещён. Никаких внешних waits, alloc/logger/await под gate. Короткий bounded copy metadata, проверка deadline и QPC read допустимы. Не удерживать отдельные resource locks, которые могут блокировать gate; slot ledger обновляет единственный Capture owner. Если source worker обнаружил fault, latch synchronously до передачи сообщения, при несовпадении revision не отзывать новое право произвольным late result. Реальная остановка при зависшем владельце lock или engine не гарантируется. Shutdown/reset не ждут ACK/GPU под gate.

### 10.3.1. Работоспособность SHM reader (R2)

Status=1 означает доступный header, а не живой исполнитель. Native ветка poll_mailbox при busy mutex и истёкшей аренде ставит failed и прекращает polls без status=2 (shm_input_client.c:332–368). Используем существующий ABI v1, не меняем lease 180 ms и fallback D-007.

- Action owner под named mutex читает согласованный header (session, client identity, generation, status, polls, ack_written, skipped, timeouts) и bounded ACK records. Проверять monotonicity/overflow, identity, status и WAIT_ABANDONED. Один снимок с теми же polls не обновляет срок; writer publication не является признаком жизни reader. Отдельно tracked last_poll_progress_at, read_progress_at, apply_progress_at. Время наблюдения writer — верхняя граница появления записи, не точное время callback.
- Bootstrap exact neutral APPLIED seed, затем проверка прогресса polls в Ready/Running/Stopped пока ресурсы считаются healthy. При outstanding publications отслеживать продвижение READ и APPLIED по текущей SHM generation; deadline первого непокрытого ожидания не переносится очередной writer publication. При новом наблюдаемом прогрессе проверять прежний срок до его обновления. Не требовать ACK на каждый heartbeat: latest может заменить промежуточную версию. Новейшая подтверждённая версия покрывает обязательство прогресса, но не доказывает применение пропущенных. При отсутствии ожидаемых публикаций read/apply obligation не активна; polls остаётся обязательным, перед новым разрешением проверять свежесть health и точный neutral barrier где требуется.
- ACK flags — самостоятельные факты, один generation/seq может иметь READ, APPLIED и последующее release. Для progress READ/APPLIED использовать валидный тип, matching known publication identity и положительные соответствующие QPC; не считать ack_written сам по себе применением. Timeout/generation/recovery release не продлевают normal APPLIED. При пропуске ring records обозначать Unknown/потерю, не выдумывать progress. Если из доступных данных нельзя подтвердить progress до срока — fail closed. Unexpected generation/session change, regression, status!=1, timeout/mutex fault, abandoned metadata — invalidate health. Штатный fallback с подтверждённым progress допускается; причина fallback не всегда есть в ABI.
- Health updates проходят advance(now) перед продлением под тем же gate. При stale polls или stalled READ/APPLIED while expected — latch hard inhibit, прекратить renew, попытка neutral, Faulted; no automatic recovery on late ACK. Даже если shared status=1 и writer продолжает писать, progress deadline не продлевается. Не обещать отпускание при остановленной очереди.
- Сроки SHM Ppoll/Pread/Papply — отдельные от F/W. Измерить интервалы фактических polls и READ/APPLIED, включая задержку до следующего poll после marker, 100/60/30 FPS, HLDS50, fallback и contention. Для прототипа сравнить 100/150 ms poll и 150/200 ms read/apply (кандидаты, не SLA; перед live выбрать по baseline и false fault). Не маскировать плохой progress увеличением native lease. Дедлайны конкретного RESET neutral ACK отдельные, не подменяют обычный health. При отсутствии доказанного healthy bootstrap не открывать gate.
- Health observer и ACK collection bounded; при переполнении/потере запись о пробеле отдельно от очереди. Не обновлять прогресс по диагностическому последнему ключу без matching flags.

Тесты R1/R2: pause после recognition до notification, Action и Capture commit -> 0 новых nonzero/grants; timer и ответ на W−1/W/W+10, повтор старого SNAP, expire при mutex wait, update health после expiry, pause runtime while acquire deadline active; status=1 + frozen polls после busy lease expiration, polls растут без READ, READ без APPLIED, replaced heartbeat, ring overflow, fallback с progress, recovery ACK с прежним seq. Отдельно измерять wait/hold gate и ложные остановки. Не объявлять тест модели доказательством Windows scheduling.

### 10.4. Каналы и bounded семантика

| Канал / состояние | Предлагаемый предел | Политика |
| --- | --- | --- |
| Action intent | 1 authoritative latest accepted + candidate identity worker | Accepted только после атомарной замены в gate; wake coalesced, candidate не независимое право; sticky neutral obligation вне latest slot |
| Gate/lifecycle view | 1 актуальная immutable view + sticky terminal/fault | Не терять окончание из-за последующего состояния; transition подтверждён перед rearm/reset |
| Server RPC | 1 in-flight + 1 lifecycle request | Busy/reject; periodic SAMPLE не накапливается; STOP закрывает локальный gate независимо |
| Capture acquire | 1 in-flight request на env/consumer; bounded lease depth | Busy/reject, без очереди старых кадров; slot claim сохраняет identity |
| Release/completion | По одному receipt на outstanding lease | Принимается для старого Epoch; exact slot generation; duplicate не освобождает чужой слот |
| Consumer responses | Фиксированное окно запросов, один bounded response slot на запрос | Reservе ответа до acceptance; при overload или write deadline закрыть соединение/gate, не silently drop |
| ACK/action history | Начальный cap 2048 entries (проверить) | Expire old; exact applied только по доказательству; потеря -> Unknown; counters |
| Diagnostics | Fixed record/byte caps, отдельный flush, dropped | Не держать unbounded Vec; performance trace opt-in |

Tokio watch может переносить latest metadata и уведомление об изменении, но не заменяет atomic commit gate. Нельзя использовать watch для гарантированной доставки Terminal, release и lifecycle transition. Bounded mpsc/oneshot или небольшой fixed mailbox — для request/reply; try_send/явный Busy там, где ожидание capacity заблокирует критическую задачу. STOP/fault через gate closure и wake, а не FIFO behind actions. Worker wake coalesced, predicate reread после wake, не полагаться на один потерянный сигнал. State ownership и lock hierarchy важнее конкретного типа канала.

### 10.5. Consumer IPC — разделение control и observation

Текущий consumer transport: один TCP request/reply (receiver/main.rs:269–306 и CAPTURE.md). Он сериализует получение FRAME, INPUT, STATE, QUIT. Backend workers сами по себе не устраняют эту зависимость.

| Вариант IPC | Плюсы | Минусы |
| --- | --- | --- |
| Один синхронный TCP | Полная совместимость | FRAME блокирует последующий ACTION/STOP, не соответствует независимому API |
| Один multiplex TCP (request_id, concurrent tasks) | Один handshake/connection, меньше sockets | Head-of-line на записи/чтении, отдельные bounded response queues и приоритеты, сложнее неизвестное состояние lease при disconnect |
| Два TCP-канала одной логической сессии | Отдельные deadlines/flow control, stalled observation transport не блокирует control/release; reuse loopback TCP | Парный handshake, два состояния подключения и teardown |
| Named pipes / SHM IPC для metadata | Возможные меньшие overhead и локальная привязка | Новый transport/lifetime, нет доказанной необходимости, GPU pixels уже не передаются TCP |

Рекомендация: два loopback TCP соединения между прежними receiver и consumer. Receiver подключается к consumer как сейчас; две роли Control и Observation связываются в одну RunId, один consumer owner на env. Не добавлять новый серверный порт/второе соединение HLDS. Пиксели остаются GPU-only. В будущем возможно in-process API или общий multi-env transport без смены domain semantics; не добавлять RPC framework сейчас.

Предлагаемый opt-in consumer protocol v3 (название локальной версии не меняет server protocol v2). Handshake: совместно известный одноразовый session nonce из доверенного launcher, version, role, env/run, capabilities. Вторая роль должна принадлежать той же сессии, duplicate/mismatched/replay rejected, bootstrap deadline; nonce не писать в логи. Не открывать gate, пока обе роли, GPU import readiness и серверный/SHM prepare не подтверждены. Control loss закрывает gate сразу при обнаружении; observation loss тоже fault для active visual session, даже если control жив. Нельзя гарантировать мгновенное обнаружение half-open; expiry и native lease резерв. Legacy synchronous protocol остаётся отдельным opt-in/control adapter, no guessing version. Фактический переход launcher default отдельная проверка D-012.

Формат проекта: ограниченные UTF-8 JSON lines, max 4096 bytes включая LF (проверить худшие payload), protocol version + request id + env/run/epoch там, где операция scoped. Уникальный монотонный request id в области роли/соединения, один terminal response на accepted request, out-of-order replies разрешены с correlation, повтор id не выполняет операцию повторно, stale/invalid rejected. Frame resource descriptions передаются при handshake/переинициализации, не raw pointers, не pixels; loss/reset не переимпортировать без доказанного освобождения. Псевдопримеры, не окончательные serde structs:

```json
{"v":3,"id":18,"op":"submit_action","scope":{"env":1,"run":"...","epoch":7},"mask":1,"source_observation":41,"ttl_ms":100}
{"v":3,"id":18,"result":"accepted","action_id":32}
{"v":3,"id":9,"op":"acquire_observation","scope":{"env":1,"run":"...","epoch":7},"freshness":{"after_observation":41}}
{"v":3,"id":9,"result":"ready","observation_id":42,"frame_sequence":83,"lease":{"slot":0,"generation":42}}
```

Примеры показывают correlation, реальный wire должен возвращать полный Scope/frame/lease key и временные метки, geometry/resource id как согласовано. Control ops: prepare/reset/start/submit_action/read_lifecycle/read_telemetry (privileged)/release_observation/stop/shutdown. Observation: acquire и (если понадобится) cancel pending acquire; release через Control, чтобы не ждать blocked observation writer. Отменённый acquire, который ещё не выдал lease, может вернуть slot в pool только при доказанном отсутствии доступа. Если grant отправлен/частично отправлен или состояние доставки неизвестно, слот считать потенциально in-use/retired, не переиспользовать до подтверждённого release/quiescence. Отмена запроса не является release GPU memory.

На каждой роли reader и writer независимы, один writer сериализует строки, читатель не ждёт отправки результата GPU/сервера. Начальные окна для прототипа: до 8 ordinary control requests in-flight, отдельный резерв для STOP/SHUTDOWN и receipts outstanding leases; 1 acquire in-flight. Клиент обязан соблюдать credits/window; receiver проверяет. При нарушении/overflow — protocol fault, gate closed, ограниченный teardown, не бесконечно копить Busy replies. STOP может обойти внутреннюю очередь после parse, но не ранее поступившие TCP bytes: bounded message size/window, absolute read deadline и немедленное закрытие gate при malformed/overload. Control reader не должен блокироваться на response capacity; ответ заранее резервируется, при исчерпании закрывать сессию. При stalled writer deadline — fault; не ожидать send для нейтрализации. Не обещать hard priority в сети.

JSON schema строго проверять: известные ops, поля/диапазоны, Scope, максимальная длина/глубина, finite числовые значения; идентификаторы u64 в Rust без потери точности, при будущих JS clients decimal strings или ограниченный safe range (уточнить wire). Не echo неограниченный input. Absolute deadline на сборку строки с первого байта и на весь request/reply; сохранить cursor/буфер при незавершённом read/write либо закрыть connection. При disconnect все pending requests получают explicit unavailable локально; ответ мог быть потерян после commit, не повторять non-idempotent reset/start по таймауту. Запросить состояние только в действующей валидной сессии или создать новую. No auto-rearm/replay старого действия.

### 10.6. Server polling, deadlines и cancellation

Server TCP v2 один запрос в полёте, до 512 ASCII bytes включая LF. Плановый SAMPLE по monotonic time; не очередь из просроченных tick. Если прошлый RPC занял период, следующий due опрос после завершения или lifecycle barrier, без burst catch-up. RESET/START/STOP имеют priority перед новым SAMPLE; in-flight RPC нельзя безопасно preempt отправкой другого запроса. При остановке до ответа gate закрыт независимо. Если deadline истёк, закрыть connection, результат Unknown/fault, не читать поздний ответ как ответ на следующий запрос. Cancellation after partial write/read либо сохраняет точное состояние единственного RPC, либо закрывает socket; никаких повторных send на том же незавершённом framing. Existing parser validation остаётся.

Budget model:
- poll period P, absolute SAMPLE timeout R, freshness F (от validated receive), progress W (от новой snapshot version), intent TTL I. Hard deadline = минимум активных server F/W, SHM reader progress, consumer/resource/acquire и transition deadlines; soft intent expiry отдельно. Все старые сроки проверяются advance(now) до обновления, acceptance и commit (§10.3). START seeded valid SNAP, repeated SNAP refreshes receipt, never progress. Terminal/evidence и запрет линейризованы до очереди/response. Новый intent не продлевает health, SAMPLE не продлевает intent. Для READY/RESET/START отдельные bounded deadlines при закрытом nonzero gate.
- Не выдавать F как возраст серверного snapshot: транспорт и server generation time различаются. W — local no-observed-progress interval, не точное время остановки сервера. Если последний Running ещё валиден, terminal мог уже произойти на сервере; замерять интервалы между наблюдениями и отдельно QPC neutral.
- Начальные experimental profiles (не принятие SLA): P=25 ms, R=75 ms, F=120 ms, W=150 ms, I<=150 ms; сравнение P=50/R=100/F=150/W=150/I<=100 ms. Проверить реальные RTT и progress distribution на HLDS 50, 30 FPS, GPU contention; при длинном RPC F/W могут закрыть gate раньше R и это корректно. SHM heartbeat не чаще 30 ms для той же mask, native lease 180 ms неизменна. Проверить меньший per-attempt SHM lock budget (например 5/10 ms против текущих 100), без агрессивного spin; подобрать по contention, false stop, publish/ACK. Transition ACK deadline отдельно, не продлевать nonzero в ожидании. Startup handshake и shutdown limits будут уточнены в lifecycle-проекте.
- Action worker ждёт до ближайшего hard/soft deadline независимо от wake; при запоздалом пробуждении advance(now). Истечение intent снимает право A и создаёт neutral obligation (§11.6); новый action не снимает hard inhibit и не стирает эту обязанность. Не продлевать intent по живому TCP, heartbeat или старому source observation.
- Отсутствие hard realtime: publish neutral, marker APPLIED, neutral usercmd и визуальное прекращение движения — отдельные наблюдения. При stalled named mutex/driver/engine последний резерв lease, и он требует работающего клиента. Сумма P+R+lease не является доказанным worst-case. Проверять scheduling p99/max и fail-closed property, а не подгонять средние.

### 10.7. Проверки проекта до production и влияние на будущее

Минимальные model/unit tests для race gate/commit: pause до получения SHM lock -> Terminal/RESET -> resume -> nonzero запрещён; publish committed before closure -> корректный in-flight evidence; expiry while waiting; same-mask heartbeat after expiry; stale Scope при повторе ID. Отдельно test server fragmented reply/deadline/cancel, partial consumer write, out-of-order correlation, duplicate/malformed/overflow, stalled observation socket с живым control и STOP, control disconnect while lease outstanding, late old-epoch release и duplicate generation, runtime pause/worker exit, progress stalled with repeated SNAP, action flood/telemetry fairness. Искусственное зависание capture или consumer не должно задерживать локальную остановку; при блокированном SHM нельзя подделывать neutral APPLIED. Не портить GPU/driver ради теста.

На Windows сравнить текущий STEP, std supervisor/control prototype и hybrid Tokio+workers при одинаковом объёме работы, фактическом FPS/server rate и active semantics. Capture publication→HIP, action accepted→publish→ACK, useful frame/action rate, p50/p95/p99/max, observation age, RPC/terminal intervals, CPU/RAM/VRAM, queue maxima, missed deadlines/false abort; synthetic delay 0/5/10/20/40 ms и controlled GPU load, 100/60/30 FPS и HLDS50. Изолированно проверить overhead IPC/worker wake, не смешивать с новой GPU buffering optimization. Если hybrid не оправдывает dependency/complexity или safety suffers, std dedicated workers остаётся допустимой физической реализацией тех же контрактов. Не реализовывать оба полноценными production paths. Сначала небольшой comparative harness; existing Windows tests сохранить. Только затем выбирать runtime и фиксировать Cargo.lock.

Будущее: shared Tokio runtime может координировать несколько env, но каждый имеет собственные gate/Scope, server owner, action/observation resources. Fair scheduling и bounded per-env credits; не держать GPU/ML tasks на I/O runtime. Для одного env можно менять slot depth независимо от IPC; отдельный consumer-owned HIP pool и stream/event completion требуют проверки в итерации GPU. Не реализовывать inference/learner, events framework, multi-env orchestrator сейчас. Требования к последовательному адаптеру: он поверх того же independent API, не отдельная domain state machine.

### 10.8. Статус

Итерация 2 подготовлена: предложены hybrid runtime, 2 consumer TCP roles, bounded channels и gate linearization. Окончательные схемы lifecycle/rearm/epoch, GPU grant/release/retirement, wire schema и сроки остаются открыты до следующих итераций и принятия полного проекта. Архитектурный выбор runtime/IPC не считается согласованным D-014; критерии сравнения обязательны. Новых игровых замеров/сборок и независимого Luna-ревью нет, исходный код не изменён. Следующая итерация — конечный автомат и порядок переходов (M−1.5.3, итерация 3).


## 11. Жизненный цикл — итерация 3 (13.12.2026)

Проект для согласования. Основание: D-011/D-014, итерации 1–2, server/training/composition.inc, episode.inc, transport.inc и bridge/src/lib.rs в базе 376b73a0de340a1953bf2dc0e53c7807dcd01e86. Не менять серверный FSM, scoring, длительность упражнения, SHM ABI. Цель — определить локальную координацию непрерывной игры и асинхронных ресурсов, не симулировать pause/lockstep. Предложения этой итерации уточняют открытые STOP/rearm и epoch вопросы §2, §6, §10.

### 11.1. Три независимые оси состояния

1. Server truth: Unavailable/Resetting/Ready/Running/Terminal/Aborted — существующие фазы HLDS, authoritative только по валидным SNAP/STATUS/ERR в соответствующей server session. Unknown означает недостаток достоверных данных, не новая серверная фаза.
2. Local lifecycle: Bootstrapping, Idle, Resetting, Ready, Starting, Running, Stopped, Terminal, Faulted, Closing, Closed. Это состояние координации среды, не подмена серверного FSM.
3. Permission: Disarmed или Armed с текущим Scope и bounded server deadlines; даже Armed не разрешает nonzero без свежего принятого intent. Отдельно InputStatus: last committed mask/key, neutral requested/published/APPLIED/unresolved и (только диагностически) наблюдаемый neutral usercmd. ResourceStatus: import/slot/worker health, outstanding leases. Не создавать декартово произведение фаз в одном enum.

Server Running может наблюдаться при local Stopped или Faulted: серверный STOP нейтрализует серверный ввод, но НЕ замораживает часы и НЕ завершает эпизод. Local Terminal означает подтверждённый или явно сообщённый сервером terminal (если финальный SNAP не получен, terminal evidence без результата). Local Faulted не генерирует фиктивный Terminal, reward или elapsed. Closed означает доказанное нормальное завершение ресурсов либо внешне подтверждённое завершение процессов/доступа; timeout сам по себе не Closed.

```mermaid
stateDiagram-v2
    [*] --> Bootstrapping
    Bootstrapping --> Idle: handshake + prepare + neutral + import
    Idle --> Resetting: RESET
    Ready --> Resetting: RESET
    Running --> Resetting: RESET
    Stopped --> Resetting: RESET
    Terminal --> Resetting: RESET
    Resetting --> Ready: all barriers + READY SNAP
    Ready --> Starting: START
    Starting --> Running: valid RUNNING SNAP
    Running --> Running: intent expiry / fresh intent
    Running --> Terminal: terminal evidence
    Running --> Stopped: STOP
    Starting --> Stopped: STOP
    Ready --> Stopped: STOP
    Resetting --> Stopped: STOP
    Stopped --> Terminal: terminal observed
    Bootstrapping --> Faulted: failure
    Idle --> Faulted: failure
    Resetting --> Faulted: failure
    Starting --> Faulted: failure
    Running --> Faulted: failure
    Ready --> Faulted: failure
    Stopped --> Faulted: failure
    Terminal --> Faulted: resource/session fault
    Faulted --> Resetting: recoverable + explicit RESET
    Faulted --> Closing: unrecoverable / shutdown
    Closing --> Closed: verified quiescence
    Closed --> [*]
```

SHUTDOWN из любого незакрытого состояния -> Closing (стрелки опущены). STOP из Idle/Bootstrapping закрывает gate, отменяет подготовку, при неопределённом исходе bootstrap — Closing/Faulted. Faulted сохраняет причину и возможное terminal evidence. Диаграмма показывает только допустимые основные переходы; guard conditions ниже обязательны.

### 11.2. Авторитетная запись и правила времени

Coordinator — единственный владелец local phase и разрешения новой ревизии. State record: Scope, local phase, optional bound ServerEpisodeKey, latest server knowledge (key/source/receive time), observed-progress time, sticky completion/invalidation evidence, pending transition id+kind+absolute deadline, cancellation revision, resource health. PermissionRecord и правила advance/recognition/commit — §10.3. Другие owners могут только синхронно latch запрет своей ревизии, не переводить phase или открывать gate. Bridge terminal latch — защита parser/transport, не разрешение ввода.

Epoch увеличивается один раз при принятом RESET и при необратимой инвалидации текущей локальной области (STOP, fault, Terminal, shutdown): атомарно закрыть permission и пометить старые work tokens недействительными. Terminal evidence и последний результат хранятся с исходным Scope/ServerEpisodeKey, не перемаркируются новым Epoch. Повторный STOP/Terminal/fault той же инвалидации не увеличивает epoch многократно. Новый RESET после инвалидации выделяет новую область. При терминальном переходе допускается хранить отдельно closed episode record; current Scope уже не разрешает его actions/observations. Один bounded closed record до следующего успешного RESET/закрытия, не история всех попыток.

Разделить identity: server session token, capture session, SHM generation не равны RunId. RunId создаётся на bootstrap и связывает конкретные соединения, client identity, импортируемый ресурс, server token. Смена server/capture session, переподключение consumer role или потеря resource identity завершает старый RunId; повторно использовать его нельзя. SHM generation change внутри диагностики/явного recovery — отдельная инвалидация; в штатном v3 unexpected change -> fault. Epoch не сбрасывается до нового RunId. Scope operations проверяются по current state; release старого lease проверяется по его собственной identity, а не только current Epoch.

Переходы имеют transition id; async RPC и worker requests содержат origin Scope, transition id, source identity. Gate closure имеет приоритет; проверка и SHM commit линейризованы по §10.3. Сетевой success after cancellation не откатывает фактическое изменение сервера: поздний ответ валидируется bridge для сохранения framing и может обновить knowledge прежней операции, но не открывает gate/не публикует success отменённому переходу. Устаревший ответ другого server session не используется. При неопределённом исходе state Unknown, connection закрывается, новый RunId. В одном RunId не принимать ответы на другую операцию по совпадению фазы.

### 11.3. Таблица переходов и операций

| Local state | Допустимые операции | Gate / условия |
| --- | --- | --- |
| Bootstrapping | prepare/status, STOP, SHUTDOWN | Disarmed; no frame grant/action; все ресурсы должны подтвердить готовность |
| Idle | RESET, status, STOP, SHUTDOWN | Disarmed; prepared, no valid exercise |
| Resetting | status, STOP, SHUTDOWN, old lease release | Disarmed; один transition; START/ACTION/ACQUIRE reject Busy/NotReady |
| Ready | START, RESET, ACQUIRE, status, STOP, SHUTDOWN | Disarmed; READY barrier completed; observation допустим, input нет |
| Starting | status, STOP, SHUTDOWN, release | Disarmed; один START; новые ACTION/ACQUIRE reject Busy |
| Running | ACTION, ACQUIRE, RESET, STOP, status, SHUTDOWN, release | Armed только при валидном Running; nonzero только с fresh intent |
| Stopped | RESET, status, SHUTDOWN, release; повтор STOP | Disarmed; no START/rearm; server может продолжать Running/Terminal |
| Terminal | RESET, status/final evidence, SHUTDOWN, release; STOP idempotent | Disarmed; immutable final SNAP если доступен; no new policy observations/actions |
| Faulted | status, STOP, SHUTDOWN, release; RESET только recoverable | Disarmed; no auto-rearm |
| Closing | status, release/import-close receipt, повтор shutdown | Disarmed; no new work; ждём доказанный drain |
| Closed | локальный final report | Нет новых операций; новый run отдельно |

READ_LIFECYCLE доступен во всех живых фазах и возвращает local phase + server knowledge/freshness + reason + Scope. Privileged READ_TELEMETRY только valid cache с identity/freshness либо unavailable; в Stopped/Faulted/Terminal старый immutable результат помечен archived, не live Running. Release допускается во всех фазах с ещё существующим lease, включая Closing. No automatic START from ACTION/STEP в новом API; legacy adapter отдельно и не меняет v3 semantics.

### 11.4. Bootstrap / prepare

1. Создать RunId, gate closed, bootstrap absolute deadline; стартовать владельцев, принять только совпадающие consumer roles/nonce.
2. Server bridge HELLO v2, STATUS/PREPARE до entities_ready. Не принимать неожиданное Running как новую готовую попытку: явный reset нужен. SHM writer проверяет header/session/client identity, публикует свежую neutral и подтверждает exact APPLIED marker. Не засчитывать прошлый neutral из предыдущей сессии.
3. Capture owner проверяет ресурс, adapter/geometry, first native publication; потребитель подтверждает успешный импорт согласованного export descriptor и готовность обоих channels. Не выдавать policy frame до READY. Если bootstrap fail — gate не открывается, bounded cleanup, fault/close.
4. Idle только после всех подтверждений. PREPARE не запускает упражнение и не подменяет RESET. Старые server snapshots не наследуются. Для начального теста сохранить существующий бюджет подключения/подготовки до 120 s, но использовать один абсолютный bootstrap deadline, а не повторные 120 s; импорт/SHM readiness имеют отдельные ограниченные подбюджеты. Значения проверяются на целевой машине.

### 11.5. RESET — барьер между локальными областями

Принимать валидный reset(spec, expected_scope) только из допустимого local state с действующими healthy channels/resource owners. Одна операция, резерв response capacity до принятия. Валидация mode/scenario/angles до инвалидации; некорректный запрос не останавливает здоровую среду. После acceptance:

A. В точке перехода под gate lock: close gate, отменить intent и renew, увеличить Epoch, phase Resetting, сохранить old episode evidence как interrupted/reset (не server Terminal). Invalidate pending old acquire, prevent new grants; wake workers. Старые action ids/observation results отвергаются, но release old lease принимается.
B. Action worker force-publish fresh neutral (обойти same-mask throttle), ждать exact APPLIED по publication key с bounded deadline, не блокировать stop/fault. Без доказанного ACK барьер не завершён: не подменять watchdog estimate или ACK другой версии. Не публиковать очередной heartbeat, вытесняющий ожидаемую neutral; если lease expires это всё равно не exact barrier. Серверный STOP может быть отправлен после текущего RPC при необходимости, но не заменяет client neutral.
C. Параллельно capture отменяет невыданные старые работы и ждёт safe quiescence: старые outstanding grants/leases освобождены, GPU owner закончил/подтвердил completion, старый output не будет выдан. Не ждать release с удержанным gate или заблокированным control reader. Если lease не возвращён к deadline -> Faulted/Closing, без принудительного reuse. При depth>1 правила возможной retirement будут рассмотрены отдельно, начально требовать drain всех старых слотов.
D. Bridge завершает текущий SAMPLE с валидным framing или закрывает соединение при deadline. Не отправляет RESET параллельно с ним. После B/C и подтверждённой серверной доступности отправить RESET v2. PREPARE при recoverable entity error разрешён только с валидным session и в допустимой server phase. Серверный CmdStart/PostThink barrier и reset tolerances не меняются.
E. При валидном READY SNAP ожидаемой новой server episode и исходного transition id: связать новый Scope с ServerEpisodeKey, очистить старый active cache/intent, установить visual freshness lower bound = QPC validated READY receive и capture sequence watermark из завершённого старого capture drain. Новая выдача требует frame publication строго после барьера и нового native sequence; старые кандидаты discard. Это гарантия новой доставки, НЕ proof обновлённой камеры/отрисованного SNAP.
F. Local Ready и reset success только после всех A–E; не ждать обязательной выдачи кадра. Первый ACQUIRE в Ready отдельно ждёт eligible frame/timeout. Если START пришёл до Ready, Busy/NotReady. READY подтверждает reset server, не старт episode.

Почему drain до server RESET: начальная depth=1 не допускает обещать новый frame при занятом старом export; серверный clock продолжает идти, но gate закрыт. Не блокировать runtime/control на время drain. При отказе reset оставляет новый Epoch невооружённым; прежний не восстанавливается. Если сервер успел увеличить episode и abort до публикации SNAP, следующий reset может дать пропуск episode id: текущий Rust parser ожидает последовательный +1. Для стартовой реализации такой неопределённый/неподтверждённый RESET завершает RunId, а не обходит parser. Возможность восстановления с пропущенными неопубликованными episode ids требует отдельного проверенного изменения parser; не делать молча.

RESET budget proposal: neutral exact ACK до 1 s (текущий контроль), capture drain до 2 s для healthy consumer, server RESET до 3 s host absolute (server reset deadline 2 s в game time), общий до 6 s (не суммировать независимо, B/C параллельно и оставшийся budget ограничивает RPC). Это кандидаты, не измеренные пределы. При timeout ответить fault и оставить ресурсы quarantined/Closing до реального quiescence; не возвращать success. Не увеличивать lease 180 ms.

### 11.6. START и Running

START только Ready с current Scope, после подтверждённого reset, здоровых roles/SHM/capture, отсутствия старой отменённой transition. Новых захватов в Starting нет; уже выданное READY observation может быть прочитано и освобождено без изменения identity, его использование для первого решения допускается при freshness policy. Pending ungranted READY acquire отменяется до START, не переименовывать его Running. START не требует, чтобы GPU чтение READY кадра завершилось, пока соблюдён lease и не выдаётся новый слот сверх depth.

Server START отдельный, ждёт первый валидный Running PostThink с elapsed=0. Gate закрыт до подтверждения. Проверить session/episode, transition id, deadline, resource health. После ответа local Running, запустить polling/freshness/progress deadlines; permission Armed без intent, neutral остаётся. Первый ACTION отдельно принимается, никогда не наследуется от READY или прошлого эпизода. Ненулевое действие не разрешено, если terminal уже известно или любая проверка свежести истекла. Сервер может перейти Terminal между SNAP и publication — неизвестное состояние неизбежно в polling; не обещать отсутствие действия после фактического серверного terminal до наблюдения. При обнаружении закрыть gate до ответа consumer.

Candidate START timeout 2–3 s absolute с закрытым gate (сервер watchdog/command deadline), уточнить сравнительными замерами. Если STOP/SHUTDOWN пришёл во время START: отменить локальный transition, gate closed, не игнорировать поздний ответ на TCP; если сервер стал Running, он продолжает время без управляющего разрешения. Никогда не открывать gate по late START. При неизвестном исходе завершить RunId.

Running имеет режимы ArmedNoIntent, ArmedIntent и NeutralPending (не отдельные lifecycle states). Истечение intent при здоровых hard deadlines — мягкий deadman, не Terminal/fault. Право A заканчивается в deadline; при первом advance(now>=expiry) атомарно создать нейтральную обязанность, даже если worker проспал срок и уже поступил B. Записать deadline и фактическое время recognition отдельно. Следующее свежее намерение может быть принято, но nonzero commit запрещён, пока эта обязанность не получила успешную neutral publication. Не путать истечение разрешения с физическим интервалом нейтрали (§11.6.1). Hard health/transport fault -> Faulted, никакого автоматического rearm.

### 11.6.1. Нейтраль и порядок замены intent (R4)

Решение для первого профиля: при мягком expiry обязательно зафиксировать прекращение права A и выполнить отдельную успешную попытку публикации нулевой маски до следующего nonzero. Не требовать exact APPLIED для каждого мягкого expiry: это увеличивает задержку реакции и всё равно не доказывает neutral usercmd. Если публикация не удалась в bounded budget, latch SHM fault и не возобновлять ввод. Exact neutral APPLIED остаётся обязательным барьером bootstrap/RESET и проверяемым результатом STOP/Terminal/shutdown. Последние операции не rearm даже при полученном ACK.

- NeutralObligation имеет уникальный локальный id, cause/Scope/revision, created_at, deadline, state Pending/Published(key)/Failed/Unresolved и при необходимости отдельный APPLIED receipt. Одна текущая obligation; если STOP/RESET/Terminal/shutdown вытесняет мягкую, прежний outcome явно записать superseded/cancelled, новую hard barrier obligation создать с собственным id. Не зачислять старый ACK новому переходу. Не публиковать heartbeat, который может вытеснить версию exact barrier до его решения. Если одновременно несколько hard reasons, сохранять причины и один активный barrier для выбранного перехода; новый переход только по lifecycle, не перезаписывать его outcome.
- После expiry A acceptance B атомарно меняет identity в gate, но сохраняет NeutralPending; B может истечь/быть заменено во время ожидания. Action force-publish mask=0 (без throttle), под gate фиксирует matching obligation/key и исход; затем B проверяется заново по всем срокам и health перед nonzero commit. Если B уже устарело, не применять. При success neutral publication допускается последующее nonzero без ожидания marker только в healthy Running при soft expiry. Физический интервал отпускания Unknown без отдельного evidence: latest mailbox может заменить ноль до client poll. В будущем при необходимости гарантированного разрыва удержания требуется отдельное решение о exact barrier и, возможно, наблюдении usercmd. Не обещать его этим контрактом.
- Обычная замена A→B до expiry не требует нейтрали. A больше не продлевается после Accepted(B). При одинаковой маске transport throttle может не породить новый seq; B не присваивать publication/ACK A. Историю различать accepted, replaced before publish, committed publication, unresolved, observed READ/APPLIED и release. Heartbeat создаёт transport version только для действующего id, не новый action.
- Exact neutral receipt: совпадают SHM session, generation, seq, исходный publish_qpc, mask=0, flags=APPLIED, apply_qpc>0 и valid ordered QPC; READ, timeout/watchdog/generation/recovery release с тем же ключом не закрывают барьер. Наблюдение APPLIED marker не равно neutral usercmd. Отдельно record receipt observed_at (включает следующий client poll). Потерянный ACK/timeout => Unresolved, no success. Для RESET отсутствие exact receipt запрещает READY; для STOP/Terminal/shutdown gate остаётся закрытым и отчёт отражает unresolved, не ждёт бесконечно.
- Журнал интервалов различает permission expired/closed, neutral mailbox committed, marker APPLIED, observed neutral usercmd/Unknown. Не считать первым фактом доказательство остальных. Bounded history с explicit gaps, не держать управление ради записи.

Проверки: A→expiry→B до следующего poll и с paused worker (A same/different mask B); acceptance B до expiry и одновременная publication A; failed neutral и поздний B; exact barrier STOP→RESET и Terminal→shutdown; READ/timeout/generation release и APPLIED с неверным publish_qpc/mask; duplicate ACK/receipt; подтверждённый ноль вытеснен следующим action — physical interval Unknown. Ноль ненулевых commit до успешной soft neutral publication или после hard inhibit.

### 11.7. STOP, Terminal, fault, recovery

STOP — явная локальная остановка управления, не pause, не завершение server episode. Предлагается консервативная семантика первой реализации: explicit STOP закрывает область и требует RESET для новой попытки, отдельный RESUME/rearm не нужен. Если в будущем нужен pause/rearm внутри эпизода, согласовать отдельный контракт: HLDS не останавливается и scoring продолжается.
- STOP принят в control reader/coordinator -> gate close/epoch invalidation, discard intent/pending capture, wake Action worker. Локальный stop acceptance означает только gate closed; финальный StopReport отдельно сообщает neutral publication/ACK, server STOP result/unknown, elapsed times, faults. Не блокировать подтверждение локального запрета до сетевого ACK. Reserved response/notification не должен копиться.
- Action force-neutral с собственной obligation identity (§11.6.1), bounded attempt exact APPLIED; если не удаётся — unresolved и native lease, без выдуманного результата. Bridge после текущего RPC отправляет STOP при здоровой сессии, не ждёт SAMPLE для нейтрализации. STOP не пересылает STEP 0. Продолжить bounded SAMPLE в Stopped, если сервер Running и соединение healthy, для сохранения фактического Terminal; не открывать gate. После terminal/abort прекратить Running polling, последующее состояние читается явно при prepare/reset.
- Terminal evidence: валидный Terminal SNAP текущего эпизода либо достоверный structured terminal rejection/status для него. Признание evidence и latch запрета — одна операция §10.3, до публикации cache/queue; не ждать финальный SAMPLE. Если SNAP отсутствует, попытаться получить frozen final по existing protocol в пределах deadline, сохранить TerminalKnownNoSnapshot при failure. Никакого fabricated score. Повторный terminal не создаёт новый action или grant. Завершившаяся работа старой области discard, ранее committed grant может прийти с прежним Scope, только release. Local Terminal сохраняет immutable result, даже если позже entities/TCP lost: historical evidence остаётся, live cache unavailable.
- Faulted: invalid framing/session/identity, Aborted, stale server progress, timeout, unhealthy worker/SHM/GPU/consumer, invariant violation. Закрыть gate, invalidate scope, attempt neutral before network cleanup. Причина и частичный результат отдельно от terminal. При soft recoverable server state (например explicit ABORTED/потеря entities с доказанным валидным TCP, здоровыми consumer/GPU/SHM, нейтраль и quiescence подтверждены) допустим явный PREPARE/RESET в том же RunId; проверить compatibility parser и server episode ordering. При uncertain RPC outcome, partial framing, disconnected role, lost resource/session, unverified GPU completion или worker failure — no in-place recovery; Closing/quarantine and fresh RunId after teardown. Для initial implementation разрешить same-run recovery только whitelist с тестами; все остальные fault cases new RunId. Никогда не повторять RESET/START автоматически.
- Terminal racing with STOP/RESET: если terminal SNAP уже получен до reset commit, сохранить historical outcome с old episode; gate не открывать. Если RESET отправлен и server terminal не наблюдался, старый результат incomplete/interrupted, не реконструировать. Только один server RPC; поздний old result не меняет new READY. Local fault takes precedence for resource availability, historical terminal remains fact.

### 11.8. SHUTDOWN, отказ потребителя и ownership

Shutdown — многофазная операция. Принятие -> Closing и gate closed, no new intent/acquire/transition. Не ждать освобождения GPU для нейтрализации. Параллельно:
1. Action owner прекращает renew, публикует нейтраль, ждёт bounded ACK. Отдельно stop outcome known/unresolved. Не оставлять Drop, способный опубликовать старую ненулевую mask; повторная neutral не должна портить exact barrier bookkeeping.
2. Bridge при healthy framing завершает in-flight RPC, отправляет STOP/QUIT по одному, закрывает socket; deadline -> close without guessing result. Нельзя полагаться на нынешний blocking AimBridge::drop (STOP/QUIT могут ждать 6 s каждый), explicit cleanup и nonblocking fallback close. Server disconnect invalidates episode, не synthetic terminal.
3. Capture перестаёт принимать work, отменяет ungranted acquisitions и сохраняет outstanding grants until proven release. Consumer прекращает новые GPU reads, дожидается completion всех операций, освобождает leases, затем unmap/import close (hipFree mapped pointer, hipDestroyExternalMemory по действующему CAPTURE.md). Подтверждает import_closed с RunId/resource identity по control channel. Только после этого producer release/export destruction. Release per-frame и import close — разные барьеры.
4. Workers confirm exit, runtime закрывает channels после необходимых receipts; bounded join coordination вне async executor. Normal Closed только при quiescence/resource proof. Shutdown result: Complete, or Pending/Unclean with unresolved resources and input outcome; timeout не означает safe free. Не создавать новый run на тех же ресурсах до proof/verified process teardown.

Если consumer TCP EOF: close gate при обнаружении, но не считать EOF или даже process exit сам по себе доказательством завершения GPU операций. Отдельно проверить Windows driver/interop guarantees для process teardown в GPU-итерации; до доказательства retire/quarantine potentially leased slot, запрет reuse. Если GPU fence/HIP hangs: контроль и SHM stop продолжаются; no force thread cancellation, no unsafe free; report Closing stalled, внешний согласованный process-level teardown при необходимости. Проект не обещает конечный срок освобождения при зависшем драйвере. Не создавать бесконечные quarantined pools: один faulted run с unresolved resources блокирует новый run на этих ресурсах. Initial shutdown budgets: input ACK до 1 s, network cleanup до 2 s, cooperative GPU/import drain до 3 s, общий до 5 s; параллельные бюджеты, диагностический Pending при истечении. Все параметры provisional, подтвердить на Windows; no hard realtime.

### 11.9. Проверочная матрица lifecycle

| Сценарий | Обязательное наблюдение |
| --- | --- |
| bootstrap partial roles/import fail | gate никогда не armed |
| RESET while nonzero / pending acquire / leased frame | old epoch invalidated before waits; exact neutral; no new grant until drain; correct READY |
| old action after reset, same numeric episode after reconnect | rejected by Scope/RunId |
| STOP while START/RESET RPC in flight | gate closed; late success cannot rearm; server result not fabricated |
| intent expires with healthy Running then fresh intent | neutral interval, no stale renew; fresh accepted intent only |
| server stale/repeated SNAP | progress deadline closes gate even if receipt refreshed |
| Terminal during frame processing or SHM mutex wait | gate closes; no nonzero commit after closure; stale frame not delivered |
| Terminal rejection without final SNAP | sticky terminal evidence, final unavailable, no fabricated score |
| repeated STOP/Terminal/RESET duplicate request | no unintended epoch churn/replay; exact correlation |
| RESET fails after server increments episode | no parser bypass; safe new RunId if unknown outcome |
| old lease release/duplicate after reset | correct slot identity, no ABA |
| consumer disconnect, GPU stall, network partial response, SHM contention | independent neutral attempt, no fake ACK, no unsafe reuse/cleanup |
| shutdown with import still open | Closing/Pending, not Closed |
| restart after verified teardown | new RunId/nonce; no prior actions/snapshots |

Unit/model tests with deterministic clock and injected interleavings before live run; real Windows profiles 100/60/30 FPS and actual HLDS50 with existing exercise rules. Log transition id, origin Scope, event/commit QPC, gate reason, RPC state, neutral key/outcome, leases and completion, no privileged data to policy. Test transition table including invalid requests without healthy-state mutation. No proof of new implementation yet.

### 11.10. Статус и открытые решения

Предложены local FSM, explicit STOP requiring RESET, мягкий intent expiry, reset neutral/drain/server barriers, terminal evidence, recovery whitelist и graceful/unclean shutdown. Не зафиксированы окончательные wire result types, slot retirement/release proof, Windows interop teardown guarantee, numeric budgets и physical runtime acceptance. GPU ownership protocol — итерация 4; затем independent architecture review, implementation plan/acceptance. Production код не изменён; сборок, новых игровых измерений и Luna review здесь нет.


## 12. GPU Pipeline и владение ресурсами — итерация 4 (13.12.2026)

Проект для согласования, основание D-014, §2–11 и код f5bfdad57cfb0bb5c9aaab27b20b357264ca4cd9. Существующий контракт CAPTURE.md остаётся действующим до реализации и сравнительной приёмки. Не выбирать ML backend, не менять разрешение/формат/обрезку, не вводить CPU pixel transfer. Цель: масштабируемая семантика владения, сначала минимальное изменение транспорта; физическое перекрытие только по результатам измерений.

### 12.1. Аудит ограничений текущей реализации

| Участок | Текущее владение / ограничения |
| --- | --- |
| Native OpenGL → D3D11 keyed texture | Один shared source; producer/consumer keys 0/1; при занятости публикация пропускается. Не произвольный latest overwrite. |
| D3D11 → D3D12 intermediate | backbuffer_source.rs:577–634: один intermediate, D3D12 queue Signal → D3D11 Wait перед reuse; CopyResource → D3D11 Signal → D3D12 Wait. Не дублировать/удалять эти зависимости. |
| D3D12 preprocess → packed BGRA8 | gpu_preprocess.rs:123–142,492–537,623–782: один output, allocator/list, descriptors и fence; очередная запись требует завершения предыдущих зависимостей. |
| Export → HIP | capture/hip/src/lib.rs: import committed D3D12 resource (type 5, dedicated flag), один mapping на сессию; synchronous D2D copy + hipDeviceSynchronize. Producer fence подтверждает запись, но не чтение HIP. Сейчас reuse основан на последовательности запросов consumer. |
| Cleanup | ImportedFrame::release: hipFree(mapped pointer), затем hipDestroyExternalMemory. GpuPreprocessor::Drop ждёт fence, закрывает handle. Обычный Drop не является cancellation protocol. |

Выявлен отдельный риск в gpu_preprocess.rs:816–834: GetCompletedValue сравнивается с pending_fence_value; при device removal UINT64_MAX сигнализирует ошибку, а не успешную работу. Также event wake сам по себе не доказывает normal completion. Проверять device loss до grant/reuse и после wait, не сбрасывать pending proof при failure. Это статическое замечание, не воспроизведённый отказ. Microsoft требует завершения всех command lists перед Reset allocator; дополнительные output buffers сами по себе не позволяют одновременно переиспользовать allocator/descriptors/intermediate. Не создавать queue cycles D3D11↔D3D12. Сохранить существующий interop и проверку HRESULT (включая специальные положительные коды keyed mutex).

### 12.2. Три независимых пула

```mermaid
flowchart LR
    N["Native keyed texture x1"] --> I["D3D11/D3D12 intermediate x1"]
    I --> P["Preprocess / producer fence"]
    P --> E["Export pool E (initial 1)"]
    E -->|"FrameLease + D2D"| H["Consumer HIP pool H (initial 1)"]
    H --> K["Future compute / inference"]
    K -.->|"local completion"| H
    H -.->|"copy completed → release"| E
```

Source/intermediate принадлежат capture owner; export slots принадлежат receiver; HIP destination buffers принадлежат consumer. Три глубины не обязаны быть равны. Shared export никогда не является storage для истории обучения. FrameLease защищает именно export, а локальное право использования HIP destination защищает его от overwrite во время downstream GPU read. Одна ObservationMeta может сопровождать локальную копию после release export, но это не продлевает права на исходный shared buffer.

| Конфигурация | E | H | Что перекрывается / зачем |
| --- | ---: | ---: | --- |
| G0 baseline | 1 | 1 | Существующий synchronous D2D + device sync, implicit next-frame ownership; контроль |
| G1 | 1 | 1 | Explicit grant/release, независимый control; тот же GPU путь |
| G2 | 1 | 2 | Один HIP destination занят compute, второй принимает новый кадр; export release сразу после доказанного D2D completion |
| G3 | 1 | 3 | Дополнительный локальный slot для jitter/preparation; проверить полезность и возраст наблюдения |
| G4 | 2 (затем 3 только при необходимости) | 2–3 | Producer может подготовить следующий export, пока предыдущий читает HIP; требует multiple committed resources/imports и slot-specific ownership |
| G5 | несколько | несколько | Несколько D3D command submissions / allocator+descriptor+intermediate contexts, cross-API GPU-side synchronization | 

G5 отдельное направление, не реализация M−1.5 по умолчанию. G4 тоже не обязательное условие. Рекомендация G1 как baseline реализации, G2 как первый эксперимент overlap, G3/G4 только если доказан bottleneck G2. Начальный export depth=1 уже даёт перекрытие D3D preprocessing с работой consumer над собственной копией. Для реального overlap нужна проверка HIP streams/events и драйвера; device-wide synchronize может сериализовать compute. Даже при нескольких очередях shared GPU не гарантирует физическую одновременность.

### 12.3. Export descriptor, lease и состояние слота

ExportPool создаётся на bootstrap RunId, фиксированные geometry, format, payload_bytes, actual_allocation_bytes, physical adapter identity, handle type. Descriptor содержит resource_id/slot_id, producer PID/handle, pool identity, frame bytes и allocation size; handle только для DuplicateHandle/import, не dereference raw pointer в другом процессе. Проверить совпадение физического адаптера, а не только ordinal 0: на Windows использовать доказуемый DXGI/HIP identity match или fail closed; конкретный SDK API проверить. Импорт всех согласованных slots один раз на run; изменение depth через согласованное закрытие/imported pool recreation с новым RunId, не динамическая замена ресурсов под существующим lease.

FrameLeaseKey = RunId + slot_id + slot_generation + ObservationId; provenance Scope хранится дополнительно. slot_generation увеличивается при каждом резервировании slot под новую запись, не при release; overflow запрещён. Lease key никогда не повторяется в RunId. Fence value — отдельный counter, не slot_generation. Producer QPC и consumer completion QPC имеют свой смысл, не GPU timeline ticks.

```mermaid
stateDiagram-v2
    [*] --> Free
    Free --> Writing: reserve + new generation
    Writing --> Ready: verified producer completion
    Ready --> Granted: grant committed before send
    Granted --> Free: matching completed release
    Ready --> Free: discard before grant
    Writing --> Free: cancelled + proven GPU completion
    Writing --> Retired: completion unknown / device fault
    Ready --> Retired: resource fault
    Granted --> Retired: disconnect / release deadline
    Retired --> Free: late valid release + healthy pool
    Retired --> [*]: verified teardown
```

Retired означает quarantine, не обычное drop/free. Для initial implementation recovery Retired → Free допускается только при доказанном completion, здоровом ресурсе, текущем RunId, согласованном drain и explicit coordinator authorization; при device loss/unknown write outcome только verified teardown. Retired capacity остаётся занятой, новый pool не создаётся для обхода лимита.

Free: доказано отсутствие producer/consumer GPU access от предыдущего использования. Writing: reserve before submit, fence/pending record before ExecuteCommandLists; failure after submit is unknown, не возвращать Free по HRESULT alone. Ready: normal producer fence completed, device healthy, все необходимые resource transitions/visibility выполнены, metadata immutable. Ready не означает lease granted. Granted: право уже committed к конкретному запросу и Scope, даже если JSON ещё не ушёл в сокет. Consumer не читает до полного validated grant. Release завершает право, не обязательно уничтожает import.

Grant linearization: Capture owner резервирует slot и готовит immutable metadata, перед передачей ответа в Observation writer выполняет advance(now) и проверяет current scope/phase/cancellation под PermissionRecord lock (§10.3). Commit Ready→Granted и invalidation упорядочены, без GPU/IPC wait под lock. При invalidation до commit — discard после producer completion; если grant committed раньше, результат может прийти позже с прежним Scope; consumer не использует его для нового action, но обязан release (NoRead если доступ не начинался). Никогда не retag. С момента grant commit producer считает slot leased даже до начала отправки. При неизвестной доставке — Retired до доказательства, а не автоматический Free.

Cancel acquire: если ещё не reserve — cancelled; если Writing — дождаться completion/discard; если Ready but ungranted — discard; если grant committed — TooLate/GrantCommitted, consumer обязан обработать grant и release. При потерянной связи outcome unknown -> retire. Cancellation запроса или Drop future не release GPU.

### 12.4. Доказательство завершения чтения

Phase G1: reuse existing hipMemcpy + hipDeviceSynchronize, оба success; consumer библиотека выдаёт receipt только после подтверждённого завершения всех операций, которые могли читать export. NoRead разрешён только если никакой GPU access к grant не был поставлен в очередь и запрещены будущие обращения. Release request идёт по Control TCP и содержит полный FrameLeaseKey, completion kind (NoRead / CopyCompleted / AllReadsCompleted), optional local completion observation QPC. В G1 нормальный метод CopyCompleted; AllReadsCompleted зарезервирован для возможного future direct-read experiment. Producer проверяет matching key/state и принимает receipt атомарно в slot owner. ACK означает receipt accepted; consumer не повторяет чтение после отправки release. Duplicate exact receipt идемпотентен в bounded bookkeeping либо AlreadyReleased/Unknown; не освобождает новый generation. Request lost -> query/retry exact release в рамках валидной сессии, не выдавать новый grant на предполагаемо свободный slot.

Receipt — доверенный контракт между нашими локальными компонентами, не криптографическое доказательство GPU и не доступ к event чужого процесса. Consumer SDK должен владеть imported pointer приватно и не выдавать его произвольному policy. При нарушении consumer контракта невозможно доказать safety только TCP сообщением. Не принимать user-provided arbitrary timestamp как proof. Direct inference из imported resource, zero-copy external memory aliasing, external semaphore IPC — отдельные эксперименты, не часть начального API. D2D copy остаётся.

Phase G2/G3: explicit non-default copy stream, preallocated HIP destination slots, hipMemcpyAsync(D2D), event record в том же stream после copy; completion via hipEventQuery (NotReady != success) или stream/event-specific synchronization. Только success после записанного event разрешает export release. Не query unrecorded event (может быть success), не recycle/re-record event до завершения всех использующих его зависимостей; привязать event generation к copy ticket. Destination slot ready для compute через проверенный event/stream dependency; reuse только после завершения всех downstream readers/writers (event после последней работы, join всех участвующих streams). При failure copy enqueue/event record/query или driver loss -> resource fault, unknown access retired, no release until proven. Не считать hipMemcpyAsync return завершением. Проверить memory visibility и совместимость именно D3D12 external memory → HIP D2D в установленном HIP SDK 7.14.1/RX 7700 XT/Windows. API documentation alone insufficient.

Consumer может выполнять работу над HIP destination N пока export N+1 производится; он должен освободить export N сразу после copy completion, не ждать inference. До начала acquire резервировать локальный destination credit, чтобы не держать экспортированный слот из-за отсутствия места для копии. При no free HIP destination — не запрашивать кадр либо bounded discard безопасно готового unclaimed local frame, never overwrite compute-in-use. Consumer completion worker отделён от control I/O, не выполнять blocking HIP synchronization в Tokio executor.

### 12.5. Freshness, backpressure и health

Начальная observation demand-driven: не более одного acquire in-flight, depth ограничивает outstanding grants. После release можно запросить следующий frame, даже когда compute над локальной копией продолжается. Не вводить бесконечный producer queue. Source выбирает eligible native publication с sequence больше last delivered/watermark, ready_qpc по согласованному freshness barrier; reject old Scope, metadata mismatch, duplicate. Latest eligible не означает, что GPU увидел действие или конкретный SNAP. При занятых slots ответ Busy/ожидание в рамках deadline, не overwrite. При отсутствии eligible frame — explicit timeout/unavailable, не повторять старый кадр как новый.

В G2/G3 latest-wins только для готовых локальных кадров, ещё не переданных ordered consumer; фиксировать dropped/replaced/gap counters. ObservationId относится к уникальной выдаче; source sequence gaps и local selection gaps различаются. Для temporal/experience history отдельный будущий bounded storage, не общий GPU pool. Срок актуальности от native publication, не от выдачи JSON; slow consumer может получить старый grant, но должен проверить age/Scope перед использованием. Нельзя обещать минимальный возраст без измерений.

Capture health: fault/worker exit/device loss сначала latch gate для matching revision (§10.3), затем notification; acquire/producer work deadline регистрируется в PermissionRecord ДО запуска работы и проверяется Action worker даже при stalled runtime. Expiry -> Faulted/Closing, revoke further grants, notify action neutral. Deadline cleared only after valid completion/cancellation evidence and advance(now), not by delayed successful result. Не объявлять намеренное отсутствие запросов GPU fault; но для Running visual action нельзя бесконечно renew на старом observation. Source-observation freshness policy и отдельный consumer liveness budget уточнить в R8/R10. Diagnostic generator exception только explicit opt-in. Frame release deadline — deadline обнаружения отказа, не deadline принудительного освобождения.

### 12.6. D3D12 fences и расширение export pool

G1–G4 сохраняют последовательный producer submission, один intermediate/allocator/list и необходимые existing barriers. Для G4 каждый output — отдельный committed resource с shared handle, slot-specific metadata и import; descriptor binding/output UAV/copy state должен соответствовать выбранному slot. Даже если другой slot Free, нельзя Reset allocator, overwrite descriptors или intermediate до завершения работ, которые их используют. Начальная multiple-export реализация не требует multiple in-flight D3D command lists; она перекрывает последовательный preprocess с чтением разных output slots в HIP. D3D12 producer completion fence подтверждает только queue work до значения, не consumer reading.

Если нужен G5, выделить per-submission context (allocator, descriptors, intermediate/resource lifetimes, fence ownership), доказать dependencies и отсутствие wait cycle. Не считать два output buffer эквивалентом двух independent producer contexts. D3D11 keyed mutex/source-copy contract остаётся до отдельного сравнения. External D3D12 fence/HIP semaphore потенциально может убрать CPU round-trip для синхронизации, но support, flags, handle ownership и visibility на Windows не проверены; не добавлять в initial path. Fence counters checked monotonic, UINT64_MAX reserved as device removal; существующий wrapping increment cross-copy fence оценить и исключить silent rollover при реализации.

GPU fault handling: distinguish timeout vs WAIT_FAILED vs device removed vs normal completion; после event wake повторно проверить fence value и device health; на Signal error after submission keep pending evidence. Не превращать INFINITE wait в timeout-and-free. Worker isolation позволяет supervisor остановить input, однако безопасный release может не закончиться. При device loss запрещены дальнейшие grants; no automatic recovery on same imported resources. Текущие Drop paths нужно проверить и заменить explicit cleanup там, где failure может привести к premature release либо indefinite blocking; обычный healthy path сохранить. Не вызывать принудительный device removal на пользовательской GPU для проверки.

### 12.6.1. Удержание GPU session при отказе исполнителя (R3)

Разделить право выполнять GPU-вызовы и lifetime ownership. Для начального G1 не добавлять второй GPU thread, не передавать raw pointer/COM/HIP объекты через unsafe Send. Предлагаемая схема:
- Внешняя функция долгоживущего Capture owner thread создаёт **GpuSessionOwner** (source/metadata/keyed texture, intermediate, queues/devices, preprocessor allocator/list/descriptors, all exports and handles, fence/event objects, slot ledger, producer submission ledger). До передачи первого descriptor launcher фиксирует RunId/pool и конкретные process incarnations в записи запуска. Рабочий capture_loop получает mutable borrow owner, а не ownership этих объектов. Ошибка/отмена loop возвращается в outer owner, который синхронно latch fault и переходит к drain/quarantine. Не создавать временный владелец export внутри cancellable future.
- Catch unwind вокруг заимствованного рабочего loop допустим для Rust panic, но не доказательство корректности GPU state и не ловит abort/driver crash. Перед unwind-sensitive GPU submit зафиксировать pending evidence в owner; panic -> prohibit further work, сохранить реальные handles/resources. Owner остаётся на исходном потоке и может принимать только release/import-close/cleanup, если это безопасно. Coordinator знает статус, но не владеет сырыми GPU объектами. При healthy cooperative cleanup явный close после proof; ordinary Drop не имеет права разрушать outstanding allocations или бесконечно ждать fence на async runtime. Механизм удержания (например explicit owner states с guarded destruction) проверить на моделях; не добавлять безусловный mem::forget/unsafe transfer как «решение». Для нереконструируемого состояния сохранять весь один owner pool quarantined до внешнего завершения, не выделять новые пулы.
- Если outer owner сам аварийно завершается и невозможно доказанно сохранить реальные ресурсы, это process-level failure, не recoverable worker error. Launcher вне receiver/consumer удерживает запись unresolved run ДО запуска/экспорта, снимает только после проверенного clean teardown. Не автоматический restart после panic/EOF/PID disappearance; неизвестный outcome блокирует повтор на этих ресурсах. Даже после process exit не утверждать GPU quiescence без проверенной Windows interop guarantee или согласованной внешней recovery procedure. Детали IPC import_closed и launcher ledger уточнить R10; постоянная служба не нужна. Не обещать абсолютную защиту при OS/driver failure.

**Producer submission ledger** фиксирует незавершённые зависимости с первого GPU enqueue, не только preprocess. Для G1 достаточно bounded record на source copy/interop stage и preprocess stage с resource references/queue/fence values/state:
1. До D3D11/D3D12 queue Signal/Wait/Copy/Execute пометить Pending, связать затрагиваемые source/intermediate/output/allocator/descriptor resources и expected fence. После успешного submit сохранять факт до verified completion; error/panic после submit -> UnknownPending, не rollback Free. Если Signal failed, нельзя считать незасигналенную работу завершённой.
2. При stale frame discard, startup frame без preprocess, отмене между copy и preprocess, или shutdown при пустом lease ledger всё равно доказать завершение последней copy dependency. Использовать existing shared-fence chain и проверенный completion point обеих очередей, при необходимости отдельный bounded drain marker на healthy queue без циклического wait. Точный fence path подтвердить на Windows по D-002; если доказательства нет — Pending/quarantine. Порядок следующей записи не равен доказательству окончания при teardown.
3. Completion проверять normal fence value (не UINT64_MAX), device health и зависимость нужного submission. Event wake/WAIT_OBJECT_0 без повторной проверки не completion. Device loss/Signal failure after submit -> no new grants/reuse; не «timeout-and-free». Checked monotonic fence values, без rollover.
4. Win32 metadata mutex WAIT_ABANDONED отличается от DXGI keyed AcquireSync. В текущих backbuffer_source.rs:667–674 и native/backbuffer32.c:519–530 abandoned metadata трактуется как acquired; для v3 освободить полученный mutex и инвалидировать источник, не считать metadata согласованной. Native ABI менять не требуется, но поведение отказа отдельно проверить/согласовать D-002. Keyed mutex WAIT_ABANDONED/WAIT_TIMEOUT не normal frame acquisition.
5. Для нормального teardown нужны одновременно: no pending/unknown producer access, all committed grants released after consumer completion, import_closed подтверждён, no queued future access. Отдельно закрывать handle/objects только после этих proof. Вызов Drop или освобождение CPU mutex не GPU proof.

Проверки R3 (детерминированные adapters и fault injection, не реальная порча GPU): ошибка после copy до signal; discard после Wait без preprocess; Execute до Signal; UINT64_MAX/event wake без expected fence; error/panic во время granted HIP read; outer owner failure и launcher unresolved record; abandoned metadata в обеих сторонах; shutdown при empty leases + pending copy; late release после worker fault; проверять порядок retain/release всех зависимостей, count ресурсов и no new grant/unsafe destruction/false Closed при Unknown. На Windows подтвердить штатные GPU pixel/D2D/cleanup пути и controlled stall; аварийное освобождение драйвера остаётся непроверенным.

### 12.7. Reset, terminal, shutdown и process failure

RESET (§11.5): закрыть gate/invalidate Scope раньше GPU wait. В начальной конфигурации drain всех старых export grants и in-flight producer writes; release старого Scope допустим по exact lease key. Consumer-owned local copies могут жить после reset только как старые данные с собственным lifetime; не использовать их для нового action/observation. Для начального consumer harness дождаться завершения локальных копий/compute перед reuse своего pool и явно очистить old-epoch pending results. READY barrier не означает visual proof. Не переимпортировать ресурсы на каждом episode reset.

Terminal/fault: stop new grants; allow old lease release. Не блокировать terminal detection на capture; late grant from prior commit помечается old scope, не принимать в новый эпизод. Terminal telemetry остаётся отдельно от GPU lifetime.

Shutdown ordering (§11.8): prevent new grants/reads -> verified producer completion ВСЕХ source/intermediate/preprocess dependencies (§12.6.1) + all consumer reads completed -> release leases -> free local HIP buffers/events/streams with their dependencies satisfied -> unmap imported HIP pointer via hipFree then hipDestroyExternalMemory -> explicit import_closed receipt with run/pool identity -> GpuSessionOwner close shared handles/resources. Owner переживает отказ рабочего loop; launcher unresolved run блокирует повторный запуск после process failure. Consumer import может быть закрыт независимо от unrelated compute только при доказанном отсутствии доступа; initial harness drains all. No network write/join under gate/SHM mutex. Lost receipt/EOF/process exit не доказывают safe reuse; quarantine bounded one failed pool/run, explicit external verified cleanup before restart. Need verify real Windows process/driver interop guarantees and handle ownership; do not infer them from Linux IPC docs. If no proof available, report unclean Pending, stop input, require user-controlled process-level recovery; no silent allocation of new pools.

### 12.8. Budget and experiment matrix

1280×720×4 = 7,372,800 B = 7.03125 MiB payload per packed frame. E+H=2 (G1) 14.06 MiB; 3 (G2) 21.09 MiB; 4 (G3 or G4 E2/H2) 28.125 MiB. Actual VRAM includes padded allocations, D3D textures/intermediate, driver, native resources, scratch and future ML; imported aliases not double-counted as independent payload. At 100 unique copied frames/s one full D2D copy is 703.125 MiB/s payload (not measured bandwidth). Fixed pool allocation at bootstrap; byte cap and checked size arithmetic; no per-frame GPU alloc/import. Depth and byte limits configured per env and global adapter budget future; don't allocate arbitrary ring just because 12GB available.

Experiments on Windows with identical geometry/scenarios/active semantics, compare existing STEP/G0, hybrid G1, G2 and only then G3/G4 if needed. Synthetic delays 0/5/10/20/40ms in consumer and separately synthetic GPU kernels (no ML implementation) plus controlled contention with game. 100/60/30 FPS and HLDS50, repeated profiles with actual swap rate; fixed action/telemetry cadence. Measure:
- native publication→grant→D2D complete, publication→local consumer start, end-to-end usable observation latency/age, unique useful fps, consumer and producer idle waits, slot occupancy, stale/drop counts, p50/p95/p99/max/N.
- action accepted→SHM publication/APPLIED, server receive/progress/terminal observation intervals, neutral timing and false faults during GPU stalls; GPU latency not allowed to starve control.
- allocation/resident/budget where available, CPU/GPU usage, GPU event timing separately from QPC, sync overhead; no unbounded log/RAM/VRAM growth.
- tagged synthetic frame data varying every generation, per-slot checksum verified against same-source reference; delayed consumer while producer requests another frame, deliberate stale/duplicate release and wrap-limit tests, no cross-slot contamination. CPU readback only diagnostic; production host_pixel_bytes=0.
- partial grant write/disconnect, cancel before/after grant, event not recorded/NotReady/failure, fake device removed UINT64_MAX, producer Signal failure after submission, delayed/absent release/import_closed, reset/terminal while copy pending, consumer crash, shutdown during GPU work. Use deterministic fake state-machine/fence adapters and controlled harness, not actual GPU corruption. Verify no reuse/free under unknown access; device removal fault classification and stuck-worker independent gate close.

Acceptance for G1: zero ownership violations/corruption, no old-epoch retag, no host pixels, independent control with stalled capture, no resource count growth, no regressions in legacy/v2 pixel and SHM tests. Compare p95/p99 and useful throughput with baseline at equal semantics. For G2+ adopt extra depth/async copy only if repeatable improvement in useful throughput and/or age with controlled p99, no regressions in safety/deadlines or excessive GPU contention. Pre-register numerical thresholds after baseline variance is known, do not claim theoretical sum/max as real measured speedup. If G2 enough, no G4; if stream-specific copy fails or global sync necessary on target driver, keep G1 and record limitation. No requirement to force overlap if hardware prevents it.

### 12.9. References and status

- Microsoft: [GetCompletedValue](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12fence-getcompletedvalue) (UINT64_MAX on device removal), [GetDeviceRemovedReason](https://learn.microsoft.com/en-us/windows/win32/api/d3d12/nf-d3d12-id3d12device-getdeviceremovedreason), [CommandAllocator::Reset](https://learn.microsoft.com/windows/win32/api/d3d12/nf-d3d12-id3d12commandallocator-reset), [multi-engine synchronization](https://learn.microsoft.com/en-us/windows/win32/direct3d12/user-mode-heap-synchronization).
- AMD: [HIP 7.14 runtime header](https://rocm.docs.amd.com/projects/HIP/en/docs-7.14.0/doxygen/html/hip__runtime__api_8h.html), [asynchronous execution](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html). API semantics verified in documentation; Windows installed SDK/driver external-resource behavior and actual overlap not tested here.

Проект GPU ownership prepared. Предложены G1 baseline + progressive G2/G3/G4 tests, explicit lease grant/release/retirement and consumer-local completion, no mandatory multi-export pipeline. Не утверждены exact wire schema, окончательные budgets, physical adapter matching mechanism, stream/event support, process teardown guarantee, chosen depths and performance thresholds. Следующий шаг M−1.5.3 — критическое сквозное ревью §1–12, устранение противоречий, финальные интерфейсы и план реализации/приёмки. Новых измерений, сборок и Luna review нет; production код не менялся.

## 13. Статус доработки независимого ревью

R1–R4: проектные ответы внесены непосредственно в связанные разделы. R1 — §10.3 (recognition/advance/commit), R2 — §10.3.1 (reader progress), R3 — §12.6.1 (GpuSessionOwner, producer dependencies, external unresolved run), R4 — §10.3 и §11.6.1 (atomic acceptance, sticky neutral obligation). Никакое замечание не считается окончательно закрытым до повторного ревью. R5–R10 — следующая итерация, R11–R14 — после неё; в частности, прежние оценки payload в §12.8 и ENVIRONMENT-CONTRACT ошибочны по R11 и не являются бюджетом реализации до исправления. Не переносить проектные примеры в production без окончательного согласования. Новые Windows измерения и независимое Luna-ревью отсутствуют. Исходный код не изменён.
