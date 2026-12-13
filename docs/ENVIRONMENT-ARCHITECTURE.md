# Архитектура асинхронной среды V2

Статус: проект M−1.5.3, итерация 2 — модель конкурентности и IPC. Начат 03.12.2026, дополнен 13.12.2026.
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

Состав Scope = EnvId + RunId + Epoch. Любой асинхронный результат с привязкой к эпизоду несёт исходный Scope, захваченный при постановке работы, а не текущий при завершении. ServerEpisodeKey является отдельным подтверждённым соответствием локальной области, допускается отсутствие при reset/error. Старый результат не активирует новый epoch. При начале RESET новый epoch выделяется ДО любых ожиданий/сетевых вызовов; при повторном отказе снова закрыть область. START в том же READY epoch, не создаёт новый эпизод. При STOP/expiry локальный gate закрывается; точная семантика повторного разрешения будет определена lifecycle-проектом, не возобновлять по heartbeat старого намерения.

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
| Action Controller | Валидация ActionRequest, ActionId/intent, expiry/heartbeat, единственный SHM writer, публикации/ACK | Не ждёт кадр; не делает сетевой START по ненулевой маске |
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

Стрелки означают контрактные взаимодействия, не синхронные вызовы под lock. Lifecycle не ждёт GPU для закрытия gate; для разрешения нового epoch может потребоваться barrier/release. Отмена/инвалидация имеют приоритет над очередным intent. Публикация nonzero и проверка разрешения должны иметь определённую точку линеаризации, не check-then-act с незащищённым промежутком. Если операция уже committed до инвалидации, она может быть исполнена позже; это in-flight transport факт, не обещание мгновенного stop. Точный способ согласования gate, SHM mutex и deadline в следующей итерации. Не держать общую блокировку в ожидании I/O/GPU.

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
| stop / shutdown | Немедленное закрытие gate по локальному контракту, нейтраль и отдельный результат подтверждения; teardown только после безопасного release. |

Нельзя считать независимость backend достаточной, если потребитель заблокирован одной командой FRAME на единственном синхронном RPC. Физический consumer IPC с независимой отправкой control и ожиданием observation, cancellation/request ids, bounded framing и shutdown — следующая итерация. Существующий STEP/FRAME/STATE сохраняется как контроль/адаптер, не объявлять STEP строгой симуляцией. Без смены server wire contract: RESET/START/SAMPLE/STOP/QUIT по-прежнему последовательно.

## 7. Правила обмена и ограничение памяти

| Данные | Начальная ёмкость / перегрузка |
| --- | --- |
| Desired intent | Один latest pending slot; замещение только ещё не обработанного состояния, явный disposition |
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
- Server Bridge task: единственный владелец connection к HLDS, сохраняет состояние handshake/parser/offset и immutable SNAP cache; отправляет validated results coordinator с исходным Scope и RPC id. Переиспользовать существующую проверку SNAP и фаз, не писать второй набор серверных правил. Конкурентный запрос к Pawn запрещён. Ни одного второго server TCP connection.
- Action worker: создаёт ShmControl внутри собственного потока, владеет pending intent/transport seq/heartbeat/ACK. Просыпается по изменению intent/gate или ближайшему monotonic deadline; не spin. Не требует готовности кадра, не обращается к TCP. Нейтраль и expiry проверяет раньше ordinary intent/ACK collection; ACK считывать небольшими ограниченными порциями; JSON/file IO вне критического пути, bounded diagnostic sink. Нынешние commands/acks Vec без границ требуют устранения для live режима. Не переносить raw mapped pointer через unsafe Send/Sync.
- Capture worker: создаёт/владеет D3D devices, queue, source, preprocessor и export slot state внутри потока. Начально demand-driven (один запрос кадра), не произвольный free-running ring. GPU waits могут зависнуть, но не держат управление/телеметрию. Готовые metadata передаются только после producer fence; никаких CPU pixels. Проверка актуальности Scope при выборе, после preprocessing и перед выдачей. Старый кадр не маркировать новым Epoch. HIP allocation/streams принадлежат consumer process.
- Gate: один авторитетный объект локального разрешения, а не дублированные booleans. Lifecycle обновляет его, Action worker проверяет при commit. Capture читает краткую immutable view для отброса устаревших работ, но не владеет правом управления. Sticky fault/terminal evidence в lifecycle; lease release и диагностический stop результат не теряются при latest coalescing.
- Workers возвращают сообщения/изменения через bounded channels/slots, не вызывают напрямую друг друга. Completion/control operations получают собственные места, не вытесняются потоком кадров. Task panic/worker exit/connection EOF сигнализируется coordinator, закрывает gate и запрещает новые работы. Если сам runtime перестал планироваться, Action worker всё равно проверяет истечение server/consumer разрешения; native lease — последний резерв. Не объявлять гарантии при полном OS/driver/client stall.

### 10.3. Линеаризация разрешения и SHM

В текущем коде ShmControl::publish_now (shm_control.rs:240–263) сам ждёт named mutex до 100 мс, затем записывает generation/seq/publish_qpc/mask. Проверки gate до вызова недостаточно: RESET или Terminal может закрыть разрешение во время ожидания. Требуется небольшой внутренний guarded commit, без изменения SHM ABI.

Предлагаемая схема:
1. Action worker выбирает candidate intent с Scope/id/expiry. Ожидает SHM mutex с ограниченным remaining budget, БЕЗ gate lock. При отказе прекращает nonzero renew, сообщает fault; не ждать GPU/TCP.
2. После получения SHM mutex и валидации заголовка берёт короткий локальный gate lock. Проверяет разрешённый Scope, identity актуального intent, server freshness/progress, intent expiry и отмену. В том же критическом участке непосредственно перед commit снимает QPC, повторно проверяет deadlines и записывает поля SHM. Не допускается check-then-act с unlock перед записью. Seq, commit timestamp и mask образуют публикацию под SHM mutex. Если новое намерение ещё только ожидает обработки, публикация прежнего фиксируется как in-flight; exact ordering граница — принятый intent/gate state в общем permission record.
3. Отпускает gate и SHM mutex, сообщает результат, обновляет диагностические counters вне обоих locks. При отказе gate не публикует nonzero; при необходимости отдельная neutral publication с прежним/актуальным Scope для safety.
4. Lifecycle закрывает gate и инвалидирует разрешённый intent в том же коротком gate lock, затем будит Action worker. Не ждёт SHM mutex, capture, server response, ACK или output socket под gate. Gate closure и commit имеют однозначный порядок. Если commit был первым, клиент может обработать уже поставленную команду позже; не обещать моментальное физическое отпускание.

Lock ordering: только Action worker может удерживать SHM mutex и затем gate; обратный порядок запрещён, никто не ждёт внешний ресурс с удержанным gate. Не вызывать QPC fallible path/alloc/logger/await с долгим ожиданием в критическом участке; QPC read и bounded memory update допускаются. Срок проверяется в точке commit decision, OS scheduling может задержать фактическое исполнение даже внутри короткой секции: измерять и не выдавать hard realtime. Если named mutex заблокирован, gate всё равно закрывается; нейтраль не гарантирована до освобождения/истечения native lease. После closure поздно полученный mutex обязан увидеть закрытый gate. Neutral обходить throttle при переходе из ненулевого состояния; не продлевать старую ненулевую маску через heartbeat. ACK wait для RESET/stop не должен блокировать отслеживание fault/deadlines: опрашивать в action worker state machine. STOP/rearm и точные состояния — итерация 3.

### 10.4. Каналы и bounded семантика

| Канал / состояние | Предлагаемый предел | Политика |
| --- | --- | --- |
| Action intent | 1 pending latest + 1 current | Acceptance с ActionId; replacement предыдущего ещё не committed; disposition/unknown в bounded history |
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
- poll period P, absolute SAMPLE timeout R, freshness F (от validated receive), progress W (от первого наблюдения новой snapshot version), intent TTL I. Gate expiry = min(last_success_receive + F, last_progress_receive + W, current_intent_expiry). START seeded valid SNAP, deadlines initialized only after successful explicit START; repeated SNAP refreshes receipt, never progress. Ошибка/terminal немедленно закрывает gate до любых response writes. Новый intent не продлевает server freshness, успешный SAMPLE не продлевает intent. Для READY/RESET/START отдельные bounded transition deadlines при закрытом gate.
- Не выдавать F как возраст серверного snapshot: транспорт и server generation time различаются. W — local no-observed-progress interval, не точное время остановки сервера. Если последний Running ещё валиден, terminal мог уже произойти на сервере; замерять интервалы между наблюдениями и отдельно QPC neutral.
- Начальные experimental profiles (не принятие SLA): P=25 ms, R=75 ms, F=120 ms, W=150 ms, I<=150 ms; сравнение P=50/R=100/F=150/W=150/I<=100 ms. Проверить реальные RTT и progress distribution на HLDS 50, 30 FPS, GPU contention; при длинном RPC F/W могут закрыть gate раньше R и это корректно. SHM heartbeat не чаще 30 ms для той же mask, native lease 180 ms неизменна. Проверить меньший per-attempt SHM lock budget (например 5/10 ms против текущих 100), без агрессивного spin; подобрать по contention, false stop, publish/ACK. Transition ACK deadline отдельно, не продлевать nonzero в ожидании. Startup handshake и shutdown limits будут уточнены в lifecycle-проекте.
- Action worker ждёт до ближайшего intent/gate deadline даже если runtime не послал wake; при запоздалом пробуждении проверяет срок перед commit. Нельзя продлевать intent только по живому TCP, heartbeat или старому source observation. Consumer refresh обязано явно поступать и быть валидным. При истечении intent neutral/closed permission; новый action не должен автоматически отменять sticky fault/terminal, rearm semantics — отдельное проектирование.
- Отсутствие hard realtime: publish neutral, marker APPLIED, neutral usercmd и визуальное прекращение движения — отдельные наблюдения. При stalled named mutex/driver/engine последний резерв lease, и он требует работающего клиента. Сумма P+R+lease не является доказанным worst-case. Проверять scheduling p99/max и fail-closed property, а не подгонять средние.

### 10.7. Проверки проекта до production и влияние на будущее

Минимальные model/unit tests для race gate/commit: pause до получения SHM lock -> Terminal/RESET -> resume -> nonzero запрещён; publish committed before closure -> корректный in-flight evidence; expiry while waiting; same-mask heartbeat after expiry; stale Scope при повторе ID. Отдельно test server fragmented reply/deadline/cancel, partial consumer write, out-of-order correlation, duplicate/malformed/overflow, stalled observation socket с живым control и STOP, control disconnect while lease outstanding, late old-epoch release и duplicate generation, runtime pause/worker exit, progress stalled with repeated SNAP, action flood/telemetry fairness. Искусственное зависание capture или consumer не должно задерживать локальную остановку; при блокированном SHM нельзя подделывать neutral APPLIED. Не портить GPU/driver ради теста.

На Windows сравнить текущий STEP, std supervisor/control prototype и hybrid Tokio+workers при одинаковом объёме работы, фактическом FPS/server rate и active semantics. Capture publication→HIP, action accepted→publish→ACK, useful frame/action rate, p50/p95/p99/max, observation age, RPC/terminal intervals, CPU/RAM/VRAM, queue maxima, missed deadlines/false abort; synthetic delay 0/5/10/20/40 ms и controlled GPU load, 100/60/30 FPS и HLDS50. Изолированно проверить overhead IPC/worker wake, не смешивать с новой GPU buffering optimization. Если hybrid не оправдывает dependency/complexity или safety suffers, std dedicated workers остаётся допустимой физической реализацией тех же контрактов. Не реализовывать оба полноценными production paths. Сначала небольшой comparative harness; existing Windows tests сохранить. Только затем выбирать runtime и фиксировать Cargo.lock.

Будущее: shared Tokio runtime может координировать несколько env, но каждый имеет собственные gate/Scope, server owner, action/observation resources. Fair scheduling и bounded per-env credits; не держать GPU/ML tasks на I/O runtime. Для одного env можно менять slot depth независимо от IPC; отдельный consumer-owned HIP pool и stream/event completion требуют проверки в итерации GPU. Не реализовывать inference/learner, events framework, multi-env orchestrator сейчас. Требования к последовательному адаптеру: он поверх того же independent API, не отдельная domain state machine.

### 10.8. Статус

Итерация 2 подготовлена: предложены hybrid runtime, 2 consumer TCP roles, bounded channels и gate linearization. Окончательные схемы lifecycle/rearm/epoch, GPU grant/release/retirement, wire schema и сроки остаются открыты до следующих итераций и принятия полного проекта. Архитектурный выбор runtime/IPC не считается согласованным D-014; критерии сравнения обязательны. Новых игровых замеров/сборок и независимого Luna-ревью нет, исходный код не изменён. Следующая итерация — конечный автомат и порядок переходов (M−1.5.3, итерация 3).
