# Архитектура асинхронной среды V2

Статус: проект M−1.5.3, итерация 1 — модель данных и границы компонентов. 03.12.2026.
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
