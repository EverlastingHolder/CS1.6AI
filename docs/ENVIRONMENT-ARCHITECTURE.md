# Архитектура асинхронной среды V2

Статус: логический контракт G1 принят 14.12.2026 (D-015), M−1.5.3 закрыт, открыт ограниченный экспериментальный стенд M−1.5.4a. Основание: итерация 5d `72d4010` и [целевое ревью Astra](ENVIRONMENT-ARCHITECTURE-REVIEW-3.md) `582bea3` — Q1–Q7 сняты на проектном уровне. Сохраняются [R1–R14](ENVIRONMENT-ARCHITECTURE-REVIEW.md) и [Q1–Q7](ENVIRONMENT-ARCHITECTURE-REVIEW-2.md) как история ревью. Нормативная сводка §13, границы согласования §13.1. Физические параметры и M−1.5.4b не утверждены, реализация не принята.
D-014 утверждает направление E (модульная bounded async среда с регулируемой глубиной pipeline), D-015 — логический G1 и ограниченный экспериментальный стенд; ни одно решение не утверждает конкретную физическую топологию или production-интеграцию. Исследования и альтернативы: [ENVIRONMENT-CONTRACT.md](ENVIRONMENT-CONTRACT.md). Сохраняются [D-007–D-015](DECISIONS.md), [серверный контракт v2](ENVIRONMENT-TELEMETRY.md) и [действующий GPU-транспорт](CAPTURE.md). База исследований c5e8492606353f0be654a68662f371ecf91b8b86. Ниже согласованные логические контракты G1 и физические кандидаты; Rust-псевдотипы иллюстративны, не код и не wire ABI. Исторические разделы итераций не отменяют актуальный статус D-015.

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
| RequestId | Монотонная корреляция внутри consumer role/RunId. Не ActionId, не номер игрового кадра; повтор старого id не выполняет действие. |

Дополнительные идентичности: AttemptKey = (EnvId, RunId, ServerEpisodeKey), OperationId = (RunId, монотонный transition counter), DecisionId = монотонный номер решения, назначаемый единственным logical producer **до** начала вычисления. DecisionId не равен ingress ActionId. В начальном профиле один producer, один Scope; high watermark решения сохраняется после expiry/replacement, сбрасывается только при новой авторизованной области. Для будущей параллельной/recurrent модели отдельно определить порядок обновления состояния; поздний результат не должен переписывать hidden state. Один RunId генерируется OS RNG как уникальный 128-bit token, не PID и не server token; глобальный ключ также включает EnvId там, где он передаётся между владельцами. Не переиспользовать token после restart.

Состав Scope = EnvId + RunId + Epoch. Scope — область авторизации работы, не идентичность серверной попытки. Асинхронный результат несёт исходный work Scope, RPC/transition id и, если известна, AttemptKey (EnvId/RunId/ServerEpisodeKey). Запись попытки хранит исходный episode Scope независимо от последующих локальных Epoch; результат может дополнить только свою попытку, не открыть новое право (§11.2). При принятии RESET новый epoch выделяется ДО ожиданий; START в том же READY epoch. STOP/hard expiry закрывает текущую ревизию, не возобновлять по heartbeat. Мягкое intent expiry снимает только право конкретного намерения и создаёт neutral obligation (§11.6.1), без нового Epoch.

FrameLeaseKey сохраняет исходный Scope как provenance, но право освобождения не зависит от того, является ли этот epoch текущим. Старый release должен освободить именно соответствующий старый slot/generation после фактического завершения доступа, а не отклоняться только из-за reset. Старый release не может освободить уже переиспользованный slot. При переполнении любого монотонного счётчика — управляемая инвалидация/новая сессия; не допускать rollover с повторным ключом. Типы не использовать взаимозаменяемо даже если представлены одинаковым числом. Точное кодирование токенов, размеры полей и wire format — следующий инкремент.

## 3. Время и происхождение

- HostQpc: счётчик Windows и frequency в области одного запуска ОС; монотонные интервалы на текущем локальном стенде. Сохранять clock-domain identity; не сравнивать между хостами/перезапусками без синхронизации.
- ServerGameTime: существующий get_gametime в домене server session, не QPC. ElapsedMs — время упражнения, не host wall time.
- Deadlines: монотонные локальные абсолютные сроки (Instant/QPC с согласованным преобразованием). UTC только для логов. Не считать timeout каждого read абсолютным deadline всей операции.
- Публикация SHM, начало опроса READ, исполнение маркера APPLIED, observation in CL_CreateMove, наблюдаемая визуальная реакция — разные события. E1 даёт точное наблюдение marker key на обеих границах callback, но не server acceptance.
- ready_qpc — публикация native backbuffer, не начало render. grant_committed_at — фиксация выдачи, не отправка/получение JSON. Отдельно sender write completed, consumer receive, D2D completion и use start/end (если наблюдались, с owner и clock domain); release receipt observed_at — верхняя граница завершения чтения, не GPU timestamp. Не заполнять неизвестное время delivery по моменту commit.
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
    decision_id: DecisionId,
    source_observation: Option<ObservationId>,
    desired: InputMask,
    valid_for: Duration, // ограничено конфигурацией
}
struct ActionIntent {
    scope: Scope,
    id: ActionId,
    decision_id: DecisionId,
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
    grant_committed_at: HostQpc, // не доставка по сети
    geometry: FrameGeometry, // 1280x720 BGRA8 currently
    gap: FrameGap,
}
struct FrameLease {
    key: FrameLeaseKey,
    meta: ObservationMeta,
    // opaque resource reference, never raw mutable pointer in metadata
}
struct TelemetryObservation {
    attempt: AttemptKey,
    episode_scope: Scope,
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

ActionRequest accepted_at/expires_at назначает runtime. Visual profile требует DecisionId и source_observation, ранее CopyCompleted и подтверждённый producer release receipt, в текущем Running Scope; приём и commit проверяют age/expiry (§12.5.1). NoRead не даёт права на visual action. Diagnostic generator может не указывать observation только при explicit capability, не выдаёт свои записи за visual-policy experience. Нельзя продлевать право повтором RequestId/DecisionId или новым id на старом кадре за исходную границу возраста. High watermark решения не сбрасывается при expiry.

SHM InputMask — десять level-triggered бит ABI, но accepted mask ограничена RunCapabilities конкретного упражнения (§11.4.1). Неподдерживаемая маска отклоняется целиком до acceptance. Acceptance не publication/application. Различать Rejected(reason), ReplacedBeforePublish, Published(key), ObservedRead, ObservedAppliedMarker, Unresolved. Отсутствие ACK не доказывает неприменение; known skipped только с evidence. Bounded bookkeeping, explicit gaps/expired/unknown. Heartbeat продлевает транспортную аренду только в пределах intent и разрешения, не сам intent. SafetyNeutral не action агента. Дискретные/одноразовые события будущей игры требуют отдельного контракта, не latest-mask.

ObservationMeta не включает SNAP, privileged geometry/angles или гарантированный applied action. FrameGap учитывает только известные потери: native sequence gaps, пропуски swap если измерены, пропущенная выдача/замещение. При недостатке данных причина unknown; не объявлять каждый swap новым доступным кадром. ObservationScope означает принадлежность локальной области доставки, не доказательство визуального соответствия серверному эпизоду. После reset не переименовывать захваченный ранее кадр новым epoch. Первый допустимый кадр требует freshness barrier, но даже это не доказывает обновление камеры; точная семантика visual readiness отдельно.

TelemetryObservation доступен environment diagnostics/будущему разрешённому сборщику опыта, не visual policy. SNAP payload повторной версии не меняется. При недоступности состояния — явный Unknown/Unavailable и закрытие разрешения по согласованному deadline; не выдавать последний Running как актуальный. Terminal/Aborted и invalidation — sticky lifecycle evidence до подтверждённого перехода/закрытия области. Не считать последний SAMPLE очередью всех игровых событий. Будущие дискретные reward/event факты потребуют отдельного bounded reliable канала и loss detection.

## 5. Компоненты и владельцы

| Компонент | Единственная ответственность / изменяемое состояние | Не делает |
| --- | --- | --- |
| Environment Runtime | Composition root, configuration, EnvId/RunId, подключение handles, порядок старта/teardown | Не принимает решение политики, не считает reward |
| Lifecycle Coordinator | Epoch, подтверждённая привязка episode, локальное разрешение ввода, sticky terminal/fault, сериализация переходов | Не владеет server scoring, GPU texture и TCP socket |
| Action Controller | Валидация ActionRequest до единственного acceptance координатором под PermissionRecord; Action worker — единственный SHM writer, expiry/neutral/heartbeat, reader health и ACK | Не ждёт кадр; не делает сетевой START по ненулевой маске |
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
| start(expected_scope) | Подтверждённые START SNAP и более новая Running версия SAMPLE в пределах срока; нет неявного START от действия. |
| submit_action(request) | Принятие/отказ намерения; не ждёт capture или плановый SAMPLE. |
| acquire_observation(scope, freshness) | Один lease готового наблюдения, либо stale/unavailable/busy/terminal/cancelled по определённой семантике. Не требует действия. |
| release_observation(lease, completion) | Освобождение конкретного права после GPU completion; stale epoch release допустим для своего slot. |
| read_lifecycle | Последняя неизменяемая локальная view, sticky переходы, source freshness; не RPC на каждый вызов. |
| read_telemetry | Последний валидный SNAP с received_at или unavailable; privileged interface. |
| stop(run), shutdown(run) | Run-scoped идемпотентный запрет независимо от Epoch, один Accepted(operation_id) после gate closure; результат через read_operation_status. Teardown после доказанных зависимостей (§10.5.1, §11.7). |

Нельзя считать независимость backend достаточной, если потребитель заблокирован одной командой FRAME на единственном синхронном RPC. Физический consumer IPC с независимой отправкой control и ожиданием observation, request ids, bounded framing и shutdown — проект §10.5; G1 local SDK cancellation без wire-cancel, окончательный выбор IPC по §13.1. Существующий STEP/FRAME/STATE сохраняется как контроль/адаптер, не объявлять STEP строгой симуляцией. Без смены server wire contract: RESET/START/SAMPLE/STOP/QUIT по-прежнему последовательно.

Операции read_operation_status(operation_id), import_ready/import_closed, role_liveness и release доступны служебному SDK в пределах capability/phase; они не вход политики. Grant/receipt credit и correlation определены §10.5.1. Lifecycle stop/shutdown адресуются всему RunId, reset/start/actions/acquire — ожидаемому Scope. Исторический SNAP адресуется AttemptKey, а не текущему Epoch.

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

### 7.1. Минимальный журнал фактов среды и граница policy (R12)

Не строить learner, replay buffer, reward function, database или универсальную event bus. Вместо этого сделать проверяемый **bounded fact journal** доступных фактов среды (metadata only), отдельный от opt-in подробных диагностических traces. Требуется в первом профиле доступность основных событий и обнаружение потери; не обещать полную реконструкцию физического движения или reward из latest SNAP.

| Источник (логический владелец, физический порядок записи ниже) | Минимальные факты |
| --- | --- |
| Coordinator / authorization | transition accepted/committed/cancelled, attempt opened/interrupted/terminal/aborted/unknown, gate revision and reason, deadline/expiry, action accepted/rejected/replaced (с DecisionId, ActionId, source observation), neutral obligation |
| Action owner | actual SHM publication с origin intent/heartbeat/safety id, READ/APPLIED/release flags и их keys/QPC, failed/unresolved/overflow, obligation outcome |
| Capture owner | frame candidate selection/discard/gap (агрегируемые счётчики), committed observation+lease identity, release receipt/NoRead/CopyCompleted, resource fault; не сохранять pixels |
| Server bridge | accepted SNAP key/version and payload (privileged), response/receive/recognition, known terminal without SNAP, invalidation/error/gap; повтор SNAP обозначается как повтор, не новый progress |
| Trusted consumer SDK (локальный owner) | frame receive, copy completion, actual observation use, decision dispatch/completion/abandon; future actor adds policy_version/input sequence, не обязанность M−1 inference |

Каждый record: schema version, EnvId/RunId, source id и монотонный SourceSeq в области этого источника/RunId, origin Scope и AttemptKey при наличии, QPC/domain, typed kind и bounded payload с относящимися identity. Не обещать global total order между независимыми источниками. Для authorization фактов Q6: coordinator выполняет atomic acceptance под gate (Action Controller валидирует request до него, Action worker только commit/health); все источники, вызывающие advance/commit, используют общий короткий gate lock для записи фиксированного факта авторизации или фиксации его потери. SourceSeq выделяется и позиция закрывается Published/Lost ДО выхода из gate; нет резервирования 41 и отложенного append после 42. Bounded copy без allocation/serialization/I/O; gate revision связывает action/lease/RPC source facts. Для остальных потоков один writer, фактическое завершение записи/потери определяет closed prefix. Bridge parse time не recognition; action accepted не published; APPLIED не usercmd. SNAP sequence gaps отличаются от потерь fact journal.

Реализация-кандидат: fixed preallocated ring per source. Authorization ring сериализован существующим gate lock, не SPSC с несколькими физическими писателями; остальные rings single owner. Для читателя authorization — короткая bounded copy одного record/малой фиксированной порции под gate, cursor/watermark согласованы; страницы, сериализация, file/network I/O вне lock, никакого дополнительного reader lock. Измерить hold/wait p95/p99/max и нагрузку; при избыточной цене уменьшить copy budget или вернуться к сравнению per-owner streams, не ослабляя полноту. При overflow/contended optional path writer немедленно закрывает позицию Lost, обновляет independent fixed loss metadata/counters, не ждёт reader. Closed watermark означает каждую позицию <= него опубликованной или явно потерянной; produced reservation не является closed watermark. Overwrite unread records фиксируется как loss, no silent replacement. Для чтения/ACK — bounded cursor, Gap/Incomplete при retained range loss, conservative interval если точная разбивка невозможна. Никаких отложенных записей в переиспользованную ячейку. Счётчики checked/no rollover; при source fault history unavailable/unknown tail. ACK cursor подтверждает сохранение/обработку metadata, не GPU/SHM ack. Lost collector не блокирует STOP/renew/RESET.

Начальные измерительные caps: до 2048 metadata records на источник, record max 1024 bytes (не JSON unbounded), read batch ≤64 records и ≤64 KiB, отдельно ограничить размер response по существующему IPC framing 4096 bytes (поэтому реальные IPC pages меньше, chunked queries, не один 64KiB message). Измерить actual allocation/record rate, observer lag, loss; выбрать минимальный cap и batch budget до реализации. Это bounded transient exchange, не долговременное хранилище; запись на диск лишь explicit test/collector вне critical path. Не считать объём полезных payload равным allocation. Если journal itself fault, явно объявить history unavailable; safety logic продолжает работать, но не заявлять пригодность интервала для обучения.

Attempt completion: один current attempt и один retained closed record. Trusted collector read_attempt_result(AttemptKey), ack_attempt_result(key, record_revision) после сохранения. Если late Terminal дополнил closed record, revision меняется; ACK прежней revision не подтверждает новую. При замещении непрочитанного/неподтверждённого closed record до следующего RESET сохранить независимо монотонный lost_attempt_count и диапазон/identity неполноты в bounded loss metadata; новый outcome не стирает факт потери. Не блокировать reset/stop ожиданием collector. Если journal gap, collector не может выдавать интервал за полный только потому, что latest state доступен. Historical Terminal и local interruption могут сосуществовать. При отсутствии финального SNAP/кадра не синтезировать terminal observation и не использовать следующий READY. Terminal/Aborted/Interrupted/Unknown — факты, mapping в terminated/truncated/reward/discount относится к M0–M2.

**Границы полноты (Q6).** ACK attempt result(key,revision) подтверждает только сохранённый результат, не завершение history всех владельцев. Trusted collector может объявить конкретный metadata interval complete только относительно согласованного набора источников и явно известных start/end cursor bounds (RunId/source/closed watermark), всех относящихся outstanding operations с известными outcomes (либо explicit unresolved → interval Incomplete) и отсутствия gaps в этих пределах. Terminal не автоматически end watermark: поздний READ/APPLIED/release и completion facts остаются возможными, сохраняют original scope/attempt. Не задерживать RESET/STOP ради их получения. Если попытка заменена или владельцы не дали конечную границу/исход, result может быть сохранён, но completeness=Incomplete/UnknownTail. Graceful source close публикует final closed watermark после завершения или явного unknown outcome всех owned pending facts; collector может прочитать до него или зафиксировать gap. Если процесс/owner исчез до подтверждённой границы, неизвестный хвост начинается после последней сохранённой подтверждённой позиции даже при отсутствии видимой дыры; external run resource report не заменяет history proof. Новый RunId отдельный поток, не закрывает старый хвост. Не обещать полную историю физического состояния или пригодность для конкретного learning algorithm.

Тест Q6: Action fixes expiry 41 then pauses immediately after gate unlock; coordinator accepts 42; reader sees 41 or explicit Lost, never unresolved hole from deferred append. Ring full, paused collector, partial pages/overwrite, late receipt after Terminal, ACK old attempt revision, source crash before final watermark, new RunId. Проверить no false Complete и отсутствие блокирующего journal I/O на safety path; измерить lock overhead.

**Capability split**: доверенный EnvironmentOwner/Collector API имеет lifecycle, raw privileged SNAP, full fact journal, diagnostics и import control. Policy-facing adapter — отдельный тип, только VisualObservation (локальная HIP copy/view с допустимым lifetime, observation identity/time/geometry/gaps), допустимая маска действий, собственная action/decision provenance и согласованные непривилегированные метаданные. Не отдавать policy общий Control client, raw import pointer/handle, произвольные RPC, full journal, telemetry, hidden angles/hitgroup/counters; privilege не обеспечивается одним переименованием поля. SDK владеет import/transport/lease, actor получает scoped local buffer. Trusted local code type boundary — не security sandbox для произвольного native кода; отдельный процесс/ACL нужен при других требованиях изоляции. Future learner may receive explicitly permitted privileged facts through separate collector, но policy input serialization/feature/history/batch builder должны проверять allowlist; изменение скрытого состояния при неизменных разрешённых данных не меняет policy input. Не выбирать сейчас, какие rewards допускают использование телеметрии.

Future actor держит собственную ordered history и ограниченный pool копий; решение может использовать несколько кадров, один кадр — несколько решений. Primary source deadline в G1 остаётся обязательным; история/DecisionId/policy_version связываются в будущем actor contract. Не приписывать delta counters локальному действию при неизвестной причинной связи: сервер считает предыдущую категорию, пропускает >100ms, wire не раскрывает все skipped/unclassified. Остаток не обязательно miss. Policy lag (version difference) отдельная величина от observation age.

Приёмка R12: two decisions/frame и several frames/decision, replacement before publish, multiple ACK flags on key, skipped SNAP versions vs lost journal records, переполнение при paused collector, два RESET без чтения результата, late Terminal after result ACK, stale ACK revision, restart source and counter limit, inference policy version change in flight (модель), отсутствие финального наблюдения, одинаковые visual inputs при изменённых hidden counters. Ноль незаметно полных интервалов с потерей и ноль privileged fields в policy adapter. Не включать ML и не обещать достаточность фактов для конкретного алгоритма.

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
5. Независимая критика, проверочные сценарии, критерии принятия и план инкрементов. Согласовать логические интерфейсы, инварианты, исходы отказов, конечные диапазоны кандидатов и процедуру выбора перед M−1.5.4; физическую конфигурацию и численные бюджеты выбрать после отдельно разрешённых сравнений (§13.1).

Открытые вопросы не являются разрешением Codex выбирать физическую архитектуру самостоятельно. M−1.5.3 принят D-015; M−1.5.4a ограничен §13.1. Новых игровых замеров и Luna-ревью при фиксации решения не выполнено.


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

**PermissionRecord** (короткий локальный mutex, bounded values): current Scope и revision; authorization для nonzero и frame grant (разные права); sticky hard inhibit с origin/reason; identity активной server attempt и ожидаемого RPC (RpcKey + absolute deadline, зарегистрирован до первого I/O); hard absolute deadlines; единственный принятый intent (ActionId/Scope/mask/expiry); neutral obligation id/state; permit snapshot для acquire deadline. Coordinator единственный разрешает новую ревизию, регистрирует transition/RPC и меняет local phase. Любой owner при достоверной ошибке своей текущей ревизии может только latch запрет/пометить причину, а не переоткрыть gate. Hard inhibit блокирует новые nonzero и grants; release, neutral, cleanup и чтение evidence разрешены. Мягкое истечение intent не блокирует кадры и не завершает Running.

**Одна точка признания evidence.** Bridge читает/разбирает bytes и проверяет wire/history вне lock. Без yield/отправки cache/очереди вызывает синхронный coordinator apply_server_evidence: под тем же gate lock проверяются run/session/episode/RPC identity и прежние deadlines; если достоверный Terminal/Aborted/invalid current response — записать evidence и latch запрет до возврата. Validated candidate до этой точки не опубликован как принятый ответ. Coordinator может оформить фазу и историческую запись позднее, но запрет уже действует. Устаревший результат не закрывает здоровую новую ревизию, сохраняется только как относящийся к своей попытке. Не обещать отсутствие публикаций после фактического серверного terminal до локального признания. Измерять byte receive, parse completion, gate recognition/closure и subsequent wake отдельно; не скрывать задержку ожидания lock.

**Единое правило advance(now)**: вызывается под gate lock перед ЛЮБЫМ обновлением сроков/health, acceptance intent, SHM commit, grant commit, разрешающим transition и при таймере. Сначала проверить все активные прежние hard deadlines (server receipt F, observed progress W, active RPC absolute deadline R_rpc, SHM poll/read/apply progress, consumer health, worker/acquire/transition и pending neutral obligation deadlines по текущей фазе), при now >= deadline — latch hard inhibit. Лишь затем рассматривать обновления: истёкший hard срок не оживает от запоздалого Running, нового ACK, healthy view или пропущенного таймера. Если ресурсный/transport fault и Terminal одновременно — оба факта сохраняются, локальное разрешение закрывается один раз на ревизию. Причина hard fault не исчезает из-за последующего Terminal. Повтор same revision closure идемпотентен; новая область только по разрешённому lifecycle переходу. Затем при истечении intent прекратить право на nonzero, зафиксировать факт и создать/объединить sticky neutral obligation по §11.6.1; при одновременно наступивших hard и soft сроках hard inhibit и выбранный hard barrier имеют приоритет. Не путать отсутствие intent с просрочкой hard deadlines. Для READY проверять applicable health/phase/freshness, не требовать Running или active intent для frame grant. Для Running без intent hard deadlines продолжают действовать.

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
{"v":3,"id":18,"op":"submit_action","scope":{"env":1,"run":"...","epoch":7},"mask":1,"decision_id":32,"source_observation":41,"ttl_ms":100}
{"v":3,"id":18,"result":"accepted","action_id":32}
{"v":3,"id":9,"op":"acquire_observation","scope":{"env":1,"run":"...","epoch":7},"freshness":{"after_observation":41}}
{"v":3,"id":9,"result":"ready","observation_id":42,"frame_sequence":83,"lease":{"slot":0,"generation":42}}
```

Примеры показывают correlation (псевдозапросы не полный schema, в ACTION также DecisionId). Control: prepare/reset/start/submit_action/read_lifecycle/read_telemetry (privileged)/release_observation/stop/shutdown/read_operation_status/import_ready/import_closed/role_liveness. Observation G1: acquire/role_liveness; отмена ожидания локальна в SDK, отдельного wire-cancel нет. Release через Control. С момента grant commit, даже до отправки bytes, слот потенциально leased; отмена future не освобождает. При неизвестной доставке Retired until proof. Полные identity, provenance, credits и lifecycle response semantics — §10.5.1.

На каждой роли reader/writer независимы, один writer сериализует строки. SDK transport reader переживает отмену вызывающей future и продолжает обработку grant/receipts. Ограничения credits/резервы §10.5.1. STOP priority после parse, не раньше уже поступивших TCP bytes. При malformed/overflow/write timeout сначала close gate, затем bounded cleanup; no unbounded Busy replies.

JSON schema строго проверять: известные ops, поля/диапазоны, Scope, максимальная длина/глубина, finite числовые значения; идентификаторы u64 в Rust без потери точности, при будущих JS clients decimal strings или ограниченный safe range (уточнить wire). Не echo неограниченный input. Absolute deadline на сборку строки с первого байта и на весь request/reply; сохранить cursor/буфер при незавершённом read/write либо закрыть connection. При disconnect все pending requests получают explicit unavailable локально; ответ мог быть потерян после commit, не повторять non-idempotent reset/start по таймауту. Запросить состояние только в действующей валидной сессии или создать новую. No auto-rearm/replay старого действия.

### 10.5.1. Межканальный порядок, credits, liveness и отчёт завершения (R10)

Новый consumer protocol v3 остаётся проектом, два TCP роли одного RunId; server v2 без изменений. Один authenticated consumer SDK владеет всеми import descriptors и двумя transport readers/writers. Domain operation acceptance и transmission/receipt различны. Role RequestId монотонный (no rollover/replay), correlation по role/run/id; дубликат не выполняет non-idempotent работу. Если ответ ещё доступен в bounded replay window, вернуть тот же outcome, иначе AlreadyProcessed/Unknown без replay. Partial frame/read/write либо resume exact cursor либо close. Не угадывать protocol version.

| Право/кредит (G1) | Когда выдаётся/возвращается |
| --- | --- |
| Ordinary control window (до 8, кандидат) | Reserve request/response before admission; release на полном response write, SDK возвращает свой credit после validated response. Не блокировать reader на writer. |
| Observation acquire (1) | До окончательного response; grant commit дополнительно расходует export credit. Local cancel future не возвращает acquire/lease credit, reader settles original response. |
| Export lease (E=1 initially) | Reserve before grant commit; только slot owner принимает matching completion receipt и возвращает credit. SDK ждёт validated release ACK перед новым acquire; out-of-order acquire → Busy без overwrite. |
| Release receipt (по outstanding lease) | Независимый reserved input/response slot, не ordinary window; duplicate exact release с новым RequestId идемпотентен по key, не освобождает новый slot. |
| STOP / SHUTDOWN | По одному independent reserved request/response и bounded operation record; coalesce повторный запрос того же активного запрета/закрытия, не бесконечная очередь. |
| Import readiness/close | Отдельный reserved receipt на pool/resource lifecycle, не обычное действие; доступен при bootstrap/Closing даже с исчерпанным обычным окном. |
| Role liveness | Один outstanding challenge/response per role, fixed latest state, separate reserve; no catch-up flood. |

Credits — пределы metadata, не доступ к GPU. Серверный gate запрет не ждёт свободного response slot: если нарушенный flow control/overload не позволяет ответить, close gate и session fault. Stop/Shutdown получают ровно один immediate Accepted(operation_id) после local commit, не два terminal responses на RequestId; read_operation_status возвращает immutable/pending report, зарезервированный status read на активную lifecycle operation при Closing. RESET/START используют обычный один terminal outcome и transition id, который не открывает отменённую ревизию. StopReport отдельно local closure, neutral key/outcome, server STOP result/unknown, cancellation/outstanding resources. Повтор STOP while pending возвращает существующий operation id; явно новый STOP после новой authorized area — новый запрет. Bounded last operation records; older query Expired/Unknown, no reexecution. Shutdown report Pending/Complete/Unclean, не success при неопределённых ресурсах.

**Отмена и межканальная гонка:** SDK читает Observation responses независимо от вызвавшей future; если RESET/STOP/SHUTDOWN начал drain, уже committed grant с прежним Scope может прийти. SDK не начинает новый read на Scope, о запрете которого ему уже известно; после полного валидного grant отправляет NoRead, если access не ставился, иначе ждёт подтверждённый completion и release. Удалённая инвалидация не может мгновенно изменить состояние SDK: read, начатый до наблюдения revoke, защищён committed lease и не разрешает action нового Scope. Если доступ уже начался до получения notice, completion обязателен. До окончания drain обе стороны обслуживают cleanup receipts. При невозможности дочитать grant/unknown delivery удерживать Retired, no new pool. Release ACK означает принятый owner receipt, не GPU proof чужого процесса; доверенный SDK отвечает за реальное completion. Не блокировать transport reader ожиданием пользовательского inference/RESET future. Cancel acquire in Writing не доказывает GPU stop. Запоздалый release валиден по lease key, не current Epoch.

**Q5 — local cancel/retry in G1.** Cancel ordinary future не занимает дополнительный wire credit и не освобождает original request window до settlement. SDK keeps transport reader and original absolute deadline; no independent cancel request. При replay grant response SDK дедуплицирует по role/request/lease identity, не создаёт второй access/release. Release repeat — §12.4: last per-slot receipt key+kind/outcome survives ordinary response eviction, conflict faults, Unknown не возвращает credit; только matching original outcome в пределах первоначального срока либо закрытие run. Не моделировать исчезновение строки в исправном TCP как штатный reorder; возможны bounded delayed response/consumer cancellation/connection fault. Тесты: full ordinary/acquire windows + local cancel during Writing/Granted, delayed/duplicate grant, ordinary replay eviction, same key conflicting kind, Unknown before/after original deadline, lost control role. No new acquire on unresolved credit.

**Liveness:** каждая роль имеет отдельный hard monotonic deadline. Authenticated protocol progress и ответ на challenge текущей роли продлевают только соответствующий transport-liveness deadline после advance(now), не intent, SHM/server progress, observation freshness или outstanding lease/acquire deadline. Idle open socket без первого байта не признак жизни. Прототип: challenge каждые 100ms, role timeout 500ms (кандидаты, измерить при 30 FPS/load; one outstanding challenge и absolute expiry). Role challenge — отдельный bounded service message с correlation, не второй response на ordinary RequestId. Valid matching challenge response подтверждает работу SDK transport, не вычислительного worker. Missing one role/half-open, incomplete frame, stalled writer -> fault текущего RunId, не продолжать renew. Намеренный idle без acquire допустим при живых ролях; в Running no fresh intent -> neutral, outstanding acquire/copy/lease остаются со своими сроками. При shutdown прекращается normal liveness contract только после закрытия gate; cleanup receipt deadlines продолжаются. Не делать transport heartbeat единственным safety watchdog.

**Partial bootstrap и import receipt:** до отправки descriptor зафиксировать possible import в GpuSessionOwner + launcher record; отсутствие import_ready не доказывает отсутствия mapping. SDK ведёт bounded state per resource: descriptor received / duplicated / imported / mapped / close pending / unmapped / destroyed / unknown. На partial map failure записать результат hipDestroyExternalMemory, не игнорировать. hipFree success + destroy failure не import_closed; unknown partial close -> Retired/Pending, не считать Drop retry доказательством. import_ready подтверждает adapter/resource identity и полный согласованный pool; import_closed подтверждает каждый возможный импорт закрыт после всех reads/leases, либо достоверный NoImport для descriptor, который не импортировался. Нельзя закрыть producer handle до доказательства. Handshake loss до Idle — тот же cleanup protocol.

**Внешний владелец Run:** один управляющий скрипт запуска (эволюция Test-Capture.ps1), вне receiver и consumer. Не постоянная служба. До старта зарегистрировать manifest/RunId, run-lock и durable unresolved record в work/ (не Git, без nonce секретов); затем process identity (process handle/start time + PID, build/role, paths, local ports, resource/pool ids). Не полагаться на то, что завершение hip-smoke или native launcher автоматически завершит receiver/HLDS. Внешний owner собирает финальные отчёты от обеих сторон и launcher, даже если оба TCP недоступны; bounded local status files с atomic replace, correlation RunId. Отсутствующая/повреждённая запись — Unknown, не clean. Запрет automatic restart/new resource pool при unresolved предыдущем run; снять lock/record только после verified clean teardown/process recovery по §12.6.1/12.7. PID reuse, TCP EOF, exit launcher не GPU completion. Если process/driver termination outcome неизвестен, report Pending/Unclean, явная согласованная процедура восстановления; не удалять пользовательские данные и не форсировать процессы автоматически. Подтверждение Windows interop cleanup при аварии остаётся экспериментальным вопросом.

Shutdown completion: gate close→Accepted; drain imports and leases with receipts, producer owner explicit verified close; final status available via Control until bounded final response and local durable report, then roles close, workers/processes joined by external owner. Финальный TCP ACK не является доказательством process exit: SDK/receiver local reports и launcher observed exit дополняют друг друга. Если final response lost, внешний report сохраняет факт или Unknown; не считать отсутствие ACK основанием для unsafe restart. При pending GPU work срок выдачи отчёта ограничен, а не срок освобождения. Состояние Closing/Pending остаётся, никакого ложного Closed. Не добавлять бесконечный двухсторонний ACK-цикл.

Тесты: release before acquire в противоположном порядке, lost release reply duplicate key, half grant + RESET/SHUTDOWN + cancelled future, NoRead vs CopyCompleted, полный ordinary window + STOP/shutdown/import_closed, молчащий канал без первого байта, живой control при мёртвом observation и живой heartbeat при stuck compute, partial import/map/destroy failure, crash receiver/consumer/launcher, PID reused, lost final report. Никакого new nonzero/grant после признанного запрета, no unsafe free/reuse, no double operations. Проверить чистую передачу ресурсов и повторный запуск на Windows до принятия; не провоцировать реальный device loss.

### 10.6. Server polling, deadlines и cancellation

Server TCP v2 один запрос в полёте, до 512 ASCII bytes включая LF. Плановый SAMPLE по monotonic time; не очередь из просроченных tick. Если прошлый RPC занял период, следующий due опрос после завершения или lifecycle barrier, без burst catch-up. RESET/START/STOP имеют priority перед новым SAMPLE; in-flight RPC нельзя безопасно preempt отправкой другого запроса. При остановке до ответа gate закрыт независимо. Если deadline истёк, закрыть connection, результат Unknown/fault, не читать поздний ответ как ответ на следующий запрос. Cancellation after partial write/read либо сохраняет точное состояние единственного RPC, либо закрывает socket; никаких повторных send на том же незавершённом framing. Existing parser validation остаётся.

Budget model:
- poll period P, absolute SAMPLE timeout R, freshness F (от validated receive), progress W (от новой snapshot version), intent TTL I. Hard deadline = минимум активных server F/W, R_rpc текущего RPC, SHM reader progress, consumer/resource/acquire, transition и pending neutral obligation deadlines; soft intent expiry отдельно. Все старые сроки проверяются advance(now) до обновления, acceptance и commit (§10.3). Authorization Running seeded только после валидного последующего SAMPLE с версией строго новее START SNAP (§11.6); repeated SNAP refreshes receipt, never progress. Terminal/evidence и запрет линейризованы до очереди/response. Новый intent не продлевает health, SAMPLE не продлевает intent. Для READY/RESET/START отдельные bounded deadlines при закрытом nonzero gate.
- Не выдавать F как возраст серверного snapshot: транспорт и server generation time различаются. W — local no-observed-progress interval, не точное время остановки сервера. Если последний Running ещё валиден, terminal мог уже произойти на сервере; замерять интервалы между наблюдениями и отдельно QPC neutral.
- Начальные experimental profiles (не принятие SLA): P=25 ms, R=75 ms, F=120 ms, W=150 ms, I<=150 ms; сравнение P=50/R=100/F=150/W=150/I<=100 ms. Проверить реальные RTT и progress distribution на HLDS 50, 30 FPS, GPU contention; при длинном RPC F/W могут закрыть gate раньше R и это корректно. SHM heartbeat не чаще 30 ms для той же mask, native lease 180 ms неизменна. Проверить меньший per-attempt SHM lock budget (например 5/10 ms против текущих 100), без агрессивного spin; подобрать по contention, false stop, publish/ACK. Transition ACK deadline отдельно, не продлевать nonzero в ожидании. Startup handshake и shutdown limits будут уточнены в lifecycle-проекте.
- Action worker ждёт до ближайшего hard/soft deadline независимо от wake; при запоздалом пробуждении advance(now). Истечение intent снимает право A и создаёт neutral obligation (§11.6); новый action не снимает hard inhibit и не стирает эту обязанность. Не продлевать intent по живому TCP, heartbeat или старому source observation.
- Отсутствие hard realtime: publish neutral, marker APPLIED, neutral usercmd и визуальное прекращение движения — отдельные наблюдения. При stalled named mutex/driver/engine последний резерв lease, и он требует работающего клиента. Сумма P+R+lease не является доказанным worst-case. Проверять scheduling p99/max и fail-closed property, а не подгонять средние.

### 10.6.1. Регистрация и признание активного RPC (Q1)

Каждый wire RPC (включая periodic SAMPLE, STATUS, RESET/START и cleanup команды) имеет уникальный RpcKey = (RunId, server_session, monotonic rpc counter) и immutable RpcContext с attempt/transition/dispatch Scope. Перед первым I/O coordinator/Bridge синхронно под PermissionRecord lock вызывает advance(now), регистрирует ровно один active RPC и его absolute deadline R_rpc = min(now + operation RPC budget, applicable enclosing transition/cleanup deadline). Если прежний RPC unresolved, новый запрещён. Регистрация не открывает gate; при hard inhibit разрешены только подходящие cleanup/settling/status операции по lifecycle, не новая управляющая работа. R_rpc входит в общий минимум и wake schedule Action Worker, не зависит от того, исполнился ли сетевой таймер. Нет незарегистрированного запроса между dispatch и регистрацией срока.

Граница окончания R_rpc — **признание полного валидированного ответа под gate**, а не поступление первого/последнего байта. Parsing, wire history validation и ожидание gate lock входят в этот budget. Под lock сначала advance(now) по всем прежним срокам, затем проверить matching RpcKey/context, применить evidence (включая Terminal/fault) и снять именно этот active deadline. Valid response, признанный при now>=R_rpc либо после hard expiry применимого к этой операции/авторизации срока, не обновляет разрешение/health и не даёт success просроченной операции. Ранее закрытый gate сам по себе не мешает достоверно признать timely cleanup receipt/OK STOP/QUIT по собственному действующему сроку, но не восстанавливает право; неизвестный wire outcome/просроченный RPC требует закрытия сессии. Его исторические факты могут быть сохранены с исходным attempt/context при достоверной identity, но timeout уже sticky, wire session считается faulted; socket close вне lock, новый управляющий RPC запрещён. Cancellation/transport error закрывают gate до снятия срока/передачи уведомления; отменённый, но не settled RPC не исчезает из record. После просроченного RPC можно завершить его bookkeeping/закрыть socket без внешнего wait под lock; не снимать срок чужим/late response. Cleanup RPC после уже закрытого gate не rearm; их expiry добавляет cleanup outcome, не создаёт лишний Epoch. Read status, neutral, release receipts и cleanup разрешены независимо от запрета новых nonzero/grants.

Acceptance, publish/heartbeat, grant, health update, transition и worker wake используют один advance. Тест Q1: F=120,W=150, SAMPLE start=25,R=75 ⇒ R_rpc=100. При pause runtime попытки nonzero/grant в 99 допустимы только при остальных валидных условиях, в 100/105 запрещены; байты в 99, признание в 101 — timeout. Переставить expiry/recognition/commit, F или W раньше R_rpc, старый ключ ответа при новом RPC, отмена/partial write и stale timer. Ноль новых разрешений после признания hard expiry, независимо от runtime timer. Не обещать hard realtime при остановке всего процесса или владельца lock.

### 10.7. Проверки проекта до production и влияние на будущее

Минимальные model/unit tests для race gate/commit: pause до получения SHM lock -> Terminal/RESET -> resume -> nonzero запрещён; publish committed before closure -> корректный in-flight evidence; expiry while waiting; same-mask heartbeat after expiry; stale Scope при повторе ID. Отдельно test server fragmented reply/deadline/cancel, partial consumer write, out-of-order correlation, duplicate/malformed/overflow, stalled observation socket с живым control и STOP, control disconnect while lease outstanding, late old-epoch release и duplicate generation, runtime pause/worker exit, progress stalled with repeated SNAP, action flood/telemetry fairness. Искусственное зависание capture или consumer не должно задерживать локальную остановку; при блокированном SHM нельзя подделывать neutral APPLIED. Не портить GPU/driver ради теста.

На Windows сравнивать по одной оси согласно §10.7.1; STEP исторический контроль, не эквивалент active G1. Не смешивать выбор executor, IPC, lease и GPU depth. Сначала небольшие comparative harness, затем один выбранный production path, без параллельной поддержки нескольких архитектур. Regression tests сохранить.

Будущее: разделение логических сред описано в §10.7.2; до отдельной проверки — строго один реальный клиент/HLDS. Shared runtime/GPU batch не гарантируют изоляцию. Не реализовывать inference/learner/multi-env orchestration сейчас.

### 10.7.1. Измерительная декомпозиция и критерии выбора (R13)

Подтверждённая необходимость — независимость control/stop от observation и планового SAMPLE, а не Tokio/два TCP/много GPU slots сами по себе. G1 E=1/H=1, один env, один logical action producer, одинаковая active семантика, обязательные gate/reader-health/ownership правила и bounded history. Ограниченные прототипы B0–B4 разрешены D-015 с промежуточным согласованием budgets; не менять production contract ради benchmark. Не строить две полные ветви.

| Серия | Меняем только | Фиксируем / вывод |
| --- | --- | --- |
| B0 | Повтор G0/STEP и FRAME+SAMPLE исторических профилей | Проверка baseline, actual cadence, variance; отличия от G1 не приписывать одной оптимизации |
| B1 | Implicit sequential release vs explicit grant/release (healthy controlled path) | Одинаковые sequential workload, GPU copy, action/SAMPLE cadence, executor/IPC. Измерить цену receipt; fault safety оценивается отдельными tests, implicit path не новый production |
| B2 | Inline SAMPLE/step control vs independent control+telemetry | Фиксированные G1 lease, executor/IPC, одинаковое целевое расписание actions/SAMPLE; отдельно actual executed schedule, missed requests и stalls/terminal/stop. Не исключать пропуски последовательного варианта из результата. Не сравнивать neutral FRAME-only с active episode |
| B3 | std dedicated I/O owners vs Tokio I/O + same Action/Capture owners | Те же G1, IPC, deadlines, request schedule, fact journal. Проверить ready-task scheduling, gate wait/hold, starvation, thread count и cleanup |
| B4 | Один multiplex TCP vs два roles | Тот же выбранный executor/G1/control cadence, одинаковые логические роли, deadlines, failure rules, bounded payload и correlation. Blocked observation reader/writer, partial frame, full buffers, one-role loss. Если single channel не обеспечивает требуемую независимость при stalled observation, reject независимо от overhead |
| B5 (опционально) | Sync D2D/device sync vs stream-specific completion, затем H=1→2 | Тот же выбранный control/IPC; сперва корректность copy/events, потом depth. G2 trace overlap with free H; G3/G4 только по измеренному bottleneck |

B2–B4 могут использовать общий минимальный harness с interchangeable transport/executor adapters, fake deterministic GPU/server для interleavings, затем representative real G1 tests. Не превращать B1 в поддерживаемый unsafe adapter. Указать blocking calls and cancellation limits каждой конфигурации. Baseline thresholds до просмотра результатов сравниваемого варианта: сначала измерить variance, выбрать допустимую деградацию p95/p99, useful rate, RAM/VRAM, false faults/deadlines, signed-off numerical budget и критерий meaningful improvement. Без согласованного бюджета не выбирать вариант по средним. Если эквивалентны в пределах разброса и safety, предпочесть меньше зависимостей/состояний отказа (std/simpler IPC), а не автоматически Tokio/две роли. Два канала остаются кандидатным contract shape, физический выбор не утверждён.

Процедура: 100/60/30 FPS и HLDS50 по **измеренному** swap/server period, не одному имени tickrate (E3 дал 31.06 vs 20.22ms при sys_ticrate50). Сравнивать только сопоставимые фактические режимы, запускать balanced order/repeated rounds, фиксировать warmup, sample count, duration, build SHA/driver/config/diagnostics, actual action and SAMPLE schedule. Begin with 3+ независимых повторов на ключевой профиль; для решения по p99 целиться минимум в 1000 валидных измерений на сравниваемый профиль/режим суммарно и показывать per-run N/p99/разброс, не смешивать разные cadence. 1000 — нижний ориентир, не статистическая гарантия. Timeouts/drops/rejected/expired/aborted — отдельные counts and denominators, не исключать их без отчёта. Если не хватает наблюдений редкого отказа, вывод ограничить. Synthetic CPU delays 0/5/10/20/40ms отдельно от GPU kernels, сначала нейтральная нагрузка и controlled active comparison; не запускать всю декартову матрицу без необходимости.

Метрики: native ready→grant→receipt→local use, age at decision start/end/commit, useful unique observations/decisions/actions per second (accepted vs committed vs READ/APPLIED separately), expired/replaced/gaps, gate recognition→closure and neutral commit/ACK, server terminal detection interval (QPC bounds, не subtraction Pawn clock), false fault/timeout rates, CPU scheduling delays, queue/lease occupancy maxima, RAM/VRAM actual allocation/residency, host pixel transfer. Для G1 synthetic consumer H busy no acquire. Для G2/G4 trace actual overlap, no alias corruption. Performance run без luma/VerifyPixels и тяжёлых traces отдельно от диагностической сверки pixels, не выдавать readback за production. Raw logs local work/v2/m15, summaries/version refs in docs. Не делать вывод о training sample efficiency из raw FPS.

**Обязательные нулевые violations независимо от скорости:** nonzero/grant after matching hard prohibition/expiry recognition, stale decision commit, unproven reuse/free, false ACK/false Closed, wrong Scope/AttemptKey, silent journal loss, privileged policy fields. Мягкое intent expiry требует neutral publication before next nonzero, не выдуманный physical release. Отдельно проверять failure cases, actual game baseline D-007/D-011/D-012, fallback, stop/terminal/reset. Multi-hour/resource endurance M−1.6 отдельно. Эксперименты и budgets не проведены/не утверждены этим документом.

Q7/D-015: G1 согласован, M−1.5.4a разрешён в ограниченном объёме. Сначала model/loopback и B0 baseline variance; затем согласованные numerical budgets до просмотра результатов кандидатов → B1–B4 в минимально необходимом объёме → пользователь утверждает один physical path и отдельно разрешает M−1.5.4b production integration. B5 не разрешена, отдельное решение. См. §13.1 и ENVIRONMENT-PLAN.md.

### 10.7.2. Границы масштабирования и shared GPU (R14)

M−1.5 initial: одна реальная игра, один HLDS, один receiver/consumer, один resource failure domain. Сохранить запрет существующего hl.exe в native launcher; фиксированные UDP27033/TCP27034 не менять ради «готовности multi-env». EnvId не изолирует процессы, ports, file names, input и adapter. RunId — глобально уникальная случайная 128-bit инкарнация; при межпроцессной корреляции использовать EnvId+RunId+resource owner incarnation, lease key scoped by run (никогда сравнивать локальные slot ids отдельно). Run manifest §11.4.1 обязателен.

Для будущего расширения предусмотреть конфигурируемые, но сейчас singleton endpoints и ownership: game/server process handle+start identity, working directories/config/logs/map/plugin instances, UDP/game/TCP/consumer endpoints, bootstrap/session/SHM/capture objects and PID binding, resource/pool identity, adapter identity and budget, cleanup owner. Не доверять HELLO как доказательству server process; launcher verifies endpoint ownership and selected plugin. Не глобальные mutable singleton variables в domain models; explicit injected environment context. Не реализовывать запуск нескольких Steam/GoldSrc clients или менять launcher safety до отдельного решения.

| Будущая топология | Выигрыш | Цена |
| --- | --- | --- |
| Receiver + consumer resource domain на env | Проще isolation отказов, teardown, deadlines | Больше процессов/ресурсов, ограниченный batching |
| Shared I/O runtime, отдельные resource owners per env | Меньше сетевых потоков, общий scheduler | Общий executor stall/fairness risk |
| Shared HIP/inference executor | Потенциальное batching и amortization | Shared context sync/allocator, общий fault/latency; hipDeviceSynchronize ждёт другие streams в контексте, hipFree может синхронизировать; конкретная Windows interop latency не проверена |

Предпочтительно сначала независимые resource domains, затем измерить выгоду shared I/O и отдельно shared HIP. Не утверждать, что отдельные процессы полностью изолируют физический GPU. Aggregate cap по adapter включает active+retired/quarantined pools, not just per-env bytes; coordinator/scheduler per-env request credits/time budgets и fair scheduling; batching bounded by earliest deadline, не ждать самого медленного env. Device loss/driver stall может быть shared failure, запрет всей affected adapter work. Policy lag измерять отдельно от age; IMPALA/Sample Factory — примеры, не предписанный algorithm или throughput forecast.

Будущая проверка до двух реальных клиентов: два логических env с одинаковыми локальными ids и разными RunId, stalled work/queue overflow/late lease/restart одного, verify no cross-env commit/release/history, отдельные gate deadlines healthy env; затем synthetic shared-context GPU contention и close одного import while other compute, aggregate budget incl quarantine. Только по результатам и разрешению пользователя — реальные concurrent game launch и выбор числа env. Не обещать linear scaling. Не делать это условием M−1.5.3 или G1.

### 10.8. Статус

Итерация 2 уточнена в итерациях 5a–5d: runtime/IPC кандидаты, общий gate, active RPC deadline и bounded exchange. Logical lifecycle и GPU ownership в §§11–12, сводка §13, физический выбор и numerical budgets по §13.1. D-014 не утверждает Tokio/два TCP. Новых замеров/сборок нет.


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

Epoch увеличивается при принятом RESET и необратимой инвалидации авторизованной/переходной области (STOP, fault, Terminal, shutdown). Под gate закрыть permission и пометить work tokens. Повторный запрет уже закрытой области не создаёт лишний Epoch; отмена принятого RESET/START инвалидирует именно его transition revision. Terminal evidence для старой попытки после STOP или RESET не закрывает новую область повторно. История AttemptKey не перемаркируется (§11.2.1).

Разделить identity: server session token, capture session, SHM generation не равны RunId. RunId создаётся на bootstrap и связывает конкретные соединения, client identity, импортируемый ресурс, server token. Смена server/capture session, переподключение consumer role или потеря resource identity завершает старый RunId; повторно использовать его нельзя. SHM generation change внутри диагностики/явного recovery — отдельная инвалидация; в штатном v3 unexpected change -> fault. Epoch не сбрасывается до нового RunId. Scope operations проверяются по current state; release старого lease проверяется по его собственной identity, а не только current Epoch.

Переходы имеют transition id; async RPC и worker requests содержат origin Scope, transition id, source identity. Gate closure имеет приоритет; проверка и SHM commit линейризованы по §10.3. Сетевой success after cancellation не откатывает фактическое изменение сервера: поздний ответ валидируется bridge для сохранения framing и может обновить knowledge прежней операции, но не открывает gate/не публикует success отменённому переходу. Устаревший ответ другого server session не используется. При неопределённом исходе state Unknown, connection закрывается, новый RunId. В одном RunId не принимать ответы на другую операцию по совпадению фазы.

### 11.2.1. Attempt record и корреляция операций (R5)

У coordinator две ортогональные записи: CurrentAuthorization(Scope/revision/phase/transition) и ServerAttemptRecord(AttemptKey, original_episode_scope, expected mode/scenario, last validated SNAP, start/stop/reset evidence, result). Серверная попытка может оставаться Running после закрытия локальной области. RPC context хранит dispatch Scope, operation id, ожидаемую server session/episode/configuration и целевой attempt, а не только текущий Epoch. Parser history относится к wire session и монотонным версиям, не к local authorization. Один серверный RPC в полёте. Перед отправкой RESET фиксировать момент фактической отправки/неизвестного результата; закрытие прежнего attempt и связывание нового подтверждённого READY не выводить из локального принятия RESET.

Пример: S под E7, STOP закрывает E7 и создаёт E8; SAMPLE(S) dispatch в E8, RESET accepted E9, но wire RESET ещё не отправлен. Terminal(S), пришедший на этот SAMPLE, обновляет attempt S с original_scope=E7; не retag E8/E9 и не отменяет новый RESET только из-за Terminal S. При этом STOP уже запретил действия, поэтому terminal evidence не нуждается в новом закрытии этой старой ревизии. Если этот terminal относится к текущему ещё разрешённому attempt, применять запрет синхронно по §10.3. Ошибка общей server session/resource, в отличие от исторической фазы S, запрещает всю текущую работу. Перед wire RESET предыдущий RPC должен быть завершён/разобран; неизвестный outcome -> close RunId.

Late READY/START после отмены: если полный валидный ответ относится к отправленной операции, обновить wire parser history и создать/уточнить historical attempt record, даже если локальный transition cancelled. Не вернуть success отменённой операции, не открыть gate. Если неизвестен факт reset или episode id, не продолжать старый RunId. Следующий RESET разрешён только после settled previous transition/STOP side effects, known wire state и необходимых barriers. Если последний attempt не получил финал до замены, сохранить last validated SNAP и Incomplete; одновременно могут существовать local Interrupted/Stopped и наблюдённый Terminal с финалом. Не перезаписывать Terminal новым interrupted.

Начальный bounded storage: одна текущая server attempt + одна закрытая запись, ещё не забранная потребителем; не более одного transition/RPC. Замещение старого закрытого record без подтверждения явно увеличивает отдельный счётчик/диапазон потерянных попыток, не скрывать потерю за latest state. Минимальный журнал фактов, acknowledgement и completeness определены §7.1 (R12/Q6); это не replay buffer. В состоянии Ready без свежего server evidence READY — историческое подтверждение; START повторно проверяет STATUS/identity до отправки и валидирует ответ. Не обещать, что entities оставались готовы между опросами.

STOP — адресуется RunId, не Epoch. Любой валидный новый STOP этой сессии прекращает текущую работу, даже Resetting/Starting, когда consumer ещё знает старый Epoch. Duplicate RequestId не исполняется повторно; новый STOP после более позднего START намеренно остановит и новую область. Старый StopReport не меняет фазу нового перехода. Idle STOP идемпотентно подтверждает закрытый gate и нейтральное/неизвестное состояние; оставляет Stopped с возможностью RESET после settled side effects. Bootstrapping STOP отменяет bootstrap и переводит Closing, без открытия gate. STOP/SHUTDOWN из Closing идемпотентны, не создают новую работу. Release и import cleanup receipts проверяются по исходному ключу во всех живых фазах. Тесты: STOP до/после START/RESET dispatch, Terminal старого S между local RESET и wire RESET, cancelled READY обновляет parser но не gate, duplicate STOP, поздний StopReport, loss of session и STOP с устаревшим Epoch.

### 11.3. Таблица переходов и операций

| Local state | Допустимые операции | Gate / условия |
| --- | --- | --- |
| Bootstrapping | prepare/status, STOP, SHUTDOWN | Disarmed; no frame grant/action; все ресурсы должны подтвердить готовность |
| Idle | RESET, status, STOP, SHUTDOWN | Disarmed; prepared, no valid exercise |
| Resetting | status, STOP, SHUTDOWN, old lease release | Disarmed; один transition; START/ACTION/ACQUIRE reject Busy/NotReady |
| Ready | START, RESET, ACQUIRE, status, STOP, SHUTDOWN, release | Disarmed nonzero; READY barrier completed; observation допустим, input нет |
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

### 11.4.1. RunCapabilities и управляемый запуск (R7)

Наличие 10 бит в SHM ABI не доказывает поддержку этих действий серверным упражнением. engine.inc:360–378 и 403–417 обнуляют движение вне direct movement; server STOP не снимает g_v2DirectMovementActive (460–487). Поэтому RunCapabilities immutable на RunId, согласован с launch manifest и проверяемым plugin path.

| Профиль начального эксперимента | AllowedMask | Назначение |
| --- | --- | --- |
| Visual / SHM aim-only | 0x00F | left/right/lookup/lookdown; штатное упражнение без перемещения |
| Explicit diagnostic movement | 0x3FF, только после проверки фактической конфигурации | Те же 4 + forward/back/moveleft/moveright/jump/duck; отдельный opt-in, не default |
| Legacy/server/client comparison | Отдельный existing protocol | Контрольные профили, не visual v3 capability |

Manifest: RunId, exercise/map, exact plugin build/hash и selected version, engine control mode, allowed mask, geometry/format, native/receiver/consumer build identities, process incarnations, local ports, SHM/capture identities, diagnostic flags/provenance. Launcher создаёт и передаёт доверенное описание собственного локального запуска, проверяет фактические параметры/путь загруженного plugin доступными startup diagnostics и ownership endpoint. HELLO/STATUS v2 не подтверждают control mode или уникальность ожидаемого HLDS: это отдельное подтверждение launcher, не server assertion. Если проверка выбранного пути невозможна или mismatch — не armed. Не открывать gate на чужом/неизвестном сервере.

В нынешнем Test-Capture.ps1 и Start-Counterstrafe.ps1 выбор SHM/direct movement связан с TimingProbe/profile. Для v3 отделить выбор транспорта/control capability от тяжёлой записи traces, не менять ABI и правила упражнения. Не заявлять, что текущий запуск уже умеет это без профиля. Приёмка: одинаковый owned launch с diagnostics off/on, aim-only/movement, ошибочный mode/plugin/process endpoint, whole-mask reject до acceptance, реальные permitted actions и neutral STOP; сохранить explicit ModularAimTraining и legacy до D-012 default switch. Probe-only INPUT_FAULT/BURST и privileged controls не доступны visual consumer. Impulses/relative deltas/use/reload/fire — будущий отдельный контракт: FIFO до latest mailbox не обеспечивает гарантированное исполнение событий.

Граница P2: singleton launch с проверенным локальным клиентом/HLDS — доверенное условие G1. STATUS v2 не содержит PID/userid/control mode и не доказывает соответствие capture client участнику scoring. Launcher проверяет owned process/endpoint, отсутствие конкурирующего hl.exe/клиента и ожидаемую локальную конфигурацию; если participant binding неоднозначна, не armed. Reconnect/second client вне G1 до отдельного доказательства соответствия capture/scoring identity; не менять server wire ради этой итерации.

### 11.5. RESET — барьер между локальными областями

Принимать валидный reset(spec, expected_scope) только из допустимого local state с действующими healthy channels/resource owners. Одна операция, резерв response capacity до принятия. Валидация mode/scenario/angles до инвалидации; некорректный запрос не останавливает здоровую среду. После acceptance:

A. В точке перехода под gate lock: close gate, отменить intent/renew, увеличить Epoch, phase Resetting, записать принятие нового RESET отдельно от исхода старой попытки. Idle: нет старого attempt. Active/unresolved old attempt: local interrupted/reset fact с сохранением last SNAP и возможностью дополнить поздним достоверным server outcome. Already Terminal (with SNAP or TerminalKnownNoSnapshot), Aborted или иной подтверждённый завершённый server outcome: сохранить его без фабрикации нового interruption; известный финал не перезаписывать. Invalidate pending old acquire, prevent new grants; wake workers. Старые action ids/observation results отвергаются, release old lease принимается.
B. Action worker force-publish fresh neutral (обойти same-mask throttle), ждать exact APPLIED по publication key с bounded deadline, не блокировать stop/fault. Без доказанного ACK барьер не завершён: не подменять watchdog estimate или ACK другой версии. Не публиковать очередной heartbeat, вытесняющий ожидаемую neutral; если lease expires это всё равно не exact barrier. Серверный STOP может быть отправлен после текущего RPC при необходимости, но не заменяет client neutral.
C. Параллельно capture отменяет невыданные старые работы и ждёт safe quiescence всех старых export grants E и producer dependencies: подтверждённые matching releases, завершение in-flight writes/copies, запрет новой выдачи старой области. Не ждать с удержанным gate или заблокированным reader. Если E lease не возвращён к deadline -> Faulted/Closing, без reuse. Downstream работа только над уже отделённым H после доказанного E release не входит в RESET barrier; SDK сохраняет H busy и запрещает новый acquire до его completion (§12.6.2/12.7). Unknown GPU access/resource fault остаётся fault. Для shutdown drain всех H обязателен.
D. Bridge завершает текущий SAMPLE с валидным framing или закрывает соединение при deadline. Не отправляет RESET параллельно с ним. После B/C и подтверждённой серверной доступности отправить RESET v2. PREPARE при recoverable entity error разрешён только с валидным session и в допустимой server phase. Серверный CmdStart/PostThink barrier и reset tolerances не меняются.
E. При валидном READY SNAP ожидаемой новой server episode и исходного transition id: связать новый Scope с ServerEpisodeKey, очистить старый active cache/intent, установить visual freshness lower bound = QPC validated READY receive и capture sequence watermark из завершённого старого capture drain. Новая выдача требует frame publication строго после барьера и нового native sequence; старые кандидаты discard. Это гарантия новой доставки, НЕ proof обновлённой камеры/отрисованного SNAP.
F. Local Ready и reset success только после всех A–E; не ждать обязательной выдачи кадра. Первый ACQUIRE в Ready отдельно допускается при свободном H и E; SDK не посылает его, пока старый H занят. Затем ждёт eligible frame/timeout. Если START пришёл до Ready, Busy/NotReady. READY подтверждает reset server, не старт episode.

Почему drain до server RESET: начальная depth=1 не допускает обещать новый frame при занятом старом export; серверный clock продолжает идти, но gate закрыт. Не блокировать runtime/control на время drain. При отказе reset оставляет новый Epoch невооружённым; прежний не восстанавливается. Если сервер успел увеличить episode и abort до публикации SNAP, следующий reset может дать пропуск episode id: текущий Rust parser ожидает последовательный +1. Для стартовой реализации такой неопределённый/неподтверждённый RESET завершает RunId, а не обходит parser. Возможность восстановления с пропущенными неопубликованными episode ids требует отдельного проверенного изменения parser; не делать молча.

RESET budget proposal: neutral exact ACK до 1 s (текущий контроль), capture drain до 2 s для healthy consumer, server RESET до 3 s host absolute (server reset deadline 2 s в game time), общий до 6 s (не суммировать независимо, B/C параллельно и оставшийся budget ограничивает RPC). Это кандидаты, не измеренные пределы. При timeout ответить fault и оставить ресурсы quarantined/Closing до реального quiescence; не возвращать success. Не увеличивать lease 180 ms.

### 11.5.1. Канонический RESET и строгий контекст ответа v2 (R6)

Не менять Pawn wire contract. Разделить pure parser/history validation, expected-operation validation и transport/lifecycle effects. Существующий Rust reset_state принимает формы, которые Pawn command_parse.inc запрещает, а parse_snapshot допускает валидный SNAP не той операции. В v3 сначала pure validate/canonicalize ResetSpec, затем принятие/инвалидация. Mode NORMAL/HEAD/HEADX, scenario integer 0..12, angles none либо обе для HEAD/HEADX only, диапазон [-30,30], максимум 6 дробных цифр. Использовать exact decimal/fixed microdegree representation, canonical ASCII token (optional minus, decimal digits, не exponent/plus; не молча округлять неподдерживаемую точность); проверить single spaces, token/line limits Pawn (128 bytes command, конкретный token max из кода), no injection. NORMAL angles rejected целиком. Старый legacy adapter остаётся отдельно. Некорректная спецификация не меняет Scope/intent/SHM здоровой среды.

| RPC v2 | Принимаемый ожидаемый ответ, кроме общего parser |
| --- | --- |
| HELLO/STATUS/PREPARE | Точная форма существующего протокола, token/connection identity, allowed phase/reason/entities_ready и episode number; известная server episode baseline перед RESET. STATUS не SNAP и не proof health навсегда. |
| RESET | Прямой SNAP нового ожидаемого episode (baseline +1, проверка overflow/known state), новая snapshot version, READY, совпадающие mode/scenario/duration, нулевой elapsed и counters. Не принимать старый повтор READY/другую конфигурацию/произвольный OK. Custom angles подтверждает существующий server reset barrier, а не сравнение непроверенной визуальной метки. |
| START | Прямой новый SNAP того же episode/config, RUNNING, elapsed=0, counters=0, соответствующий единственному in-flight START. |
| SAMPLE | SNAP именно ожидаемого attempt и допустимой истории фаз, repeated version только byte-identical; не принимать новый episode без RESET. Или проверенный структурированный ERR. |
| STOP/QUIT | Ровно OK STOP / OK QUIT, не implicit SAMPLE/STEP; OK STOP не доказательство client neutral. |

Контекст transition id локальный (его нет в SNAP), корреляция по единственному wire RPC/session и зарегистрированному context. RESET/START success — текущий transport_complete отправляет SNAP; v3 не наследует permissive OK/STATUS→SAMPLE workaround. Сохранить строгий parser monotonicity, cumulative counters, duration, phase, same snapshot immutability, no silent skipped episodes. При cancelled RPC valid known response сначала обновляет parser history, потом historical attempt; неизвестный/ambiguous side effect -> новый RunId, не повторять RESET/START наугад. При exact ERR без изменения wire framing определить known outcome только по допустимой паре command/code/phase/episode; незнакомая комбинация fault, не считать гарантированным no-op.

ERR parse до generic error: SAMPLE ERR NOT_READY TERMINAL n для совпадающего текущего expected episode — достоверное terminal evidence без payload, немедленный запрет по §10.3 (или historical evidence по §11.2.1), TerminalKnownNoSnapshot; попытка получить final SNAP в пределах bounded policy, отсутствие финала не превращать в score. Exact ERR ABORTED для своей попытки — aborted/fault, не Terminal; CONTROL terminal race остаётся regression existing adapter, v3 SHM не отправляет CONTROL nonzero. Несовпадение episode/session/phase/command -> protocol fault, не fabricated Terminal. При loss of entities stale Running cache unavailable. Не менять scoring/серверную FSM.

Тесты: общая таблица ResetSpec Rust/Pawn (NORMAL extra angles, +, exponent, precision, bounds, no partial invalidation); fake loopback old READY, wrong mode/scenario, unexpected episode, START elapsed=1, cancelled valid READY, ERR NOT_READY TERMINAL свой/чужой, partial response/deadline. Проверять gate closure before queue и zero nonzero after recognition. Перед START отдельно STATUS подтверждает текущий READY/entities, не открывает gate; по mismatch reject/fault с явным recovery.

### 11.6. START и Running

START только Ready с current Scope, после подтверждённого reset, здоровых roles/SHM/capture, отсутствия старой unsettled transition и подтверждённого STATUS READY/entities того же episode. Новых захватов в Starting нет; pending ungranted READY acquire отменяется. Уже committed READY grant сохраняет identity и может быть освобождён, но для первого visual action требуется observation, committed в Running после START freshness barrier (§12.5.1). START не требует освобождения READY lease, однако следующий acquire ждёт credit; старые данные не превращаются в Running observation.

Server START отдельный, ждёт первый валидный Running PostThink с elapsed=0 (§11.5.1). Gate закрыт до подтверждения; затем Running confirmation pending: прежде чем Armed, получить отдельный SAMPLE того же Running attempt с snapshot_id строго больше START version, в пределах общего START deadline и R на каждый RPC (повторы не продлевают общий срок, без busy loop); Terminal/error -> latch, не вооружать. Старый START reply не обновляет свежесть сам по себе. Freshness deadlines и Running visual barrier seed от подтверждённого SAMPLE, nonzero только с отдельным current visual intent. Сервер может перейти Terminal между SNAP и publication — неизбежная неопределённость polling. Не обещать отсутствие действия после фактического terminal до recognition.

Candidate START timeout 2–3 s absolute с закрытым gate (сервер watchdog/command deadline), уточнить сравнительными замерами. Если STOP/SHUTDOWN пришёл во время START: отменить локальный transition, gate closed, не игнорировать поздний ответ на TCP; если сервер стал Running, он продолжает время без управляющего разрешения. Никогда не открывать gate по late START. При неизвестном исходе завершить RunId.

Running имеет режимы ArmedNoIntent, ArmedIntent и NeutralPending (не отдельные lifecycle states). Истечение intent при здоровых hard deadlines — мягкий deadman, не Terminal/fault. Право A заканчивается в deadline; при первом advance(now>=expiry) атомарно создать нейтральную обязанность, даже если worker проспал срок и уже поступил B. Записать deadline и фактическое время recognition отдельно. Следующее свежее намерение может быть принято, но nonzero commit запрещён, пока эта обязанность не получила успешную neutral publication. Не путать истечение разрешения с физическим интервалом нейтрали (§11.6.1). Hard health/transport fault -> Faulted, никакого автоматического rearm.

Граница P2 повторного ревью: более новая snapshot_id после START доказывает новую публикацию, не новый server frame, не elapsed progress и не обновление камеры. Для G1 same frame/time/elapsed + newer version допустимо при остальных invariants; W в этом профиле срок observed snapshot version progress, не игровых часов. Модельный тест такого ответа обязателен. Более строгий server-time/visual barrier только при отдельном требовании упражнения и сравнении задержки. Не изменять scoring.

### 11.6.1. Нейтраль и порядок замены intent (R4)

Решение для первого профиля: при мягком expiry обязательно зафиксировать прекращение права A и выполнить отдельную успешную попытку публикации нулевой маски до следующего nonzero. Не требовать exact APPLIED для каждого мягкого expiry: это увеличивает задержку реакции и всё равно не доказывает neutral usercmd. Если публикация не удалась в bounded budget, latch SHM fault и не возобновлять ввод. Exact neutral APPLIED остаётся обязательным барьером bootstrap/RESET и проверяемым результатом STOP/Terminal/shutdown. Последние операции не rearm даже при полученном ACK.

- NeutralObligation имеет уникальный локальный id, cause/Scope/revision, created_at, absolute deadline, state Pending/Published(key)/Failed/Unresolved и при необходимости отдельный APPLIED receipt. Одна текущая obligation. До успешной публикации нуля все soft expiries объединяются в ту же Pending obligation: id сохраняется, deadline не увеличивается (min(existing, candidate)), bounded cause summary + каждое expiry отдельным фактом. B/C acceptance/replacement не сбрасывают срок. При now>=deadline advance latch hard SHM fault ДО renewal/commit, outcome Failed/Unresolved; поздний ноль не rearm. Hard reason имеет приоритет при совпадении сроков: если STOP/RESET/Terminal/shutdown вытесняет мягкую, прежний outcome явно записать superseded/cancelled либо failed, если deadline уже наступил; выбрать один hard barrier с собственным id, cause/revision, не скрывать прежний hard fault новым cleanup budget. Не зачислять старый ACK новому переходу. Не публиковать heartbeat, который вытесняет версию exact barrier до его решения. Несколько hard reasons сохраняются, один активный barrier; только coordinator меняет transition. §10.3 проверяет deadline obligation независимо от Action wake.
- После expiry A acceptance B атомарно меняет identity в gate, но сохраняет NeutralPending; B может истечь/быть заменено во время ожидания. Action force-publish mask=0 (без throttle), под gate фиксирует matching obligation/key и исход; затем B проверяется заново по всем срокам и health перед nonzero commit. Если B уже устарело, не применять. При success neutral publication допускается последующее nonzero без ожидания marker только в healthy Running при soft expiry. Физический интервал отпускания Unknown без отдельного evidence: latest mailbox может заменить ноль до client poll. В будущем при необходимости гарантированного разрыва удержания требуется отдельное решение о exact barrier и, возможно, наблюдении usercmd. Не обещать его этим контрактом.
- Обычная замена A→B до expiry не требует нейтрали. A больше не продлевается после Accepted(B). При одинаковой маске transport throttle может не породить новый seq; B не присваивать publication/ACK A. Историю различать accepted, replaced before publish, committed publication, unresolved, observed READ/APPLIED и release. Heartbeat создаёт transport version только для действующего id, не новый action.
- Exact neutral receipt: совпадают SHM session, generation, seq, исходный publish_qpc, mask=0, flags=APPLIED, apply_qpc>0 и valid ordered QPC; READ, timeout/watchdog/generation/recovery release с тем же ключом не закрывают барьер. Наблюдение APPLIED marker не равно neutral usercmd. Отдельно record receipt observed_at (включает следующий client poll). Потерянный ACK/timeout => Unresolved, no success. Для RESET отсутствие exact receipt запрещает READY; для STOP/Terminal/shutdown gate остаётся закрытым и отчёт отражает unresolved, не ждёт бесконечно.
- Журнал интервалов различает permission expired/closed, neutral mailbox committed, marker APPLIED, observed neutral usercmd/Unknown. Не считать первым фактом доказательство остальных. Bounded history с explicit gaps, не держать управление ради записи.

Проверки Q3: A→expiry→B→expiry→C при paused worker, same obligation id, неувеличенный deadline, оба expiry facts, success neutral до deadline либо hard fault на/после deadline; concurrent STOP/RESET/Terminal at deadline, no hard barrier replacement by soft expiry. A→expiry→B до следующего poll и с paused worker (A same/different mask B); acceptance B до expiry и одновременная publication A; failed neutral и поздний B; exact barrier STOP→RESET и Terminal→shutdown; READ/timeout/generation release и APPLIED с неверным publish_qpc/mask; duplicate ACK/receipt; подтверждённый ноль вытеснен следующим action — physical interval Unknown. Ноль ненулевых commit до успешной soft neutral publication или после hard inhibit.

### 11.7. STOP, Terminal, fault, recovery

STOP — явная локальная остановка управления, не pause, не завершение server episode. Предлагается консервативная семантика первой реализации: explicit STOP закрывает область и требует RESET для новой попытки, отдельный RESUME/rearm не нужен. Если в будущем нужен pause/rearm внутри эпизода, согласовать отдельный контракт: HLDS не останавливается и scoring продолжается.
- STOP run-scoped (§11.2.1) -> gate close/epoch invalidation, discard intent/pending capture, wake Action worker. Один Accepted(operation_id) означает только закрытое локальное разрешение; StopReport доступен через read_operation_status (§10.5.1). До завершения/отмены связанных wire RPC/neutral obligations не принимать конфликтующий RESET/START. Не ждать сетевого ACK для acceptance.
- Action force-neutral с собственной obligation identity (§11.6.1), bounded attempt exact APPLIED; если не удаётся — unresolved и native lease, без выдуманного результата. Bridge после текущего RPC отправляет STOP при здоровой сессии, не ждёт SAMPLE для нейтрализации. STOP не пересылает STEP 0. Продолжить bounded SAMPLE в Stopped, если сервер Running и соединение healthy, для сохранения фактического Terminal; не открывать gate. После terminal/abort прекратить Running polling, последующее состояние читается явно при prepare/reset.
- Terminal evidence: валидный Terminal SNAP текущего эпизода либо достоверный structured terminal rejection/status для него. Признание evidence и latch запрета — одна операция §10.3, до публикации cache/queue; не ждать финальный SAMPLE. Если SNAP отсутствует, попытаться получить frozen final по existing protocol в пределах deadline, сохранить TerminalKnownNoSnapshot при failure. Никакого fabricated score. Повторный terminal не создаёт новый action или grant. Завершившаяся работа старой области discard, ранее committed grant может прийти с прежним Scope, только release. Local Terminal сохраняет immutable result, даже если позже entities/TCP lost: historical evidence остаётся, live cache unavailable.
- Faulted: invalid framing/session/identity, Aborted, stale server progress, timeout, unhealthy worker/SHM/GPU/consumer, invariant violation. Закрыть gate, invalidate scope, attempt neutral before network cleanup. Причина и частичный результат отдельно от terminal. При soft recoverable server state (например explicit ABORTED/потеря entities с доказанным валидным TCP, здоровыми consumer/GPU/SHM, нейтраль и quiescence подтверждены) допустим явный PREPARE/RESET в том же RunId; проверить compatibility parser и server episode ordering. При uncertain RPC outcome, partial framing, disconnected role, lost resource/session, unverified GPU completion или worker failure — no in-place recovery; Closing/quarantine and fresh RunId after teardown. Для initial implementation разрешить same-run recovery только whitelist с тестами; все остальные fault cases new RunId. Никогда не повторять RESET/START автоматически.
- Terminal racing with STOP/RESET: правила AttemptKey/RPC context §11.2.1. Local interruption и later Terminal могут быть одновременно истинны; late historical evidence не меняет новую authorization. Fault общей session/resource закрывает текущую работу. Никогда не реконструировать финал из последнего Running или нового READY.

### 11.8. SHUTDOWN, отказ потребителя и ownership

Shutdown — многофазная операция. Принятие -> Closing и gate closed, no new intent/acquire/transition. Не ждать освобождения GPU для нейтрализации. Параллельно:
1. Action owner прекращает renew, публикует нейтраль, ждёт bounded ACK. Отдельно stop outcome known/unresolved. Не оставлять Drop, способный опубликовать старую ненулевую mask; повторная neutral не должна портить exact barrier bookkeeping.
2. Bridge при healthy framing завершает in-flight RPC, отправляет STOP/QUIT по одному, закрывает socket; deadline -> close without guessing result. Нельзя полагаться на нынешний blocking AimBridge::drop (STOP/QUIT могут ждать 6 s каждый), explicit cleanup и nonblocking fallback close. Server disconnect invalidates episode, не synthetic terminal.
3. Capture перестаёт принимать work, отменяет ungranted acquisitions и сохраняет outstanding grants until proven release. Consumer прекращает новые GPU reads, дожидается completion всех операций, освобождает leases, затем unmap/import close (hipFree mapped pointer, hipDestroyExternalMemory по действующему CAPTURE.md). Подтверждает import_closed с RunId/resource identity по control channel. Только после этого producer release/export destruction. Release per-frame и import close — разные барьеры.
4. Workers confirm exit, runtime закрывает channels после необходимых receipts; bounded join coordination вне async executor. Normal Closed только при quiescence/resource proof. Shutdown result: Complete, or Pending/Unclean with unresolved resources and input outcome; timeout не означает safe free. Не создавать новый run на тех же ресурсах до proof/verified process teardown.

Если consumer TCP EOF: close gate при обнаружении, но не считать EOF или process exit доказательством GPU completion. Внешний owner/record §10.5.1, quarantine §12.6.1; не выдавать новый pool до verified recovery. Если GPU fence/HIP hangs: контроль и SHM stop продолжаются; no force thread cancellation/unsafe free; report Closing stalled/Pending. Один unresolved run блокирует повтор. Initial shutdown budgets: input ACK до 1 s, network cleanup до 2 s, cooperative GPU/import drain до 3 s, общий до 5 s; параллельные бюджеты, диагностический Pending при истечении. Параметры provisional; no hard realtime. Final response/EOF не заменяют durable cleanup report.

### 11.9. Проверочная матрица lifecycle

| Сценарий | Обязательное наблюдение |
| --- | --- |
| bootstrap partial roles/import fail | gate никогда не armed |
| RESET while nonzero / pending acquire / leased frame | old epoch invalidated before waits; exact neutral; no new grant until drain; correct READY |
| old action after reset, same numeric episode after reconnect | rejected by Scope/RunId |
| STOP while START/RESET RPC in flight | gate closed; late success cannot rearm; server result not fabricated |
| intent expires with healthy Running then fresh intent | nonzero prohibited from expiry recognition until neutral publication; no stale renew; fresh accepted intent only. Physical neutral interval Unknown unless separately observed |
| server stale/repeated SNAP | progress deadline closes gate even if receipt refreshed |
| Terminal during frame processing or SHM mutex wait | gate closes; no new nonzero/grant after closure; already committed old grant may finish delivery; SDK no new reads after known revoke, completion/release of prior access by old key |
| Terminal rejection without final SNAP | sticky terminal evidence, final unavailable, no fabricated score |
| repeated STOP/Terminal/RESET duplicate request | no unintended epoch churn/replay; exact correlation |
| RESET fails after server increments episode | no parser bypass; safe new RunId if unknown outcome |
| old lease release/duplicate after reset | correct slot identity, no ABA |
| consumer disconnect, GPU stall, network partial response, SHM contention | independent neutral attempt, no fake ACK, no unsafe reuse/cleanup |
| shutdown with import still open | Closing/Pending, not Closed |
| restart after verified teardown | new RunId/nonce; no prior actions/snapshots |

Дополнительные Q2/Q4: RESET из Idle без prior attempt; RESET после подтверждённого Terminal/TerminalKnownNoSnapshot без новой interruption; active attempt interruption с поздним Terminal и ACK old revision; E released + H busy → RESET READY allowed, no acquire until H free; E read stuck → no READY; half-written old grant before Terminal/RESET/START cancellation дочитать для NoRead/release, не считать поздние bytes новой выдачей. Проверять отдельно grant commit, transport completion, SDK knowledge of revoke, GPU read start/end и release. 

Unit/model tests with deterministic clock and injected interleavings before live run; real Windows profiles 100/60/30 FPS and actual HLDS50 with existing exercise rules. Log transition id, origin Scope, event/commit QPC, gate reason, RPC state, neutral key/outcome, leases and completion, no privileged data to policy. Test transition table including invalid requests without healthy-state mutation. No proof of new implementation yet.

### 11.10. Статус и открытые решения

Local FSM уточнён по R5–R10 и Q1–Q5: STOP requiring RESET, stable soft neutral obligation, exact neutral + E/producer drain (не detached H), terminal preservation, historical evidence, recovery и graceful/unclean shutdown. Окончательные wire types, numeric budgets, Windows interop recovery и physical path открыты (§13.1). Production код не изменён; новых игровых измерений/сборок нет.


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

G5 отдельное направление; G2–G4 также не условие принятия M−1.5.3. G1 (E=1,H=1) — исходный профиль: при занятом H новый acquire запрещён, перекрытия последовательного получения кадра с downstream compute нет. Независимость control/telemetry сохраняется. G2 (E=1,H=2) позволяет потенциальное перекрытие preprocess и compute при наличии свободного H; G3/G4 только при выявленном bottleneck. Нужна проверка HIP streams/events и драйвера; device-wide synchronize может сериализовать compute. Даже при нескольких очередях shared GPU не гарантирует одновременность.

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

Cancel acquire (Q5): G1 не содержит отдельного wire-cancel. Отмена пользовательского ожидания локальна в SDK, транспорт сохраняет original request/credit/deadline и дочитывает единственный response. При позднем grant без начатого access SDK отправляет NoRead; иначе ждёт completion. Receiver может отменить ещё не committed работу по lifecycle invalidation/timeout: unreserved cancelled, Writing wait for proof then discard, Ready ungranted discard; committed grant сохраняет identity, release обязателен. Потеря связи/unknown delivery -> Retired. Цена local cancel — возможная ненужная работа до исходного response/deadline. Wire-cancel с отдельным bounded reserve только будущий измеренный вариант.

### 12.4. Доказательство завершения чтения

Phase G1: reuse existing hipMemcpy + hipDeviceSynchronize, оба success; consumer библиотека выдаёт receipt только после подтверждённого завершения всех операций, которые могли читать export. NoRead разрешён только если никакой GPU access к grant не был поставлен в очередь и запрещены будущие обращения. Release request идёт по Control TCP и содержит полный FrameLeaseKey, completion kind (NoRead / CopyCompleted / AllReadsCompleted), optional local completion observation QPC. В G1 нормальный метод CopyCompleted; AllReadsCompleted зарезервирован для возможного future direct-read experiment. Producer проверяет matching key/state и принимает receipt атомарно в slot owner. ACK означает receipt accepted; consumer не повторяет чтение после отправки release. Capture owner сохраняет last accepted release key + completion kind + original outcome отдельно от обычного replay window (E=1), до следующего подтверждённого использования слота или конца run. Exact duplicate возвращает исходный ReleaseAccepted, не освобождает новый generation. Conflict completion kind (NoRead→CopyCompleted и наоборот) rejected/protocol fault, не повышает provenance. Old unknown key → Unknown (не успешный ACK). SDK при Unknown не получает credit, может запросить exact outcome/повторить identical receipt только в той же healthy session до исходного absolute release deadline; если подтверждение не получено — fault/close run, no further acquire or reread. Retry не продлевает срок и не повторяет GPU read. При TCP loss нельзя retry в новом RunId. Duplicate acquire response не выдаёт приложению использованный grant повторно.

Receipt — доверенный контракт между нашими локальными компонентами, не криптографическое доказательство GPU и не доступ к event чужого процесса. Consumer SDK должен владеть imported pointer приватно и не выдавать его произвольному policy. При нарушении consumer контракта невозможно доказать safety только TCP сообщением. Не принимать user-provided arbitrary timestamp как proof. Direct inference из imported resource, zero-copy external memory aliasing, external semaphore IPC — отдельные эксперименты, не часть начального API. D2D copy остаётся.

Phase G2/G3: explicit non-default copy stream, preallocated HIP destination slots, hipMemcpyAsync(D2D), event record в том же stream после copy; completion via hipEventQuery (NotReady != success) или stream/event-specific synchronization. Только success после записанного event разрешает export release. Не query unrecorded event (может быть success), не recycle/re-record event до завершения всех использующих его зависимостей; привязать event generation к copy ticket. Destination slot ready для compute через проверенный event/stream dependency; reuse только после завершения всех downstream readers/writers (event после последней работы, join всех участвующих streams). При failure copy enqueue/event record/query или driver loss -> resource fault, unknown access retired, no release until proven. Не считать hipMemcpyAsync return завершением. Проверить memory visibility и совместимость именно D3D12 external memory → HIP D2D в установленном HIP SDK 7.14.1/RX 7700 XT/Windows. API documentation alone insufficient.

Consumer в G2+ может выполнять работу над HIP destination N пока export N+1 производится, только при наличии другого свободного H и после подтверждённого release export N (или другого свободного E в G4). В G1 один H занят downstream, следующий acquire запрещён до его completion. До acquire резервировать локальный destination credit. При no free H не запрашивать кадр либо bounded discard безопасно готового unclaimed local frame, never overwrite compute-in-use. Consumer completion worker отделён от control I/O, не выполнять blocking HIP synchronization в I/O runtime.

### 12.5. Freshness, backpressure и health

Начальная observation demand-driven: один acquire request in-flight до terminal response/grant; export depth отдельно ограничивает число outstanding grants. В G1 SDK ждёт validated release ACK и свободный H до нового acquire. В будущем G4 следующий acquire может быть принят после response на предыдущий при свободных E/H, даже если предыдущий lease ещё не release; иначе второй E простаивает. Credits по отдельным слотам, не менять ownership правила. Source выбирает eligible native publication с новым sequence и требуемой свежестью (§12.5.2); stale published candidate физически снять/вернуть keyed texture до ожидания следующего. Latest eligible не visual effect/SNAP. Busy/timeout/unavailable явны.

В G2/G3 latest-wins только для готовых локальных кадров, ещё не переданных ordered consumer; фиксировать dropped/replaced/gap counters. ObservationId относится к уникальной выдаче; source sequence gaps и local selection gaps различаются. Для temporal/experience history отдельный будущий bounded storage, не общий GPU pool. Срок актуальности от native publication, не от выдачи JSON; slow consumer может получить старый grant, но должен проверить age/Scope перед использованием. Нельзя обещать минимальный возраст без измерений.

Capture health: fault/worker exit/device loss сначала latch gate для matching revision (§10.3), затем notification; outstanding acquire/producer work deadline регистрируется ДО работы и проверяется Action worker даже при stalled runtime. Expiry -> Faulted/Closing; clear only after validated completion/cancellation and advance(now), not delayed success. Намеренное отсутствие acquire не GPU fault; role liveness и observation age (§10.5.1, §12.5.1) отдельны. Frame release deadline обнаруживает отказ, не принудительно освобождает ресурс.

### 12.5.1. Свежесть visual decision и история происхождения (R8)

Различить native ready QPC, grant commit, sender write completed, consumer receive, D2D completed, consumer use/decision start/end. Последние timestamps принадлежат consumer, optional evidence; не подставлять sender timestamp за delivery. ObservationId резервируется на grant. Bounded provenance index независим от export slot generation: ObservationId → Scope, FrameKey, native ready, grant phase, copy completion receipt, expiry. Запись после release сохраняется до истечения max_source_age/ограниченного cap (кандидат 256 per run, eviction явно Unknown/SourceEvicted). NoRead, unknown delivery, unknown source, other Scope rejected. Для initial visual profile требовать CopyCompleted receipt, принятый capture owner; SDK ждёт ACK до submit_action, так не нужна дополнительная гипотеза о завершении копии. Будущий более быстрый вариант потребует эквивалентного доказательства. Политика не получает raw import handle.

Visual action acceptance и каждый nonzero commit/heartbeat:
- require current Scope, Running grant (не READY frame), source known CopyCompleted, native ready strictly after Running confirmation barrier, DecisionId > highest accepted decision для нового запроса. Assign DecisionId before computation; acceptance атомарно обновляет high watermark. Для одного producer sequential, out-of-order late 41 после принятого 42 rejected даже после expiry 42. Duplicate request не reexecute. Не разрешать обновить decision 42 новым RequestId. Diagnostic no-source path только по явной capability.
- effective expiry = min(accepted_at + capped intent TTL, source.native_ready + max_source_age). Если предусмотрен локально подтверждённый более ранний decision deadline, также min; не принимать произвольный consumer timestamp как основание продлить срок. Это ограничивает весь inference age, включая ожидание SHM mutex. При равенстве истёк. На commit использовать immutable verified source deadline из PermissionRecord, не искать в большой истории под lock. Новое намерение по тому же кадру не может сдвинуть source deadline. Expiry -> §11.6.1 soft neutral; hard health expiry отдельно. High watermark/eligibility проверяется до Accepted.
- READY observation допустим для диагностики, но не visual action after START в G1. START reply сам не вооружает gate: отдельный Running SAMPLE текущего episode с версией строго новее стартовой, ограниченный общим START deadline и R на RPC, затем Running visual lower bound = validated SAMPLE receive QPC; кадр для первого visual action должен быть committed в Running и publication строго после этого барьера. Цена — дополнительный начальный RTT и ожидание swap, не постоянная задержка каждого кадра. Не обещать доказанную camera readiness. Не принимать late START reply за свежую Running telemetry.
- Кандидаты max_source_age 100/150/250 ms, I из §10.6; калибровать на 100/60/30 FPS и synthetic 0/5/10/20/40ms load, включая задержки receipt/accept/commit. Сначала измерить baseline, затем выбрать бюджеты до live acceptance; не гарантировать 100ms на всех FPS. Дедлайн от ready_qpc не время начала render. Нет hard realtime. Для future concurrent inference and recurrent state сериализовать обновление actor state per env; DecisionId/copy provenance не навязывают конкретный ML stack.

Тесты: source age 95ms acceptance и 105ms commit при 100ms cap; duplicate/new request same decision, новый DecisionId на том же кадре после age expiry; READY grant across delayed START, NoRead/evicted provenance, old-epoch release и поздний result 41 after 42. FrameLease generation reuse не уничтожает ещё валидную provenance. Никаких принятых visual commits с неизвестным/просроченным источником.

### 12.5.2. Снятие stale keyed publication и выбор свежести (R9)

Native shared texture держит key 1 после publication до consumer copy/release key 0. Простое чтение metadata и ожидание нового sequence при старом кадре приводит к самоблокировке producer. Сохранить существующий backbuffer_source.next/copy_frame/next_frame_after принцип:
1. Проверить session/metadata identity/health; взять опубликованный candidate с key 1 и выполнить действующую copy/fence chain, вернуть key 0. Даже если ready_qpc уже старше freshness barrier, физически снять publication, затем discard без grant/preprocess (producer dependency остаётся в submission ledger §12.6.1). Не удерживать mutex в ожидании нового кадра. Без доказанного безопасного альтернативного discard path не удалять copy ради оптимизации.
2. Обновить consumed sequence watermark (не delivered/grant watermark). Проверить strictly increasing sequence, same capture session, valid metadata; mismatch/regression/wrap -> fault/new capture session, не считать старый key новым. Native counter u32 (LONG storage); плановый restart до rollover, искусственные boundary tests; конкретный trigger выбрать с запасом.
3. Сравнить candidate с request lower bound, current Scope/phase и age. Для initial G1 default freshness after_request (native ready strictly after request boundary) плюс READY/Running lower bounds. Альтернатива latest_available с явным max_age и sequence > last grant — отдельный benchmark; она может дать меньшую задержку, но более старый кадр. Не менять режим без явного параметра. Устаревший/невыданный frame не становится новым observation. Повторить поиск до одного absolute deadline, который включает metadata wait, lock/copy/queue/fence и cancellation checks. Не считать каждую вложенную операцию имеющей собственные 2s; worker может фактически зависнуть, coordinator deadline закрывает gate, slot/resource остаётся Pending.
4. На eligible frame preprocess → verified producer completion → grant commit (§10.3). If reset/terminal/cancel before commit discard with proven producer completion. Committed old grant может прибыть позднее; SDK release, never use in new epoch.
5. Считать отдельно native sequence gaps, consumed/discarded candidates, grant gaps, local HIP selection gaps и swap gaps только если точный swap-at-publication есть в profile. Live header.swaps может быть новее publication; не выдавать его за точную причину пропуска. READY/Running barrier доказывает только publication after boundary; render мог начаться раньше. Фиксированный sleep не доказательство. Строгий visual reset criterion относится к будущему упражнению/исследованию.

Тесты: pause consumer до накопления старого keyed frame, запрос fresh after reset/after_request, снять и discard старый frame, получить новый sequence без deadlock; metadata lock stall, WAIT_ABANDONED, counter boundary/regression, stale discard followed by shutdown with pending copy, late grant after reset. Сравнить age и useful throughput двух freshness modes при одинаковых семантиках, не увеличивать очередь кадров.

### 12.6. D3D12 fences и расширение export pool

G1–G4 сохраняют последовательный producer submission, один intermediate/allocator/list и необходимые existing barriers. Для G4 каждый output — отдельный committed resource с shared handle, slot-specific metadata и import; descriptor binding/output UAV/copy state должен соответствовать выбранному slot. Даже если другой slot Free, нельзя Reset allocator, overwrite descriptors или intermediate до завершения работ, которые их используют. Начальная multiple-export реализация не требует multiple in-flight D3D command lists; она перекрывает последовательный preprocess с чтением разных output slots в HIP. D3D12 producer completion fence подтверждает только queue work до значения, не consumer reading.

Если нужен G5, выделить per-submission context (allocator, descriptors, intermediate/resource lifetimes, fence ownership), доказать dependencies и отсутствие wait cycle. Не считать два output buffer эквивалентом двух independent producer contexts. D3D11 keyed mutex/source-copy contract остаётся до отдельного сравнения. External D3D12 fence/HIP semaphore потенциально может убрать CPU round-trip для синхронизации, но support, flags, handle ownership и visibility на Windows не проверены; не добавлять в initial path. Fence counters checked monotonic, UINT64_MAX reserved as device removal; существующий wrapping increment cross-copy fence оценить и исключить silent rollover при реализации.

GPU fault handling: distinguish timeout vs WAIT_FAILED vs device removed vs normal completion; после event wake повторно проверить fence value и device health; на Signal error after submission keep pending evidence. Не превращать INFINITE wait в timeout-and-free. Worker isolation позволяет supervisor остановить input, однако безопасный release может не закончиться. При device loss запрещены дальнейшие grants; no automatic recovery on same imported resources. Текущие Drop paths нужно проверить и заменить explicit cleanup там, где failure может привести к premature release либо indefinite blocking; обычный healthy path сохранить. Не вызывать принудительный device removal на пользовательской GPU для проверки.

### 12.6.1. Удержание GPU session при отказе исполнителя (R3)

Разделить право выполнять GPU-вызовы и lifetime ownership. Для начального G1 не добавлять второй GPU thread, не передавать raw pointer/COM/HIP объекты через unsafe Send. Предлагаемая схема:
- Внешняя функция долгоживущего Capture owner thread создаёт **GpuSessionOwner** (source/metadata/keyed texture, intermediate, queues/devices, preprocessor allocator/list/descriptors, all exports and handles, fence/event objects, slot ledger, producer submission ledger). До передачи первого descriptor launcher фиксирует RunId/pool и конкретные process incarnations в записи запуска. Рабочий capture_loop получает mutable borrow owner, а не ownership этих объектов. Ошибка/отмена loop возвращается в outer owner, который синхронно latch fault и переходит к drain/quarantine. Не создавать временный владелец export внутри cancellable future.
- Catch unwind вокруг заимствованного рабочего loop допустим для Rust panic, но не доказательство корректности GPU state и не ловит abort/driver crash. Перед unwind-sensitive GPU submit зафиксировать pending evidence в owner; panic -> prohibit further work, сохранить реальные handles/resources. Owner остаётся на исходном потоке и может принимать только release/import-close/cleanup, если это безопасно. Coordinator знает статус, но не владеет сырыми GPU объектами. При healthy cooperative cleanup явный close после proof; ordinary Drop не имеет права разрушать outstanding allocations или бесконечно ждать fence на async runtime. Механизм удержания (например explicit owner states с guarded destruction) проверить на моделях; не добавлять безусловный mem::forget/unsafe transfer как «решение». Для нереконструируемого состояния сохранять весь один owner pool quarantined до внешнего завершения, не выделять новые пулы.
- Если outer owner сам аварийно завершается и невозможно доказанно сохранить реальные ресурсы, это process-level failure, не recoverable worker error. Launcher вне receiver/consumer удерживает запись unresolved run ДО запуска/экспорта, снимает только после проверенного clean teardown. Не автоматический restart после panic/EOF/PID disappearance; неизвестный outcome блокирует повтор на этих ресурсах. Даже после process exit не утверждать GPU quiescence без проверенной Windows interop guarantee или согласованной внешней recovery procedure. Детали IPC import_closed и launcher ledger определены §10.5.1 (R10/Q2); постоянная служба не нужна. Не обещать абсолютную защиту при OS/driver failure.

**Producer submission ledger** фиксирует незавершённые зависимости с первого GPU enqueue, не только preprocess. Для G1 достаточно bounded record на source copy/interop stage и preprocess stage с resource references/queue/fence values/state:
1. До D3D11/D3D12 queue Signal/Wait/Copy/Execute пометить Pending, связать затрагиваемые source/intermediate/output/allocator/descriptor resources и expected fence. После успешного submit сохранять факт до verified completion; error/panic после submit -> UnknownPending, не rollback Free. Если Signal failed, нельзя считать незасигналенную работу завершённой.
2. При stale frame discard, startup frame без preprocess, отмене между copy и preprocess, или shutdown при пустом lease ledger всё равно доказать завершение последней copy dependency. Использовать existing shared-fence chain и проверенный completion point обеих очередей, при необходимости отдельный bounded drain marker на healthy queue без циклического wait. Точный fence path подтвердить на Windows по D-002; если доказательства нет — Pending/quarantine. Порядок следующей записи не равен доказательству окончания при teardown.
3. Completion проверять normal fence value (не UINT64_MAX), device health и зависимость нужного submission. Event wake/WAIT_OBJECT_0 без повторной проверки не completion. Device loss/Signal failure after submit -> no new grants/reuse; не «timeout-and-free». Checked monotonic fence values, без rollover.
4. Win32 metadata mutex WAIT_ABANDONED отличается от DXGI keyed AcquireSync. В текущих backbuffer_source.rs:667–674 и native/backbuffer32.c:519–530 abandoned metadata трактуется как acquired; для v3 освободить полученный mutex и инвалидировать источник, не считать metadata согласованной. Native ABI менять не требуется, но поведение отказа отдельно проверить/согласовать D-002. Keyed mutex WAIT_ABANDONED/WAIT_TIMEOUT не normal frame acquisition.
5. Для нормального teardown нужны одновременно: no pending/unknown producer access, all committed grants released after consumer completion, import_closed подтверждён, no queued future access. Отдельно закрывать handle/objects только после этих proof. Вызов Drop или освобождение CPU mutex не GPU proof.

Проверки R3 (детерминированные adapters и fault injection, не реальная порча GPU): ошибка после copy до signal; discard после Wait без preprocess; Execute до Signal; UINT64_MAX/event wake без expected fence; error/panic во время granted HIP read; outer owner failure и launcher unresolved record; abandoned metadata в обеих сторонах; shutdown при empty leases + pending copy; late release после worker fault; проверять порядок retain/release всех зависимостей, count ресурсов и no new grant/unsafe destruction/false Closed при Unknown. На Windows подтвердить штатные GPU pixel/D2D/cleanup пути и controlled stall; аварийное освобождение драйвера остаётся непроверенным.

### 12.6.2. ConsumerHipSessionOwner и симметрия владения (Q2)

Для G1 внешний scope долгоживущего HIP owner удерживает import mapping/external memory, локальный H, stream/event resources (если используются), grant/copy/read ledger и partial close state. Copy/compute loop заимствует owner, не владеет ресурсами напрямую; error/cancellation/Rust unwind рабочего loop не запускают обычный Drop с потенциально активным GPU access. Перед первым enqueue зафиксировать pending read/write identity; success hipMemcpy без success hipDeviceSynchronize не CopyCompleted. NoRead допустим только если доступ вообще не ставился и запрещён в будущем. Не считать возврат функции/transport receipt доказательством завершения GPU. Ошибка/unknown completion → latch fault, удержать owner и его зависимости, обслуживать только доказуемый cleanup; без proof Pending/Retired. Catch unwind не ловит abort/driver crash; outer owner failure остаётся process-level unresolved run у внешнего владельца (§10.5.1). Не применять unconditional free/leak/unsafe transfer как штатный recovery.

Release имеет три границы: SDK получил доказательство completion и сформировал receipt; transport принял/доставил его; Capture owner признал exact receipt и вернул E credit. Только последняя даёт ReleaseAccepted, а SDK начинает новый acquire лишь после matching ACK и свободного H. Если GPU read E завис, receipt completion сформировать нельзя, но status/STOP/SHUTDOWN acceptance и neutral attempt доступны; closing report Pending. После release E независимый H может оставаться busy: RESET не ждёт только downstream H (§12.7), shutdown требует полного H/import drain. SDK отдельно ведёт H state Free/InUse/UnknownPending и completion ticket, не выводит H Free из E release. При известном busy H без outstanding E/acquire normal RESET не fault только из-за его занятости; active compute budget и health faults отдельны, no hard realtime.

Cleanup explicit state: all reads/writes proven done → H and associated events/streams close (порядок по dependencies) → hipFree(mapped pointer) → hipDestroyExternalMemory. Отдельно фиксировать результат каждой стадии и possible import с момента descriptor. При map failure + failed destroy или free success + destroy error не повторять слепо через Drop, не посылать import_closed; state Partial/Unknown, hold surviving resources, only verified recovery. Ordinary healthy RAII допустим после proof/explicit state. Не освобождать потенциально используемые объекты ради соблюдения timeout. Проверки: error between copy/sync, panic loop with outstanding grant, map/destroy partial failure, H busy after E release and RESET, H completion then new acquire, shutdown blocked HIP while control alive, full normal import→grant→copy→release→H done→next acquire→close. Windows driver crash recovery не доказан.

### 12.7. Reset, terminal, shutdown и process failure

RESET (§11.5, Q2): закрыть gate/invalidate Scope раньше GPU wait. Drain всех старых export grants E, всех in-flight producer writes и невыданных работ, требующих этих ресурсов. Release old Scope допустим по exact lease key. Receiver не ждёт downstream compute, использующий только уже отделённую HIP-копию H после доказанного release E; новый READY может быть получен, пока старый H занят. SDK удерживает H и запрещает новый acquire до доказанного окончания всех его читателей/писателей; stale result отвергается по Scope до любого action. Старый H не retag, не overwrite. Если E release не доказан, RESET не проходит свой deadline/barrier. Ошибка/unknown H access влечёт fault, а не принудительное освобождение. READY barrier не означает visual proof. Не переимпортировать ресурсы на каждом episode reset.

Terminal/fault: stop new grants; allow old lease release. Не блокировать terminal detection на capture; late grant from prior commit помечается old scope, не принимать в новый эпизод. Terminal telemetry остаётся отдельно от GPU lifetime.

Shutdown ordering (§11.8): prevent new grants/reads -> verified producer completion ВСЕХ source/intermediate/preprocess dependencies (§12.6.1) + all consumer reads completed -> release leases -> free local HIP buffers/events/streams with their dependencies satisfied -> unmap imported HIP pointer via hipFree then hipDestroyExternalMemory -> explicit import_closed receipt with run/pool identity -> GpuSessionOwner close shared handles/resources. Owner переживает отказ рабочего loop; launcher unresolved run блокирует повторный запуск после process failure. Consumer import может быть закрыт независимо от unrelated compute только при доказанном отсутствии доступа; initial harness drains all. No network write/join under gate/SHM mutex. Lost receipt/EOF/process exit не доказывают safe reuse; quarantine bounded one failed pool/run, explicit external verified cleanup before restart. Need verify real Windows process/driver interop guarantees and handle ownership; do not infer them from Linux IPC docs. If no proof available, report unclean Pending, stop input, require user-controlled process-level recovery; no silent allocation of new pools.

### 12.8. Budget and experiment matrix

1280×720×4 = 3,686,400 B = 3.515625 MiB полезного BGRA8 payload (R11; исправлено прежнее удвоение, которое относилось к двум диагностическим readback). Текущий D3D12 output выделяется под три плоскости Float32: 1280×720×3×4 = 11,059,200 B = 10.546875 MiB resource width, actual allocation отдельно GetResourceAllocationInfo. H — 3.515625 MiB requested payload per buffer. 100 unique D2D copies/s = 351.5625 MiB/s payload в одном направлении, не измеренная bandwidth; 320 кадров = 1125 MiB ≈1.10 GiB. Import alias не второй самостоятельный ресурс.

| Профиль | E / H | Payload E+H, MiB | E resource widths + H requested sizes, MiB (до выравнивания) |
| --- | --- | ---: | ---: |
| G1 | 1 / 1 | 7.03125 | 14.0625 |
| G2 | 1 / 2 | 10.546875 | 17.578125 |
| G3 | 1 / 3 | 14.0625 | 21.09375 |
| G4 | 2 / 2 | 14.0625 | 28.125 |

Бюджет строить по фактическим allocations/residency/budget, включая source/intermediate, driver, native resources, scratch и будущий ML. Fixed allocations at bootstrap, checked arithmetic, byte/depth caps, no per-frame alloc/import. Compact BGRA D3D12 resource — отдельное сравнение D-002, не требование G1. G1 test: H busy ⇒ no acquire; G2 trace фактического overlap; G4 delayed E0 read ⇒ E1 grant без overwrite E0, отдельный credit. Не увеличивать depth для теоретического выигрыша.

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

GPU ownership проект уточнён по R3/R8–R11. G1 baseline, G2+ only optional measured improvement; explicit lease and consumer-local completion. Не утверждены exact wire schema, окончательные budgets, physical adapter matching, stream/event support и Windows failure teardown guarantees. Следующий шаг — повторное независимое ревью всей сводки §13; production код не менялся.

## 13. Сводный контракт первого профиля и статус ревью

Эта таблица — нормативная сводка принятого логического контракта G1 (один env, E=1/H=1, один producer, явный visual aim capability, no ML). Уточняет §§2–8 и §§10–12, а не вводит третью wire version. Server protocol v2 неизменен; consumer v3 — проект независимого API. STOP/SHUTDOWN acceptance, role liveness, статус и приём уже доказанных cleanup/release receipts не ждут GPU completion; завершение чтения, возврат слота, import close и clean shutdown зависят от доказанного окончания соответствующего GPU-доступа. Физический transport/executor выбирается по §10.7.1 и §13.1 после разрешённых D-015 сравнений и отдельного решения пользователя. Противоречие между сводкой и подробным разделом — блокер ревью, не разрешение выбирать трактовку произвольно.

| Операция | Область и владелец | Момент фиксации, срок | Отмена/повтор |
| --- | --- | --- | --- |
| prepare/bootstrap | RunId, coordinator + owners | Idle после roles, verified capabilities, neutral APPLIED, import ready, server preparation; общий bootstrap deadline | STOP→Closing, unknown import retained; повтор status only |
| reset(spec,scope) | expected Scope, coordinator, one wire RPC | pure canonical validation before acceptance; epoch invalidation; exact neutral ACK + drain E/producer dependencies (not detached H compute) + new READY; preserve old final; общий reset deadline | late valid reply updates parser/attempt only; no replay unknown; new run if ambiguous |
| start(scope) | Ready Scope, coordinator | validated STATUS, new START SNAP elapsed=0, newer Running SAMPLE before authorization; общий START deadline | STOP closes revision; late success not rearm; no automatic retry |
| submit_action | Running Scope+DecisionId+source, coordinator acceptance | advance(now), strict capability/source age, atomic replacement; min intent/source deadline | duplicate id no replay; superseded/expired; soft expiry stable neutral obligation/min deadline |
| SHM publish/heartbeat | matching intent/revision, Action owner | SHM mutex→gate→advance→commit; health/read/apply deadlines, mask allowed | no late nonzero; committed in-flight remains fact; no ACK inferred |
| SAMPLE / server evidence | wire context+AttemptKey, Bridge/coordinator | one RPC registered before first I/O with RpcKey+absolute deadline in gate; clear only matching settlement after advance; recognize current negative and latch; repeated SNAP no progress | historical response updates its attempt; unknown framing closes run |
| acquire | Ready/Running Scope, Capture owner | one request in flight, eligible fresh native frame, producer completion, grant commit with advance, E/H credits | G1 local SDK wait cancel only; lifecycle discard ungranted after proof; committed grant release/quarantine |
| release | exact lease key even old Epoch, Capture owner | matching proven completion receipt; return E credit on owner acceptance; next acquire requires matching ACK and H Free | retained key+kind exact replay; conflict fault; Unknown until original deadline then close run; never release new generation |
| read_lifecycle / telemetry / facts / attempt result | Run/AttemptKey/source cursor, trusted owner | immutable views, bounded query/response; historical or gap/unknown explicit; privileged only | safe repeat by key/cursor; no live claim for stale cache |
| ack facts / attempt result | collector cursor / key+revision | acknowledgment of persisted/processed metadata; not GPU/SHM ack | duplicate no side effects; no blocking control; lost metadata explicit |
| stop / shutdown | authenticated RunId, coordinator | gate closure before Accepted(operation_id), neutral/drain separately bounded | run scoped incl transitional state, idempotent active operation; no auto-resume |
| import ready/closed | RunId+pool/resource ids, SDK/Capture | verified complete import/cleanup receipt; possible import recorded before descriptor | partial/unknown → Pending/Retired, no false close |
| role liveness | role+RunId, transport/coordinator | matching challenge/progress before old deadline; no other expiry extended | silence/half-open fault, no rearm after timeout |
| read_operation_status | RunId+OperationId, coordinator | Pending/Complete/Unclean/Expired, one immutable outcome per revision | safe repeat, no reexecution; external durable report after channels fail |

Shared gate rules §10.3: coordinator alone arms, matching owners latch inhibit, old deadlines checked before any renewal; hard inhibit and neutral/grant commit ordered under one lock, no external I/O. Old server attempt evidence does not authorize or disable an unrelated new scope except shared session fault. Multiple simultaneous prohibits preserve causes, one current revision invalidation, no stale ACK transferred to newer obligation. Resource lifetime §12.6.1 and external unresolved run §10.5.1; timeout/EOF/process exit alone not proof. Numeric deadlines/credits/age are candidate profiles; baseline variance and chosen budgets must be recorded before accepting comparisons.

| Review | Проектный ответ |
| --- | --- |
| R1 | §10.3 recognition/advance/commit |
| R2 | §10.3.1 reader progress |
| R3 | §12.6.1 GpuSessionOwner + dependency ledger |
| R4 | §11.6.1 neutral obligation + atomic acceptance |
| R5 | §11.2.1 AttemptKey and run STOP |
| R6 | §11.5.1 operation-specific validation |
| R7 | §11.4.1 verified RunCapabilities |
| R8 | §12.5.1 source deadline and DecisionId |
| R9 | §12.5.2 keyed stale drain |
| R10 | §10.5.1 IPC/SDK/external run/partial cleanup |
| R11 | §§12.2,12.5,12.8 correct payload/allocations, free H and credits |
| R12 | §7.1 bounded facts, loss detection, policy capability split |
| R13 | §10.7.1 isolated comparison series and acceptance |
| R14 | §10.7.2 singleton initial profile, future isolation/budget |

Повторное ревью 14.12.2026: 8 исходных замечаний сняты в пределах G1, 6 частично; Q1 P0 и Q2–Q7 P1. Снято означает достаточно проектного ответа, не implementation acceptance. Уточнения прошли целевое [третье ревью](ENVIRONMENT-ARCHITECTURE-REVIEW-3.md): все Q1–Q7 сняты для логического G1, не для реализации.

| Q | Проектный ответ / проверка |
| --- | --- |
| Q1 | §§10.3,10.6,10.6.1: active RpcKey/deadline before I/O, recognition under gate, expiry independent of timer; 99/100/105ms tests |
| Q2 | §§11.5,11.8,12.4,12.6.2,12.7: independent admission vs completion, E drain not detached H, symmetric HIP owner and partial close |
| Q3 | §§10.3,11.6.1: soft obligation stable id/min deadline, hard precedence, explicit physical Unknown |
| Q4 | §§11.5,11.9: preserve known result/Idle case, late committed grant delivery distinct from new commit/read |
| Q5 | §§10.5.1,12.3,12.4: local cancel only, per-slot exact receipt replay and Unknown fail-closed deadline |
| Q6 | §7.1: bounded authorization fact commit under gate, closed prefix/explicit loss, interval bounds and unknown tail |
| Q7 | §§9,10.7.1,13.1: separate logical approval, experimental authorization, physical choice/implementation |

### 13.1. Границы решений и план приёмки (Q7)

| Gate / этап | Что требуется для решения | Что разрешает отдельное согласование пользователя |
| --- | --- | --- |
| M−1.5.3 — логический контракт G1 | Целевое ревью Q1–Q7 без блокирующих противоречий; один env/producer/E=H=1; invariants, operation/ownership/failure semantics, candidate bounded profiles, test matrix and rejection rules | Принять логический проект. Это само по себе не выбор Tokio/IPC/чисел и не запуск экспериментов |
| M−1.5.4a — ограниченный сравнительный стенд | Принятый G1 и отдельное разрешение на реализацию/эксперименты | Deterministic models, loopback/fake transport, минимальные B0–B4 harness, только собственный Windows stand; без ML/G2+/multienv/production default changes |
| Выбор физического пути | Baseline variance; численные budgets согласованы до просмотра candidate comparisons; zero safety violations, comparable cadence/semantics, overhead and complexity report | Утвердить один executor/IPC, конкретные budgets/credits/codec и scope production integration либо продолжить ограниченное исследование |
| M−1.5.4b — реализация выбранного G1 | Отдельное решение по результатам 4a | Интегрировать один выбранный production path, сохранить legacy control and regressions, обновить actual protocol docs; не поддерживать два full stacks |
| M−1.5.5 / M−1.6 | Штатная Windows приёмка, сравнимые p50/p95/p99, fault tests, resource/pixel proofs; затем endurance и verified restart | Принять соответствующий этап отдельно. Дальнейший M0 только по ROADMAP |

Декомпозиция M−1.5.4a/b и открытие 4a согласованы D-015. Строки таблицы задают границы разрешений; 4b ещё не разрешён. B5/G2+ опциональны и требуют отдельного обоснования/разрешения. При отсутствии разрешения на 4a текущий этап заканчивается только утверждением логического контракта, а не выдуманным выбором по отсутствующим измерениям. Нет необходимости снова проектировать всю среду при успешном целевом ревью. P2: проверка version progress vs frame/time и singleton participant trust ограничены G1; реальный multi-env и shared GPU не условие приёмки.

Исходный код не изменён. Новых игровых замеров/сборок и независимого Luna review нет; Windows resource recovery proof и фактическое ускорение остаются открыты. M−1.5.3 принят D-015; следующий практический шаг — модели/loopback и B0 в 4a.
