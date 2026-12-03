#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <wchar.h>
#include <string.h>
#include "client_timing.h"
#include "shm_input_client.h"
#include "shm_input_protocol.h"
#include "shm_sdk_bootstrap.h"

#define CS16_INPUT_BITS 10u
#define CS16_INPUT_MASK ((1u << CS16_INPUT_BITS) - 1u)
/* GoldSrc kbutton_t stores two caller-supplied key identifiers per button. */
#define CS16_BUTTON_ID_BASE 22000
#define CS16_WATCHDOG_MS 180u

typedef void (__cdecl *ShmTimingMarkerCallback)(LONGLONG qpc, DWORD marker_id,
                                                BOOL known, uint64_t generation,
                                                uint64_t seq, uint32_t ack_flags,
                                                uint32_t mask);
typedef void (__cdecl *ShmTimingSessionCallback)(LONGLONG qpc, uint64_t session);

typedef int (__cdecl *ClientCmdFn)(char *command);
typedef int (__cdecl *AddCommandFn)(char *name, void (__cdecl *callback)(void));

typedef struct ShmInputState {
    HANDLE bootstrap_mapping;
    HANDLE mapping;
    HANDLE mutex;
    Cs16ShmHeader *header;
    Cs16ShmAck *acks;
    ClientCmdFn client_cmd;
    AddCommandFn add_command;
    uint64_t session;
    uint64_t generation;
    uint64_t last_seq;
    uint64_t last_generation;
    uint64_t pending_seq;
    uint64_t pending_generation;
    int64_t pending_publish_qpc;
    int64_t pending_read_qpc;
    uint32_t pending_mask;
    uint32_t pending_flags;
    uint32_t held_mask;
    BOOL failed;
    BOOL mutex_abandoned;
    int64_t last_publish_qpc;
    int64_t qpc_frequency;
    volatile LONG enabled;
    volatile LONG marker_seen;
    volatile LONG64 marker_apply_qpc;
    char marker_name[40];
    char poll_name[40];
    int64_t poll_queued_qpc;
    BOOL queue_poll_disabled;
    BOOL diagnostic_markers;
    volatile LONG diagnostic_marker_id;
    volatile LONG diagnostic_snapshot_valid;
    DWORD diagnostic_snapshot_owner;
    uint64_t diagnostic_snapshot_generation;
    uint64_t diagnostic_snapshot_seq;
    uint32_t diagnostic_snapshot_flags;
    uint32_t diagnostic_snapshot_mask;
} ShmInputState;

static ShmInputState g_shm = {0};
/* Initialization can retry before the writer creates the mailbox. */
static ShmTimingMarkerCallback g_timing_marker_callback;
static ShmTimingSessionCallback g_timing_session_callback;
static const char *const g_button_names[CS16_INPUT_BITS] = {
    "left", "right", "lookup", "lookdown", "forward", "back",
    "moveleft", "moveright", "jump", "duck"
};

static int64_t qpc_now(void)
{
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return value.QuadPart;
}

DWORD ShmInputDiagnosticLastMarkerId(void)
{
    return (DWORD)InterlockedCompareExchange(&g_shm.diagnostic_marker_id, 0, 0);
}

void ShmInputSetTimingCallbacks(ShmTimingMarkerCallback marker_callback,
                                ShmTimingSessionCallback session_callback)
{
    g_timing_marker_callback = marker_callback;
    g_timing_session_callback = session_callback;
}

static BOOL is_hex_session(const WCHAR *text, uint64_t *value)
{
    unsigned int i;
    uint64_t result = 0;
    for (i = 0; i < 16; ++i) {
        WCHAR c = text[i];
        unsigned int digit;
        if (c >= L'0' && c <= L'9') digit = (unsigned int)(c - L'0');
        else if (c >= L'a' && c <= L'f') digit = 10u + (unsigned int)(c - L'a');
        else return FALSE;
        result = (result << 4) | digit;
    }
    if (text[16] != L'\0') return FALSE;
    *value = result;
    return result != 0;
}

static BOOL is_executable_address(HMODULE module, uint32_t address)
{
    MEMORY_BASIC_INFORMATION mbi;
    BYTE *base = (BYTE *)module;
    PIMAGE_DOS_HEADER dos;
    PIMAGE_NT_HEADERS32 nt;
    DWORD image_size;
    BYTE *pointer = (BYTE *)(uintptr_t)address;
    DWORD protection;
    if (module == NULL || address == 0) return FALSE;
    dos = (PIMAGE_DOS_HEADER)base;
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return FALSE;
    nt = (PIMAGE_NT_HEADERS32)(base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return FALSE;
    image_size = nt->OptionalHeader.SizeOfImage;
    if (pointer < base || pointer >= base + image_size) return FALSE;
    if (VirtualQuery(pointer, &mbi, sizeof(mbi)) != sizeof(mbi) || mbi.State != MEM_COMMIT)
        return FALSE;
    protection = mbi.Protect & 0xffu;
    return protection == PAGE_EXECUTE || protection == PAGE_EXECUTE_READ ||
           protection == PAGE_EXECUTE_READWRITE || protection == PAGE_EXECUTE_WRITECOPY;
}

static BOOL try_lock(void)
{
    DWORD result;
    if (g_shm.mutex == NULL) return FALSE;
    result = WaitForSingleObject(g_shm.mutex, 0);
    if (result == WAIT_OBJECT_0) return TRUE;
    if (result == WAIT_ABANDONED) {
        g_shm.mutex_abandoned = TRUE;
        return TRUE;
    }
    return FALSE;
}

static void queue_key_changes(uint32_t desired)
{
    unsigned int i;
    char command[64];
    uint32_t changes = g_shm.held_mask ^ desired;
    for (i = 0; i < CS16_INPUT_BITS; ++i) {
        uint32_t bit = 1u << i;
        if ((changes & bit) == 0) continue;
        _snprintf(command, sizeof(command), "%c%s %u\n",
                  (desired & bit) ? '+' : '-', g_button_names[i],
                  CS16_BUTTON_ID_BASE + (int)i);
        command[sizeof(command) - 1] = '\0';
        g_shm.client_cmd(command);
    }
    g_shm.held_mask = desired;
}

static void __cdecl marker_callback(void)
{
    int64_t now = qpc_now();
    InterlockedExchange64(&g_shm.marker_apply_qpc, now);
    if (g_shm.diagnostic_markers) {
        DWORD marker_id = (DWORD)InterlockedIncrement(&g_shm.diagnostic_marker_id);
        BOOL known;
        if (marker_id == 0)
            marker_id = (DWORD)InterlockedIncrement(&g_shm.diagnostic_marker_id);
        known = InterlockedCompareExchange(&g_shm.diagnostic_snapshot_valid, 0, 0) != 0 &&
                g_shm.diagnostic_snapshot_owner == GetCurrentThreadId();
        g_timing_marker_callback(now, marker_id, known,
            known ? g_shm.diagnostic_snapshot_generation : 0,
            known ? g_shm.diagnostic_snapshot_seq : 0,
            known ? g_shm.diagnostic_snapshot_flags : 0,
            known ? g_shm.diagnostic_snapshot_mask : 0);
        InterlockedExchange(&g_shm.diagnostic_snapshot_valid, 0);
    }
    InterlockedExchange(&g_shm.marker_seen, 1);
}

/* Caller owns the mailbox mutex. No shared field is written by the marker. */
static void record_ack(uint32_t flags, int64_t applied)
{
    uint64_t index = g_shm.header->ack_written;
    Cs16ShmAck *ack = &g_shm.acks[index % CS16_SHM_ACK_CAPACITY];
    ack->seq = g_shm.pending_seq;
    ack->generation = g_shm.pending_generation;
    ack->publish_qpc = g_shm.pending_publish_qpc;
    ack->read_qpc = g_shm.pending_read_qpc;
    ack->apply_qpc = applied;
    ack->mask = g_shm.pending_mask;
    ack->flags = flags;
    if (applied != 0) g_shm.header->applied_mask = g_shm.pending_mask;
    g_shm.header->ack_written = index + 1;
}

static void set_pending(uint64_t seq, uint64_t generation, int64_t published,
                        int64_t now, uint32_t desired, uint32_t flags)
{
    g_shm.pending_seq = seq;
    g_shm.pending_generation = generation;
    g_shm.pending_publish_qpc = published;
    g_shm.pending_read_qpc = now;
    g_shm.pending_mask = desired;
    g_shm.pending_flags = flags;
    InterlockedExchange(&g_shm.marker_seen, 0);
}

static BOOL expired(int64_t now, int64_t published)
{
    return published > 0 && now >= published &&
           now - published > (g_shm.qpc_frequency * CS16_WATCHDOG_MS) / 1000;
}

static BOOL validate_header(Cs16ShmHeader *header, uint64_t session)
{
    return header != NULL && header->magic == CS16_SHM_MAGIC &&
           header->abi == CS16_SHM_ABI && header->bytes == CS16_SHM_TOTAL_BYTES &&
           header->client_pid == GetCurrentProcessId() && header->session == session;
}

static void poll_mailbox(int64_t now);

static void use_callback_poll(enum ShmPollFallbackReason reason, int64_t now)
{
    g_shm.queue_poll_disabled = TRUE;
    g_shm.poll_queued_qpc = 0;
    ClientTimingRecordShmFallback(reason, now);
}

static void __cdecl poll_callback(void)
{
    if (!ShmInputEnabled() || g_shm.queue_poll_disabled || g_shm.poll_queued_qpc == 0) return;
    int64_t now = qpc_now();
    if (expired(now, g_shm.poll_queued_qpc)) {
        use_callback_poll(SHM_POLL_QUEUE_TIMEOUT, now);
        return;
    }
    g_shm.poll_queued_qpc = 0;
    poll_mailbox(now);
}

BOOL ShmInputInitialize(void)
{
    WCHAR env[32];
    WCHAR mapping_name[96];
    WCHAR mutex_name[96];
    WCHAR bootstrap_name[96];
    uint64_t session;
    BOOL poll_registered;
    ShmSdkBootstrap *bootstrap;
    HMODULE engine;
    DWORD length = GetEnvironmentVariableW(L"CS16_CAPTURE_SHM_SESSION", env, ARRAYSIZE(env));
    if (length == 0) return FALSE;
    if (length != 16 || !is_hex_session(env, &session)) return FALSE;

    _snwprintf(mapping_name, ARRAYSIZE(mapping_name), L"Local\\CS16AI.Input.%016llx",
               (unsigned long long)session);
    _snwprintf(mutex_name, ARRAYSIZE(mutex_name), L"Local\\CS16AI.Input.Lock.%016llx",
               (unsigned long long)session);
    _snwprintf(bootstrap_name, ARRAYSIZE(bootstrap_name), L"Local\\CS16AI.InputInit.%016llx",
               (unsigned long long)session);
    g_shm.bootstrap_mapping = OpenFileMappingW(FILE_MAP_READ, FALSE, bootstrap_name);
    if (g_shm.bootstrap_mapping == NULL) goto fail;
    bootstrap = (ShmSdkBootstrap *)MapViewOfFile(g_shm.bootstrap_mapping, FILE_MAP_READ, 0, 0,
                                                   sizeof(*bootstrap));
    if (bootstrap == NULL) goto fail;
    engine = GetModuleHandleW(L"hw.dll");
    if (bootstrap->magic != SHM_SDK_BOOTSTRAP_MAGIC || bootstrap->version != SHM_SDK_BOOTSTRAP_VERSION ||
        bootstrap->bytes != sizeof(*bootstrap) || bootstrap->game_pid != GetCurrentProcessId() ||
        bootstrap->session != session || !is_executable_address(engine, bootstrap->client_cmd) ||
        !is_executable_address(engine, bootstrap->add_command)) {
        UnmapViewOfFile(bootstrap);
        goto fail;
    }
    g_shm.client_cmd = (ClientCmdFn)(uintptr_t)bootstrap->client_cmd;
    g_shm.add_command = (AddCommandFn)(uintptr_t)bootstrap->add_command;
    UnmapViewOfFile(bootstrap);

    g_shm.mapping = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, mapping_name);
    if (g_shm.mapping == NULL) goto fail;
    g_shm.header = (Cs16ShmHeader *)MapViewOfFile(g_shm.mapping, FILE_MAP_READ | FILE_MAP_WRITE,
                                                  0, 0, CS16_SHM_TOTAL_BYTES);
    if (!validate_header(g_shm.header, session)) goto fail;
    g_shm.acks = (Cs16ShmAck *)((BYTE *)g_shm.header + CS16_SHM_HEADER_BYTES);
    g_shm.mutex = OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutex_name);
    if (g_shm.mutex == NULL) goto fail;
    g_shm.session = session;
    g_shm.diagnostic_markers =
        g_timing_marker_callback != NULL && g_timing_session_callback != NULL;
    g_shm.generation = g_shm.header->generation;
    QueryPerformanceFrequency((LARGE_INTEGER *)&g_shm.qpc_frequency);
    _snprintf(g_shm.marker_name, sizeof(g_shm.marker_name), "cs16_ack_%016llx",
              (unsigned long long)session);
    g_shm.marker_name[sizeof(g_shm.marker_name) - 1] = '\0';
    _snprintf(g_shm.poll_name, sizeof(g_shm.poll_name), "cs16_poll_%016llx",
              (unsigned long long)session);
    if (!try_lock()) goto fail;
    if (!validate_header(g_shm.header, session)) {
        ReleaseMutex(g_shm.mutex);
        goto fail;
    }
    if (g_shm.add_command(g_shm.marker_name, marker_callback) == 0) {
        ReleaseMutex(g_shm.mutex);
        goto fail;
    }
    poll_registered = g_shm.add_command(g_shm.poll_name, poll_callback) != 0;
    g_shm.header->status = g_shm.mutex_abandoned ? 2u : 1u;
    ReleaseMutex(g_shm.mutex);
    if (!poll_registered)
        use_callback_poll(SHM_POLL_REGISTRATION_FAILED, qpc_now());
    InterlockedExchange(&g_shm.enabled, 1);
    if (g_shm.diagnostic_markers)
        g_timing_session_callback(qpc_now(), g_shm.session);
    return TRUE;

fail:
    ShmInputShutdown();
    return FALSE;
}

BOOL ShmInputEnabled(void)
{
    return InterlockedCompareExchange(&g_shm.enabled, 0, 0) != 0;
}

void ShmInputPoll(void)
{
    char command[48];
    if (!ShmInputEnabled() || g_shm.failed) return;
    int64_t now = qpc_now();
    if (!g_shm.queue_poll_disabled) {
        if (g_shm.poll_queued_qpc == 0) {
            _snprintf(command, sizeof(command), "%s\n", g_shm.poll_name);
            g_shm.poll_queued_qpc = now;
            g_shm.client_cmd(command);
            return;
        }
        /* A missing poll must not disable the existing release watchdog. */
        if (g_shm.held_mask != 0 && expired(now, g_shm.last_publish_qpc))
            use_callback_poll(SHM_POLL_LEASE_EXPIRED, now);
        else if (expired(now, g_shm.poll_queued_qpc))
            use_callback_poll(SHM_POLL_QUEUE_TIMEOUT, now);
        else
            return;
    }
    poll_mailbox(now);
}

static void poll_mailbox(int64_t now)
{
    int64_t published;
    uint64_t seq, generation;
    uint32_t desired, release_flags = 0;
    if (!ShmInputEnabled() || g_shm.failed) return;
    if (!try_lock()) {
        /* Release even if a stalled writer is holding the mutex. If that
           happens the shared acknowledgement itself is unavailable. */
        if (g_shm.held_mask != 0 && expired(now, g_shm.last_publish_qpc)) {
            g_shm.failed = TRUE;
            queue_key_changes(0);
        }
        return;
    }
    if (!validate_header(g_shm.header, g_shm.session)) {
        ReleaseMutex(g_shm.mutex);
        g_shm.failed = TRUE;
        queue_key_changes(0);
        return;
    }
    if (g_shm.mutex_abandoned || g_shm.header->status != 1) {
        if (g_shm.last_seq != 0) {
            set_pending(g_shm.last_seq, g_shm.last_generation, g_shm.last_publish_qpc,
                        now, 0, CS16_SHM_ACK_RECOVERY_RELEASE);
            record_ack(CS16_SHM_ACK_RECOVERY_RELEASE, 0);
        }
        g_shm.header->status = 2;
        ReleaseMutex(g_shm.mutex);
        g_shm.failed = TRUE;
        queue_key_changes(0);
        return;
    }
    ++g_shm.header->polls;
    if (g_shm.pending_seq != 0) {
        if (InterlockedExchange(&g_shm.marker_seen, 0) != 0) {
            int64_t applied = InterlockedCompareExchange64(&g_shm.marker_apply_qpc, 0, 0);
            record_ack(g_shm.pending_flags, applied);
            g_shm.pending_seq = 0;
        } else if (expired(now, g_shm.pending_read_qpc)) {
            /* A late marker cannot become the ACK of a later command.
               Close this diagnostic session after requesting neutral. */
            g_shm.pending_mask = 0;
            record_ack(CS16_SHM_ACK_TIMEOUT_RELEASE, 0);
            ++g_shm.header->timeouts;
            g_shm.header->status = 2;
            ReleaseMutex(g_shm.mutex);
            g_shm.failed = TRUE;
            queue_key_changes(0);
            return;
        } else {
            ReleaseMutex(g_shm.mutex);
            return;
        }
    }

    seq = g_shm.header->seq;
    generation = g_shm.header->generation;
    published = g_shm.header->publish_qpc;
    desired = g_shm.header->mask;
    if (generation > g_shm.generation) {
        g_shm.generation = generation;
        if (g_shm.held_mask != 0) release_flags = CS16_SHM_ACK_GENERATION_RELEASE;
    }
    if (release_flags == 0 && g_shm.header->enabled == 1 &&
        desired <= CS16_INPUT_MASK && seq > g_shm.last_seq &&
        generation == g_shm.generation && published > 0 && published <= now &&
        !expired(now, published)) {
        g_shm.header->skipped += seq - g_shm.last_seq - 1;
        g_shm.last_seq = seq;
        g_shm.last_generation = generation;
        g_shm.last_publish_qpc = published;
        set_pending(seq, generation, published, now, desired, CS16_SHM_ACK_APPLIED);
        record_ack(CS16_SHM_ACK_READ, 0);
    } else {
        if (release_flags == 0 && g_shm.held_mask != 0 && expired(now, g_shm.last_publish_qpc)) {
            release_flags = CS16_SHM_ACK_TIMEOUT_RELEASE;
            ++g_shm.header->timeouts;
        }
        if (release_flags == 0) {
            ReleaseMutex(g_shm.mutex);
            return;
        }
        desired = 0;
        set_pending(g_shm.last_seq, g_shm.last_generation, g_shm.last_publish_qpc,
                    now, desired, release_flags);
    }
    ReleaseMutex(g_shm.mutex);

    queue_key_changes(desired);
    if (g_shm.diagnostic_markers) {
        InterlockedExchange(&g_shm.diagnostic_snapshot_valid, 0);
        g_shm.diagnostic_snapshot_owner = GetCurrentThreadId();
        g_shm.diagnostic_snapshot_generation = g_shm.pending_generation;
        g_shm.diagnostic_snapshot_seq = g_shm.pending_seq;
        g_shm.diagnostic_snapshot_flags = g_shm.pending_flags;
        g_shm.diagnostic_snapshot_mask = g_shm.pending_mask;
        MemoryBarrier();
        InterlockedExchange(&g_shm.diagnostic_snapshot_valid,
                            g_shm.pending_seq != 0 ? 1 : 0);
    }
    char marker[64];
    _snprintf(marker, sizeof(marker), "%s\n", g_shm.marker_name);
    marker[sizeof(marker) - 1] = '\0';
    g_shm.client_cmd(marker);
}

void ShmInputShutdown(void)
{
    if (g_shm.held_mask != 0 && g_shm.client_cmd != NULL) queue_key_changes(0);
    InterlockedExchange(&g_shm.enabled, 0);
    if (g_shm.header != NULL) UnmapViewOfFile(g_shm.header);
    if (g_shm.mapping != NULL) CloseHandle(g_shm.mapping);
    if (g_shm.bootstrap_mapping != NULL) CloseHandle(g_shm.bootstrap_mapping);
    if (g_shm.mutex != NULL) CloseHandle(g_shm.mutex);
    memset(&g_shm, 0, sizeof(g_shm));
}
