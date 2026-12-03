#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "MinHook.h"
#include "client_timing.h"
#include "shm_input_client.h"

#define CLIENT_TIMING_CAPACITY 1000000u
#define CLIENT_TIMING_VERSION 1u
#define CLIENT_TIMING_MAGIC "CS16CTM1"
#define SHM_TIMING_MARKER_UNKNOWN 0x80000000u

enum ClientTimingRecordFlags {
    CLIENT_RECORD_HAS_VIEW_ANGLES = 1,
};

#pragma pack(push, 8)
typedef struct ClientTimingHeader {
    char magic[8];
    DWORD version;
    DWORD header_bytes;
    DWORD record_bytes;
    DWORD capacity;
    volatile LONG published_records;
    volatile LONG next_record;
    volatile LONG dropped_records;
    volatile LONG exports_found;
    volatile LONG hooks_installed;
    volatile LONG setup_error;
    DWORD process_id;
    DWORD flags;
    ULONGLONG qpc_frequency;
} ClientTimingHeader;

typedef struct ClientTimingRecord {
    volatile LONG committed;
    DWORD event;
    DWORD thread_id;
    DWORD flags;
    LONGLONG qpc_start;
    LONGLONG qpc_end;
    float view_angles[3];
} ClientTimingRecord;
#pragma pack(pop)

_Static_assert(sizeof(ClientTimingHeader) == 64, "client timing header layout");
_Static_assert(sizeof(ClientTimingRecord) == 48, "client timing record layout");

/*
 * Valve's x86 client DLL callbacks use the default C calling convention.
 * Only the ABI-stable ref_params prefix is named here because the hook reads
 * just viewangles. Entity/client data payloads are intentionally opaque.
 */
typedef struct RefParamsPrefix {
    float vieworg[3];
    float viewangles[3];
} RefParamsPrefix;

/* Valve common/usercmd.h: short lerp_msec, byte msec, then aligned vec3_t viewangles. */
typedef struct UserCmdPrefix {
    short lerp_msec;
    BYTE msec;
    float viewangles[3];
    float forwardmove;
    float sidemove;
    float upmove;
    BYTE lightlevel;
    unsigned short buttons;
} UserCmdPrefix;

_Static_assert(offsetof(RefParamsPrefix, viewangles) == 12,
               "Valve ref_params viewangles prefix layout");
_Static_assert(offsetof(UserCmdPrefix, viewangles) == 4,
               "Valve usercmd viewangles prefix layout");
_Static_assert(offsetof(UserCmdPrefix, forwardmove) == 16,
               "Valve usercmd forwardmove offset");
_Static_assert(offsetof(UserCmdPrefix, sidemove) == 20,
               "Valve usercmd sidemove offset");
_Static_assert(offsetof(UserCmdPrefix, upmove) == 24,
               "Valve usercmd upmove offset");
_Static_assert(offsetof(UserCmdPrefix, buttons) == 30,
               "Valve usercmd buttons offset");

typedef void (__cdecl *CalcRefdefFn)(RefParamsPrefix *params);
typedef void (__cdecl *ProcessPlayerStateFn)(void *destination, const void *source);
typedef void (__cdecl *TransferLocalOverridesFn)(void *state, const void *client);
typedef void (__cdecl *PostRunCmdFn)(void *from, void *to, void *command,
                                     int runfuncs, double time, unsigned int random_seed);
typedef void (__cdecl *CreateMoveFn)(float frametime, UserCmdPrefix *command, int active);

enum CreateMoveRecordFlags {
    CLIENT_RECORD_CREATE_MOVE_VALID_ANGLES = 1,
    CLIENT_RECORD_CREATE_MOVE_ACTIVE = 2,
    CLIENT_RECORD_CREATE_MOVE_FOREGROUND = 4,
    CLIENT_RECORD_DIRECT_MOVEMENT_VALID = 1,
    CLIENT_RECORD_DIRECT_MOVEMENT_ACTIVE = 2,
    CLIENT_RECORD_E1_ACTIVE = 1u << 16,
    CLIENT_RECORD_E1_COMMAND_VALID = 1u << 17,
};

/* Implemented by shm_input_client.c. Calls are made only while tracing. */
extern DWORD ShmInputDiagnosticLastMarkerId(void);
extern void ShmInputSetTimingCallbacks(
    void (__cdecl *marker_callback)(LONGLONG, DWORD, BOOL, uint64_t, uint64_t,
                                    uint32_t, uint32_t),
    void (__cdecl *session_callback)(LONGLONG, uint64_t));
static void __cdecl client_timing_record_shm_session(LONGLONG qpc, uint64_t session);
static void __cdecl client_timing_record_shm_marker(LONGLONG qpc, DWORD marker_id,
                                                      BOOL known, uint64_t generation,
                                                      uint64_t seq, uint32_t ack_flags,
                                                      uint32_t mask);

typedef struct ClientTimingState {
    HANDLE file;
    HANDLE mapping;
    BYTE *view;
    ClientTimingHeader *header;
    ClientTimingRecord *records;
    volatile LONG initialized;
    volatile LONG flushed;
    volatile LONG active_writers;
    volatile LONG refdef_state;
    volatile LONG process_state_state;
    volatile LONG transfer_state;
    volatile LONG post_run_cmd_state;
    volatile LONG create_move_state;
    BOOL post_run_cmd_enabled;
    BOOL create_move_enabled;
    BOOL direct_movement_enabled;
    BOOL shm_requested;
    BOOL m15_markers_enabled;
    CalcRefdefFn original_refdef;
    ProcessPlayerStateFn original_process_state;
    TransferLocalOverridesFn original_transfer;
    PostRunCmdFn original_post_run_cmd;
    CreateMoveFn original_create_move;
} ClientTimingState;

static ClientTimingState g_client_timing = {0};
#if defined(_MSC_VER)
static __declspec(thread) DWORD g_e1_command_sequence;
#else
static __thread DWORD g_e1_command_sequence;
#endif

static void store_u32_payload(float *slot, uint32_t value)
{
    memcpy(slot, &value, sizeof(value));
}

static void copy_create_move_payload(UserCmdPrefix *command, int active,
                                     float angles[3], float movement[3],
                                     DWORD *flags, DWORD *movement_flags)
{
    if (active) *flags |= CLIENT_RECORD_CREATE_MOVE_ACTIVE;
    if (command == NULL) return;
    angles[0] = command->viewangles[0];
    angles[1] = command->viewangles[1];
    *flags |= CLIENT_RECORD_CREATE_MOVE_VALID_ANGLES;
    movement[0] = command->forwardmove;
    movement[1] = command->sidemove;
    movement[2] = command->upmove;
    *movement_flags |= CLIENT_RECORD_DIRECT_MOVEMENT_VALID;
    *movement_flags |= (DWORD)command->buttons << 8;
    if (active) *movement_flags |= CLIENT_RECORD_DIRECT_MOVEMENT_ACTIVE;
}

static LONGLONG qpc_now(void)
{
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return value.QuadPart;
}

static void try_publish_records(LONG ticket)
{
    ClientTimingHeader *header = g_client_timing.header;
    if (header == NULL) return;

    for (;;) {
        LONG published = InterlockedCompareExchange(&header->published_records, 0, 0);
        if ((DWORD)published >= header->capacity) return;
        if (InterlockedCompareExchange(&g_client_timing.records[published].committed, 0, 0) == 0) {
            return;
        }
        if (InterlockedCompareExchange(&header->published_records, published + 1, published) == published) {
            if (published >= ticket) return;
        }
    }
}

static void record_event(DWORD event, LONGLONG started, LONGLONG ended,
                         DWORD flags, const float *angles)
{
    ClientTimingHeader *header = g_client_timing.header;
    LONG ticket;
    ClientTimingRecord *record = NULL;
    if (header == NULL) return;
    InterlockedIncrement(&g_client_timing.active_writers);
    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) goto done;

    ticket = InterlockedIncrement(&header->next_record) - 1;
    if ((DWORD)ticket >= header->capacity) {
        InterlockedIncrement(&header->dropped_records);
        goto done;
    }

    record = &g_client_timing.records[ticket];
    record->event = event;
    record->thread_id = GetCurrentThreadId();
    record->flags = flags;
    record->qpc_start = started;
    record->qpc_end = ended;
    if (angles != NULL) memcpy(record->view_angles, angles, sizeof(record->view_angles));
    MemoryBarrier();
    InterlockedExchange(&record->committed, 1);
    try_publish_records(ticket);
done:
    InterlockedDecrement(&g_client_timing.active_writers);
}

static void __cdecl hooked_calc_refdef(RefParamsPrefix *params)
{
    float angles[3] = {0.0f, 0.0f, 0.0f};
    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) {
        if (g_client_timing.original_refdef != NULL) g_client_timing.original_refdef(params);
        return;
    }
    LONGLONG started = qpc_now();
    if (params != NULL) {
        angles[0] = params->viewangles[0];
        angles[1] = params->viewangles[1];
        angles[2] = params->viewangles[2];
    }
    if (g_client_timing.original_refdef != NULL) {
        g_client_timing.original_refdef(params);
    }
    if (params != NULL) {
        angles[0] = params->viewangles[0];
        angles[1] = params->viewangles[1];
        angles[2] = params->viewangles[2];
    }
    record_event(CLIENT_EVENT_REFDEF, started, qpc_now(),
                 params != NULL ? CLIENT_RECORD_HAS_VIEW_ANGLES : 0, angles);
}

static void __cdecl hooked_process_player_state(void *destination, const void *source)
{
    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) {
        if (g_client_timing.original_process_state != NULL)
            g_client_timing.original_process_state(destination, source);
        return;
    }
    LONGLONG started = qpc_now();
    if (g_client_timing.original_process_state != NULL) {
        g_client_timing.original_process_state(destination, source);
    }
    record_event(CLIENT_EVENT_PROCESS_PLAYER_STATE, started, qpc_now(), 0, NULL);
}

static void __cdecl hooked_transfer_local_overrides(void *state, const void *client)
{
    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) {
        if (g_client_timing.original_transfer != NULL)
            g_client_timing.original_transfer(state, client);
        return;
    }
    LONGLONG started = qpc_now();
    if (g_client_timing.original_transfer != NULL) {
        g_client_timing.original_transfer(state, client);
    }
    record_event(CLIENT_EVENT_TXFER_LOCAL_OVERRIDES, started, qpc_now(), 0, NULL);
}

static void __cdecl hooked_post_run_cmd(void *from, void *to, void *command,
                                        int runfuncs, double time,
                                        unsigned int random_seed)
{
    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) {
        if (g_client_timing.original_post_run_cmd != NULL)
            g_client_timing.original_post_run_cmd(from, to, command, runfuncs, time, random_seed);
        return;
    }
    LONGLONG started = qpc_now();
    if (g_client_timing.original_post_run_cmd != NULL) {
        g_client_timing.original_post_run_cmd(from, to, command, runfuncs, time, random_seed);
    }
    record_event(CLIENT_EVENT_POST_RUN_CMD, started, qpc_now(), 0, NULL);
}

static void __cdecl hooked_create_move(float frametime, UserCmdPrefix *command, int active)
{
    LONGLONG started;
    LONGLONG ended;
    float values[3] = {0.0f, 0.0f, frametime};
    float movement[3] = {0.0f, 0.0f, 0.0f};
    DWORD flags = 0;
    DWORD movement_flags = 0;
    HWND foreground;
    DWORD foreground_process = 0;
    DWORD e1_command_sequence = 0;
    DWORD e1_entry_marker = 0;
    DWORD e1_exit_marker = 0;

    if (InterlockedCompareExchange(&g_client_timing.flushed, 0, 0) != 0) {
        if (g_client_timing.original_create_move != NULL)
            g_client_timing.original_create_move(frametime, command, active);
        return;
    }
    started = qpc_now();
    if (g_client_timing.m15_markers_enabled) {
        float edge[3];
        e1_command_sequence = ++g_e1_command_sequence;
        e1_entry_marker = ShmInputDiagnosticLastMarkerId();
        store_u32_payload(&edge[0], e1_entry_marker);
        edge[1] = 0.0f;
        edge[2] = 0.0f;
        record_event(CLIENT_EVENT_E1_BEGIN, started, started, e1_command_sequence, edge);
    }
    if (g_client_timing.original_create_move != NULL)
        g_client_timing.original_create_move(frametime, command, active);
    ended = qpc_now();

    if (g_client_timing.m15_markers_enabled) {
        float edge[3] = {0.0f, 0.0f, 0.0f};
        float state[3] = {0.0f, 0.0f, 0.0f};
        DWORD button_flags = 0;
        e1_exit_marker = ShmInputDiagnosticLastMarkerId();
        if (command != NULL) {
            edge[1] = command->viewangles[0];
            edge[2] = command->viewangles[1];
            state[0] = command->forwardmove;
            state[1] = command->sidemove;
            state[2] = command->upmove;
            button_flags |= command->buttons;
            button_flags |= CLIENT_RECORD_E1_COMMAND_VALID;
        }
        if (active) button_flags |= CLIENT_RECORD_E1_ACTIVE;
        copy_create_move_payload(command, active, values, movement,
                                 &flags, &movement_flags);
        store_u32_payload(&edge[0], e1_exit_marker);
        record_event(CLIENT_EVENT_E1_END, ended, ended, e1_command_sequence, edge);
        record_event(CLIENT_EVENT_E1_STATE, ended, ended, e1_command_sequence, state);
        {
            float button_payload[3] = {0.0f, 0.0f, 0.0f};
            store_u32_payload(&button_payload[0], e1_command_sequence);
            record_event(CLIENT_EVENT_E1_BUTTONS, ended, ended, button_flags,
                         button_payload);
        }
    }
    if (g_client_timing.shm_requested) ShmInputPoll();

    if (!g_client_timing.m15_markers_enabled)
        copy_create_move_payload(command, active, values, movement,
                                 &flags, &movement_flags);
    foreground = GetForegroundWindow();
    if (foreground != NULL) GetWindowThreadProcessId(foreground, &foreground_process);
    if (foreground_process == GetCurrentProcessId())
        flags |= CLIENT_RECORD_CREATE_MOVE_FOREGROUND;
    if (g_client_timing.create_move_enabled)
        record_event(CLIENT_EVENT_CREATE_MOVE, started, ended, flags, values);
    if (g_client_timing.direct_movement_enabled)
        record_event(CLIENT_EVENT_DIRECT_MOVEMENT, started, ended,
                     movement_flags, movement);
}

static void install_callback(HMODULE client, const char *name, LPVOID detour,
                             volatile LONG *state, LPVOID *original, LONG flag)
{
    LPVOID target;
    MH_STATUS status;
    ClientTimingHeader *header = g_client_timing.header;

    if (InterlockedCompareExchange(state, 0, 0) != 0) return;
    target = (LPVOID)GetProcAddress(client, name);
    if (target == NULL) {
        if (header != NULL) InterlockedOr(&header->setup_error, (LONG)flag);
        InterlockedExchange(state, -1);
        return;
    }
    if (header != NULL) InterlockedOr(&header->exports_found, (LONG)flag);

    status = MH_CreateHook(target, detour, original);
    if (status == MH_OK) status = MH_EnableHook(target);
    if (status == MH_OK) {
        InterlockedOr(state, 1);
        if (header != NULL) InterlockedOr(&header->hooks_installed, (LONG)flag);
    } else {
        if (header != NULL) InterlockedOr(&header->setup_error, (LONG)(flag << 16));
        InterlockedExchange(state, -1);
    }
}

void ClientTimingInitialize(void)
{
    WCHAR path[MAX_PATH];
    DWORD path_length;
    LARGE_INTEGER size;
    LARGE_INTEGER frequency;
    HANDLE file;
    HANDLE mapping;
    BYTE *view;
    DWORD post_run_cmd_length;
    WCHAR post_run_cmd[8];
    DWORD create_move_length;
    WCHAR create_move[8];
    DWORD direct_movement_length;
    WCHAR direct_movement[8];
    DWORD m15_markers_length;
    WCHAR m15_markers[8];

    if (InterlockedCompareExchange(&g_client_timing.initialized, 1, 0) != 0) return;
    g_client_timing.shm_requested =
        GetEnvironmentVariableW(L"CS16_CAPTURE_SHM_SESSION", NULL, 0) == 17;
    path_length = GetEnvironmentVariableW(L"CS16_CAPTURE_CLIENT_TIMING", path, ARRAYSIZE(path));
    if (path_length == 0 || path_length >= ARRAYSIZE(path)) {
        InterlockedExchange(&g_client_timing.initialized, 2);
        return;
    }

    size.QuadPart = sizeof(ClientTimingHeader) +
                    (ULONGLONG)CLIENT_TIMING_CAPACITY * sizeof(ClientTimingRecord);
    file = CreateFileW(path, GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ, NULL,
                       CREATE_NEW, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        OutputDebugStringW(L"CS16 client timing: could not create requested log file\n");
        InterlockedExchange(&g_client_timing.initialized, -1);
        return;
    }
    if (!SetFilePointerEx(file, size, NULL, FILE_BEGIN) || !SetEndOfFile(file)) {
        CloseHandle(file);
        OutputDebugStringW(L"CS16 client timing: could not preallocate log file\n");
        InterlockedExchange(&g_client_timing.initialized, -1);
        return;
    }
    mapping = CreateFileMappingW(file, NULL, PAGE_READWRITE, 0, 0, NULL);
    if (mapping == NULL) {
        CloseHandle(file);
        OutputDebugStringW(L"CS16 client timing: could not map log file\n");
        InterlockedExchange(&g_client_timing.initialized, -1);
        return;
    }
    view = (BYTE *)MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, 0);
    if (view == NULL) {
        CloseHandle(mapping);
        CloseHandle(file);
        OutputDebugStringW(L"CS16 client timing: could not map log view\n");
        InterlockedExchange(&g_client_timing.initialized, -1);
        return;
    }

    memset(view, 0, (size_t)size.QuadPart);
    g_client_timing.file = file;
    g_client_timing.mapping = mapping;
    g_client_timing.view = view;
    g_client_timing.header = (ClientTimingHeader *)view;
    g_client_timing.records = (ClientTimingRecord *)(view + sizeof(ClientTimingHeader));
    QueryPerformanceFrequency(&frequency);
    memcpy(g_client_timing.header->magic, CLIENT_TIMING_MAGIC, 8);
    g_client_timing.header->version = CLIENT_TIMING_VERSION;
    g_client_timing.header->header_bytes = sizeof(ClientTimingHeader);
    g_client_timing.header->record_bytes = sizeof(ClientTimingRecord);
    g_client_timing.header->capacity = CLIENT_TIMING_CAPACITY;
    g_client_timing.header->process_id = GetCurrentProcessId();
    g_client_timing.header->qpc_frequency = (ULONGLONG)frequency.QuadPart;

    post_run_cmd_length = GetEnvironmentVariableW(
        L"CS16_CAPTURE_CLIENT_TIMING_POSTRUNCMD", post_run_cmd, ARRAYSIZE(post_run_cmd));
    g_client_timing.post_run_cmd_enabled =
        post_run_cmd_length > 0 && post_run_cmd_length < ARRAYSIZE(post_run_cmd) &&
        (post_run_cmd[0] == L'1' || post_run_cmd[0] == L'y' || post_run_cmd[0] == L'Y');
    if (g_client_timing.post_run_cmd_enabled) {
        g_client_timing.header->flags |= CLIENT_TIMING_FLAG_POST_RUN_CMD_ENABLED;
    }
    create_move_length = GetEnvironmentVariableW(
        L"CS16_CAPTURE_CLIENT_TIMING_CREATEMOVE", create_move, ARRAYSIZE(create_move));
    g_client_timing.create_move_enabled =
        create_move_length > 0 && create_move_length < ARRAYSIZE(create_move) &&
        (create_move[0] == L'1' || create_move[0] == L'y' || create_move[0] == L'Y');
    if (g_client_timing.create_move_enabled)
        g_client_timing.header->flags |= CLIENT_TIMING_FLAG_CREATE_MOVE_ENABLED;
    direct_movement_length = GetEnvironmentVariableW(
        L"CS16_CAPTURE_DIRECT_MOVEMENT", direct_movement, ARRAYSIZE(direct_movement));
    g_client_timing.direct_movement_enabled =
        direct_movement_length > 0 && direct_movement_length < ARRAYSIZE(direct_movement) &&
        (direct_movement[0] == L'1' || direct_movement[0] == L'y' || direct_movement[0] == L'Y');
    if (g_client_timing.direct_movement_enabled)
        g_client_timing.header->flags |= CLIENT_TIMING_FLAG_DIRECT_MOVEMENT_ENABLED;
    m15_markers_length = GetEnvironmentVariableW(
        L"CS16_CAPTURE_M15_MARKERS", m15_markers, ARRAYSIZE(m15_markers));
    g_client_timing.m15_markers_enabled = g_client_timing.shm_requested &&
        m15_markers_length == 1 && m15_markers[0] == L'1';
    if (g_client_timing.m15_markers_enabled)
        g_client_timing.header->flags |= CLIENT_TIMING_FLAG_M15_MARKERS_ENABLED;
    ShmInputSetTimingCallbacks(g_client_timing.m15_markers_enabled ?
                                   client_timing_record_shm_marker : NULL,
                               g_client_timing.m15_markers_enabled ?
                                   client_timing_record_shm_session : NULL);
    InterlockedExchange(&g_client_timing.initialized, 2);
}

void ClientTimingTryInstall(void)
{
    HMODULE client;
    ClientTimingHeader *header = g_client_timing.header;
    if (header == NULL) return;
    if (g_client_timing.shm_requested && !ShmInputEnabled()) ShmInputInitialize();
    client = GetModuleHandleW(L"client.dll");
    if (client == NULL) {
        InterlockedOr(&header->setup_error, 0x40000000L);
        return;
    }
    InterlockedAnd(&header->setup_error, (LONG)~0x40000000L);

    install_callback(client, "V_CalcRefdef", (LPVOID)hooked_calc_refdef,
                     &g_client_timing.refdef_state,
                     (LPVOID *)&g_client_timing.original_refdef, CLIENT_TIMING_REFDEF);
    install_callback(client, "HUD_ProcessPlayerState", (LPVOID)hooked_process_player_state,
                     &g_client_timing.process_state_state,
                     (LPVOID *)&g_client_timing.original_process_state,
                     CLIENT_TIMING_PROCESS_PLAYER_STATE);
    install_callback(client, "HUD_TxferLocalOverrides", (LPVOID)hooked_transfer_local_overrides,
                     &g_client_timing.transfer_state,
                     (LPVOID *)&g_client_timing.original_transfer,
                     CLIENT_TIMING_TXFER_LOCAL_OVERRIDES);
    if (g_client_timing.post_run_cmd_enabled) {
        install_callback(client, "HUD_PostRunCmd", (LPVOID)hooked_post_run_cmd,
                         &g_client_timing.post_run_cmd_state,
                         (LPVOID *)&g_client_timing.original_post_run_cmd,
                         CLIENT_TIMING_POST_RUN_CMD);
    }
    if (g_client_timing.create_move_enabled || g_client_timing.direct_movement_enabled ||
        g_client_timing.shm_requested) {
        install_callback(client, "CL_CreateMove", (LPVOID)hooked_create_move,
                         &g_client_timing.create_move_state,
                         (LPVOID *)&g_client_timing.original_create_move,
                         CLIENT_TIMING_CREATE_MOVE);
    }
}

void ClientTimingRecordPublication(DWORD sequence, LONGLONG ready_qpc)
{
    if (g_client_timing.header == NULL) return;
    record_event(CLIENT_EVENT_FRAME_PUBLISHED, ready_qpc, ready_qpc, sequence, NULL);
}

void ClientTimingRecordShmFallback(DWORD reason, LONGLONG qpc)
{
    switch (reason) {
    case SHM_POLL_REGISTRATION_FAILED:
        OutputDebugStringA("CS16 SHM: switched to CL_CreateMove polling (command registration failed)\n");
        break;
    case SHM_POLL_QUEUE_TIMEOUT:
        OutputDebugStringA("CS16 SHM: switched to CL_CreateMove polling (queued poll timed out)\n");
        break;
    case SHM_POLL_LEASE_EXPIRED:
        OutputDebugStringA("CS16 SHM: switched to CL_CreateMove polling (input lease expired with poll pending)\n");
        break;
    }
    record_event(CLIENT_EVENT_SHM_POLL_FALLBACK, qpc, qpc, reason, NULL);
}

static void __cdecl client_timing_record_shm_session(LONGLONG qpc, uint64_t session)
{
    float payload[3] = {0.0f, 0.0f, 0.0f};
    if (!g_client_timing.m15_markers_enabled) return;
    store_u32_payload(&payload[0], (uint32_t)session);
    store_u32_payload(&payload[1], (uint32_t)(session >> 32));
    record_event(CLIENT_EVENT_SHM_SESSION, qpc, qpc, 0, payload);
}

static void __cdecl client_timing_record_shm_marker(LONGLONG qpc, DWORD marker_id,
                                                      BOOL known, uint64_t generation,
                                                      uint64_t seq, uint32_t ack_flags,
                                                      uint32_t mask)
{
    float key[3] = {0.0f, 0.0f, 0.0f};
    float meta[3] = {0.0f, 0.0f, 0.0f};
    if (!g_client_timing.m15_markers_enabled) return;
    if (known) {
        store_u32_payload(&key[0], (uint32_t)seq);
        store_u32_payload(&key[1], (uint32_t)(seq >> 32));
        store_u32_payload(&key[2], (uint32_t)generation);
        store_u32_payload(&meta[0], (uint32_t)(generation >> 32));
        store_u32_payload(&meta[1], mask);
    } else {
        ack_flags = SHM_TIMING_MARKER_UNKNOWN;
    }
    store_u32_payload(&meta[2], marker_id);
    record_event(CLIENT_EVENT_SHM_MARKER_KEY, qpc, qpc, marker_id, key);
    record_event(CLIENT_EVENT_SHM_MARKER_META, qpc, qpc, ack_flags, meta);
}

BOOL ClientTimingEnabled(void)
{
    return g_client_timing.header != NULL;
}

void ClientTimingFlush(void)
{
    if (InterlockedCompareExchange(&g_client_timing.flushed, 1, 0) != 0) return;
    while (InterlockedCompareExchange(&g_client_timing.active_writers, 0, 0) != 0) {
        SwitchToThread();
    }
    if (g_client_timing.view != NULL) {
        FlushViewOfFile(g_client_timing.view, 0);
        FlushFileBuffers(g_client_timing.file);
    }
}
