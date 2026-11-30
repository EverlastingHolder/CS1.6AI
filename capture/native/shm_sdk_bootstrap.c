#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <tlhelp32.h>
#include <stdint.h>
#include <wchar.h>
#include <stdio.h>
#include "shm_sdk_bootstrap.h"

#define SDK_INIT_TIMEOUT_MS 20000
#define SDK_INIT_VERSION 7
#define SDK_ADD_COMMAND_OFFSET (17u * sizeof(uint32_t))
#define SDK_CLIENT_CMD_OFFSET  (20u * sizeof(uint32_t))
#define MAX_DEBUG_THREADS 256

typedef struct DebugThreadState { DWORD id; DWORD dr3; DWORD dr6; DWORD dr7; BOOL saved; } DebugThreadState;

static DebugThreadState g_threads[MAX_DEBUG_THREADS];
static DWORD g_thread_count;
static DWORD g_process_id;
static DWORD_PTR g_break_address;

static void sdk_error(const wchar_t *message, DWORD error) {
    fwprintf(stderr, L"Shared-memory SDK bootstrap: %ls (Win32 error %lu).\n", message, error);
}

static DebugThreadState *thread_state(DWORD id, BOOL create) {
    for (DWORD i = 0; i < g_thread_count; ++i) if (g_threads[i].id == id) return &g_threads[i];
    if (!create || g_thread_count == MAX_DEBUG_THREADS) return NULL;
    DebugThreadState *state = &g_threads[g_thread_count++];
    ZeroMemory(state, sizeof(*state)); state->id = id;
    return state;
}

static BOOL set_thread_breakpoint(HANDLE thread, DWORD thread_id) {
    CONTEXT context;
    DebugThreadState *state = thread_state(thread_id, TRUE);
    if (!state) return FALSE;
    ZeroMemory(&context, sizeof(context)); context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    if (!GetThreadContext(thread, &context)) return FALSE;
    if (!state->saved) { state->dr3 = context.Dr3; state->dr6 = context.Dr6; state->dr7 = context.Dr7; state->saved = TRUE; }
    context.Dr3 = (DWORD)g_break_address;
    context.Dr7 = (context.Dr7 & ~((DWORD)3 << 6 | (DWORD)15 << 28)) | ((DWORD)1 << 6);
    return SetThreadContext(thread, &context);
}

static BOOL restore_thread(DWORD id) {
    DebugThreadState *state = thread_state(id, FALSE);
    if (!state || !state->saved) return TRUE;
    HANDLE thread = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, id);
    if (!thread) return FALSE;
    CONTEXT context; ZeroMemory(&context, sizeof(context)); context.ContextFlags = CONTEXT_DEBUG_REGISTERS;
    BOOL ok = GetThreadContext(thread, &context);
    if (ok) { context.Dr3 = state->dr3; context.Dr6 = state->dr6; context.Dr7 = state->dr7; ok = SetThreadContext(thread, &context); }
    CloseHandle(thread); state->saved = FALSE; return ok;
}

static BOOL restore_all_threads(void) {
    BOOL ok = TRUE;
    for (DWORD i = 0; i < g_thread_count; ++i) if (!restore_thread(g_threads[i].id)) ok = FALSE;
    return ok;
}

static BOOL canonical_path(const wchar_t *in, wchar_t *out, DWORD capacity) {
    DWORD n = GetFullPathNameW(in, capacity, out, NULL);
    if (!n || n >= capacity) return FALSE;
    for (DWORD i = 0; out[i]; ++i) { if (out[i] == L'/') out[i] = L'\\'; out[i] = (wchar_t)towlower(out[i]); }
    return TRUE;
}

static BOOL load_event_is_client(const LOAD_DLL_DEBUG_INFO *info, const wchar_t *target) {
    wchar_t path[32768], expected[32768];
    DWORD n;
    if (!info->hFile) return FALSE;
    n = GetFinalPathNameByHandleW(info->hFile, path, ARRAYSIZE(path), FILE_NAME_NORMALIZED);
    CloseHandle(info->hFile);
    if (!n || n >= ARRAYSIZE(path) || !canonical_path(target, expected, ARRAYSIZE(expected))) return FALSE;
    /* GetFinalPathNameByHandle uses the extended path prefix; remove it for comparison. */
    if (wcsncmp(path, L"\\\\?\\", 4) == 0) memmove(path, path + 4, (wcslen(path + 4) + 1) * sizeof(wchar_t));
    for (DWORD i = 0; path[i]; ++i) { if (path[i] == L'/') path[i] = L'\\'; path[i] = (wchar_t)towlower(path[i]); }
    return _wcsicmp(path, expected) == 0;
}

static DWORD export_rva(const wchar_t *path) {
    HMODULE image = LoadLibraryExW(path, NULL, DONT_RESOLVE_DLL_REFERENCES);
    if (!image) return 0;
    FARPROC entry = GetProcAddress(image, "Initialize");
    DWORD rva = entry ? (DWORD)((BYTE *)entry - (BYTE *)image) : 0;
    FreeLibrary(image); return rva;
}

static BOOL readable_pointer(HANDLE process, DWORD address, DWORD *value) {
    SIZE_T got = 0;
    return address && ReadProcessMemory(process, (LPCVOID)(ULONG_PTR)address, value, sizeof(*value), &got) && got == sizeof(*value);
}

static BOOL executable_image_address(HANDLE process, DWORD address) {
    MEMORY_BASIC_INFORMATION info;
    if (!VirtualQueryEx(process, (LPCVOID)(ULONG_PTR)address, &info, sizeof(info))) return FALSE;
    if (info.State != MEM_COMMIT || info.Type != MEM_IMAGE || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS))) return FALSE;
    DWORD protection = info.Protect & 0xff;
    return protection == PAGE_EXECUTE || protection == PAGE_EXECUTE_READ ||
           protection == PAGE_EXECUTE_READWRITE || protection == PAGE_EXECUTE_WRITECOPY;
}

static BOOL address_in_engine_image(DWORD address) {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, g_process_id);
    if (snapshot == INVALID_HANDLE_VALUE) return FALSE;
    MODULEENTRY32W module; ZeroMemory(&module, sizeof(module)); module.dwSize = sizeof(module);
    BOOL found = FALSE;
    if (Module32FirstW(snapshot, &module)) do {
        DWORD base = (DWORD)(ULONG_PTR)module.modBaseAddr;
        if (_wcsicmp(module.szModule, L"hw.dll") == 0 && address >= base && address - base < module.modBaseSize) {
            found = TRUE; break;
        }
    } while (Module32NextW(snapshot, &module));
    CloseHandle(snapshot); return found;
}

static BOOL table_pointer(HANDLE process, DWORD table, DWORD offset, DWORD *out) {
    MEMORY_BASIC_INFORMATION info;
    DWORD slot = table + offset;
    if (!table || slot < table || !VirtualQueryEx(process, (LPCVOID)(ULONG_PTR)slot, &info, sizeof(info)) ||
        info.State != MEM_COMMIT || (info.Protect & (PAGE_GUARD | PAGE_NOACCESS)) ||
        !readable_pointer(process, slot, out)) return FALSE;
    return executable_image_address(process, *out) && address_in_engine_image(*out);
}

static BOOL capture_sdk_table(HANDLE process, const CONTEXT *context, ShmSdkBootstrap *record,
                              DWORD *client_cmd, DWORD *add_command) {
    DWORD args[2], table, version;
    if (!ReadProcessMemory(process, (LPCVOID)(ULONG_PTR)(context->Esp + 4), args, sizeof(args), NULL)) return FALSE;
    table = args[0]; version = args[1];
    if (version != SDK_INIT_VERSION ||
        !table_pointer(process, table, SDK_CLIENT_CMD_OFFSET, client_cmd) ||
        !table_pointer(process, table, SDK_ADD_COMMAND_OFFSET, add_command)) return FALSE;
    record->client_cmd = *client_cmd; record->add_command = *add_command;
    return TRUE;
}

static BOOL install_on_process_threads(void) {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot == INVALID_HANDLE_VALUE) return FALSE;
    THREADENTRY32 entry; ZeroMemory(&entry, sizeof(entry)); entry.dwSize = sizeof(entry);
    BOOL ok = TRUE;
    if (Thread32First(snapshot, &entry)) do {
        if (entry.th32OwnerProcessID == g_process_id) {
            HANDLE thread = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, entry.th32ThreadID);
            if (!thread || !set_thread_breakpoint(thread, entry.th32ThreadID)) ok = FALSE;
            if (thread) CloseHandle(thread);
        }
    } while (Thread32Next(snapshot, &entry));
    CloseHandle(snapshot); return ok;
}

BOOL shm_sdk_create_and_bootstrap(const wchar_t *executable, const wchar_t *command_line,
                                  const wchar_t *working_directory, STARTUPINFOW *startup,
                                  const wchar_t *client_dll, uint64_t session,
                                  PROCESS_INFORMATION *process, HANDLE *mapping,
                                  ShmSdkBootstrap **view) {
    wchar_t name[96]; DWORD rva = export_rva(client_dll); BOOL attached = FALSE, ok = FALSE, found = FALSE;
    DWORD client_cmd = 0, add_command = 0;
    BOOL initial_breakpoint_seen = FALSE;
    if (!rva) { fwprintf(stderr, L"Shared-memory SDK bootstrap: client.dll has no readable Initialize export.\n"); return FALSE; }
    _snwprintf_s(name, ARRAYSIZE(name), _TRUNCATE, L"Local\\CS16AI.InputInit.%016llx", (unsigned long long)session);
    *mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, sizeof(**view), name);
    if (!*mapping || GetLastError() == ERROR_ALREADY_EXISTS) { sdk_error(L"could not create a unique bootstrap mapping", GetLastError()); goto done; }
    *view = (ShmSdkBootstrap *)MapViewOfFile(*mapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(**view));
    if (!*view) { sdk_error(L"could not map bootstrap page", GetLastError()); goto done; }
    ZeroMemory(*view, sizeof(**view));
    if (!CreateProcessW(executable, (wchar_t *)command_line, NULL, NULL, FALSE, DEBUG_ONLY_THIS_PROCESS,
                        NULL, working_directory, startup, process)) { sdk_error(L"CreateProcessW failed", GetLastError()); goto done; }
    attached = TRUE; g_process_id = process->dwProcessId; g_thread_count = 0; ZeroMemory(g_threads, sizeof(g_threads));
    ULONGLONG deadline = GetTickCount64() + SDK_INIT_TIMEOUT_MS;
    while (GetTickCount64() < deadline) {
        DEBUG_EVENT event;
        DWORD remaining = (DWORD)(deadline - GetTickCount64());
        if (remaining > 100) remaining = 100;
        if (!WaitForDebugEvent(&event, remaining)) {
            if (GetLastError() != ERROR_SEM_TIMEOUT) { sdk_error(L"WaitForDebugEvent failed", GetLastError()); goto done; }
            continue;
        }
        DWORD disposition = DBG_CONTINUE;
        BOOL abort_after_continue = FALSE;
        if (event.dwDebugEventCode == CREATE_PROCESS_DEBUG_EVENT) {
            /* The debug subsystem owns its process/thread handles. The launcher
               separately owns the handles returned by CreateProcessW. */
            if (event.u.CreateProcessInfo.hFile) CloseHandle(event.u.CreateProcessInfo.hFile);
        } else if (event.dwDebugEventCode == CREATE_THREAD_DEBUG_EVENT) {
            if (g_break_address && !set_thread_breakpoint(event.u.CreateThread.hThread, event.dwThreadId)) {
                sdk_error(L"could not initialize new thread debug state", GetLastError());
                abort_after_continue = TRUE;
            }
        } else if (event.dwDebugEventCode == EXIT_THREAD_DEBUG_EVENT) {
            DebugThreadState *state = thread_state(event.dwThreadId, FALSE);
            if (state) state->saved = FALSE;
        } else if (event.dwDebugEventCode == LOAD_DLL_DEBUG_EVENT) {
            if (g_break_address) {
                if (event.u.LoadDll.hFile) CloseHandle(event.u.LoadDll.hFile);
            } else if (load_event_is_client(&event.u.LoadDll, client_dll)) {
                g_break_address = (DWORD_PTR)event.u.LoadDll.lpBaseOfDll + rva;
                if (!install_on_process_threads()) {
                    sdk_error(L"could not set SDK entry breakpoint", GetLastError());
                    abort_after_continue = TRUE;
                }
            }
        } else if (event.dwDebugEventCode == EXCEPTION_DEBUG_EVENT) {
            const EXCEPTION_DEBUG_INFO *exception = &event.u.Exception;
            if (exception->ExceptionRecord.ExceptionCode == EXCEPTION_BREAKPOINT &&
                exception->dwFirstChance && !initial_breakpoint_seen) {
                initial_breakpoint_seen = TRUE;
            } else if (exception->ExceptionRecord.ExceptionCode == EXCEPTION_SINGLE_STEP && g_break_address) {
                HANDLE thread = OpenThread(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_QUERY_INFORMATION, FALSE, event.dwThreadId);
                CONTEXT context; ZeroMemory(&context, sizeof(context)); context.ContextFlags = CONTEXT_CONTROL | CONTEXT_DEBUG_REGISTERS;
                if (thread && GetThreadContext(thread, &context) && context.Eip == (DWORD)g_break_address &&
                    capture_sdk_table(process->hProcess, &context, *view, &client_cmd, &add_command)) {
                    if (!restore_all_threads()) { sdk_error(L"could not restore process debug state", GetLastError()); abort_after_continue = TRUE; }
                    (*view)->magic = SHM_SDK_BOOTSTRAP_MAGIC; (*view)->version = SHM_SDK_BOOTSTRAP_VERSION;
                    (*view)->bytes = sizeof(**view); (*view)->game_pid = process->dwProcessId; (*view)->session = session;
                    MemoryBarrier(); found = TRUE;
                } else if (thread && GetThreadContext(thread, &context) && context.Eip == (DWORD)g_break_address) {
                    sdk_error(L"Initialize did not provide the expected version-7 SDK table", ERROR_INVALID_DATA);
                    restore_all_threads(); abort_after_continue = TRUE;
                } else disposition = DBG_EXCEPTION_NOT_HANDLED;
                if (thread) CloseHandle(thread);
            } else disposition = DBG_EXCEPTION_NOT_HANDLED;
        }
        DWORD event_pid = event.dwProcessId, event_tid = event.dwThreadId;
        if (!ContinueDebugEvent(event_pid, event_tid, disposition)) { sdk_error(L"ContinueDebugEvent failed", GetLastError()); goto done; }
        if (abort_after_continue) goto done;
        if (event.dwDebugEventCode == EXIT_PROCESS_DEBUG_EVENT) { fwprintf(stderr, L"Shared-memory SDK bootstrap: game exited before Initialize.\n"); goto done; }
        if (found) { ok = TRUE; break; }
    }
    if (!ok) fwprintf(stderr, L"Shared-memory SDK bootstrap: timed out waiting for client Initialize v7.\n");
    if (ok && !DebugActiveProcessStop(process->dwProcessId)) { sdk_error(L"could not detach debugger", GetLastError()); ok = FALSE; }
    else if (ok) attached = FALSE;
done:
    if (attached) {
        restore_all_threads();
        DebugActiveProcessStop(process->dwProcessId);
        if (process->hProcess) TerminateProcess(process->hProcess, 1);
    }
    g_break_address = 0; g_thread_count = 0;
    if (!ok) {
        if (process->hThread) { CloseHandle(process->hThread); process->hThread = NULL; }
        if (process->hProcess) { CloseHandle(process->hProcess); process->hProcess = NULL; }
        if (*view) { UnmapViewOfFile(*view); *view = NULL; }
        if (*mapping) { CloseHandle(*mapping); *mapping = NULL; }
    } else {
        wprintf(L"Shared-memory SDK bootstrap ready: Initialize version 7 callbacks captured (PID %lu).\n", process->dwProcessId);
    }
    return ok;
}
