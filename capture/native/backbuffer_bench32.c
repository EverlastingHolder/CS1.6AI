#define WIN32_LEAN_AND_MEAN
#define _CRT_SECURE_NO_WARNINGS
#include <windows.h>
#include <mmsystem.h>
#include <tlhelp32.h>
#define COBJMACROS
#include <d3d11.h>
#include <d3d11_1.h>
#include <dxgi.h>
#include <stdint.h>
#include <stdio.h>
#include <wchar.h>
#include <stdlib.h>
#include "backbuffer_protocol.h"
#include "shm_sdk_bootstrap.h"

typedef LRESULT (CALLBACK *BackbufferGetMessageFn)(int, WPARAM, LPARAM);

typedef struct BenchState {
    HWND hwnd;
    DWORD pid;
} BenchState;

static void print_win_error(const wchar_t *what, DWORD error);

static BOOL environment_flag_enabled(const wchar_t *name) {
    wchar_t value[8];
    DWORD length = GetEnvironmentVariableW(name, value, ARRAYSIZE(value));
    return length == 1 && value[0] == L'1';
}

typedef struct GpuReceiver {
    ID3D11Device *device;
    ID3D11Device1 *device1;
    ID3D11DeviceContext *context;
    ID3D11Texture2D *shared_texture;
    ID3D11Texture2D *private_texture;
    IDXGIKeyedMutex *keyed_mutex;
    ID3D11Query *drain_query;
    DXGI_FORMAT format;
} GpuReceiver;

static const IID IID_ID3D11Texture2D_LOCAL =
    {0x6f15aaf2,0xd208,0x4e89,{0x9a,0xb4,0x48,0x95,0x35,0xd3,0x4f,0x9c}};
static const IID IID_ID3D11Device1_LOCAL =
    {0xa04bfb29,0x08ef,0x43d6,{0xa4,0x9c,0xa9,0xbd,0xbd,0xcb,0xe6,0x86}};
static const IID IID_IDXGIKeyedMutex_LOCAL =
    {0x9d8e1289,0xd7b3,0x465f,{0x81,0x26,0x25,0x0e,0x34,0x9a,0xf8,0x5d}};

#define SAFE_RELEASE(p) do { if (p) { (p)->lpVtbl->Release(p); (p) = NULL; } } while (0)

static const wchar_t *gpu_stage_name(LONG stage) {
    switch (stage) {
        case BACKBUFFER_GPU_WAITING: return L"waiting";
        case BACKBUFFER_GPU_READY: return L"ready";
        case BACKBUFFER_GPU_CONTEXT: return L"OpenGL context";
        case BACKBUFFER_GPU_D3D_DEVICE: return L"D3D device";
        case BACKBUFFER_GPU_ADAPTER: return L"adapter";
        case BACKBUFFER_GPU_INTEROP_TEXTURE: return L"OpenGL interop texture";
        case BACKBUFFER_GPU_INTEROP_REGISTRATION: return L"interop registration";
        case BACKBUFFER_GPU_FRAMEBUFFER: return L"framebuffer";
        case BACKBUFFER_GPU_SHARED_TEXTURE: return L"shared texture";
        case BACKBUFFER_GPU_INTEROP_LOCK: return L"interop lock";
        case BACKBUFFER_GPU_BLIT: return L"GPU blit";
        case BACKBUFFER_GPU_SHARED_LOCK: return L"shared texture lock";
        case BACKBUFFER_GPU_SHARED_RELEASE: return L"shared texture release";
        case BACKBUFFER_GPU_SIZE_CHANGED: return L"size change";
        default: return L"unknown";
    }
}

static BOOL gpu_create_receiver(GpuReceiver *receiver, const BackbufferHeader *header, HANDLE producer_process) {
    static const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0
    };
    IDXGIDevice *dxgi_device = NULL;
    IDXGIAdapter *adapter = NULL;
    ID3D11Texture2D *source = NULL;
    HANDLE duplicated_handle = NULL;
    DXGI_ADAPTER_DESC adapter_desc;
    D3D11_TEXTURE2D_DESC texture_desc;
    D3D11_QUERY_DESC query_desc;
    HRESULT hr;
    ZeroMemory(receiver, sizeof(*receiver));
    if (!header->gpu_handle) { fwprintf(stderr, L"GPU producer reported ready without a shared handle.\n"); return FALSE; }
    /* Match the producer's device creation path. On the RX 7700 XT, opening
       a cross-process texture fails when the receiver supplies an explicit adapter. */
    hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                           levels, ARRAYSIZE(levels), D3D11_SDK_VERSION,
                           &receiver->device, NULL, &receiver->context);
    if (hr == E_INVALIDARG) {
        hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                               levels + 1, ARRAYSIZE(levels) - 1, D3D11_SDK_VERSION,
                               &receiver->device, NULL, &receiver->context);
    }
    if (hr != S_OK) { fwprintf(stderr, L"D3D11CreateDevice failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    hr = ID3D11Device_QueryInterface(receiver->device, &IID_IDXGIDevice, (void **)&dxgi_device);
    if (hr == S_OK) hr = IDXGIDevice_GetAdapter(dxgi_device, &adapter);
    if (hr == S_OK) hr = IDXGIAdapter_GetDesc(adapter, &adapter_desc);
    if (hr != S_OK) { fwprintf(stderr, L"Could not verify the receiver's GPU adapter: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    if (adapter_desc.AdapterLuid.LowPart != header->gpu_adapter.LowPart ||
        adapter_desc.AdapterLuid.HighPart != header->gpu_adapter.HighPart) {
        fwprintf(stderr, L"Receiver GPU does not match producer adapter LUID %08lx:%08lx.\n",
                 (unsigned long)header->gpu_adapter.HighPart, (unsigned long)header->gpu_adapter.LowPart);
        goto fail;
    }
    hr = ID3D11Device_QueryInterface(receiver->device, &IID_ID3D11Device1_LOCAL, (void **)&receiver->device1);
    if (hr != S_OK) { fwprintf(stderr, L"D3D11 device has no ID3D11Device1 for NT shared handles: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    if (!DuplicateHandle(producer_process, (HANDLE)(ULONG_PTR)header->gpu_handle,
                         GetCurrentProcess(), &duplicated_handle, 0, FALSE, DUPLICATE_SAME_ACCESS)) {
        print_win_error(L"DuplicateHandle(GPU shared texture)", GetLastError()); goto fail;
    }
    hr = ID3D11Device1_OpenSharedResource1(receiver->device1, duplicated_handle,
                                            &IID_ID3D11Texture2D_LOCAL, (void **)&source);
    CloseHandle(duplicated_handle); duplicated_handle = NULL;
    if (hr != S_OK) { fwprintf(stderr, L"ID3D11Device1::OpenSharedResource1 failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    hr = ID3D11Texture2D_QueryInterface(source, &IID_IDXGIKeyedMutex_LOCAL, (void **)&receiver->keyed_mutex);
    if (hr != S_OK) { fwprintf(stderr, L"Shared texture has no IDXGIKeyedMutex: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    ID3D11Texture2D_GetDesc(source, &texture_desc);
    if (!texture_desc.Width || !texture_desc.Height || texture_desc.SampleDesc.Count != 1) {
        fwprintf(stderr, L"Shared texture has unsupported dimensions or multisampling (%lu x %lu, samples %u).\n",
                 texture_desc.Width, texture_desc.Height, texture_desc.SampleDesc.Count); goto fail;
    }
    if (texture_desc.Width != (UINT)header->width || texture_desc.Height != (UINT)header->height) {
        fwprintf(stderr, L"Shared texture dimensions %ux%u do not match producer metadata %ldx%ld.\n",
                 texture_desc.Width, texture_desc.Height, header->width, header->height); goto fail;
    }
    receiver->format = texture_desc.Format;
    texture_desc.MiscFlags = 0;
    texture_desc.BindFlags = 0;
    texture_desc.CPUAccessFlags = 0;
    texture_desc.Usage = D3D11_USAGE_DEFAULT;
    hr = ID3D11Device_CreateTexture2D(receiver->device, &texture_desc, NULL, &receiver->private_texture);
    if (hr != S_OK) { fwprintf(stderr, L"Creating private same-device drain texture failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    ZeroMemory(&query_desc, sizeof(query_desc)); query_desc.Query = D3D11_QUERY_EVENT;
    hr = ID3D11Device_CreateQuery(receiver->device, &query_desc, &receiver->drain_query);
    if (hr != S_OK) { fwprintf(stderr, L"Creating D3D11_QUERY_EVENT failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto fail; }
    receiver->shared_texture = source; source = NULL;
    SAFE_RELEASE(adapter); SAFE_RELEASE(dxgi_device);
    return TRUE;
fail:
    if (duplicated_handle) CloseHandle(duplicated_handle);
    SAFE_RELEASE(source); SAFE_RELEASE(adapter); SAFE_RELEASE(dxgi_device);
    SAFE_RELEASE(receiver->drain_query); SAFE_RELEASE(receiver->private_texture);
    SAFE_RELEASE(receiver->keyed_mutex); SAFE_RELEASE(receiver->context); SAFE_RELEASE(receiver->device1); SAFE_RELEASE(receiver->device);
    return FALSE;
}

static void gpu_destroy_receiver(GpuReceiver *receiver) {
    SAFE_RELEASE(receiver->drain_query); SAFE_RELEASE(receiver->private_texture);
    SAFE_RELEASE(receiver->keyed_mutex); SAFE_RELEASE(receiver->shared_texture);
    SAFE_RELEASE(receiver->context); SAFE_RELEASE(receiver->device1); SAFE_RELEASE(receiver->device);
}

static BOOL gpu_write_report(const wchar_t *path, double baseline_seconds, LONG baseline_swaps,
                             double baseline_fps, double capture_seconds, LONG capture_swaps,
                             LONG published, LONGLONG drained, LONGLONG skipped,
                             double gpu_fps, LONG width, LONG height, DXGI_FORMAT format,
                             LONGLONG ready_qpc, LONGLONG qpc_frequency,
                             double drain_seconds, BOOL drain_complete) {
    FILE *f = NULL;
    if (_wfopen_s(&f, path, L"wt, ccs=UTF-8") != 0 || !f) return FALSE;
    fwprintf(f, L"{\n  \"mode\": \"gpu\",\n  \"baseline_seconds\": %.6f,\n  \"baseline_swaps\": %ld,\n"
             L"  \"baseline_fps\": %.3f,\n  \"capture_seconds\": %.6f,\n  \"capture_swaps\": %ld,\n"
             L"  \"published_frames\": %ld,\n  \"gpu_drained_frames\": %lld,\n  \"skipped_frames\": %lld,\n"
             L"  \"gpu_drain_fps\": %.3f,\n  \"last_width\": %ld,\n  \"last_height\": %ld,\n"
             L"  \"dxgi_format\": %u,\n  \"last_ready_qpc\": %lld,\n  \"qpc_frequency\": %lld,\n"
             L"  \"drain_seconds\": %.6f,\n  \"gpu_drain_complete\": %ls\n}\n",
             baseline_seconds, baseline_swaps, baseline_fps, capture_seconds, capture_swaps,
             published, drained, skipped, gpu_fps, width, height, (unsigned)format,
             ready_qpc, qpc_frequency, drain_seconds, drain_complete ? L"true" : L"false");
    return fclose(f) == 0;
}

static void print_win_error(const wchar_t *what, DWORD error) {
    wchar_t *message = NULL;
    DWORD n = FormatMessageW(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                             FORMAT_MESSAGE_IGNORE_INSERTS, NULL, error, 0,
                             (wchar_t *)&message, 0, NULL);
    if (n && message) {
        while (n && (message[n - 1] == L'\r' || message[n - 1] == L'\n')) message[--n] = 0;
        fwprintf(stderr, L"%ls: %ls (Win32 error %lu)\n", what, message, error);
        LocalFree(message);
    } else {
        fwprintf(stderr, L"%ls: Win32 error %lu\n", what, error);
    }
}

static BOOL has_existing_hl(void) {
    HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    PROCESSENTRY32W entry;
    BOOL found = FALSE;
    if (snapshot == INVALID_HANDLE_VALUE) return TRUE;
    ZeroMemory(&entry, sizeof(entry));
    entry.dwSize = sizeof(entry);
    if (Process32FirstW(snapshot, &entry)) {
        do {
            if (_wcsicmp(entry.szExeFile, L"hl.exe") == 0) { found = TRUE; break; }
        } while (Process32NextW(snapshot, &entry));
    }
    CloseHandle(snapshot);
    return found;
}

static BOOL CALLBACK find_window(HWND hwnd, LPARAM lparam) {
    BenchState *state = (BenchState *)lparam;
    DWORD pid = 0;
    RECT client;
    GetWindowThreadProcessId(hwnd, &pid);
    if (pid == state->pid && IsWindowVisible(hwnd) && !IsIconic(hwnd) &&
        GetWindow(hwnd, GW_OWNER) == NULL && GetClientRect(hwnd, &client) &&
        client.right > client.left && client.bottom > client.top) {
        state->hwnd = hwnd;
        return FALSE;
    }
    return TRUE;
}

static BOOL make_sibling_path(wchar_t *out, size_t cap, const wchar_t *base, const wchar_t *leaf) {
    wchar_t *slash1, *slash2, *slash;
    if (wcslen(base) >= cap) return FALSE;
    wcscpy_s(out, cap, base);
    slash1 = wcsrchr(out, L'\\');
    slash2 = wcsrchr(out, L'/');
    slash = slash1 && slash2 ? (slash1 > slash2 ? slash1 : slash2) : (slash1 ? slash1 : slash2);
    if (!slash) return FALSE;
    slash[1] = 0;
    return wcscat_s(out, cap, leaf) == 0;
}

static BOOL write_bmp(const wchar_t *path, const BYTE *pixels, LONG width, LONG height) {
    BITMAPFILEHEADER file_header;
    BITMAPINFOHEADER info_header;
    FILE *file = NULL;
    DWORD image_bytes = (DWORD)width * (DWORD)height * 4u;
    BOOL ok = FALSE;
    ZeroMemory(&file_header, sizeof(file_header));
    ZeroMemory(&info_header, sizeof(info_header));
    file_header.bfType = 0x4d42;
    file_header.bfOffBits = sizeof(file_header) + sizeof(info_header);
    file_header.bfSize = file_header.bfOffBits + image_bytes;
    info_header.biSize = sizeof(info_header);
    info_header.biWidth = width;
    info_header.biHeight = height; /* positive height: input rows are bottom-up */
    info_header.biPlanes = 1;
    info_header.biBitCount = 32;
    info_header.biCompression = BI_RGB;
    info_header.biSizeImage = image_bytes;
    if (_wfopen_s(&file, path, L"wb") != 0 || !file) return FALSE;
    if (fwrite(&file_header, sizeof(file_header), 1, file) == 1 &&
        fwrite(&info_header, sizeof(info_header), 1, file) == 1 &&
        fwrite(pixels, image_bytes, 1, file) == 1) ok = TRUE;
    if (fclose(file) != 0) ok = FALSE;
    return ok;
}

static BOOL write_report(const wchar_t *path,
                         double baseline_seconds, LONG baseline_swaps, double baseline_fps,
                         double capture_seconds, LONG capture_swaps, LONG published_delta,
                         LONGLONG consumed, LONGLONG gaps, double consumed_fps,
                         LONG width, LONG height, LONGLONG ready_qpc,
                         LONGLONG qpc_frequency, BOOL bmp_written) {
    FILE *f = NULL;
    if (_wfopen_s(&f, path, L"wt, ccs=UTF-8") != 0 || !f) return FALSE;
    fwprintf(f,
        L"{\n  \"baseline_seconds\": %.6f,\n  \"baseline_swaps\": %ld,\n"
        L"  \"baseline_fps\": %.3f,\n  \"capture_seconds\": %.6f,\n"
        L"  \"capture_swaps\": %ld,\n  \"published_delta\": %ld,\n"
        L"  \"consumed_frames\": %lld,\n  \"receive_gap_frames\": %lld,\n"
        L"  \"consumed_fps\": %.3f,\n"
        L"  \"last_width\": %ld,\n  \"last_height\": %ld,\n"
        L"  \"last_ready_qpc\": %lld,\n  \"qpc_frequency\": %lld,\n"
        L"  \"last_frame_bmp_written\": %ls\n}\n",
        baseline_seconds, baseline_swaps, baseline_fps, capture_seconds,
        capture_swaps, published_delta, consumed, gaps, consumed_fps, width, height,
        ready_qpc, qpc_frequency, bmp_written ? L"true" : L"false");
    return fclose(f) == 0;
}

static void usage(void) {
    fwprintf(stderr, L"Usage: backbuffer_bench32.exe <full-path-to-hl.exe> [--gpu | --hip]\n"
                     L"       backbuffer_bench32.exe --gpu <full-path-to-hl.exe>\n"
                     L"Runs a 3-second swap baseline followed by a 9-second CPU or GPU capture.\n");
}

static BOOL run_hip_receiver(const wchar_t *launcher_path, DWORD game_pid, BOOL background_mode) {
    wchar_t executable[MAX_PATH], command[5 * MAX_PATH], port[6];
    const DWORD length = GetEnvironmentVariableW(L"CS16_CAPTURE_PORT", port, ARRAYSIZE(port));
    if (length == 0 || length >= ARRAYSIZE(port) || wcsspn(port, L"0123456789") != length ||
        wcstoul(port, NULL, 10) == 0 || wcstoul(port, NULL, 10) > 65535) {
        fwprintf(stderr, L"CS16_CAPTURE_PORT must be a valid consumer port.\n"); return FALSE;
    }
    if (!make_sibling_path(executable, ARRAYSIZE(executable), launcher_path, L"capture-receiver.exe") ||
        swprintf_s(command, ARRAYSIZE(command), L"\"%ls\" %lu %ls", executable, game_pid, port) < 0) {
        fwprintf(stderr, L"Could not resolve capture receiver paths.\n"); return FALSE;
    }
    STARTUPINFOW startup = {0};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION process = {0};
    if (!CreateProcessW(executable, command, NULL, NULL, FALSE,
        background_mode ? CREATE_NO_WINDOW : 0, NULL, NULL, &startup, &process)) {
        print_win_error(L"CreateProcessW(capture receiver)", GetLastError()); return FALSE;
    }
    CloseHandle(process.hThread);
    DWORD exit_code = 1;
    if (WaitForSingleObject(process.hProcess, INFINITE) == WAIT_OBJECT_0) {
        GetExitCodeProcess(process.hProcess, &exit_code);
    } else {
        TerminateProcess(process.hProcess, 1);
        WaitForSingleObject(process.hProcess, 2000);
    }
    CloseHandle(process.hProcess);
    return exit_code == 0;
}

int wmain(int argc, wchar_t **argv) {
    int result = 1;
    DWORD wait_result, thread_id = 0;
    wchar_t exe_path[32768], exe_dir[32768], dll_path[32768], report_path[32768], bmp_path[32768];
    wchar_t command_line[32768], cwd[32768];
    const wchar_t *hl_path;
    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    HANDLE mapping = NULL, mutex = NULL;
    BackbufferHeader *header = NULL;
    HMODULE dll = NULL;
    HHOOK hook = NULL;
    BYTE *private_pixels = NULL;
    GpuReceiver gpu_receiver;
    BOOL gpu_mode = FALSE, hip_mode = FALSE;
    BOOL gpu_receiver_ready = FALSE;
    BOOL gpu_drain_complete = FALSE, capture_started = FALSE;
    SIZE_T max_bytes = (SIZE_T)BACKBUFFER_MAX_WIDTH * BACKBUFFER_MAX_HEIGHT * 4;
    BenchState window_state;
    LARGE_INTEGER qpc_freq, qpc_start, qpc_now;
    LONG baseline_swaps_start = 0, baseline_swaps_end = 0;
    LONG capture_swaps_start = 0, capture_swaps_end = 0;
    LONG sequence_start = 0, last_sequence = 0, last_width = 0, last_height = 0;
    LONGLONG consumed = 0, gaps = 0, last_ready_qpc = 0;
    double drain_seconds = 0;
    BOOL bmp_written = FALSE, timer_resolution_enabled = FALSE;
    BOOL background_mode = FALSE, keep_game_open = FALSE;
    HANDLE profile_mapping = NULL;
    wchar_t mapping_name[128], mutex_name[160];
    HANDLE input_bootstrap_mapping = NULL;
    ShmSdkBootstrap *input_bootstrap = NULL;
    BOOL input_shm_mode = FALSE;
    uint64_t input_session = 0;
    wchar_t input_client_dll[32768];

    ZeroMemory(&gpu_receiver, sizeof(gpu_receiver));
    if (argc == 2 && argv[1][0] == L'-') { usage(); return 2; }
    if (argc == 3) {
        if (_wcsicmp(argv[1], L"--gpu") == 0) { gpu_mode = TRUE; hl_path = argv[2]; }
        else if (_wcsicmp(argv[2], L"--gpu") == 0) { gpu_mode = TRUE; hl_path = argv[1]; }

        else if (_wcsicmp(argv[2], L"--hip") == 0) { gpu_mode = TRUE; hip_mode = TRUE; hl_path = argv[1]; }

        else { usage(); return 2; }
    } else if (argc == 2) hl_path = argv[1];
    else { usage(); return 2; }
    if (hip_mode) {
        background_mode = environment_flag_enabled(L"CS16_CAPTURE_BACKGROUND");
        keep_game_open = environment_flag_enabled(L"CS16_CAPTURE_KEEP_GAME_OPEN");
    }
    if (wcslen(hl_path) < 6 || _wcsicmp(wcsrchr(hl_path, L'\\') ? wcsrchr(hl_path, L'\\') + 1 : hl_path, L"hl.exe") != 0 ||
        !wcschr(hl_path, L'\\') || wcschr(hl_path, L'"') || GetFileAttributesW(hl_path) == INVALID_FILE_ATTRIBUTES) {
        fwprintf(stderr, L"argv[1] must be an existing full path whose basename is hl.exe.\n");
        return 2;
    }
    if (has_existing_hl()) {
        fwprintf(stderr, L"An hl.exe process is already running; close it before starting the dedicated benchmark client.\n");
        return 2;
    }
    if (!GetModuleFileNameW(NULL, exe_path, ARRAYSIZE(exe_path)) ||
        !make_sibling_path(exe_dir, ARRAYSIZE(exe_dir), exe_path, L"") ||
        !make_sibling_path(dll_path, ARRAYSIZE(dll_path), exe_path, L"backbuffer32.dll") ||
        !make_sibling_path(report_path, ARRAYSIZE(report_path), exe_path,
                           gpu_mode ? L"backbuffer_bench32_gpu_report.json" : L"backbuffer_bench32_report.json") ||
        !make_sibling_path(bmp_path, ARRAYSIZE(bmp_path), exe_path, L"backbuffer_bench32_last.bmp")) {
        fwprintf(stderr, L"Could not resolve benchmark and sibling output paths.\n");
        return 1;
    }
    wcscpy_s(cwd, ARRAYSIZE(cwd), hl_path);
    wchar_t *last_slash = wcsrchr(cwd, L'\\');
    if (!last_slash) { fwprintf(stderr, L"Could not derive hl.exe working directory.\n"); return 2; }
    *last_slash = 0;
    {
        wchar_t session_text[32];
        DWORD session_length = hip_mode ? GetEnvironmentVariableW(L"CS16_CAPTURE_SHM_SESSION", session_text, ARRAYSIZE(session_text)) : 0;
        if (session_length) {
            input_session = 0;
            for (DWORD i = 0; i < 16 && i < session_length; ++i) {
                unsigned digit = session_text[i] <= L'9' ? (unsigned)(session_text[i] - L'0') :
                                 (unsigned)(session_text[i] - L'a' + 10);
                input_session = (input_session << 4) | digit;
            }
            if (session_length != 16 || wcsspn(session_text, L"0123456789abcdef") != 16 || input_session == 0) {
                fwprintf(stderr, L"CS16_CAPTURE_SHM_SESSION must contain 16 lowercase hexadecimal digits and be nonzero.\n"); return 2;
            }
            if (!make_sibling_path(input_client_dll, ARRAYSIZE(input_client_dll), hl_path, L"cstrike\\cl_dlls\\client.dll") ||
                GetFileAttributesW(input_client_dll) == INVALID_FILE_ATTRIBUTES) {
                fwprintf(stderr, L"Could not find cstrike\\cl_dlls\\client.dll beside the selected hl.exe.\n"); return 2;
            }
            input_shm_mode = TRUE;
        }
    }
    if (swprintf_s(command_line, ARRAYSIZE(command_line), L"\"%ls\" -steam -game cstrike -insecure -windowed -w %d -h %d +fps_override 1 +fps_max 240 +gl_vsync 0 +connect 127.0.0.1:27033",
                   hl_path, hip_mode ? 2560 : 1280, hip_mode ? 1440 : 720) < 0) {
        fwprintf(stderr, L"Could not build hl.exe command line.\n"); return 1;
    }
    wchar_t direct_boot[32];
    DWORD direct_length = hip_mode ? GetEnvironmentVariableW(
        L"CS16_CAPTURE_DIRECT_BOOT", direct_boot, ARRAYSIZE(direct_boot)) : 0;
    if (direct_length) {
        if (direct_length != 17 || wcscmp(direct_boot + 8, L"_boot.cfg") != 0
            || wcsspn(direct_boot, L"0123456789abcdefghijklmnopqrstuvwxyz") != 8
            || wcscat_s(command_line, ARRAYSIZE(command_line), L" +exec ") != 0
            || wcscat_s(command_line, ARRAYSIZE(command_line), direct_boot) != 0) {
            fwprintf(stderr, L"Invalid diagnostic control bootstrap filename.\n"); return 2;
        }
    }
    ZeroMemory(&si, sizeof(si));
    si.cb = sizeof(si);
    if (background_mode) {
        si.dwFlags = STARTF_USESHOWWINDOW;
        si.wShowWindow = SW_SHOWNOACTIVATE;
    }
    ZeroMemory(&pi, sizeof(pi));
    ZeroMemory(&window_state, sizeof(window_state));
    if (input_shm_mode) {
        if (!shm_sdk_create_and_bootstrap(hl_path, command_line, cwd, &si, input_client_dll,
                                          input_session, &pi, &input_bootstrap_mapping, &input_bootstrap)) return 1;
    } else if (!CreateProcessW(hl_path, command_line, NULL, NULL, FALSE, CREATE_SUSPENDED,
                              NULL, cwd, &si, &pi)) {
        print_win_error(L"CreateProcessW(hl.exe)", GetLastError()); return 1;
    }
    if (background_mode || keep_game_open) {
        wprintf(L"Dedicated CS client PID: %lu.\n", pi.dwProcessId);
        fflush(stdout);
    }
    _snwprintf_s(mapping_name, ARRAYSIZE(mapping_name), _TRUNCATE, L"Local\\CS16AI.Backbuffer.%lu", pi.dwProcessId);
    _snwprintf_s(mutex_name, ARRAYSIZE(mutex_name), _TRUNCATE, L"Local\\CS16AI.Backbuffer.Lock.%lu", pi.dwProcessId);
    const DWORD mapping_size = (DWORD)(gpu_mode ? BACKBUFFER_GPU_MAPPING_BYTES : BACKBUFFER_MAPPING_BYTES);
    mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0, mapping_size, mapping_name);
    if (!mapping || GetLastError() == ERROR_ALREADY_EXISTS) {
        print_win_error(L"CreateFileMappingW(backbuffer mapping)", mapping ? ERROR_ALREADY_EXISTS : GetLastError());
        goto cleanup;
    }
    header = (BackbufferHeader *)MapViewOfFile(mapping, FILE_MAP_ALL_ACCESS, 0, 0, mapping_size);
    if (!header) { print_win_error(L"MapViewOfFile(backbuffer mapping)", GetLastError()); goto cleanup; }
    ZeroMemory(header, mapping_size);
    if (hip_mode && GetEnvironmentVariableW(L"CS16_CAPTURE_PROFILE", NULL, 0)) {
        wchar_t profile_name[128];
        _snwprintf_s(profile_name, ARRAYSIZE(profile_name), _TRUNCATE,
                     L"Local\\CS16AI.Backbuffer.Profile.%lu", pi.dwProcessId);
        profile_mapping = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE,
                                             0, sizeof(BackbufferProfile), profile_name);
        if (!profile_mapping || GetLastError() == ERROR_ALREADY_EXISTS) {
            print_win_error(L"CreateFileMappingW(backbuffer profile)", GetLastError());
            goto cleanup;
        }
    }
    mutex = CreateMutexW(NULL, FALSE, mutex_name);
    if (!mutex || GetLastError() == ERROR_ALREADY_EXISTS) {
        print_win_error(L"CreateMutexW(backbuffer lock)", mutex ? ERROR_ALREADY_EXISTS : GetLastError());
        goto cleanup;
    }
    InterlockedExchange(&header->enabled, 1);
    if (!input_shm_mode && ResumeThread(pi.hThread) == (DWORD)-1) { print_win_error(L"ResumeThread(hl.exe)", GetLastError()); goto cleanup; }
    CloseHandle(pi.hThread); pi.hThread = NULL;

    ZeroMemory(&window_state, sizeof(window_state)); window_state.pid = pi.dwProcessId;
    for (DWORD elapsed = 0; elapsed < 30000 && !window_state.hwnd; elapsed += 50) {
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            fwprintf(stderr, L"The dedicated hl.exe exited before creating its game window.\n"); goto cleanup;
        }
        EnumWindows(find_window, (LPARAM)&window_state);
        if (!window_state.hwnd) Sleep(50);
    }
    if (!window_state.hwnd || GetWindowThreadProcessId(window_state.hwnd, &wait_result) == 0 || wait_result != pi.dwProcessId) {
        fwprintf(stderr, L"Timed out waiting for a top-level window owned by the launched hl.exe process.\n"); goto cleanup;
    }
    if (background_mode &&
        !SetWindowPos(window_state.hwnd, HWND_BOTTOM, 0, 0, 0, 0,
                      SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER)) {
        print_win_error(L"SetWindowPos(background game window)", GetLastError()); goto cleanup;
    }
    /* SDL can expose a window before GoldSrc is done initializing its renderer. */
    if (WaitForSingleObject(pi.hProcess, 1000) == WAIT_OBJECT_0) {
        DWORD exit_code = 0;
        GetExitCodeProcess(pi.hProcess, &exit_code);
        fwprintf(stderr, L"The dedicated hl.exe exited during window initialization (0x%08lx).\n", exit_code); goto cleanup;
    }
    thread_id = GetWindowThreadProcessId(window_state.hwnd, NULL);
    if (!thread_id) { print_win_error(L"GetWindowThreadProcessId(game window)", GetLastError()); goto cleanup; }
    dll = LoadLibraryW(dll_path);
    if (!dll) { print_win_error(L"LoadLibraryW(backbuffer32.dll)", GetLastError()); goto cleanup; }
    BackbufferGetMessageFn proc = (BackbufferGetMessageFn)GetProcAddress(dll, "BackbufferGetMessage");
    if (!proc) proc = (BackbufferGetMessageFn)GetProcAddress(dll, "_BackbufferGetMessage@12");
    if (!proc) { fwprintf(stderr, L"backbuffer32.dll does not export BackbufferGetMessage or _BackbufferGetMessage@12.\n"); goto cleanup; }
    hook = SetWindowsHookExW(WH_GETMESSAGE, proc, dll, thread_id);
    if (!hook) { print_win_error(L"SetWindowsHookExW(WH_GETMESSAGE)", GetLastError()); goto cleanup; }
    if (!PostMessageW(window_state.hwnd, WM_NULL, 0, 0)) { print_win_error(L"PostMessageW(WM_NULL)", GetLastError()); goto cleanup; }

    QueryPerformanceFrequency(&qpc_freq);
    /* Let the local connection and renderer settle for two seconds after the first swap. */
    DWORD warmup_ms = 0;
    while (warmup_ms < 15000 && InterlockedCompareExchange(&header->swaps, 0, 0) == 0) {
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            DWORD exit_code = 0;
            GetExitCodeProcess(pi.hProcess, &exit_code);
            fwprintf(stderr, L"The dedicated hl.exe exited before its first backbuffer swap (0x%08lx).\n", exit_code); goto cleanup;
        }
        Sleep(20); warmup_ms += 20;
    }
    if (InterlockedCompareExchange(&header->swaps, 0, 0) == 0) {
        fwprintf(stderr, L"No relevant backbuffer swap arrived within 15 seconds.\n"); goto cleanup;
    }
    QueryPerformanceCounter(&qpc_start);
    while (1) {
        QueryPerformanceCounter(&qpc_now);
        if (qpc_now.QuadPart - qpc_start.QuadPart >= 2 * qpc_freq.QuadPart) break;
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            fwprintf(stderr, L"The dedicated hl.exe exited during renderer warmup.\n"); goto cleanup;
        }
        Sleep(20);
    }
    QueryPerformanceCounter(&qpc_start);
    baseline_swaps_start = InterlockedCompareExchange(&header->swaps, 0, 0);
    while (1) {
        QueryPerformanceCounter(&qpc_now);
        if (qpc_now.QuadPart - qpc_start.QuadPart >= 3 * qpc_freq.QuadPart) break;
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
            fwprintf(stderr, L"The dedicated hl.exe exited during the baseline.\n"); goto cleanup;
        }
        Sleep(2);
    }
    QueryPerformanceCounter(&qpc_now);
    double baseline_seconds = (double)(qpc_now.QuadPart - qpc_start.QuadPart) / (double)qpc_freq.QuadPart;
    baseline_swaps_end = InterlockedCompareExchange(&header->swaps, 0, 0);
    LONG baseline_swap_delta = baseline_swaps_end - baseline_swaps_start;
    double baseline_fps = baseline_seconds > 0 ? (double)baseline_swap_delta / baseline_seconds : 0;
    if (baseline_swap_delta <= 0) { fwprintf(stderr, L"No relevant backbuffer swaps were reported during the baseline.\n"); goto cleanup; }
    if (hip_mode) {
        wprintf(L"Game baseline: %.2f FPS. Starting %ls.\n", baseline_fps,
                L"HIP capture receiver");
        fflush(stdout);
        result = run_hip_receiver(exe_path, pi.dwProcessId, background_mode) ? 0 : 1;
        goto cleanup;
    }

    /* Switch modes at a mutex-protected boundary and ignore baseline sequence state. */
    if (timeBeginPeriod(1) != TIMERR_NOERROR) { fwprintf(stderr, L"timeBeginPeriod(1) failed; capture polling resolution is unavailable.\n"); goto cleanup; }
    timer_resolution_enabled = TRUE;
    DWORD lock_result = WaitForSingleObject(mutex, 2000);
    if (lock_result != WAIT_OBJECT_0 && lock_result != WAIT_ABANDONED) {
        print_win_error(L"WaitForSingleObject(backbuffer lock)", lock_result == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError()); goto cleanup;
    }
    sequence_start = header->published;
    last_sequence = sequence_start;
    InterlockedExchange(&header->enabled, gpu_mode ? 3 : 2);
    ReleaseMutex(mutex);
    if (gpu_mode) {
        BackbufferHeader gpu_metadata;
        DWORD wait_ms;
        BOOL metadata_ready = FALSE;
        for (wait_ms = 0; wait_ms < 30000; wait_ms += 10) {
            DWORD m = WaitForSingleObject(mutex, 2000);
            if (m != WAIT_OBJECT_0 && m != WAIT_ABANDONED) {
                print_win_error(L"WaitForSingleObject(GPU metadata lock)", m == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError()); goto cleanup;
            }
            CopyMemory(&gpu_metadata, header, sizeof(gpu_metadata));
            ReleaseMutex(mutex);
            if (gpu_metadata.gpu_error != 0) {
                fwprintf(stderr, L"GPU producer failed at stage %ld (%ls), HRESULT 0x%08lx.\n",
                         gpu_metadata.gpu_stage, gpu_stage_name(gpu_metadata.gpu_stage),
                         (unsigned long)gpu_metadata.gpu_error); goto cleanup;
            }
            if (gpu_metadata.gpu_stage == BACKBUFFER_GPU_READY && gpu_metadata.gpu_handle) { metadata_ready = TRUE; break; }
            if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
                fwprintf(stderr, L"The dedicated hl.exe exited while the GPU producer was initializing.\n"); goto cleanup;
            }
            Sleep(10);
        }
        if (!metadata_ready) {
            fwprintf(stderr, L"Timed out waiting for GPU producer readiness (stage %ld, %ls, HRESULT 0x%08lx).\n",
                     gpu_metadata.gpu_stage, gpu_stage_name(gpu_metadata.gpu_stage), (unsigned long)gpu_metadata.gpu_error); goto cleanup;
        }
        if (!gpu_create_receiver(&gpu_receiver, &gpu_metadata, pi.hProcess)) goto cleanup;
        gpu_receiver_ready = TRUE;
        wprintf(L"GPU receiver ready on producer adapter; DXGI format %u.\n", (unsigned)gpu_receiver.format);
        /* Consume the first published key-1 frame before starting the timed interval. */
        for (wait_ms = 0; wait_ms < 30000; wait_ms += 10) {
            DWORD m = WaitForSingleObject(mutex, 2000);
            if (m != WAIT_OBJECT_0 && m != WAIT_ABANDONED) {
                print_win_error(L"WaitForSingleObject(GPU startup lock)", m == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError()); goto cleanup;
            }
            if (header->gpu_error != 0) {
                LONG stage = header->gpu_stage, error = header->gpu_error;
                ReleaseMutex(mutex);
                fwprintf(stderr, L"GPU producer failed at stage %ld (%ls), HRESULT 0x%08lx.\n",
                         stage, gpu_stage_name(stage), (unsigned long)error); goto cleanup;
            }
            if (header->published > sequence_start) {
                HRESULT hr = IDXGIKeyedMutex_AcquireSync(gpu_receiver.keyed_mutex, 1, 0);
                if (hr == S_OK) {
                    ID3D11DeviceContext_CopyResource(gpu_receiver.context,
                                                     (ID3D11Resource *)gpu_receiver.private_texture,
                                                     (ID3D11Resource *)gpu_receiver.shared_texture);
                    hr = IDXGIKeyedMutex_ReleaseSync(gpu_receiver.keyed_mutex, 0);
                    if (hr != S_OK) {
                        ReleaseMutex(mutex);
                        fwprintf(stderr, L"GPU startup ReleaseSync(0) failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto cleanup;
                    }
                    sequence_start = header->published;
                    last_sequence = sequence_start;
                    QueryPerformanceCounter(&qpc_start);
                    capture_swaps_start = InterlockedCompareExchange(&header->swaps, 0, 0);
                    ReleaseMutex(mutex);
                    capture_started = TRUE;
                    break;
                }
                if (hr != WAIT_TIMEOUT && hr != DXGI_ERROR_WAIT_TIMEOUT) {
                    ReleaseMutex(mutex);
                    fwprintf(stderr, L"GPU startup AcquireSync(1, 0) failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto cleanup;
                }
            }
            ReleaseMutex(mutex);
            if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) {
                fwprintf(stderr, L"The dedicated hl.exe exited before its first GPU frame.\n"); goto cleanup;
            }
            Sleep(10);
        }
        if (!capture_started) { fwprintf(stderr, L"Timed out waiting for the first GPU frame.\n"); goto cleanup; }
    } else {
        private_pixels = (BYTE *)malloc(max_bytes);
        if (!private_pixels) { fwprintf(stderr, L"Could not allocate the private frame buffer.\n"); goto cleanup; }
    }
    if (!capture_started) {
        QueryPerformanceCounter(&qpc_start);
        capture_swaps_start = InterlockedCompareExchange(&header->swaps, 0, 0);
        capture_started = TRUE;
    }
    while (1) {
        DWORD m = WaitForSingleObject(mutex, 2000);
        if (m != WAIT_OBJECT_0 && m != WAIT_ABANDONED) { print_win_error(L"WaitForSingleObject(backbuffer lock)", m == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError()); goto cleanup; }
        if (gpu_mode && header->gpu_error != 0) {
            LONG stage = header->gpu_stage, error = header->gpu_error;
            ReleaseMutex(mutex);
            fwprintf(stderr, L"GPU producer failed at stage %ld (%ls), HRESULT 0x%08lx.\n",
                     stage, gpu_stage_name(stage), (unsigned long)error); goto cleanup;
        }
        LONG sequence = header->published;
        if (sequence > last_sequence) {
            LONG width = header->width, height = header->height;
            if (width <= 0 || height <= 0 || width > BACKBUFFER_MAX_WIDTH || height > BACKBUFFER_MAX_HEIGHT) {
                ReleaseMutex(mutex);
                fwprintf(stderr, L"Producer published frame %ld with invalid dimensions %ldx%ld.\n", sequence, width, height);
                goto cleanup;
            }
            LONGLONG ready_qpc = header->ready_qpc;
            if (gpu_mode && header->gpu_error != 0) {
                LONG stage = header->gpu_stage, error = header->gpu_error;
                ReleaseMutex(mutex);
                fwprintf(stderr, L"GPU producer failed at stage %ld (%ls), HRESULT 0x%08lx.\n",
                         stage, gpu_stage_name(stage), (unsigned long)error); goto cleanup;
            }
            if (ready_qpc <= qpc_start.QuadPart) {
                ReleaseMutex(mutex);
                fwprintf(stderr, L"Producer frame %ld has ready_qpc outside the capture interval.\n", sequence); goto cleanup;
            }
            if (gpu_mode) {
                HRESULT hr = IDXGIKeyedMutex_AcquireSync(gpu_receiver.keyed_mutex, 1, 0);
                if (hr == WAIT_TIMEOUT || hr == DXGI_ERROR_WAIT_TIMEOUT) {
                    /* Keep this sequence pending; the producer may still own key 0. */
                    ReleaseMutex(mutex);
                    goto capture_iteration_done;
                } else if (hr != S_OK) {
                    ReleaseMutex(mutex);
                    fwprintf(stderr, L"IDXGIKeyedMutex::AcquireSync(1, 0) failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto cleanup;
                } else {
                    ID3D11DeviceContext_CopyResource(gpu_receiver.context,
                                                     (ID3D11Resource *)gpu_receiver.private_texture,
                                                     (ID3D11Resource *)gpu_receiver.shared_texture);
                    hr = IDXGIKeyedMutex_ReleaseSync(gpu_receiver.keyed_mutex, 0);
                    if (hr != S_OK) {
                        ReleaseMutex(mutex);
                        fwprintf(stderr, L"IDXGIKeyedMutex::ReleaseSync(0) failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto cleanup;
                    }
                    consumed++;
                }
            } else {
                SIZE_T bytes = (SIZE_T)width * (SIZE_T)height * 4;
                CopyMemory(private_pixels, ((BYTE *)header) + sizeof(*header), bytes);
                consumed++;
            }
            last_width = width; last_height = height; last_ready_qpc = ready_qpc;
            gaps += (LONGLONG)sequence - (LONGLONG)last_sequence - 1;
            last_sequence = sequence;
        }
        ReleaseMutex(mutex);
capture_iteration_done:
        capture_swaps_end = InterlockedCompareExchange(&header->swaps, 0, 0);
        QueryPerformanceCounter(&qpc_now);
        if (qpc_now.QuadPart - qpc_start.QuadPart >= 9 * qpc_freq.QuadPart) break;
        if (WaitForSingleObject(pi.hProcess, 0) == WAIT_OBJECT_0) { fwprintf(stderr, L"The dedicated hl.exe exited during the benchmark.\n"); goto cleanup; }
        Sleep(1);
    }
    lock_result = WaitForSingleObject(mutex, 2000);
    if (lock_result != WAIT_OBJECT_0 && lock_result != WAIT_ABANDONED) {
        print_win_error(L"WaitForSingleObject(final backbuffer lock)", lock_result == WAIT_TIMEOUT ? ERROR_TIMEOUT : GetLastError()); goto cleanup;
    }
    InterlockedExchange(&header->enabled, 0);
    QueryPerformanceCounter(&qpc_now);
    double capture_seconds = (double)(qpc_now.QuadPart - qpc_start.QuadPart) / (double)qpc_freq.QuadPart;
    capture_swaps_end = InterlockedCompareExchange(&header->swaps, 0, 0);
    LONG published_delta = header->published - sequence_start;
    gaps += (LONGLONG)header->published - last_sequence;
    ReleaseMutex(mutex);
    LONG capture_swap_delta = capture_swaps_end - capture_swaps_start;
    if (capture_swap_delta <= 0) { fwprintf(stderr, L"No relevant backbuffer swaps were reported during %ls capture.\n", gpu_mode ? L"GPU" : L"pixel"); goto cleanup; }
    if (consumed == 0) { fwprintf(stderr, L"No complete %ls frame was published during capture.\n", gpu_mode ? L"GPU" : L"pixel"); goto cleanup; }
    if (timeEndPeriod(1) != TIMERR_NOERROR) fwprintf(stderr, L"Warning: timeEndPeriod(1) failed.\n");
    timer_resolution_enabled = FALSE;
    if (gpu_mode) {
        LARGE_INTEGER drain_start, drain_now;
        HRESULT hr;
        QueryPerformanceCounter(&drain_start);
        ID3D11DeviceContext_End(gpu_receiver.context, (ID3D11Asynchronous *)gpu_receiver.drain_query);
        ID3D11DeviceContext_Flush(gpu_receiver.context);
        do {
            hr = ID3D11DeviceContext_GetData(gpu_receiver.context, (ID3D11Asynchronous *)gpu_receiver.drain_query, NULL, 0, 0);
            if (FAILED(hr)) { fwprintf(stderr, L"D3D11_QUERY_EVENT GetData failed: HRESULT 0x%08lx.\n", (unsigned long)hr); goto cleanup; }
            if (hr == S_FALSE) Sleep(1);
            QueryPerformanceCounter(&drain_now);
        } while (hr == S_FALSE && drain_now.QuadPart - drain_start.QuadPart < 30 * qpc_freq.QuadPart);
        drain_seconds = (double)(drain_now.QuadPart - drain_start.QuadPart) / (double)qpc_freq.QuadPart;
        if (hr != S_OK) { fwprintf(stderr, L"D3D11_QUERY_EVENT did not signal within 30 seconds; GPU drain is unverified.\n"); goto cleanup; }
        gpu_drain_complete = TRUE;
        if (!gpu_write_report(report_path, baseline_seconds, baseline_swap_delta, baseline_fps,
                              capture_seconds, capture_swap_delta, published_delta, consumed,
                              gaps, capture_seconds > 0 ? (double)consumed / capture_seconds : 0,
                              last_width, last_height, gpu_receiver.format, last_ready_qpc,
                              qpc_freq.QuadPart, drain_seconds, gpu_drain_complete)) {
            fwprintf(stderr, L"Could not write GPU benchmark report: %ls\n", report_path); goto cleanup;
        }
        wprintf(L"GPU benchmark complete: baseline %.2f FPS; %ld swaps, %ld published, %lld GPU copies, %lld skipped, %.2f GPU FPS. D3D11 event drain %.3f s.\nReport: %ls\n",
                baseline_fps, capture_swap_delta, published_delta, consumed, gaps,
                capture_seconds > 0 ? (double)consumed / capture_seconds : 0, drain_seconds, report_path);
        wprintf(L"GPU copies completed: %ls; last texture %ldx%ld, DXGI format %u.\n",
                gpu_drain_complete ? L"yes" : L"no", last_width, last_height, (unsigned)gpu_receiver.format);
    } else {
        /* Timer has stopped before this single disk write. */
        if (!write_bmp(bmp_path, private_pixels, last_width, last_height)) {
            fwprintf(stderr, L"Could not write last-frame BMP: %ls\n", bmp_path); goto cleanup;
        }
        bmp_written = TRUE;
        double consumed_fps = capture_seconds > 0 ? (double)consumed / capture_seconds : 0;
        if (!write_report(report_path, baseline_seconds, baseline_swap_delta, baseline_fps,
                          capture_seconds, capture_swap_delta, published_delta, consumed, gaps,
                          consumed_fps, last_width, last_height, last_ready_qpc,
                          qpc_freq.QuadPart, bmp_written)) {
            fwprintf(stderr, L"Could not write benchmark report: %ls\n", report_path); goto cleanup;
        }
        wprintf(L"Benchmark complete: baseline %.2f FPS; capture %ld swaps, %ld published frames, %lld copied, %lld gaps, %.2f copied FPS.\nReport: %ls\n",
                baseline_fps, capture_swap_delta, published_delta, consumed, gaps, consumed_fps, report_path);
        wprintf(L"Last frame: %ls (%ldx%ld)\n", bmp_path, last_width, last_height);
    }
    result = 0;

cleanup:
    if (header) InterlockedExchange(&header->enabled, 0);
    if (gpu_receiver_ready) gpu_destroy_receiver(&gpu_receiver);
    if (timer_resolution_enabled) timeEndPeriod(1);
    if (hook) UnhookWindowsHookEx(hook);
    if (dll) FreeLibrary(dll);
    if (pi.hThread) CloseHandle(pi.hThread);
    if (pi.hProcess) {
        BOOL retain_client = result == 0 && hip_mode && keep_game_open &&
                             WaitForSingleObject(pi.hProcess, 0) != WAIT_OBJECT_0;
        if (retain_client) {
            wprintf(L"Leaving dedicated CS client PID %lu open.\n", pi.dwProcessId);
            fflush(stdout);
        } else if (WaitForSingleObject(pi.hProcess, 0) != WAIT_OBJECT_0) {
            DWORD owner_pid = 0;
            if (window_state.hwnd && GetWindowThreadProcessId(window_state.hwnd, &owner_pid) && owner_pid == pi.dwProcessId)
                PostMessageW(window_state.hwnd, WM_CLOSE, 0, 0);
            if (WaitForSingleObject(pi.hProcess, 2000) != WAIT_OBJECT_0) {
                TerminateProcess(pi.hProcess, 1);
                WaitForSingleObject(pi.hProcess, 2000);
            }
        }
        CloseHandle(pi.hProcess);
    }
    if (private_pixels) free(private_pixels);
    if (header) UnmapViewOfFile(header);
    if (input_bootstrap) UnmapViewOfFile(input_bootstrap);
    if (input_bootstrap_mapping) CloseHandle(input_bootstrap_mapping);
    if (mutex) CloseHandle(mutex);
    if (mapping) CloseHandle(mapping);
    if (profile_mapping) CloseHandle(profile_mapping);
    return result;
}
