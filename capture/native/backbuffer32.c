#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <windows.h>
#include <GL/gl.h>
#include <GL/wglext.h>
#include <d3d11.h>
#include <dxgi.h>
#include <dxgi1_2.h>

#include "backbuffer_protocol.h"
#include "MinHook.h"
#include "client_timing.h"
#include "diagnostic_pacing.h"

#ifndef GL_BGRA
#define GL_BGRA 0x80E1
#endif
#ifndef GL_PIXEL_PACK_BUFFER
#define GL_PIXEL_PACK_BUFFER 0x88EB
#define GL_PIXEL_PACK_BUFFER_BINDING 0x88ED
#endif
#ifndef GL_READ_FRAMEBUFFER
#define GL_READ_FRAMEBUFFER 0x8CA8
#define GL_DRAW_FRAMEBUFFER 0x8CA9
#define GL_READ_FRAMEBUFFER_BINDING 0x8CAA
#define GL_DRAW_FRAMEBUFFER_BINDING 0x8CA6
#define GL_COLOR_ATTACHMENT0 0x8CE0
#define GL_TEXTURE_2D 0x0DE1
#define GL_COLOR_BUFFER_BIT 0x00004000
#define GL_NEAREST 0x2600
#define GL_FRAMEBUFFER_COMPLETE 0x8CD5
#endif

typedef HANDLE (WINAPI *WglDXOpenDeviceNVFn)(void *device);
typedef BOOL (WINAPI *WglDXCloseDeviceNVFn)(HANDLE device);
typedef HANDLE (WINAPI *WglDXRegisterObjectNVFn)(HANDLE device, void *object,
                                                 GLuint name, GLenum type,
                                                 GLenum access);
typedef BOOL (WINAPI *WglDXUnregisterObjectNVFn)(HANDLE device, HANDLE object);
typedef BOOL (WINAPI *WglDXLockObjectsNVFn)(HANDLE device, GLint count,
                                            HANDLE *objects);
typedef BOOL (WINAPI *WglDXUnlockObjectsNVFn)(HANDLE device, GLint count,
                                              HANDLE *objects);
typedef BOOL (WINAPI *WglDXObjectAccessNVFn)(HANDLE object, GLenum access);
typedef void (APIENTRY *GlGenFramebuffersFn)(GLsizei count, GLuint *framebuffers);
typedef void (APIENTRY *GlDeleteFramebuffersFn)(GLsizei count, const GLuint *framebuffers);
typedef void (APIENTRY *GlBindFramebufferFn)(GLenum target, GLuint framebuffer);
typedef void (APIENTRY *GlFramebufferTexture2DFn)(GLenum target, GLenum attachment,
                                                 GLenum textarget, GLuint texture,
                                                 GLint level);
typedef GLenum (APIENTRY *GlCheckFramebufferStatusFn)(GLenum target);
typedef void (APIENTRY *GlBlitFramebufferFn)(GLint src_x0, GLint src_y0,
                                             GLint src_x1, GLint src_y1,
                                             GLint dst_x0, GLint dst_y0,
                                             GLint dst_x1, GLint dst_y1,
                                             GLbitfield mask, GLenum filter);

typedef struct GpuProducer {
    ID3D11Device *device;
    ID3D11DeviceContext *context;
    ID3D11Texture2D *interop_texture;
    ID3D11Texture2D *shared_texture;
    IDXGIKeyedMutex *keyed_mutex;
    HANDLE interop_device;
    HANDLE interop_object;
    HANDLE shared_handle;
    GLuint framebuffer;
    GLuint interop_name;
    GLint width;
    GLint height;
    LUID adapter_luid;
    LONG stage;
    LONG error;
    BOOL initialized;
    BOOL failed;
} GpuProducer;

typedef BOOL (WINAPI *SwapBuffersFn)(HDC);
typedef BOOL (WINAPI *WglSwapBuffersFn)(HDC);
typedef void (APIENTRY *GlBindBufferFn)(GLenum, GLuint);

static SwapBuffersFn g_real_swap_buffers;
static WglSwapBuffersFn g_real_wgl_swap_buffers;
static SRWLOCK g_resource_lock = SRWLOCK_INIT;
static HANDLE g_mutex_handle;
static BackbufferHeader *g_header;
static BackbufferProfile *g_profile;
static volatile LONG g_retry_at;
static volatile LONG g_hooks_ready;
static DWORD g_tls_index = TLS_OUT_OF_INDEXES;
static GlBindBufferFn g_gl_bind_buffer;
static GpuProducer g_gpu;
static WglDXOpenDeviceNVFn g_wgl_dx_open_device;
static WglDXCloseDeviceNVFn g_wgl_dx_close_device;
static WglDXRegisterObjectNVFn g_wgl_dx_register_object;
static WglDXUnregisterObjectNVFn g_wgl_dx_unregister_object;
static WglDXLockObjectsNVFn g_wgl_dx_lock_objects;
static WglDXUnlockObjectsNVFn g_wgl_dx_unlock_objects;
static WglDXObjectAccessNVFn g_wgl_dx_object_access;
static GlGenFramebuffersFn g_gl_gen_framebuffers;
static GlDeleteFramebuffersFn g_gl_delete_framebuffers;
static GlBindFramebufferFn g_gl_bind_framebuffer;
static GlFramebufferTexture2DFn g_gl_framebuffer_texture_2d;
static GlCheckFramebufferStatusFn g_gl_check_framebuffer_status;
static GlBlitFramebufferFn g_gl_blit_framebuffer;

__declspec(dllexport) LRESULT CALLBACK BackbufferGetMessage(int code,
                                                             WPARAM wparam,
                                                             LPARAM lparam);

static void make_object_names(WCHAR *mapping_name, SIZE_T mapping_chars,
                              WCHAR *mutex_name, SIZE_T mutex_chars)
{
    DWORD pid = GetCurrentProcessId();
    wsprintfW(mapping_name, L"Local\\CS16AI.Backbuffer.%lu", (unsigned long)pid);
    wsprintfW(mutex_name, L"Local\\CS16AI.Backbuffer.Lock.%lu", (unsigned long)pid);
    mapping_name[mapping_chars - 1] = L'\0';
    mutex_name[mutex_chars - 1] = L'\0';
}

static BOOL try_open_mapping(void)
{
    WCHAR mapping_name[96];
    WCHAR mutex_name[112];
    HANDLE mapping = NULL;
    HANDLE mutex = NULL;
    BackbufferHeader *header = NULL;
    DWORD now = GetTickCount();

    AcquireSRWLockExclusive(&g_resource_lock);
    if (g_header != NULL) {
        ReleaseSRWLockExclusive(&g_resource_lock);
        return TRUE;
    }
    if ((LONG)(now - g_retry_at) < 0) {
        ReleaseSRWLockExclusive(&g_resource_lock);
        return FALSE;
    }
    g_retry_at = now + 250;
    make_object_names(mapping_name, ARRAYSIZE(mapping_name),
                      mutex_name, ARRAYSIZE(mutex_name));
    mapping = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, mapping_name);
    if (mapping != NULL) {
        header = (BackbufferHeader *)MapViewOfFile(mapping,
                                                   FILE_MAP_READ | FILE_MAP_WRITE,
                                                   0, 0, 0);
    }
    if (header != NULL) {
        mutex = OpenMutexW(SYNCHRONIZE | MUTEX_MODIFY_STATE, FALSE, mutex_name);
    }
    if (header != NULL && mutex != NULL) {
        WCHAR profile_name[112];
        wsprintfW(profile_name, L"Local\\CS16AI.Backbuffer.Profile.%lu",
                  (unsigned long)GetCurrentProcessId());
        HANDLE profile = OpenFileMappingW(FILE_MAP_WRITE, FALSE, profile_name);
        if (profile != NULL) {
            g_profile = (BackbufferProfile *)MapViewOfFile(
                profile, FILE_MAP_WRITE, 0, 0, sizeof(BackbufferProfile));
            CloseHandle(profile);
        }
        diagnostic_prepare_pacing();
        ClientTimingInitialize();
        g_mutex_handle = mutex;
        g_header = header;
        CloseHandle(mapping);
        ReleaseSRWLockExclusive(&g_resource_lock);
        return TRUE;
    }
    if (header != NULL) UnmapViewOfFile(header);
    if (mutex != NULL) CloseHandle(mutex);
    if (mapping != NULL) CloseHandle(mapping);
    ReleaseSRWLockExclusive(&g_resource_lock);
    return FALSE;
}

static PROC valid_wgl_proc(const char *name)
{
    PROC proc = wglGetProcAddress(name);
    if (proc == NULL || proc == (PROC)1 || proc == (PROC)2 ||
        proc == (PROC)3 || proc == (PROC)(LONG_PTR)-1) {
        return NULL;
    }
    return proc;
}

static void initialize_gl_helpers(void)
{
    if (g_gl_bind_buffer == NULL) {
        g_gl_bind_buffer = (GlBindBufferFn)valid_wgl_proc("glBindBuffer");
    }
}

static BOOL client_size(HDC dc, GLint *width, GLint *height)
{
    HWND window = WindowFromDC(dc);
    RECT client;
    LONG w, h;
    if (window == NULL || !GetClientRect(window, &client)) return FALSE;
    w = client.right - client.left;
    h = client.bottom - client.top;
    if (w <= 0 || h <= 0 || w > BACKBUFFER_MAX_WIDTH ||
        h > BACKBUFFER_MAX_HEIGHT) return FALSE;
    *width = (GLint)w;
    *height = (GLint)h;
    return TRUE;
}

static void initialize_gpu_helpers(void)
{
    if (g_wgl_dx_open_device != NULL) return;
    g_wgl_dx_open_device = (WglDXOpenDeviceNVFn)valid_wgl_proc("wglDXOpenDeviceNV");
    g_wgl_dx_close_device = (WglDXCloseDeviceNVFn)valid_wgl_proc("wglDXCloseDeviceNV");
    g_wgl_dx_register_object = (WglDXRegisterObjectNVFn)valid_wgl_proc("wglDXRegisterObjectNV");
    g_wgl_dx_unregister_object = (WglDXUnregisterObjectNVFn)valid_wgl_proc("wglDXUnregisterObjectNV");
    g_wgl_dx_lock_objects = (WglDXLockObjectsNVFn)valid_wgl_proc("wglDXLockObjectsNV");
    g_wgl_dx_unlock_objects = (WglDXUnlockObjectsNVFn)valid_wgl_proc("wglDXUnlockObjectsNV");
    g_wgl_dx_object_access = (WglDXObjectAccessNVFn)valid_wgl_proc("wglDXObjectAccessNV");
    g_gl_gen_framebuffers = (GlGenFramebuffersFn)valid_wgl_proc("glGenFramebuffers");
    g_gl_delete_framebuffers = (GlDeleteFramebuffersFn)valid_wgl_proc("glDeleteFramebuffers");
    g_gl_bind_framebuffer = (GlBindFramebufferFn)valid_wgl_proc("glBindFramebuffer");
    g_gl_framebuffer_texture_2d = (GlFramebufferTexture2DFn)valid_wgl_proc("glFramebufferTexture2D");
    g_gl_check_framebuffer_status = (GlCheckFramebufferStatusFn)valid_wgl_proc("glCheckFramebufferStatus");
    g_gl_blit_framebuffer = (GlBlitFramebufferFn)valid_wgl_proc("glBlitFramebuffer");
}

static void gpu_fail(LONG stage, LONG error)
{
    g_gpu.stage = stage;
    g_gpu.error = error != 0 ? error : ERROR_GEN_FAILURE;
    g_gpu.failed = TRUE;
}

static void gpu_set_stage(LONG stage)
{
    g_gpu.stage = stage;
}

static void clear_previous_gl_errors(void)
{
    // GoldSrc can leave an error pending before SwapBuffers. Attribute only
    // errors from this module's GL operations to the capture stage.
    for (unsigned int i = 0; i < 8 && glGetError() != GL_NO_ERROR; ++i) {}
}

static void gpu_release_resources(void)
{
    if (g_gpu.interop_device != NULL && g_gpu.interop_object != NULL &&
        g_wgl_dx_unregister_object != NULL) {
        g_wgl_dx_unregister_object(g_gpu.interop_device, g_gpu.interop_object);
    }
    if (g_gpu.framebuffer != 0 && g_gl_delete_framebuffers != NULL) {
        g_gl_delete_framebuffers(1, &g_gpu.framebuffer);
    }
    if (g_gpu.interop_name != 0) glDeleteTextures(1, &g_gpu.interop_name);
    if (g_gpu.interop_device != NULL && g_wgl_dx_close_device != NULL) {
        g_wgl_dx_close_device(g_gpu.interop_device);
    }
    if (g_gpu.shared_handle != NULL) CloseHandle(g_gpu.shared_handle);
    if (g_gpu.keyed_mutex != NULL) IDXGIKeyedMutex_Release(g_gpu.keyed_mutex);
    if (g_gpu.shared_texture != NULL) ID3D11Texture2D_Release(g_gpu.shared_texture);
    if (g_gpu.interop_texture != NULL) ID3D11Texture2D_Release(g_gpu.interop_texture);
    if (g_gpu.context != NULL) ID3D11DeviceContext_Release(g_gpu.context);
    if (g_gpu.device != NULL) ID3D11Device_Release(g_gpu.device);
    ZeroMemory(&g_gpu, sizeof(g_gpu));
}

static BOOL gpu_initialize(HDC dc, GLint width, GLint height)
{
    static const D3D_FEATURE_LEVEL levels[] = {
        D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0,
        D3D_FEATURE_LEVEL_10_1, D3D_FEATURE_LEVEL_10_0
    };
    D3D_FEATURE_LEVEL selected_level;
    HRESULT hr;
    IDXGIDevice *dxgi_device = NULL;
    IDXGIAdapter *adapter = NULL;
    DXGI_ADAPTER_DESC adapter_desc;
    D3D11_TEXTURE2D_DESC desc;
    GLuint texture = 0;
    GLint old_read_fbo = 0, old_draw_fbo = 0, old_texture = 0;
    GLenum gl_error, framebuffer_status;
    BOOL ok = FALSE;

    gpu_set_stage(BACKBUFFER_GPU_CONTEXT);
    if (wglGetCurrentContext() == NULL || wglGetCurrentDC() != dc) {
        gpu_fail(BACKBUFFER_GPU_CONTEXT, ERROR_INVALID_HANDLE);
        return FALSE;
    }
    initialize_gpu_helpers();
    if (g_wgl_dx_open_device == NULL || g_wgl_dx_close_device == NULL ||
        g_wgl_dx_register_object == NULL || g_wgl_dx_unregister_object == NULL ||
        g_wgl_dx_lock_objects == NULL || g_wgl_dx_unlock_objects == NULL ||
        g_gl_gen_framebuffers == NULL || g_gl_delete_framebuffers == NULL ||
        g_gl_bind_framebuffer == NULL || g_gl_framebuffer_texture_2d == NULL ||
        g_gl_check_framebuffer_status == NULL ||
        g_gl_blit_framebuffer == NULL) {
        gpu_fail(BACKBUFFER_GPU_CONTEXT, ERROR_NOT_SUPPORTED);
        return FALSE;
    }

    gpu_set_stage(BACKBUFFER_GPU_D3D_DEVICE);
    hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
                           D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels,
                           ARRAYSIZE(levels), D3D11_SDK_VERSION,
                           &g_gpu.device, &selected_level, &g_gpu.context);
    if (FAILED(hr)) {
        /* Older runtimes reject the 11.1 feature-level token. */
        hr = D3D11CreateDevice(NULL, D3D_DRIVER_TYPE_HARDWARE, NULL,
                               D3D11_CREATE_DEVICE_BGRA_SUPPORT, levels + 1,
                               ARRAYSIZE(levels) - 1, D3D11_SDK_VERSION,
                               &g_gpu.device, &selected_level, &g_gpu.context);
    }
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_D3D_DEVICE, (LONG)hr);
        goto done;
    }

    gpu_set_stage(BACKBUFFER_GPU_ADAPTER);
    hr = ID3D11Device_QueryInterface(g_gpu.device, &IID_IDXGIDevice, (void **)&dxgi_device);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_ADAPTER, (LONG)hr);
        goto done;
    }
    hr = IDXGIDevice_GetAdapter(dxgi_device, &adapter);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_ADAPTER, (LONG)hr);
        goto done;
    }
    hr = IDXGIAdapter_GetDesc(adapter, &adapter_desc);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_ADAPTER, (LONG)hr);
        goto done;
    }
    g_gpu.adapter_luid = adapter_desc.AdapterLuid;

    gpu_set_stage(BACKBUFFER_GPU_INTEROP_TEXTURE);
    ZeroMemory(&desc, sizeof(desc));
    desc.Width = (UINT)width;
    desc.Height = (UINT)height;
    desc.MipLevels = 1;
    desc.ArraySize = 1;
    desc.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    desc.SampleDesc.Count = 1;
    desc.Usage = D3D11_USAGE_DEFAULT;
    desc.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED;
    hr = ID3D11Device_CreateTexture2D(g_gpu.device, &desc, NULL, &g_gpu.interop_texture);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_INTEROP_TEXTURE, (LONG)hr);
        goto done;
    }
    g_gpu.interop_device = g_wgl_dx_open_device(g_gpu.device);
    if (g_gpu.interop_device == NULL) {
        gpu_fail(BACKBUFFER_GPU_ADAPTER, (LONG)GetLastError());
        goto done;
    }
    glGenTextures(1, &texture);
    if (texture == 0) {
        gpu_fail(BACKBUFFER_GPU_INTEROP_REGISTRATION, ERROR_NOT_ENOUGH_MEMORY);
        goto done;
    }
    g_gpu.interop_object = g_wgl_dx_register_object(g_gpu.interop_device,
                                                    g_gpu.interop_texture,
                                                    texture, GL_TEXTURE_2D,
                                                    WGL_ACCESS_READ_WRITE_NV);
    if (g_gpu.interop_object == NULL) {
        gpu_fail(BACKBUFFER_GPU_INTEROP_REGISTRATION, (LONG)GetLastError());
        glDeleteTextures(1, &texture);
        goto done;
    }
    g_gpu.interop_name = texture;
    if (g_wgl_dx_object_access != NULL &&
        !g_wgl_dx_object_access(g_gpu.interop_object, WGL_ACCESS_READ_WRITE_NV)) {
        gpu_fail(BACKBUFFER_GPU_INTEROP_REGISTRATION, (LONG)GetLastError());
        goto done;
    }

    gpu_set_stage(BACKBUFFER_GPU_FRAMEBUFFER);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &old_read_fbo);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &old_draw_fbo);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &old_texture);
    g_gl_gen_framebuffers(1, &g_gpu.framebuffer);
    g_gl_bind_framebuffer(GL_DRAW_FRAMEBUFFER, g_gpu.framebuffer);
    glBindTexture(GL_TEXTURE_2D, texture);
    g_gl_framebuffer_texture_2d(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                                GL_TEXTURE_2D, texture, 0);
    framebuffer_status = g_gl_check_framebuffer_status(GL_DRAW_FRAMEBUFFER);
    if (framebuffer_status != GL_FRAMEBUFFER_COMPLETE) {
        gpu_fail(BACKBUFFER_GPU_FRAMEBUFFER, (LONG)framebuffer_status);
    }
    g_gl_bind_framebuffer(GL_READ_FRAMEBUFFER, (GLuint)old_read_fbo);
    g_gl_bind_framebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)old_draw_fbo);
    glBindTexture(GL_TEXTURE_2D, (GLuint)old_texture);
    gl_error = glGetError();
    if (g_gpu.framebuffer == 0 || gl_error != GL_NO_ERROR || g_gpu.failed) {
        if (!g_gpu.failed) {
            gpu_fail(BACKBUFFER_GPU_FRAMEBUFFER,
                     gl_error != GL_NO_ERROR ? (LONG)gl_error : ERROR_NOT_ENOUGH_MEMORY);
        }
        goto done;
    }

    gpu_set_stage(BACKBUFFER_GPU_SHARED_TEXTURE);
    desc.MiscFlags = D3D11_RESOURCE_MISC_SHARED_KEYEDMUTEX |
                     D3D11_RESOURCE_MISC_SHARED_NTHANDLE;
    hr = ID3D11Device_CreateTexture2D(g_gpu.device, &desc, NULL, &g_gpu.shared_texture);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_SHARED_TEXTURE, (LONG)hr);
        goto done;
    }
    hr = ID3D11Texture2D_QueryInterface(g_gpu.shared_texture,
                                        &IID_IDXGIKeyedMutex,
                                        (void **)&g_gpu.keyed_mutex);
    if (FAILED(hr)) {
        gpu_fail(BACKBUFFER_GPU_SHARED_TEXTURE, (LONG)hr);
        goto done;
    }
    {
        IDXGIResource1 *resource = NULL;
        hr = ID3D11Texture2D_QueryInterface(g_gpu.shared_texture,
                                            &IID_IDXGIResource1,
                                            (void **)&resource);
        if (SUCCEEDED(hr)) {
            hr = IDXGIResource1_CreateSharedHandle(resource, NULL,
                                                   DXGI_SHARED_RESOURCE_READ |
                                                   DXGI_SHARED_RESOURCE_WRITE,
                                                   NULL, &g_gpu.shared_handle);
            IDXGIResource1_Release(resource);
        }
    }
    if (FAILED(hr) || g_gpu.shared_handle == NULL) {
        gpu_fail(BACKBUFFER_GPU_SHARED_TEXTURE,
                 FAILED(hr) ? (LONG)hr : ERROR_INVALID_HANDLE);
        goto done;
    }
    g_gpu.width = width;
    g_gpu.height = height;
    g_gpu.initialized = TRUE;
    ok = TRUE;
done:
    if (adapter != NULL) IDXGIAdapter_Release(adapter);
    if (dxgi_device != NULL) IDXGIDevice_Release(dxgi_device);
    if (!ok) {
        LONG failure_stage = g_gpu.stage;
        LONG failure_error = g_gpu.error;
        BOOL failed = g_gpu.failed;
        gpu_release_resources();
        g_gpu.stage = failure_stage;
        g_gpu.error = failure_error;
        g_gpu.failed = failed;
        if (!failed) gpu_fail(BACKBUFFER_GPU_CONTEXT, ERROR_GEN_FAILURE);
    }
    return ok;
}

static void publish_gpu_error(void)
{
    DWORD wait_result;
    if (g_mutex_handle == NULL || g_header == NULL || !g_gpu.failed) return;
    wait_result = WaitForSingleObject(g_mutex_handle, 0);
    if (wait_result == WAIT_OBJECT_0 || wait_result == WAIT_ABANDONED) {
        g_header->gpu_error = g_gpu.error;
        g_header->gpu_stage = g_gpu.stage;
        ReleaseMutex(g_mutex_handle);
    }
}

static void profile_stamp(LARGE_INTEGER *stamp)
{
    if (g_profile != NULL) QueryPerformanceCounter(stamp);
}

static void produce_gpu_frame(HDC dc, LONG mode, LONG swap)
{
    GLint width, height;
    const BOOL prepare_cnn = mode == BACKBUFFER_CNN_MODE;
    HWND window;
    RECT client;
    GLint old_read_fbo, old_draw_fbo, old_read_buffer, old_default_read_buffer;
    GLboolean old_scissor;
    LARGE_INTEGER ready;
    HRESULT hr;
    DWORD wait_result;
    BOOL locked = FALSE;
    GLenum gl_error;
    LARGE_INTEGER timings[7];

    if (g_header == NULL || g_mutex_handle == NULL ||
        InterlockedCompareExchange(&g_header->enabled, 0, 0) != mode ||
        wglGetCurrentContext() == NULL) return;
    profile_stamp(&timings[0]);
    window = WindowFromDC(dc);
    if (window == NULL || !GetClientRect(window, &client)) {
        gpu_fail(BACKBUFFER_GPU_CONTEXT,
                 window == NULL ? ERROR_INVALID_HANDLE : (LONG)GetLastError());
        publish_gpu_error();
        return;
    }
    width = client.right - client.left;
    height = client.bottom - client.top;
    if (width <= 0 || height <= 0) return;
    if (width > BACKBUFFER_MAX_WIDTH || height > BACKBUFFER_MAX_HEIGHT) {
        gpu_fail(BACKBUFFER_GPU_SIZE_CHANGED, ERROR_BUFFER_OVERFLOW);
        publish_gpu_error();
        return;
    }
    if (g_gpu.failed) { publish_gpu_error(); return; }
    clear_previous_gl_errors();
    if (!g_gpu.initialized && !gpu_initialize(dc, width, height)) {
        publish_gpu_error();
        return;
    }
    if (width != g_gpu.width || height != g_gpu.height) {
        gpu_fail(BACKBUFFER_GPU_SIZE_CHANGED, ERROR_NOT_SUPPORTED);
        publish_gpu_error();
        return;
    }

    wait_result = WaitForSingleObject(g_mutex_handle, 0);
    if (wait_result != WAIT_OBJECT_0 && wait_result != WAIT_ABANDONED) {
        if (g_profile) InterlockedIncrement(&g_profile->metadata_busy);
        return;
    }
    profile_stamp(&timings[1]);
    if (InterlockedCompareExchange(&g_header->enabled, 0, 0) != mode) {
        ReleaseMutex(g_mutex_handle);
        return;
    }
    gpu_set_stage(BACKBUFFER_GPU_SHARED_LOCK);
    hr = IDXGIKeyedMutex_AcquireSync(g_gpu.keyed_mutex, 0, 0);
    if (hr == DXGI_ERROR_WAIT_TIMEOUT || hr == (HRESULT)WAIT_TIMEOUT) {
        if (g_profile) InterlockedIncrement(&g_profile->texture_busy);
        ReleaseMutex(g_mutex_handle);
        return;
    }
    if (hr != S_OK) {
        gpu_fail(BACKBUFFER_GPU_SHARED_LOCK, (LONG)hr);
        g_header->gpu_error = g_gpu.error;
        g_header->gpu_stage = g_gpu.stage;
        ReleaseMutex(g_mutex_handle);
        return;
    }

    profile_stamp(&timings[2]);
    gpu_set_stage(BACKBUFFER_GPU_INTEROP_LOCK);
    if (!g_wgl_dx_lock_objects(g_gpu.interop_device, 1, &g_gpu.interop_object)) {
        gpu_fail(BACKBUFFER_GPU_INTEROP_LOCK, (LONG)GetLastError());
        goto fail_locked;
    }
    profile_stamp(&timings[3]);
    locked = TRUE;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &old_read_fbo);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &old_draw_fbo);
    glGetIntegerv(GL_READ_BUFFER, &old_read_buffer);
    old_scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (old_scissor) glDisable(GL_SCISSOR_TEST);
    g_gl_bind_framebuffer(GL_READ_FRAMEBUFFER, 0);
    glGetIntegerv(GL_READ_BUFFER, &old_default_read_buffer);
    glReadBuffer(GL_BACK);
    g_gl_bind_framebuffer(GL_DRAW_FRAMEBUFFER, g_gpu.framebuffer);
    gpu_set_stage(BACKBUFFER_GPU_BLIT);
    // A same-size blit can resolve a multisampled backbuffer. Crop, flip, and
    // resize the CNN input together in the receiver's D3D12 shader.
    g_gl_blit_framebuffer(0, 0, width, height, 0, 0, width, height,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
    gl_error = glGetError();
    glReadBuffer((GLenum)old_default_read_buffer);
    g_gl_bind_framebuffer(GL_READ_FRAMEBUFFER, (GLuint)old_read_fbo);
    g_gl_bind_framebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)old_draw_fbo);
    glReadBuffer((GLenum)old_read_buffer);
    if (old_scissor) glEnable(GL_SCISSOR_TEST);
    if (gl_error != GL_NO_ERROR) {
        gpu_fail(BACKBUFFER_GPU_BLIT, (LONG)gl_error);
        goto fail_locked;
    }
    profile_stamp(&timings[4]);
    if (!g_wgl_dx_unlock_objects(g_gpu.interop_device, 1, &g_gpu.interop_object)) {
        locked = FALSE;
        gpu_fail(BACKBUFFER_GPU_INTEROP_LOCK, (LONG)GetLastError());
        goto fail_locked;
    }
    profile_stamp(&timings[5]);
    locked = FALSE;

    ID3D11DeviceContext_CopyResource(g_gpu.context,
                                     (ID3D11Resource *)g_gpu.shared_texture,
                                     (ID3D11Resource *)g_gpu.interop_texture);
    profile_stamp(&timings[6]);
    gpu_set_stage(BACKBUFFER_GPU_SHARED_RELEASE);
    hr = IDXGIKeyedMutex_ReleaseSync(g_gpu.keyed_mutex, 1);
    if (hr != S_OK) {
        gpu_fail(BACKBUFFER_GPU_SHARED_RELEASE, (LONG)hr);
        g_header->gpu_error = g_gpu.error;
        g_header->gpu_stage = g_gpu.stage;
        ReleaseMutex(g_mutex_handle);
        return;
    }

    QueryPerformanceCounter(&ready);
    g_header->width = width;
    g_header->height = height;
    g_header->reserved = prepare_cnn ? (LONG)(((UINT)width << 16) | (UINT)height) : 0;
    g_header->ready_qpc = ready.QuadPart;
    g_header->gpu_handle = (UINT64)(ULONG_PTR)g_gpu.shared_handle;
    g_header->gpu_adapter = g_gpu.adapter_luid;
    g_header->gpu_error = 0;
    g_header->gpu_stage = BACKBUFFER_GPU_READY;
    LONG sequence = InterlockedIncrement(&g_header->published);
    if (g_profile) {
        g_profile->sequence = sequence;
        g_profile->swap = swap;
        g_profile->metadata_busy_at_publish = InterlockedCompareExchange(&g_profile->metadata_busy, 0, 0);
        g_profile->texture_busy_at_publish = InterlockedCompareExchange(&g_profile->texture_busy, 0, 0);
        for (unsigned i = 0; i < ARRAYSIZE(timings); ++i)
            g_profile->qpc[i] = timings[i].QuadPart;
    }
    ReleaseMutex(g_mutex_handle);
    if (ClientTimingEnabled())
        ClientTimingRecordPublication((DWORD)sequence, ready.QuadPart);
    return;

fail_locked:
    if (locked) g_wgl_dx_unlock_objects(g_gpu.interop_device, 1, &g_gpu.interop_object);
    IDXGIKeyedMutex_ReleaseSync(g_gpu.keyed_mutex, 0);
    g_header->gpu_error = g_gpu.error;
    g_header->gpu_stage = g_gpu.stage;
    ReleaseMutex(g_mutex_handle);
}

static void read_backbuffer(HDC dc)
{
    GLint width, height;
    GLint old_read_buffer;
    GLint old_pack_alignment;
    GLint old_pack_row_length;
    GLint old_pack_skip_pixels;
    GLint old_pack_skip_rows;
    GLint old_pack_swap_bytes;
    GLint old_pack_lsb_first;
    GLint old_pack_buffer = 0;
    BOOL has_pack_buffer;
    LARGE_INTEGER ready;
    BYTE *pixels;
    DWORD wait_result;

    if (g_header == NULL || g_mutex_handle == NULL ||
        InterlockedCompareExchange(&g_header->enabled, 0, 0) != 2 ||
        wglGetCurrentContext() == NULL || !client_size(dc, &width, &height)) {
        return;
    }

    wait_result = WaitForSingleObject(g_mutex_handle, 0);
    if (wait_result != WAIT_OBJECT_0 && wait_result != WAIT_ABANDONED) return;

    if (InterlockedCompareExchange(&g_header->enabled, 0, 0) != 2) {
        ReleaseMutex(g_mutex_handle);
        return;
    }

    initialize_gl_helpers();
    has_pack_buffer = g_gl_bind_buffer != NULL;
    glGetIntegerv(GL_READ_BUFFER, &old_read_buffer);
    glGetIntegerv(GL_PACK_ALIGNMENT, &old_pack_alignment);
    glGetIntegerv(GL_PACK_ROW_LENGTH, &old_pack_row_length);
    glGetIntegerv(GL_PACK_SKIP_PIXELS, &old_pack_skip_pixels);
    glGetIntegerv(GL_PACK_SKIP_ROWS, &old_pack_skip_rows);
    glGetIntegerv(GL_PACK_SWAP_BYTES, &old_pack_swap_bytes);
    glGetIntegerv(GL_PACK_LSB_FIRST, &old_pack_lsb_first);
    if (has_pack_buffer) {
        glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &old_pack_buffer);
        g_gl_bind_buffer(GL_PIXEL_PACK_BUFFER, 0);
    }

    glReadBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SWAP_BYTES, GL_FALSE);
    glPixelStorei(GL_PACK_LSB_FIRST, GL_FALSE);

    pixels = (BYTE *)(g_header + 1);
    glReadPixels(0, 0, width, height, GL_BGRA, GL_UNSIGNED_BYTE, pixels);

    glPixelStorei(GL_PACK_ALIGNMENT, old_pack_alignment);
    glPixelStorei(GL_PACK_ROW_LENGTH, old_pack_row_length);
    glPixelStorei(GL_PACK_SKIP_PIXELS, old_pack_skip_pixels);
    glPixelStorei(GL_PACK_SKIP_ROWS, old_pack_skip_rows);
    glPixelStorei(GL_PACK_SWAP_BYTES, old_pack_swap_bytes);
    glPixelStorei(GL_PACK_LSB_FIRST, old_pack_lsb_first);
    if (has_pack_buffer) g_gl_bind_buffer(GL_PIXEL_PACK_BUFFER, (GLuint)old_pack_buffer);
    glReadBuffer((GLenum)old_read_buffer);

    QueryPerformanceCounter(&ready);
    g_header->width = width;
    g_header->height = height;
    g_header->ready_qpc = ready.QuadPart;
    InterlockedIncrement(&g_header->published);
    ReleaseMutex(g_mutex_handle);
}

static BOOL capture_before_swap(HDC dc)
{
    LONG enabled;
    if (!try_open_mapping()) return FALSE;
    enabled = InterlockedCompareExchange(&g_header->enabled, 0, 0);
    if (enabled != 1 && enabled != 2 && enabled != 3 && enabled != BACKBUFFER_CNN_MODE) {
        if (enabled == 0 && ClientTimingEnabled()) ClientTimingFlush();
        return FALSE;
    }
    if (ClientTimingEnabled()) ClientTimingTryInstall();

    /* Swaps is deliberately atomic and outside the pixel-copy mutex so a
       contended receiver never stalls the game or hides an observed swap. */
    LONG swap = InterlockedIncrement(&g_header->swaps);
    if (enabled == 2) read_backbuffer(dc);
    else if (enabled == 3 || enabled == BACKBUFFER_CNN_MODE) produce_gpu_frame(dc, enabled, swap);
    return TRUE;
}

static BOOL WINAPI hooked_swap_buffers(HDC dc)
{
    BOOL result;
    BOOL captured = FALSE;
    BOOL guarded = g_tls_index != TLS_OUT_OF_INDEXES &&
                   TlsGetValue(g_tls_index) != NULL;
    if (guarded) return g_real_swap_buffers != NULL ? g_real_swap_buffers(dc) : FALSE;
    if (g_tls_index != TLS_OUT_OF_INDEXES) TlsSetValue(g_tls_index, (LPVOID)1);
    if (wglGetCurrentContext() != NULL) captured = capture_before_swap(dc);
    result = g_real_swap_buffers != NULL ? g_real_swap_buffers(dc) : FALSE;
    if (result && captured && diagnostic_pacing_enabled()) diagnostic_pace_after_swap();
    if (g_tls_index != TLS_OUT_OF_INDEXES) TlsSetValue(g_tls_index, NULL);
    return result;
}

static BOOL WINAPI hooked_wgl_swap_buffers(HDC dc)
{
    BOOL result;
    BOOL captured = FALSE;
    BOOL guarded = g_tls_index != TLS_OUT_OF_INDEXES &&
                   TlsGetValue(g_tls_index) != NULL;
    if (guarded) return g_real_wgl_swap_buffers != NULL ? g_real_wgl_swap_buffers(dc) : FALSE;
    if (g_tls_index != TLS_OUT_OF_INDEXES) TlsSetValue(g_tls_index, (LPVOID)1);
    if (wglGetCurrentContext() != NULL) captured = capture_before_swap(dc);
    result = g_real_wgl_swap_buffers != NULL ? g_real_wgl_swap_buffers(dc) : FALSE;
    if (result && captured && diagnostic_pacing_enabled()) diagnostic_pace_after_swap();
    if (g_tls_index != TLS_OUT_OF_INDEXES) TlsSetValue(g_tls_index, NULL);
    return result;
}

static BOOL install_hooks(void)
{
    MH_STATUS status;
    LPVOID wgl_target = NULL;
    LPVOID gdi_target = NULL;
    BOOL installed = FALSE;
    HMODULE self = NULL;
    if (InterlockedCompareExchange(&g_hooks_ready, 1, 0) != 0) return TRUE;

    g_tls_index = TlsAlloc();
    if (g_tls_index == TLS_OUT_OF_INDEXES) goto fail;

    GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                       GET_MODULE_HANDLE_EX_FLAG_PIN,
                       (LPCWSTR)(const void *)&BackbufferGetMessage, &self);

    status = MH_Initialize();
    if (status != MH_OK && status != MH_ERROR_ALREADY_INITIALIZED) goto fail;

    status = MH_CreateHookApiEx(L"opengl32.dll", "wglSwapBuffers",
                                (LPVOID)hooked_wgl_swap_buffers,
                                (LPVOID *)&g_real_wgl_swap_buffers, &wgl_target);
    if (status == MH_OK && MH_EnableHook(wgl_target) == MH_OK) installed = TRUE;

    status = MH_CreateHookApiEx(L"gdi32.dll", "SwapBuffers",
                                (LPVOID)hooked_swap_buffers,
                                (LPVOID *)&g_real_swap_buffers, &gdi_target);
    if (status == MH_OK && MH_EnableHook(gdi_target) == MH_OK) installed = TRUE;

    if (!installed) goto fail;
    InterlockedExchange(&g_hooks_ready, 2);
    return TRUE;

fail:
    InterlockedExchange(&g_hooks_ready, -1);
    return FALSE;
}

__declspec(dllexport) LRESULT CALLBACK BackbufferGetMessage(int code,
                                                             WPARAM wparam,
                                                             LPARAM lparam)
{
    if (code == HC_ACTION && InterlockedCompareExchange(&g_hooks_ready, 0, 0) == 0) {
        install_hooks();
    }
    return CallNextHookEx(NULL, code, wparam, lparam);
}
