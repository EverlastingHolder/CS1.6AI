#ifndef CS16_DIAGNOSTIC_PACING_H
#define CS16_DIAGNOSTIC_PACING_H

#include <windows.h>
#include <wchar.h>
#include <stdlib.h>

// A cap for timing experiments only. Pace the thread after the game's real
// swap has returned, outside capture, publication and all GPU interop calls.
static INIT_ONCE diagnostic_pace_once = INIT_ONCE_STATIC_INIT;
static LONGLONG diagnostic_period_qpc, diagnostic_frequency_qpc;
static HANDLE diagnostic_timer;
static LONG diagnostic_pacing_thread;
static LONGLONG diagnostic_last_return;

static BOOL CALLBACK diagnostic_init_pacing(PINIT_ONCE once, PVOID parameter, PVOID *context)
{
    (void)once;
    (void)parameter;
    (void)context;
    wchar_t value[16];
    DWORD length = GetEnvironmentVariableW(L"CS16_CAPTURE_DIAGNOSTIC_FPS", value, ARRAYSIZE(value));
    if (!length || length >= ARRAYSIZE(value)) return TRUE;
    wchar_t *end;
    long fps = wcstol(value, &end, 10);
    LARGE_INTEGER frequency;
    if (*end || fps < 20 || fps > 240 || !QueryPerformanceFrequency(&frequency)) return TRUE;
    diagnostic_frequency_qpc = frequency.QuadPart;
    diagnostic_period_qpc = diagnostic_frequency_qpc / fps;
#ifdef CREATE_WAITABLE_TIMER_HIGH_RESOLUTION
    diagnostic_timer = CreateWaitableTimerExW(NULL, NULL, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                                             TIMER_MODIFY_STATE | SYNCHRONIZE);
#endif
    return TRUE;
}

static void diagnostic_prepare_pacing(void)
{
    InitOnceExecuteOnce(&diagnostic_pace_once, diagnostic_init_pacing, NULL, NULL);
}

static BOOL diagnostic_pacing_enabled(void)
{
    return diagnostic_period_qpc != 0;
}

static void diagnostic_pace_after_swap(void)
{
    LONG thread = (LONG)GetCurrentThreadId();
    LONG owner = InterlockedCompareExchange(&diagnostic_pacing_thread, thread, 0);
    if (owner && owner != thread) return;
    LARGE_INTEGER now;
    QueryPerformanceCounter(&now);
    if (diagnostic_last_return) {
        LONGLONG remaining = diagnostic_last_return + diagnostic_period_qpc - now.QuadPart;
        if (remaining > 0) {
            LARGE_INTEGER due;
            due.QuadPart = -(remaining * 10000000 / diagnostic_frequency_qpc);
            if (diagnostic_timer && SetWaitableTimer(diagnostic_timer, &due, 0, NULL, NULL, FALSE))
                WaitForSingleObject(diagnostic_timer, INFINITE);
            else
                Sleep((DWORD)((remaining * 1000 + diagnostic_frequency_qpc - 1)
                    / diagnostic_frequency_qpc));
            QueryPerformanceCounter(&now);
        }
    }
    diagnostic_last_return = now.QuadPart;
}

#endif
