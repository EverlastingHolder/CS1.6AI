#ifndef CS16AI_SHM_SDK_BOOTSTRAP_H
#define CS16AI_SHM_SDK_BOOTSTRAP_H

#include <windows.h>
#include <stdint.h>

#define SHM_SDK_BOOTSTRAP_MAGIC UINT32_C(0x33495343)
#define SHM_SDK_BOOTSTRAP_VERSION UINT32_C(1)

typedef struct ShmSdkBootstrap {
    uint32_t magic;
    uint32_t version;
    uint32_t bytes;
    uint32_t game_pid;
    uint64_t session;
    uint32_t client_cmd;
    uint32_t add_command;
} ShmSdkBootstrap;

#if defined(__cplusplus)
static_assert(sizeof(ShmSdkBootstrap) == 32, "Shared-memory SDK bootstrap ABI must be 32 bytes");
#else
_Static_assert(sizeof(ShmSdkBootstrap) == 32, "Shared-memory SDK bootstrap ABI must be 32 bytes");
#endif

/* Starts one owned process under DEBUG_ONLY_THIS_PROCESS until the matching
   SDK Initialize entry point has supplied a validated version-7 table. */
BOOL shm_sdk_create_and_bootstrap(const wchar_t *executable, const wchar_t *command_line,
                                  const wchar_t *working_directory, STARTUPINFOW *startup,
                                  const wchar_t *client_dll, uint64_t session,
                                  PROCESS_INFORMATION *process, HANDLE *mapping,
                                  ShmSdkBootstrap **view);

#endif
