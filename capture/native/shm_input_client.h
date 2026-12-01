#ifndef CS16_SHM_INPUT_CLIENT_H
#define CS16_SHM_INPUT_CLIENT_H

#include <windows.h>

enum ShmPollFallbackReason {
    SHM_POLL_REGISTRATION_FAILED = 1,
    SHM_POLL_QUEUE_TIMEOUT = 2,
    SHM_POLL_LEASE_EXPIRED = 3,
};

BOOL ShmInputInitialize(void);
BOOL ShmInputEnabled(void);
void ShmInputPoll(void);
void ShmInputShutdown(void);

#endif
