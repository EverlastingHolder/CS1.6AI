#ifndef CS16_SHM_INPUT_CLIENT_H
#define CS16_SHM_INPUT_CLIENT_H

#include <windows.h>

BOOL ShmInputInitialize(void);
BOOL ShmInputEnabled(void);
void ShmInputPoll(void);
void ShmInputShutdown(void);

#endif
