#ifndef CS16_CLIENT_TIMING_H
#define CS16_CLIENT_TIMING_H

#include <windows.h>

enum ClientTimingExport {
    CLIENT_TIMING_REFDEF = 1,
    CLIENT_TIMING_PROCESS_PLAYER_STATE = 2,
    CLIENT_TIMING_TXFER_LOCAL_OVERRIDES = 4,
    CLIENT_TIMING_POST_RUN_CMD = 8,
};

enum ClientTimingEvent {
    CLIENT_EVENT_REFDEF = 1,
    CLIENT_EVENT_PROCESS_PLAYER_STATE = 2,
    CLIENT_EVENT_TXFER_LOCAL_OVERRIDES = 3,
    CLIENT_EVENT_POST_RUN_CMD = 4,
    CLIENT_EVENT_FRAME_PUBLISHED = 5,
};

enum ClientTimingHeaderFlags {
    CLIENT_TIMING_FLAG_POST_RUN_CMD_ENABLED = 1,
};

/*
 * Binary v1 log offsets, little-endian x86.
 * Header: 64 bytes. Record: 48 bytes.
 * Record flags carry valid-angle bit 1 for REFDEF and the frame sequence for
 * FRAME_PUBLISHED. Publish time is duplicated in qpc_start and qpc_end.
 */
void ClientTimingInitialize(void);
void ClientTimingTryInstall(void);
void ClientTimingRecordPublication(DWORD sequence, LONGLONG ready_qpc);
void ClientTimingFlush(void);
BOOL ClientTimingEnabled(void);

#endif
