#ifndef CS16_CLIENT_TIMING_H
#define CS16_CLIENT_TIMING_H

#include <windows.h>

enum ClientTimingExport {
    CLIENT_TIMING_REFDEF = 1,
    CLIENT_TIMING_PROCESS_PLAYER_STATE = 2,
    CLIENT_TIMING_TXFER_LOCAL_OVERRIDES = 4,
    CLIENT_TIMING_POST_RUN_CMD = 8,
    CLIENT_TIMING_CREATE_MOVE = 16,
};

enum ClientTimingEvent {
    CLIENT_EVENT_REFDEF = 1,
    CLIENT_EVENT_PROCESS_PLAYER_STATE = 2,
    CLIENT_EVENT_TXFER_LOCAL_OVERRIDES = 3,
    CLIENT_EVENT_POST_RUN_CMD = 4,
    CLIENT_EVENT_FRAME_PUBLISHED = 5,
    CLIENT_EVENT_CREATE_MOVE = 6,
    CLIENT_EVENT_DIRECT_MOVEMENT = 7,
    CLIENT_EVENT_SHM_POLL_FALLBACK = 8,
};

enum ClientTimingHeaderFlags {
    CLIENT_TIMING_FLAG_POST_RUN_CMD_ENABLED = 1,
    CLIENT_TIMING_FLAG_CREATE_MOVE_ENABLED = 2,
    CLIENT_TIMING_FLAG_DIRECT_MOVEMENT_ENABLED = 4,
};

/*
 * Binary v1 log offsets, little-endian x86.
 * Header: 64 bytes. Record: 48 bytes.
 * Record flags carry valid-angle bit 1 for REFDEF and the frame sequence for
 * FRAME_PUBLISHED. CREATE_MOVE uses flags bits 0/1/2 for valid angles, active,
 * and foreground process respectively; view_angles[2] stores frametime seconds
 * for that event. DIRECT_MOVEMENT stores forward/side/up movement in the three
 * floats; flags bits 0/1 carry valid-command and active, while bits 8..23 carry
 * the 16-bit buttons mask. SHM_POLL_FALLBACK stores ShmPollFallbackReason in
 * flags. Instantaneous events duplicate their QPC in qpc_start and qpc_end.
 */
void ClientTimingInitialize(void);
void ClientTimingTryInstall(void);
void ClientTimingRecordPublication(DWORD sequence, LONGLONG ready_qpc);
void ClientTimingRecordShmFallback(DWORD reason, LONGLONG qpc);
void ClientTimingFlush(void);
BOOL ClientTimingEnabled(void);

#endif
