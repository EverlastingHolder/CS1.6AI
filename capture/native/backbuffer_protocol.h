#ifndef CS16_BACKBUFFER_PROTOCOL_H
#define CS16_BACKBUFFER_PROTOCOL_H

#include <windows.h>

#define BACKBUFFER_MAX_WIDTH 2560
#define BACKBUFFER_MAX_HEIGHT 1440
#define BACKBUFFER_CNN_MODE 4

enum BackbufferGpuStage {
    BACKBUFFER_GPU_WAITING,
    BACKBUFFER_GPU_READY,
    BACKBUFFER_GPU_CONTEXT,
    BACKBUFFER_GPU_D3D_DEVICE,
    BACKBUFFER_GPU_ADAPTER,
    BACKBUFFER_GPU_INTEROP_TEXTURE,
    BACKBUFFER_GPU_INTEROP_REGISTRATION,
    BACKBUFFER_GPU_FRAMEBUFFER,
    BACKBUFFER_GPU_SHARED_TEXTURE,
    BACKBUFFER_GPU_INTEROP_LOCK,
    BACKBUFFER_GPU_BLIT,
    BACKBUFFER_GPU_SHARED_LOCK,
    BACKBUFFER_GPU_SHARED_RELEASE,
    BACKBUFFER_GPU_SIZE_CHANGED,
};

typedef struct BackbufferHeader {
    LONG enabled;
    LONG swaps;
    LONG published;
    LONG width;
    LONG height;
    LONG reserved; /* CNN mode: render width in high 16 bits, height in low 16. */
    LONGLONG ready_qpc;
    UINT64 gpu_handle;
    LUID gpu_adapter;
    LONG gpu_stage;
    LONG gpu_error;
} BackbufferHeader;

/* Optional sidecar. The frame sample is protected by the publication mutex. */
typedef struct BackbufferProfile {
    LONG metadata_busy;
    LONG texture_busy;
    LONG sequence;
    LONG swap;
    LONG metadata_busy_at_publish;
    LONG texture_busy_at_publish;
    LONGLONG qpc[7];
} BackbufferProfile;
_Static_assert(sizeof(BackbufferProfile) == 80, "backbuffer profile layout");

#define BACKBUFFER_GPU_MAPPING_BYTES sizeof(BackbufferHeader)
#define BACKBUFFER_MAPPING_BYTES (sizeof(BackbufferHeader) + \
    (SIZE_T)BACKBUFFER_MAX_WIDTH * BACKBUFFER_MAX_HEIGHT * 4)

#endif
