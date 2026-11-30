#ifndef CS16_SHM_INPUT_PROTOCOL_H
#define CS16_SHM_INPUT_PROTOCOL_H

#include <windows.h>
#include <stdint.h>
#include <stddef.h>

#define CS16_SHM_MAGIC 0x314D4853u
#define CS16_SHM_ABI 1u
#define CS16_SHM_HEADER_BYTES 96u
#define CS16_SHM_ACK_CAPACITY 2048u
#define CS16_SHM_ACK_BYTES 48u
#define CS16_SHM_TOTAL_BYTES (CS16_SHM_HEADER_BYTES + CS16_SHM_ACK_CAPACITY * CS16_SHM_ACK_BYTES)

#define CS16_SHM_ACK_APPLIED 1u
#define CS16_SHM_ACK_TIMEOUT_RELEASE 2u
#define CS16_SHM_ACK_SUPERSEDED 4u
#define CS16_SHM_ACK_READ 8u
#define CS16_SHM_ACK_GENERATION_RELEASE 16u
#define CS16_SHM_ACK_RECOVERY_RELEASE 32u

typedef struct Cs16ShmHeader {
    uint32_t magic;
    uint32_t abi;
    uint32_t bytes;
    uint32_t client_pid;
    uint64_t session;
    uint64_t generation;
    uint64_t seq;
    int64_t publish_qpc;
    uint32_t mask;
    uint32_t enabled;
    uint64_t ack_written;
    uint64_t polls;
    uint64_t timeouts;
    uint64_t skipped;
    uint32_t applied_mask;
    uint32_t status;
} Cs16ShmHeader;

typedef struct Cs16ShmAck {
    uint64_t seq;
    uint64_t generation;
    int64_t publish_qpc;
    int64_t read_qpc;
    int64_t apply_qpc;
    uint32_t mask;
    uint32_t flags;
} Cs16ShmAck;

_Static_assert(sizeof(Cs16ShmHeader) == CS16_SHM_HEADER_BYTES, "shared input header ABI");
_Static_assert(offsetof(Cs16ShmHeader, ack_written) == 56, "shared input counters offset");
_Static_assert(sizeof(Cs16ShmAck) == CS16_SHM_ACK_BYTES, "shared input ack ABI");
_Static_assert(offsetof(Cs16ShmAck, apply_qpc) == 32, "shared input apply QPC offset");

#endif
