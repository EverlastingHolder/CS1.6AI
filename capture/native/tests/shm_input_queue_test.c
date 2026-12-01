#include <assert.h>
#include <windows.h>

static LONGLONG clock_qpc;

static BOOL fixture_qpc(LARGE_INTEGER *counter)
{
    counter->QuadPart = clock_qpc;
    return TRUE;
}

#define QueryPerformanceCounter fixture_qpc
#include "../shm_input_client.c"
#undef QueryPerformanceCounter

static Cs16ShmHeader header;
static Cs16ShmAck acks[CS16_SHM_ACK_CAPACITY];
static unsigned int polls, presses, releases, markers, fallbacks;
static enum ShmPollFallbackReason fallback_reason;

void ClientTimingRecordShmFallback(DWORD reason, LONGLONG qpc)
{
    assert(qpc > 0);
    ++fallbacks;
    fallback_reason = reason;
}

static int __cdecl submit(char *command)
{
    if (strcmp(command, "poll\n") == 0) ++polls;
    else if (strcmp(command, "ack\n") == 0) ++markers;
    else if (command[0] == '+') ++presses;
    else if (command[0] == '-') ++releases;
    else assert(0);
    return 1;
}

static void start(void)
{
    memset(&header, 0, sizeof(header));
    memset(acks, 0, sizeof(acks));
    polls = presses = releases = markers = fallbacks = 0;
    clock_qpc = 1000;
    header.magic = CS16_SHM_MAGIC;
    header.abi = CS16_SHM_ABI;
    header.bytes = CS16_SHM_TOTAL_BYTES;
    header.client_pid = GetCurrentProcessId();
    header.session = 1;
    header.generation = 1;
    header.status = 1;
    g_shm.header = &header;
    g_shm.acks = acks;
    g_shm.mutex = CreateMutexW(NULL, FALSE, NULL);
    assert(g_shm.mutex != NULL);
    g_shm.enabled = 1;
    g_shm.session = 1;
    g_shm.generation = 1;
    g_shm.qpc_frequency = 1000;
    g_shm.client_cmd = submit;
    strcpy(g_shm.poll_name, "poll");
    strcpy(g_shm.marker_name, "ack");
}

static void publish(uint64_t seq, uint64_t generation, uint32_t mask)
{
    header.seq = seq;
    header.generation = generation;
    header.mask = mask;
    header.publish_qpc = qpc_now();
    header.enabled = 1;
}

static void expect_ack(size_t index, uint64_t seq, uint64_t generation, uint32_t flags, BOOL applied)
{
    assert(header.ack_written > index);
    assert(acks[index].seq == seq && acks[index].generation == generation);
    assert(acks[index].flags == flags && (acks[index].apply_qpc != 0) == applied);
}

static void finish(void)
{
    g_shm.header = NULL; /* The fixture header was never mapped. */
    ShmInputShutdown();
}

static void lost_poll_while_held(void)
{
    start();
    publish(1, 1, 16);
    ShmInputPoll();
    ShmInputPoll();
    assert(polls == 1 && header.ack_written == 0);
    poll_callback();
    assert(presses == 1 && markers == 1);
    expect_ack(0, 1, 1, CS16_SHM_ACK_READ, FALSE);
    marker_callback();
    clock_qpc += 10;
    ShmInputPoll();
    assert(polls == 2);

    /* Drop poll #2, keeping the command queue available for release. */
    clock_qpc += 171; /* Lease is 181 ms old, poll is only 171 ms old. */
    ShmInputPoll();
    assert(releases == 1 && fallbacks == 1 && fallback_reason == SHM_POLL_LEASE_EXPIRED);
    expect_ack(1, 1, 1, CS16_SHM_ACK_APPLIED, TRUE);
    assert(header.ack_written == 2);
    marker_callback();
    ShmInputPoll();
    expect_ack(2, 1, 1, CS16_SHM_ACK_TIMEOUT_RELEASE, TRUE);
    assert(header.applied_mask == 0);

    publish(2, 2, 0);
    poll_callback(); /* Delayed poll #2 must be inert. */
    assert(header.ack_written == 3);
    ShmInputPoll();
    expect_ack(3, 2, 2, CS16_SHM_ACK_READ, FALSE);
    marker_callback();
    ShmInputPoll();
    expect_ack(4, 2, 2, CS16_SHM_ACK_APPLIED, TRUE);

    publish(3, 2, 128);
    ShmInputPoll();
    marker_callback();
    ShmInputPoll();
    expect_ack(6, 3, 2, CS16_SHM_ACK_APPLIED, TRUE);
    publish(4, 2, 0);
    ShmInputPoll();
    marker_callback();
    ShmInputPoll();
    expect_ack(8, 4, 2, CS16_SHM_ACK_APPLIED, TRUE);
    assert(releases == 2 && header.applied_mask == 0 && polls == 2 && fallbacks == 1);
    finish();
}

static void lost_poll_then_lost_marker(void)
{
    start();
    ShmInputPoll();
    clock_qpc += 181;
    publish(1, 1, 16);
    ShmInputPoll();
    assert(fallbacks == 1 && fallback_reason == SHM_POLL_QUEUE_TIMEOUT);
    expect_ack(0, 1, 1, CS16_SHM_ACK_READ, FALSE);
    clock_qpc += 181;
    ShmInputPoll();
    expect_ack(1, 1, 1, CS16_SHM_ACK_TIMEOUT_RELEASE, FALSE);
    assert(releases == 1 && header.status == 2);

    publish(2, 2, 0);
    marker_callback();
    poll_callback();
    ShmInputPoll();
    assert(header.ack_written == 2 && header.applied_mask == 0 && fallbacks == 1);
    finish();
}

static void expired_poll_callback(void)
{
    start();
    ShmInputPoll();
    clock_qpc += 181;
    publish(1, 1, 0);
    poll_callback();
    assert(fallbacks == 1 && fallback_reason == SHM_POLL_QUEUE_TIMEOUT);
    assert(header.ack_written == 0 && markers == 0);
    ShmInputPoll();
    expect_ack(0, 1, 1, CS16_SHM_ACK_READ, FALSE);
    marker_callback();
    ShmInputPoll();
    expect_ack(1, 1, 1, CS16_SHM_ACK_APPLIED, TRUE);
    finish();
}

int main(void)
{
    lost_poll_while_held();
    lost_poll_then_lost_marker();
    expired_poll_callback();
    puts("SHM queue fallback checks passed");
    return 0;
}
