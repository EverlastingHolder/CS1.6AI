// Runs the production coordinator against deterministic module fixtures.
// It deliberately does not call gameplay_plugin_init or open a socket.
#include <amxmodx>
#include <fakemeta>
#include <cstrike>
#include <hamsandwich>
#include <sockets>
#include <xs>
#include "training/contract_types.inc"
#include "training/command_parse.inc"
#include "training/episode.inc"
#include "training/exercise_counters.inc"
#include "training/telemetry.inc"
#define plugin_init gameplay_plugin_init
#define plugin_end gameplay_plugin_end
#include "training/engine.inc"
#include "training/composition.inc"
#include "training/transport.inc"
#include "training/diagnostics_v2.inc"
#undef plugin_init
#undef plugin_end

new g_compositionAssertions;

probe_require(bool:condition, const message[])
{
	++g_compositionAssertions;
	if (!condition) set_fail_state(message);
}

probe_begin_running(const session[], Float:startTime, hitgroup)
{
	v2_on_session_started(startTime - 1.0);
	probe_require(telemetry_begin_session(session), "session fixture");
	probe_require(episode_begin_reset() && episode_confirm_reset(), "ready fixture");
	g_v2Frame = 1;
	probe_require(telemetry_publish(episode_id(), g_v2Frame, startTime, EpisodeReady,
		TrainingNormal, 0, 0, 0.0, 0.0, hitgroup, 0, 0, 0, 0, 0, 0), "ready fixture snapshot");
	probe_require(episode_start(startTime), "running fixture");
	exercise_clear(hitgroup);
	exercise_seed_trace(hitgroup);
	probe_require(telemetry_publish(episode_id(), g_v2Frame, startTime, EpisodeRunning,
		TrainingNormal, 0, 0, 0.0, 0.0, hitgroup, 0, 0, 0, 0, 0, 0), "running fixture snapshot");
}

public plugin_init()
{
	register_plugin("Training Composition Probe", "0.1", "CS1.6AI");
	probe_begin_running("0123456789abcdef0123456789abcdef", 10.0, HIT_LEFTLEG);
	new elapsed;
	probe_require(episode_preview_advance(13.3125, elapsed) && elapsed == 3312,
		"preview full crossing interval");
	// An intentionally inconsistent exercise clock: old scored time is ahead of the
	// next candidate, while all counters remain valid and zero.
	exercise_clear(HIT_LEFTLEG);
	probe_require(exercise_accumulate(3313, HIT_LEFTLEG), "seed stale exercise clock");
	// An in-memory socket sentinel enables response formatting only; no socket native is called.
	g_tSocket = 1;
	transport_defer(V2CommandControl, 20.0);
	g_v2Action = 1;
	g_v2Pending = V2PendingControl;
	g_v2CmdSeen = true;
	new bool:updated = v2_update_running(13.3125, TrainingNormal, 0, 0.0, 0.0, HIT_GENERIC);
	new latest[TRAINING_LINE_MAX + 1];
	probe_require(!updated, "exercise rejection aborts update");
	probe_require(episode_phase() == EpisodeAborted, "exercise rejection stays aborted at terminal crossing");
	probe_require(!telemetry_read_latest(latest, charsmax(latest)), "exercise rejection invalidates old snapshot");
	probe_require(g_telSequence == 2, "exercise rejection does not advance snapshot sequence");
	probe_require(g_v2Action == 0 && g_v2Pending == V2PendingNone,
		"exercise rejection neutralizes engine control");
	new bool:deferredError = equal(g_tOutput, "ERR ABORTED ABORTED 1^n") != 0;
	probe_require(deferredError, "exercise rejection fails deferred request");
	g_tOutput[0] = 0;
	g_tSocket = -1;
	probe_require(episode_begin_reset() && episode_phase() == EpisodeResetting, "reset recovers aborted episode");
	probe_require(episode_confirm_reset() && episode_phase() == EpisodeReady, "recovered reset reaches ready");

	probe_begin_running("fedcba9876543210fedcba9876543210", 20.0, HIT_LEFTLEG);
	probe_require(v2_update_running(20.0625, TrainingNormal, 0, 0.0, 0.0, HIT_LEFTLEG),
		"valid running interval");
	probe_require(episode_phase() == EpisodeRunning && episode_elapsed_ms() == 62,
		"valid interval stays running");
	new legs, body, head, miss, streak, longest, skipped, unclassified;
	exercise_read_counters(legs, body, head, miss, streak, longest);
	exercise_read_diagnostics(skipped, unclassified);
	probe_require(legs == 62 && skipped == 0, "valid interval remains scored");
	probe_require(v2_update_running(23.3125, TrainingNormal, 0, 0.0, 0.0, HIT_LEFTLEG),
		"full terminal interval updates");
	probe_require(episode_phase() == EpisodeTerminal && episode_elapsed_ms() == 3312,
		"full terminal elapsed is preserved");
	exercise_read_diagnostics(skipped, unclassified);
	probe_require(skipped == 3250, "terminal interval over 100ms is skipped by existing scoring rule");
	new terminalBefore[TRAINING_LINE_MAX + 1], terminalAfter[TRAINING_LINE_MAX + 1];
	probe_require(g_telSequence == 4 && telemetry_read_latest(terminalBefore, charsmax(terminalBefore)),
		"terminal snapshot published");
	probe_require(!v2_update_running(23.5, TrainingNormal, 0, 0.0, 0.0, HIT_LEFTLEG),
		"terminal update is frozen");
	probe_require(g_telSequence == 4
		&& telemetry_read_latest(terminalAfter, charsmax(terminalAfter))
		&& equal(terminalBefore, terminalAfter), "terminal payload remains immutable");

	probe_begin_running("00112233445566778899aabbccddeeff", 30.0, HIT_LEFTLEG);
	probe_require(!v2_update_running(30.0625, TrainingNormal, 0, 0.0, 0.0, 11),
		"invalid hitgroup aborts coordinator update");
	probe_require(episode_phase() == EpisodeAborted && g_telSequence == 2
		&& !telemetry_read_latest(latest, charsmax(latest)), "invalid hitgroup cannot publish");

	probe_begin_running("ffeeddccbbaa99887766554433221100", 40.0, HIT_LEFTLEG);
	probe_require(exercise_accumulate(63, HIT_LEFTLEG), "seed preterminal exercise clock");
	probe_require(!v2_update_running(40.0625, TrainingNormal, 0, 0.0, 0.0, HIT_LEFTLEG),
		"exercise failure below terminal aborts");
	probe_require(episode_phase() == EpisodeAborted && g_telSequence == 2
		&& !telemetry_read_latest(latest, charsmax(latest)), "preterminal failure cannot publish");
	server_print("[training_composition_probe] PASS (%d assertions)", g_compositionAssertions);
}
