// Isolated AMXX contract probe. Do not load together with the gameplay plugin.
#include <amxmodx>
#include <fakemeta>
#include <cstrike>
#include "training/contract_types.inc"
#include "training/command_parse.inc"
#include "training/episode.inc"
#include "training/telemetry.inc"
#include "training/exercise_counters.inc"
new g_probeAssertions;

probe_require(bool:condition, const message[])
{
	++g_probeAssertions;
	if (!condition)
		set_fail_state(message);
}

public plugin_init()
{
	register_plugin("Training Contract Probe", "0.1", "CS1.6AI");
	episode_begin_session();
	probe_require(episode_phase() == EpisodeUnavailable, "initial phase");
	probe_require(!episode_start(10.0), "start before reset");
	new writeOffset, delivered[9], deliveredLength;
	new const wireLine[] = "READY 2^n";
	new const chunks[3] = {3, 1, 4};
	for (new chunk = 0; chunk < 3; ++chunk)
	{
		new before = writeOffset;
		new TrainingWriteProgress:progress = training_advance_write(chunks[chunk], 8, writeOffset);
		for (new byte = 0; byte < chunks[chunk]; ++byte)
			delivered[deliveredLength++] = wireLine[before + byte];
		delivered[deliveredLength] = 0;
		probe_require(progress == (chunk == 2 ? TrainingWriteComplete : TrainingWritePartial), "partial write progress");
	}
	probe_require(writeOffset == 8 && equal(delivered, "READY 2^n"), "partial writes preserve exact bytes without duplication");
	probe_require(training_advance_write(0, 8, writeOffset) == TrainingWriteFailed && writeOffset == 8, "zero send does not advance");
	writeOffset = 511;
	probe_require(training_advance_write(2, 512, writeOffset) == TrainingWriteFailed && writeOffset == 511, "send cannot exceed remaining bytes");
	probe_require(training_advance_write(1, 512, writeOffset) == TrainingWriteComplete && writeOffset == 512, "maximum line completes exactly");
	writeOffset = 0;
	probe_require(training_advance_write(-1, 8, writeOffset) == TrainingWriteFailed && writeOffset == 0, "send error does not advance");
	new bool:domainBlocked;
	probe_require(training_check_time_domain(1999999.0, domainBlocked) == TrainingTimeValid && !domainBlocked, "valid clock domain");
	probe_require(training_check_time_domain(2000000.0, domainBlocked) == TrainingTimeExhausted && domainBlocked, "time exhaustion once");
	probe_require(training_check_time_domain(2000001.0, domainBlocked) == TrainingTimeBlocked && domainBlocked, "time exhaustion does not reconnect repeatedly");
	probe_require(training_check_time_domain(10.0, domainBlocked) == TrainingTimeRecovered && !domainBlocked, "time domain recovers after reset");
	probe_require(training_check_time_domain(11.0, domainBlocked) == TrainingTimeValid && !domainBlocked, "recovered clock remains usable");
	new parsedNumber;
	probe_require(training_parse_uint("27034", parsedNumber) && parsedNumber == 27034, "parse TCP port");
	probe_require(training_parse_uint("2147483647", parsedNumber) && parsedNumber == 2147483647, "parse maximum signed id");
	probe_require(!training_parse_uint("2147483648", parsedNumber), "reject integer overflow");
	probe_require(!training_watchdog_expired(10.0, 9.0, 1.1), "watchdog before deadline");
	probe_require(training_watchdog_expired(10.0, 9.0, 1.0), "watchdog at deadline");
	probe_require(!training_watchdog_expired(8.0, 9.0, 1.0), "watchdog ignores rolled back time");
	new Float:yawRate, Float:pitchRate;
	training_control_rates(TrainingNormal, 60.0, 16.0, yawRate, pitchRate);
	probe_require(yawRate == 60.0 && pitchRate == 60.0, "normal control rate mapping");
	training_control_rates(TrainingHead, 60.0, 16.0, yawRate, pitchRate);
	probe_require(yawRate == 60.0 && pitchRate == 16.0, "head control rate mapping");
	training_control_rates(TrainingHeadX, 60.0, 16.0, yawRate, pitchRate);
	probe_require(yawRate == 16.0 && pitchRate == 16.0, "headx control rate mapping");
	training_control_rates(TrainingNormal, 24.0, 12.0, yawRate, pitchRate);
	probe_require(yawRate == 24.0 && pitchRate == 24.0, "custom normal control rate mapping");
	training_control_rates(TrainingHead, 24.0, 12.0, yawRate, pitchRate);
	probe_require(yawRate == 24.0 && pitchRate == 12.0, "custom head control rate mapping");
	training_control_rates(TrainingHeadX, 24.0, 12.0, yawRate, pitchRate);
	probe_require(yawRate == 12.0 && pitchRate == 12.0, "custom headx control rate mapping");

	// Contract parser must reject malformed requests before the coordinator mutates state.
	new TrainingMode:parsedMode, parsedScenario, bool:customView;
	new Float:parsedYaw, Float:parsedPitch;
	probe_require(training_parse_reset("RESET HEAD 4 -12.5 8.25", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "parse custom reset");
	probe_require(parsedMode == TrainingHead && parsedScenario == 4 && customView
		&& floatabs(parsedYaw + 12.5) < 0.001 && floatabs(parsedPitch - 8.25) < 0.001,
		"reset parsed values");
	probe_require(!training_parse_reset("RESET HEAD 4 -12.5 8.25 EXTRA", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject reset trailing token");
	probe_require(!training_parse_reset("RESET HEAD 4 1e2 0", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject exponent notation");
	probe_require(!training_parse_reset("RESET NORMAL 13", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject reset scenario range");
	probe_require(!training_parse_reset("RESET HEAD 4 +1 0", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject reset noncanonical number");
	probe_require(!training_parse_reset("RESET NORMAL 2 0 0", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject custom normal reset");
	probe_require(!training_parse_reset("RESET  HEAD 2", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject repeated separator");
	probe_require(!training_parse_reset("RESET HEAD 2 ", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject trailing separator");
	probe_require(!training_parse_reset("RESET HEAD 2 31 0", parsedMode,
		parsedScenario, customView, parsedYaw, parsedPitch), "reject reset view range");
	probe_require(episode_begin_reset(), "reset");
	probe_require(episode_id() == 1 && episode_phase() == EpisodeResetting, "reset phase/id");
	probe_require(episode_confirm_reset(), "ready");
	probe_require(episode_start(10.0), "start");
	probe_require(!episode_start(11.0), "duplicate start");
	probe_require(episode_advance(11.0) && episode_elapsed_ms() == 1000, "running elapsed");
	probe_require(!episode_advance(10.0), "backwards time");
	probe_require(episode_advance(13.25), "terminal advance");
	probe_require(episode_phase() == EpisodeTerminal && episode_elapsed_ms() == 3250, "terminal overshoot");
	probe_require(!episode_advance(14.0) && episode_elapsed_ms() == 3250, "terminal freeze");

	probe_require(!telemetry_begin_session("invalid"), "invalid session");
	probe_require(telemetry_begin_session("0123456789abcdef0123456789abcdef"), "session");
	probe_require(telemetry_can_publish(), "telemetry reports publish capacity");
	new first[TRAINING_LINE_MAX + 1], second[TRAINING_LINE_MAX + 1];
	probe_require(!telemetry_read_latest(first, charsmax(first)), "no initial snapshot");
	probe_require(telemetry_publish(1, 98, 9.0, EpisodeReady, TrainingHead, 1, 0,
		0.0, 0.0, 1, 0, 0, 0, 0, 0, 0), "first ready snapshot");
	probe_require(telemetry_publish(1, 99, 11.0, EpisodeRunning, TrainingHead, 1, 1000,
		0.0, 0.0, 1, 0, 0, 1000, 0, 1000, 1000), "running snapshot");
	probe_require(!telemetry_publish(1, 100, 12.0, EpisodeRunning, TrainingHead, 1, 2000,
		0.0, 0.0, 1, 0, 0, 999, 0, 999, 999), "reject backwards counters");
	probe_require(telemetry_publish(1, 100, 13.25, EpisodeTerminal, TrainingHead, 1, 3250,
		0.0, 0.0, 1, 0, 0, 3000, 250, 3000, 3000), "publish terminal");
	probe_require(telemetry_read_latest(first, charsmax(first)), "read");
	probe_require(telemetry_read_latest(second, charsmax(second)) && equal(first, second), "immutable read");
	probe_require(!telemetry_publish(1, 101, 14.0, EpisodeTerminal, TrainingHead, 1, 4000,
		0.0, 0.0, 1, 0, 0, 3000, 250, 3000, 3000), "terminal overwrite");
	probe_require(telemetry_read_latest(second, charsmax(second)) && equal(first, second), "terminal unchanged");
	probe_require(episode_begin_reset() && episode_id() == 2, "next episode");
	telemetry_invalidate();
	probe_require(!telemetry_read_latest(second, charsmax(second)), "invalidate");
	probe_require(episode_confirm_reset(), "second ready");
	probe_require(!telemetry_publish(2, 102, 15.0, EpisodeReady, TrainingHead, 1, 0,
		0.0, 0.0, 1, 1, 0, 0, 0, 0, 0), "reject inconsistent counters");
	probe_require(telemetry_publish(2, 102, 15.0, EpisodeReady, TrainingHead, 1, 0,
		0.0, 0.0, 1, 0, 0, 0, 0, 0, 0), "second snapshot");
	probe_require(telemetry_read_latest(second, charsmax(second)) && !equal(first, second), "new version");
	probe_require(episode_start(15.0), "second start");
	episode_abort();
	probe_require(episode_phase() == EpisodeAborted && !episode_advance(16.0), "abort");
	telemetry_invalidate();
	probe_require(!telemetry_publish(2, 103, 16.0, EpisodeReady, TrainingHead, 1, 0,
		0.0, 0.0, 1, 0, 0, 0, 0, 0, 0), "reject invalidated episode");
	probe_require(!telemetry_begin_session("0123456789abcdef0123456789abcdef"), "reject duplicate token");
	exercise_clear(HIT_HEAD);
	exercise_seed_trace(HIT_HEAD);
	probe_require(exercise_accumulate(0, HIT_HEAD), "zero interval");
	probe_require(exercise_accumulate(1, HIT_HEAD), "one ms");
	probe_require(exercise_accumulate(101, HIT_LEFTARM), "100 ms previous head");
	probe_require(exercise_accumulate(202, HIT_LEFTARM), "101 ms skipped");
	probe_require(exercise_accumulate(203, HIT_GENERIC), "unclassified arm");
	probe_require(exercise_accumulate(204, HIT_HEAD), "miss");
	probe_require(exercise_accumulate(205, HIT_HEAD), "new head streak");
	probe_require(!exercise_accumulate(204, HIT_HEAD), "reject backwards scoring time");
	new legs, body, head, miss, streak, longest, skipped, unclassified;
	exercise_read_counters(legs, body, head, miss, streak, longest);
	exercise_read_diagnostics(skipped, unclassified);
	probe_require(legs == 0 && body == 0 && head == 102 && miss == 1, "interval accounting");
	probe_require(streak == 1 && longest == 101 && skipped == 101 && unclassified == 1, "streak and gaps");
	exercise_clear(HIT_GENERIC);
	exercise_read_counters(legs, body, head, miss, streak, longest);
	exercise_read_diagnostics(skipped, unclassified);
	probe_require(head == 0 && miss == 0 && streak == 0 && longest == 0 && skipped == 0 && unclassified == 0, "reset counters");
	g_epId = TRAINING_ID_MAX;
	probe_require(!episode_begin_reset() && episode_id() == TRAINING_ID_MAX, "episode exhaustion never rolls over");
	episode_begin_session();
	probe_require(episode_id() == 0 && episode_begin_reset() && episode_id() == 1, "new session resets episode ids");
	probe_require(episode_confirm_reset(), "boundary test ready");
	probe_require(telemetry_begin_session("fedcba9876543210fedcba9876543210"), "fresh session after exhaustion");
	probe_require(telemetry_can_publish(), "new session restores publish capacity");
	probe_require(telemetry_publish(1, 1, 1.0, EpisodeReady, TrainingNormal, 0, 0,
		0.0, 0.0, 0, 0, 0, 0, 0, 0, 0), "first boundary snapshot");
	telemetry_read_latest(first, charsmax(first));
	g_telSequence = TRAINING_ID_MAX;
	probe_require(!telemetry_can_publish(), "telemetry capacity reports id exhaustion");
	probe_require(!telemetry_publish(1, 2, 1.1, EpisodeReady, TrainingNormal, 0, 0,
		0.0, 0.0, 0, 0, 0, 0, 0, 0, 0), "snapshot exhaustion never rolls over");
	probe_require(telemetry_read_latest(second, charsmax(second)) && equal(first, second), "exhaustion preserves last payload");
	server_print("[training_contract_probe] PASS (%d assertions)", g_probeAssertions);
}
