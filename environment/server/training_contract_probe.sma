// Isolated AMXX contract probe. Do not load together with the gameplay plugin.
#include <amxmodx>
#include "training/contract_types.inc"
#include "training/episode.inc"
#include "training/telemetry.inc"

probe_require(bool:condition, const message[])
{
	if (!condition)
		set_fail_state(message);
}

public plugin_init()
{
	register_plugin("Training Contract Probe", "0.1", "CS1.6AI");
	episode_begin_session();
	probe_require(episode_phase() == EpisodeUnavailable, "initial phase");
	probe_require(!episode_start(10.0), "start before reset");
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
	server_print("[training_contract_probe] PASS");
}
