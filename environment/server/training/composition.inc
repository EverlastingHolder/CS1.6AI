new bool:g_v2TimeDomainBlocked;
new g_v2Frame;
new Float:g_v2LastPostThink, Float:g_v2LastIntegrate;
new g_v2Reason[24];

public plugin_init()
{
	register_plugin("CS16 Training Environment v2", "2.0", "CS1.6AI");
	episode_begin_session();
	g_v2Reason[0] = 0;
	engine_init();
	transport_init();
}

public plugin_end()
{
	transport_close();
	engine_end();
}

public client_putinserver(id) { v2_client_putinserver(id); }
public client_disconnected(id) { v2_client_disconnected(id); }

bool:v2_dispatch_prepare()
{
	if (episode_phase() == EpisodeRunning || episode_phase() == EpisodeResetting) return false;
	return engine_prepare();
}

bool:v2_dispatch_reset(TrainingMode:mode, scenario, bool:custom, Float:yaw, Float:pitch, Float:now)
{
	if (episode_id() >= TRAINING_ID_MAX)
	{
		transport_close_retry(now);
		return false;
	}
	if (!engine_is_prepared() || !engine_entities_ready() || scenario < 0 || scenario > 12
		|| !episode_begin_reset()) return false;
	telemetry_invalidate();
	if (!engine_reset(mode, scenario, custom, yaw, pitch, now))
	{
		episode_abort();
		return false;
	}
	copy(g_v2Reason, charsmax(g_v2Reason), "RESETTING");
	exercise_clear(0);
	transport_defer(V2CommandReset, now + engine_reset_timeout());
	return true;
}

bool:v2_dispatch_start(Float:now)
{
	if (episode_phase() != EpisodeReady) return false;
	engine_request_start();
	diagnostics_v2_mark(V2TimingStartAccepted, now);
	transport_defer(V2CommandStart, now + engine_watchdog_timeout() + 1.0);
	return true;
}

bool:v2_dispatch_control(action, Float:now)
{
	if (episode_phase() != EpisodeRunning) return false;
	if (!engine_control(action)) return false;
	diagnostics_v2_mark(V2TimingControlAccepted, now);
	transport_defer(V2CommandControl, now + engine_watchdog_timeout() + 1.0);
	return true;
}

v2_dispatch_stop()
{
	engine_stop();
}

v2_dispatch_quit()
{
	v2_invalidate("QUIT");
}

v2_on_session_started(Float:now)
{
	episode_begin_session();
	engine_session_started();
	g_v2Frame = 0;
	g_v2LastPostThink = 0.0;
	g_v2LastIntegrate = now;
	g_v2Reason[0] = 0;
	exercise_clear(0);
}

public v2_on_postthink(id)
{
	if (!engine_postthink_prepare(id)) return HAM_IGNORED;
	new Float:now = get_gametime();
	diagnostics_v2_mark(V2TimingPostThinkApplied, now);
	new TrainingMode:mode, scenario, hitgroup;
	new Float:yaw, Float:pitch;
	engine_read_sample(mode, scenario, yaw, pitch, hitgroup);
	if (episode_phase() == EpisodeResetting && engine_reset_pending())
	{
		if (!engine_reset_identity_valid())
		{
			v2_abort("IDENTITY");
			return HAM_IGNORED;
		}
		new Float:yawResidual, Float:pitchResidual, Float:clientResidual, Float:targetResidual;
		if (engine_confirm_reset_barrier(yawResidual, pitchResidual, clientResidual, targetResidual))
		{
			server_print("[training_v2] RESET residual yaw=%.4f pitch=%.4f client_pos=%.4f target_pos=%.4f",
				yawResidual, pitchResidual, clientResidual, targetResidual);
			diagnostics_v2_mark(V2TimingPostThinkAck, now);
			if (!episode_confirm_reset())
			{
				v2_abort("RESET_STATE");
				return HAM_IGNORED;
			}
			copy(g_v2Reason, charsmax(g_v2Reason), "NONE");
			exercise_clear(hitgroup);
			exercise_seed_trace(hitgroup);
			v2_publish(now, mode, scenario, yaw, pitch, hitgroup);
			transport_complete(0);
		}
		return HAM_IGNORED;
	}
	if (episode_phase() == EpisodeReady && engine_start_pending())
	{
		if (episode_start(now))
		{
			g_v2LastPostThink = now;
			exercise_clear(hitgroup);
			exercise_seed_trace(hitgroup);
			engine_acknowledge_start();
			v2_publish(now, mode, scenario, yaw, pitch, hitgroup);
			transport_complete(0);
		}
		else v2_abort("START_TIME");
		return HAM_IGNORED;
	}
	if (episode_phase() == EpisodeRunning)
		v2_update_running(now, mode, scenario, yaw, pitch, hitgroup);
	return HAM_IGNORED;
}

bool:v2_update_running(Float:now, TrainingMode:mode, scenario,
	Float:yaw, Float:pitch, hitgroup)
{
	if (episode_phase() != EpisodeRunning) return false;
	if (now < g_v2LastPostThink || now >= 2000000.0)
	{
		transport_close_retry(now);
		return false;
	}
	new elapsed;
	if (!episode_preview_advance(now, elapsed))
	{
		v2_abort("TIME_ROLLBACK");
		return false;
	}
	if (!exercise_accumulate(elapsed, hitgroup))
	{
		v2_abort("EXERCISE_UPDATE");
		return false;
	}
	if (!episode_advance(now))
	{
		v2_abort("TIME_ROLLBACK");
		return false;
	}
	g_v2LastPostThink = now;
	if (!v2_publish(now, mode, scenario, yaw, pitch, hitgroup)) return false;
	if (episode_phase() == EpisodeTerminal)
	{
		new skipped, unclassified;
		exercise_read_diagnostics(skipped, unclassified);
		server_print("[training_v2] TERMINAL elapsed_ms=%d skipped_ms=%d unclassified_ms=%d",
			episode_elapsed_ms(), skipped, unclassified);
		if (engine_control_pending()) transport_complete(0);
		v2_dispatch_stop();
	}
	else if (engine_control_barrier_ready())
	{
		diagnostics_v2_mark(V2TimingPostThinkAck, now);
		engine_acknowledge_control();
		transport_complete(0);
	}
	return true;
}

public v2_on_frame()
{
	new Float:now = get_gametime();
	new TrainingTimeDomainEvent:domain = training_check_time_domain(now, g_v2TimeDomainBlocked);
	if (domain == TrainingTimeExhausted)
	{
		server_print("[training_v2] TIME_DOMAIN_EXHAUSTED: session closed; reset map/server time before reconnect.");
		transport_close();
		copy(g_v2Reason, charsmax(g_v2Reason), "TIME_DOMAIN");
		return FMRES_IGNORED;
	}
	if (domain == TrainingTimeBlocked) return FMRES_IGNORED;
	if (domain == TrainingTimeRecovered)
	{
		transport_close_retry(now);
		g_v2Frame = 0;
		g_v2LastIntegrate = now;
		return FMRES_IGNORED;
	}
	if (now < g_v2LastIntegrate || g_v2Frame >= TRAINING_ID_MAX)
	{
		server_print("[training_v2] SESSION clock/ID fault frame=%d now=%.6f frame_time=%.6f postthink_time=%.6f",
			g_v2Frame, now, g_v2LastIntegrate, g_v2LastPostThink);
		transport_close_retry(now);
		// No game payload remains valid. Allow a fresh connection after a
		// clock rollback or exhausted frame counter instead of closing forever.
		g_v2Frame = 0;
		g_v2LastIntegrate = now;
		return FMRES_IGNORED;
	}
	++g_v2Frame;
	diagnostics_v2_mark(V2TimingFrameEnter, now);
	if (engine_reset_pending() && now >= engine_reset_deadline())
	{
		server_print("[training_v2] RESET timeout waiting for CmdStart/PostThink verification.");
		v2_abort("RESET_TIMEOUT");
	}
	if (episode_phase() == EpisodeRunning
		&& training_watchdog_expired(now, g_v2LastPostThink, engine_watchdog_timeout()))
		v2_abort("NO_POSTTHINK");
	if (!engine_entities_ready() && episode_phase() >= EpisodeResetting && episode_phase() <= EpisodeTerminal)
		v2_invalidate("ENTITIES");
	engine_frame_control(now, g_v2LastIntegrate);
	g_v2LastIntegrate = now;
	transport_frame(now);
	return FMRES_IGNORED;
}

bool:v2_publish(Float:now, TrainingMode:mode, scenario,
	Float:yaw, Float:pitch, hitgroup)
{
	new legs, body, head, miss, streak, longest;
	exercise_read_counters(legs, body, head, miss, streak, longest);
	new EpisodePhase:phase = episode_phase();
	if (phase != EpisodeReady && phase != EpisodeRunning && phase != EpisodeTerminal) return false;
	diagnostics_v2_mark(V2TimingSnapshot, now);
	if (!telemetry_can_publish())
	{
		transport_close_retry(now);
		return false;
	}
	if (!telemetry_publish(episode_id(), g_v2Frame, now, phase, mode, scenario,
		episode_elapsed_ms(), yaw, pitch, hitgroup,
		legs, body, head, miss, streak, longest))
	{
		v2_invalidate("SNAPSHOT_INVALID");
		return false;
	}
	return true;
}

v2_abort(const reason[])
{
	v2_invalidate(reason);
}

v2_invalidate(const reason[])
{
	if (episode_phase() == EpisodeRunning || episode_phase() == EpisodeReady || episode_phase() == EpisodeResetting)
		episode_abort();
	telemetry_invalidate();
	copy(g_v2Reason, charsmax(g_v2Reason), reason);
	v2_dispatch_stop();
	transport_complete(1);
}

v2_on_transport_closed()
{
	engine_transport_closed();
	v2_dispatch_stop();
	v2_invalidate("TCP");
}

v2_on_transport_connected()
{
	engine_transport_connected();
}

v2_on_engine_client_joined()
{
	if (episode_id() > 0 || episode_phase() != EpisodeUnavailable)
		v2_invalidate("CLIENT");
}

v2_on_engine_entities_lost(const reason[])
{
	v2_invalidate(reason);
}
