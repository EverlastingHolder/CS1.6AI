// Only the coordinator may invoke transitions after checking the engine barrier.
// The module receives game time from the caller; it never queries the engine.
new EpisodePhase:g_epPhase = EpisodeUnavailable;
new g_epId, g_epElapsedMs;
new Float:g_epStartTime, Float:g_epLastTime;

episode_begin_session()
{
	g_epPhase = EpisodeUnavailable;
	g_epId = 0;
	g_epElapsedMs = 0;
	g_epStartTime = 0.0;
	g_epLastTime = 0.0;
}

bool:episode_begin_reset()
{
	if (g_epId >= TRAINING_ID_MAX)
		return false;
	++g_epId;
	g_epPhase = EpisodeResetting;
	g_epElapsedMs = 0;
	g_epStartTime = 0.0;
	g_epLastTime = 0.0;
	return true;
}

bool:episode_confirm_reset()
{
	if (g_epPhase != EpisodeResetting)
		return false;
	g_epPhase = EpisodeReady;
	return true;
}

bool:episode_start(Float:now)
{
	// A bounded representable time domain, not the watchdog deadline.
	if (g_epPhase != EpisodeReady || !(now >= 0.0 && now < 2000000.0))
		return false;
	g_epStartTime = now;
	g_epLastTime = now;
	g_epElapsedMs = 0;
	g_epPhase = EpisodeRunning;
	return true;
}

bool:episode_preview_advance(Float:now, &elapsed)
{
	if (g_epPhase != EpisodeRunning || !(now >= g_epLastTime && now < 2000000.0))
		return false;
	elapsed = floatround((now - g_epStartTime) * 1000.0, floatround_floor);
	if (elapsed < g_epElapsedMs)
		return false;
	return true;
}

bool:episode_advance(Float:now)
{
	new elapsed;
	if (!episode_preview_advance(now, elapsed))
		return false;
	g_epElapsedMs = elapsed;
	g_epLastTime = now;
	// The coordinator must account for the complete last interval before publishing.
	if (elapsed >= TRAINING_ATTEMPT_MS)
		g_epPhase = EpisodeTerminal;
	return true;
}

episode_abort()
{
	if (g_epPhase == EpisodeResetting || g_epPhase == EpisodeReady || g_epPhase == EpisodeRunning)
		g_epPhase = EpisodeAborted;
}

EpisodePhase:episode_phase() { return g_epPhase; }
episode_id() { return g_epId; }
episode_elapsed_ms() { return g_epElapsedMs; }
