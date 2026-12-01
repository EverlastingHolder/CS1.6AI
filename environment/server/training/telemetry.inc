// Owns a single canonical serialized snapshot. No game natives or scoring.
new g_telSession[TRAINING_SESSION_LEN + 1];
new g_telPayload[TRAINING_LINE_MAX + 1];
new g_telSequence, g_telLastEpisode, g_telLastFrame, g_telInvalidatedEpisode;
new g_telLastElapsed, g_telLastLegs, g_telLastBody, g_telLastHead, g_telLastMiss, g_telLastLongest;
new TrainingMode:g_telLastMode;
new g_telLastScenario;
new Float:g_telLastTime;
new EpisodePhase:g_telLastPhase;
new bool:g_telValid;

bool:telemetry_begin_session(const session[])
{
	if (strlen(session) != TRAINING_SESSION_LEN)
		return false;
	for (new i = 0; i < TRAINING_SESSION_LEN; ++i)
	{
		new ch = session[i];
		if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f')))
			return false;
	}
	// Reusing the same active token would allow duplicate snapshot keys.
	if (equal(session, g_telSession))
		return false;
	copy(g_telSession, charsmax(g_telSession), session);
	g_telSequence = 0;
	g_telLastEpisode = 0;
	g_telLastFrame = 0;
	g_telInvalidatedEpisode = 0;
	g_telLastElapsed = 0;
	g_telLastLegs = 0;
	g_telLastBody = 0;
	g_telLastHead = 0;
	g_telLastMiss = 0;
	g_telLastLongest = 0;
	g_telLastMode = TrainingNormal;
	g_telLastScenario = 0;
	g_telLastTime = 0.0;
	g_telLastPhase = EpisodeUnavailable;
	g_telValid = false;
	g_telPayload[0] = 0;
	return true;
}

telemetry_invalidate()
{
	g_telInvalidatedEpisode = g_telLastEpisode;
	g_telValid = false;
	g_telPayload[0] = 0;
}

bool:telemetry_publish(episode, frame, Float:gameTime, EpisodePhase:phase, TrainingMode:mode,
	scenario, elapsed, Float:yaw, Float:pitch, hitgroup,
	legs, body, head, miss, streak, longest)
{
	if (!g_telSession[0] || g_telSequence >= TRAINING_ID_MAX || episode <= 0
		|| episode < g_telLastEpisode || episode <= g_telInvalidatedEpisode || frame <= 0 || frame < g_telLastFrame
		|| !(gameTime >= g_telLastTime && gameTime < 2000000.0))
		return false;
	if (episode == g_telLastEpisode)
	{
		if (g_telLastPhase == EpisodeTerminal || mode != g_telLastMode || scenario != g_telLastScenario
			|| elapsed < g_telLastElapsed || legs < g_telLastLegs || body < g_telLastBody
			|| head < g_telLastHead || miss < g_telLastMiss || longest < g_telLastLongest)
			return false;
		if (g_telLastPhase == EpisodeRunning && phase == EpisodeReady)
			return false;
		if (g_telLastPhase == EpisodeReady && phase == EpisodeTerminal)
			return false;
	}
	else if (phase != EpisodeReady)
		return false;
	if (scenario < 0 || scenario > 12 || elapsed < 0 || hitgroup < 0 || hitgroup > 10
		|| !(yaw >= -100000.0 && yaw <= 100000.0 && pitch >= -100000.0 && pitch <= 100000.0))
		return false;
	if (legs < 0 || body < 0 || head < 0 || miss < 0 || streak < 0 || streak > longest || longest > head)
		return false;
	// Subtraction avoids overflowing a sum of untrusted counters.
	new remaining = elapsed;
	if (legs > remaining) return false;
	remaining -= legs;
	if (body > remaining) return false;
	remaining -= body;
	if (head > remaining) return false;
	remaining -= head;
	if (miss > remaining) return false;

	new phaseName[12], modeName[8];
	switch (phase)
	{
		case EpisodeReady:
		{
			if (elapsed != 0) return false;
			copy(phaseName, charsmax(phaseName), "READY");
		}
		case EpisodeRunning:
		{
			if (elapsed >= TRAINING_ATTEMPT_MS) return false;
			copy(phaseName, charsmax(phaseName), "RUNNING");
		}
		case EpisodeTerminal:
		{
			if (elapsed < TRAINING_ATTEMPT_MS) return false;
			copy(phaseName, charsmax(phaseName), "TERMINAL");
		}
		default: return false;
	}
	switch (mode)
	{
		case TrainingNormal: copy(modeName, charsmax(modeName), "NORMAL");
		case TrainingHead: copy(modeName, charsmax(modeName), "HEAD");
		case TrainingHeadX: copy(modeName, charsmax(modeName), "HEADX");
		default: return false;
	}

	new candidate[TRAINING_LINE_MAX + 1];
	new nextSequence = g_telSequence + 1;
	new length = formatex(candidate, charsmax(candidate),
		"SNAP %s %d %d %d %.6f %s %s %d %d %d %.3f %.3f %d %d %d %d %d %d %d^n",
		g_telSession, episode, nextSequence, frame, gameTime, phaseName, modeName,
		scenario, TRAINING_ATTEMPT_MS, elapsed, yaw, pitch, hitgroup, legs, body, head, miss, streak, longest);
	if (length <= 0 || length > TRAINING_LINE_MAX || candidate[length - 1] != '^n')
		return false;
	copy(g_telPayload, charsmax(g_telPayload), candidate);
	g_telSequence = nextSequence;
	g_telLastEpisode = episode;
	g_telLastFrame = frame;
	g_telLastTime = gameTime;
	g_telLastPhase = phase;
	g_telLastElapsed = elapsed;
	g_telLastLegs = legs;
	g_telLastBody = body;
	g_telLastHead = head;
	g_telLastMiss = miss;
	g_telLastLongest = longest;
	g_telLastMode = mode;
	g_telLastScenario = scenario;
	g_telValid = true;
	return true;
}

bool:telemetry_read_latest(output[], maxlen)
{
	if (!g_telValid || strlen(g_telPayload) > maxlen)
		return false;
	copy(output, maxlen, g_telPayload);
	return true;
}

bool:telemetry_can_publish()
{
	return g_telSession[0] != 0 && g_telSequence < TRAINING_ID_MAX;
}
