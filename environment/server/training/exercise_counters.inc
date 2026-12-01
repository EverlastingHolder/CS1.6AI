// Scoring core for the new coordinator. No engine reads, no socket operations.
// Intervals use the previous trace category, exactly as the legacy plugin.
new g_exHitgroup;
new g_exLegs, g_exBody, g_exHead, g_exMiss;
new g_exStreak, g_exLongest, g_exLastScoredMs;
new g_exSkippedMs, g_exUnclassifiedMs;

exercise_clear(hitgroup)
{
	g_exHitgroup = hitgroup;
	g_exLegs = 0;
	g_exBody = 0;
	g_exHead = 0;
	g_exMiss = 0;
	g_exStreak = 0;
	g_exLongest = 0;
	g_exLastScoredMs = 0;
	g_exSkippedMs = 0;
	g_exUnclassifiedMs = 0;
}

// At START, the first valid trace is the baseline; no duration is credited yet.
exercise_seed_trace(hitgroup)
{
	g_exHitgroup = hitgroup;
}

bool:exercise_accumulate(elapsed, hitgroup)
{
	if (elapsed < g_exLastScoredMs || hitgroup < 0 || hitgroup > 10)
		return false;
	new duration = elapsed - g_exLastScoredMs;
	g_exLastScoredMs = elapsed;
	if (duration > 0 && duration <= 100)
	{
		switch (g_exHitgroup)
		{
			case HIT_GENERIC: g_exMiss += duration;
			case HIT_LEFTLEG, HIT_RIGHTLEG: g_exLegs += duration;
			case HIT_CHEST, HIT_STOMACH: g_exBody += duration;
			case HIT_HEAD: g_exHead += duration;
			default: g_exUnclassifiedMs += duration;
		}
		if (g_exHitgroup == HIT_HEAD)
		{
			g_exStreak += duration;
			if (g_exStreak > g_exLongest)
				g_exLongest = g_exStreak;
		}
	}
	else if (duration > 100)
		g_exSkippedMs += duration;

	if (g_exHitgroup != HIT_HEAD || duration > 100)
		g_exStreak = 0;
	g_exHitgroup = hitgroup;
	if (hitgroup != HIT_HEAD)
		g_exStreak = 0;
	return true;
}

exercise_read_counters(&legs, &body, &head, &miss, &streak, &longest)
{
	legs = g_exLegs;
	body = g_exBody;
	head = g_exHead;
	miss = g_exMiss;
	streak = g_exStreak;
	longest = g_exLongest;
}

exercise_read_diagnostics(&skipped, &unclassified)
{
	skipped = g_exSkippedMs;
	unclassified = g_exUnclassifiedMs;
}
