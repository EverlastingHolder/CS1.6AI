send_status()
{
	// A local client can enter during the warm-up restart with no live pawn.
	if (g_client && is_user_connected(g_client) && g_target && is_user_connected(g_target))
	{
		if (!is_user_alive(g_client))
		{
			cs_set_user_team(g_client, CS_TEAM_CT);
			set_ent_data(g_client, "CBasePlayer", "m_iJoiningState", 0);
			ExecuteHamB(Ham_CS_RoundRespawn, g_client);
		}
		if (!is_user_alive(g_target))
		{
			cs_set_user_team(g_target, CS_TEAM_T);
			set_ent_data(g_target, "CBasePlayer", "m_iJoiningState", 0);
			ExecuteHamB(Ham_CS_RoundRespawn, g_target);
		}
	}
	new response[32];
	new ready = g_client && is_user_alive(g_client) && g_target && is_user_alive(g_target);
	formatex(response, charsmax(response), "STATUS %d^n", ready);
	queue_text(response);
}
send_state()
{
	new response[192];
	if (g_timingEnabled)
		timing_mark(TimingSnapshot);
	if (g_reportMiss)
		formatex(response, charsmax(response), "STATE %d %.3f %.3f %d %d %d %d %d %d %d^n",
			max(elapsed_ms(), g_lastScoredMs), g_view[1], g_view[0], g_rawHitgroup,
			g_legsMs, g_bodyMs, g_headMs, g_headStreakMs, g_longestHeadMs, g_missMs);
	else if (g_headMode)
		formatex(response, charsmax(response), "STATE %d %.3f %.3f %d %d %d %d %d %d^n",
			max(elapsed_ms(), g_lastScoredMs), g_view[1], g_view[0], g_rawHitgroup,
			g_legsMs, g_bodyMs, g_headMs, g_headStreakMs, g_longestHeadMs);
	else
		formatex(response, charsmax(response), "STATE %d %.3f %.3f %d %d %d %d^n",
			max(elapsed_ms(), g_lastScoredMs), g_view[1], g_view[0], g_rawHitgroup,
			g_legsMs, g_bodyMs, g_headMs);
	if (g_timingEnabled)
		timing_mark(TimingSerialized);
	queue_text(response);
}
queue_text(const message[])
{
	copy(g_output, charsmax(g_output), message);
	g_outputOffset = 0;
	g_outputTimingRequest = g_timingEnabled ? g_timingActiveRequest : 0;
}
flush_output()
{
	if (!g_output[0] || g_socket == -1 || !socket_is_writable(g_socket, 0))
		return;
	new length = strlen(g_output);
	new sent = socket_send(g_socket, g_output[g_outputOffset], length - g_outputOffset);
	if (sent <= 0)
	{
		close_bridge();
		return;
	}
	if (g_timingEnabled && g_outputTimingRequest)
	{
		if (g_outputOffset == 0)
			timing_mark_for(g_outputTimingRequest, TimingQueueWriteFirst);
		if (g_outputOffset + sent >= length)
			timing_mark_for(g_outputTimingRequest, TimingQueueWriteFull);
	}
	g_outputOffset += sent;
	if (g_outputOffset >= length)
	{
		g_output[0] = 0;
		g_outputOffset = 0;
	}
}

