start_reset()
{

	static const Float:distances[13] =
	{
		368.0, 320.0, 280.0, 360.0, 400.0, 420.0, 500.0, 540.0, 460.0, 390.0, 510.0, 340.0, 480.0
	};
	new Float:playerOrigin[3] = {PLAYER_X, PLAYER_Y, PLAYER_Z};
	new Float:targetOrigin[3];
	targetOrigin[0] = PLAYER_X + distances[g_scenario];
	targetOrigin[1] = PLAYER_Y;
	targetOrigin[2] = PLAYER_Z;
	new Float:zero[3] = {0.0, 0.0, 0.0};
	engfunc(EngFunc_SetOrigin, g_client, playerOrigin);
	engfunc(EngFunc_SetOrigin, g_target, targetOrigin);
	set_pev(g_client, pev_movetype, MOVETYPE_WALK);
	set_pev(g_client, pev_takedamage, DAMAGE_NO);
	set_pev(g_client, pev_velocity, zero);
	set_pev(g_client, pev_basevelocity, zero);
	set_pev(g_client, pev_avelocity, zero);
	set_pev(g_target, pev_movetype, MOVETYPE_NONE);
	set_pev(g_target, pev_velocity, zero);
	set_pev(g_target, pev_takedamage, DAMAGE_NO);
	g_view[0] = floatatan(TORSO_BELOW_EYE / distances[g_scenario], degrees);
	g_view[1] = 0.0;
	if (g_customResetView)
	{
		g_view[1] = g_resetYaw;
		g_view[0] = g_resetPitch;
	}
	g_customResetView = false;
	g_view[2] = 0.0;
	if (g_timingEnabled)
		timing_mark(TimingResetTarget);
	set_pev(g_client, pev_v_angle, g_view);
	set_pev(g_client, pev_angles, g_view);
	set_pev(g_client, pev_fixangle, 1);
	new Float:targetAngles[3];
	targetAngles[0] = 0.0;
	targetAngles[1] = 180.0;
	targetAngles[2] = 0.0;
	set_pev(g_target, pev_v_angle, targetAngles);
	set_pev(g_target, pev_angles, targetAngles);
	g_action = 0;
	g_trialStarted = false;
	g_trialStartTime = 0.0;
	g_lastScoredMs = 0;
	g_legsMs = 0;
	g_bodyMs = 0;
	g_headMs = 0;
	g_missMs = 0;
	g_headStreakMs = 0;
	g_longestHeadMs = 0;
	g_rawHitgroup = 0;
	g_pendingCommandSerial = g_commandSerial;
	g_commandSeen = false;
}

trace_target()
{
	if (!g_target || !is_user_alive(g_target))
		return 0;
	new Float:start[3], Float:offset[3], Float:end[3], Float:angles[3];
	new Float:forwardVec[3], Float:right[3], Float:up[3], Float:ray[3];
	pev(g_client, pev_origin, start);
	pev(g_client, pev_view_ofs, offset);
	xs_vec_add(start, offset, start);
	pev(g_client, pev_v_angle, angles);
	xs_anglevectors(angles, forwardVec, right, up);
	xs_vec_mul_scalar(forwardVec, 8192.0, ray);
	xs_vec_add(start, ray, end);
	engfunc(EngFunc_TraceLine, start, end, DONT_IGNORE_MONSTERS, g_client, g_trace);
	if (get_tr2(g_trace, TR_pHit) != g_target)
		return 0;
	return get_tr2(g_trace, TR_iHitgroup);
}

elapsed_ms()
{
	return g_trialStarted
		? max(0, floatround((get_gametime() - g_trialStartTime) * 1000.0, floatround_floor))
		: 0;
}
