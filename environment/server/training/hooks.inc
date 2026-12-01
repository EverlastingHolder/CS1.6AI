public plugin_init()
{
	register_plugin("Aim Hall Training Bridge", "1.0", "Codex");
	new mapName[32];
	get_mapname(mapName, charsmax(mapName));
	if (!equal(mapName, TRAINING_MAP))
	{
		pause("ad");
		return;
	}

	new portText[12];
	get_localinfo("aim_hall_port", portText, charsmax(portText));
	g_port = str_to_num(portText);
	if (g_port < 1024 || g_port > 65535)
	{
		set_fail_state("Set localinfo aim_hall_port to a valid TCP port.");
		return;
	}
	g_trace = create_tr2();
	new timingProbe[32];
	get_localinfo("aim_hall_timing_probe", timingProbe, charsmax(timingProbe));
	g_timingEnabled = timingProbe[0] != 0;
	if (g_timingEnabled)
	{
		new diagnosticControl[8], directControl[8], directMovement[8], rateText[16];
		get_localinfo("aim_hall_diag_client_control", diagnosticControl, charsmax(diagnosticControl));
		g_diagnosticClientControl = equal(diagnosticControl, "1") != 0;
		get_localinfo("aim_hall_diag_direct_control", directControl, charsmax(directControl));
		g_diagnosticDirectControl = equal(directControl, "1") != 0;
		get_localinfo("aim_hall_diag_direct_movement", directMovement, charsmax(directMovement));
		g_diagnosticDirectMovement = equal(directMovement, "1") != 0;
		if ((g_diagnosticDirectControl && g_diagnosticDirectMovement)
			|| ((g_diagnosticDirectControl || g_diagnosticDirectMovement) && g_diagnosticClientControl))
			set_fail_state("Select exactly one diagnostic control mode.");
		get_localinfo("aim_hall_diag_yawrate", rateText, charsmax(rateText));
		if (rateText[0])
		{
			new rate = str_to_num(rateText);
			if (rate < 1 || rate > 1000) set_fail_state("aim_hall_diag_yawrate must be 1..1000.");
			else g_diagnosticYawRate = float(rate);
		}
		get_localinfo("aim_hall_diag_pitchrate", rateText, charsmax(rateText));
		if (rateText[0])
		{
			new rate = str_to_num(rateText);
			if (rate < 1 || rate > 1000) set_fail_state("aim_hall_diag_pitchrate must be 1..1000.");
			else g_diagnosticPitchRate = float(rate);
		}
		copy(g_timingToken, charsmax(g_timingToken), timingProbe);
		formatex(g_timingPath, charsmax(g_timingPath), "addons/amxmodx/logs/cs16_timing_%s.csv", g_timingToken);
		server_print("[aim_hall] Timing probe enabled. Dump path: %s", g_timingPath);
	}
	if (g_diagnosticClientControl)
		server_print("[aim_hall] Diagnostic client control enabled; server rates %.0f/%.0f deg/s.", g_diagnosticYawRate, g_diagnosticPitchRate);
	if (g_diagnosticDirectControl || g_diagnosticDirectMovement)
		server_print("[aim_hall] Direct usercmd diagnostic enabled (movement=%d).", _:g_diagnosticDirectMovement);
	register_forward(FM_StartFrame, "on_frame");
	register_forward(FM_CmdStart, "on_command");
	RegisterHamPlayer(Ham_Player_PostThink, "on_player_postthink", 1);
	register_message(get_user_msgid("MOTD"), "hide_motd");
	server_print("[aim_hall] Waiting for Python on 127.0.0.1:%d", g_port);
}

public plugin_end()
{
	release_diagnostic_buttons();
	if (g_trace)
		free_tr2(g_trace);
}

public hide_motd() return PLUGIN_HANDLED;

public client_putinserver(id)
{
	if (!is_user_bot(id) && !g_client)
	{
		new ip[48];
		get_user_ip(id, ip, charsmax(ip), 1);
		if ((!g_diagnosticClientControl && !g_diagnosticDirectControl && !g_diagnosticDirectMovement)
			|| equal(ip, "127.0.0.1"))
		{
			g_client = id;
			if (g_diagnosticClientControl)
			{
				query_client_cvar(id, "cl_yawspeed", "on_client_cvar_result", 1);
				server_print("[aim_hall] Diagnostic CVAR_QUERY_SENT cl_yawspeed (read-only).");
				query_client_cvar(id, "cl_pitchspeed", "on_client_cvar_result", 2);
				server_print("[aim_hall] Diagnostic CVAR_QUERY_SENT cl_pitchspeed (read-only).");
			}
			set_task(0.5, "ensure_target");
		}
	}
}

public on_client_cvar_result(id, const cvar[], const value[], param)
{
	if (id == g_client && g_diagnosticClientControl)
		server_print("[aim_hall] Diagnostic CVAR %s=%s (read-only).", cvar, value);
}

public client_disconnected(id)
{
	if (id == g_client)
	{
		release_diagnostic_buttons();
		g_directMovementActive = false;
		g_client = 0;
		g_action = 0;
		g_request = RequestNone;
		g_trialStarted = false;
	}
	if (id == g_target)
		g_target = 0;
}

public ensure_target()
{
	if (!g_client || !is_user_connected(g_client))
		return;
	if (g_target && is_user_connected(g_target))
		return;
	new const name[] = "Aim Target";
	g_target = engfunc(EngFunc_CreateFakeClient, name);
	if (!g_target)
	{
		server_print("[aim_hall] Could not create target bot");
		return;
	}
	new rejection[128];
	if (!dllfunc(DLLFunc_ClientConnect, g_target, name, "127.0.0.1", rejection))
	{
		server_cmd("kick #%d", get_user_userid(g_target));
		g_target = 0;
		return;
	}
	dllfunc(DLLFunc_ClientPutInServer, g_target);
	set_pev(g_target, pev_flags, pev(g_target, pev_flags) | FL_FAKECLIENT);
	engclient_cmd(g_target, "jointeam", "1");
	set_ent_data(g_target, "CBasePlayer", "m_iJoiningState", 4);
	engclient_cmd(g_target, "joinclass", "1");
	engfunc(EngFunc_RunPlayerMove, g_target, Float:{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0, 0, 1);
	set_ent_data(g_target, "CBasePlayer", "m_iJoiningState", 0);
	set_task(0.25, "freeze_target");
}

public freeze_target()
{
	if (!g_target || !is_user_connected(g_target))
		return;
	set_pev(g_target, pev_movetype, MOVETYPE_NONE);
	set_pev(g_target, pev_takedamage, DAMAGE_NO);
	set_pev(g_target, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_target, pev_button, 0);
	set_pev(g_target, pev_flags, pev(g_target, pev_flags) | FL_FROZEN);
	new CsTeams:team = cs_get_user_team(g_target);
	if (team != CS_TEAM_T)
		server_print("[aim_hall] Target team is %d (expected T)", _:team);
}

public on_command(id, command, seed)
{
	if (id == g_client)
	{
		if (g_diagnosticDirectMovement && g_directMovementActive)
		{
			new buttons = get_uc(command, UC_Buttons);
			set_uc(command, UC_Buttons, buttons & (IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP | IN_DUCK));
		}
		else
		{
			set_uc(command, UC_Buttons, 0);
			set_uc(command, UC_ForwardMove, 0.0);
			set_uc(command, UC_SideMove, 0.0);
			set_uc(command, UC_UpMove, 0.0);
		}
		if (!g_diagnosticClientControl && !g_diagnosticDirectControl && !g_diagnosticDirectMovement)
			set_uc(command, UC_ViewAngles, g_view);
		if (g_request == RequestStep || g_request == RequestReset || g_request == RequestAim)
		{
			++g_commandSerial;
			g_commandSeen = true;
			if (g_timingEnabled && g_timingActiveKind != TimingNone && !g_timingCmdStartMarked)
			{
				timing_mark(TimingCmdStart);
				g_timingCmdStartMarked = true;
			}
		}
	}
	if (id == g_target)
	{
		set_uc(command, UC_Buttons, 0);
		set_uc(command, UC_ForwardMove, 0.0);
		set_uc(command, UC_SideMove, 0.0);
		set_uc(command, UC_UpMove, 0.0);
	}
	return FMRES_IGNORED;
}

public on_player_postthink(id)
{
	if (id == g_target && is_user_alive(id))
	{
		set_pev(id, pev_velocity, Float:{0.0, 0.0, 0.0});
		set_pev(id, pev_button, 0);
		return HAM_IGNORED;
	}
	if (id != g_client || !is_user_alive(id))
		return HAM_IGNORED;
	if (g_diagnosticClientControl || g_diagnosticDirectControl || g_diagnosticDirectMovement)
	{
		// Ham post-hook: read the server-applied view angle after GoldSrc consumes the client usercmd.
		pev(id, pev_v_angle, g_view);
	}
	else
	{
		set_pev(id, pev_v_angle, g_view);
		set_pev(id, pev_angles, g_view);
		set_pev(id, pev_fixangle, 1);
	}
	if (g_timingEnabled)
		timing_mark(TimingPostThinkApplied);
	if (!g_diagnosticDirectMovement || !g_directMovementActive)
	{
		set_pev(id, pev_velocity, Float:{0.0, 0.0, 0.0});
		set_pev(id, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	}
	new Float:now = get_gametime();
	if (g_timingEnabled && g_timingActiveKind != TimingNone
		&& g_commandSeen && g_commandSerial > g_pendingCommandSerial)
		timing_mark(TimingPostThinkAck);
	new hitgroup = trace_target();
	if (g_trialStarted)
	{
		new currentMs = elapsed_ms();
		new duration = currentMs - g_lastScoredMs;
		g_lastScoredMs = currentMs;
		// Attribute the elapsed interval to the last trace, until this sample changes it.
		if (duration > 0 && duration <= 100)
		{
			switch (g_rawHitgroup)
			{
				case HIT_GENERIC:
					g_missMs += duration;
				case HIT_LEFTLEG, HIT_RIGHTLEG:
					g_legsMs += duration;
				case HIT_CHEST, HIT_STOMACH:
					g_bodyMs += duration;
				case HIT_HEAD:
					g_headMs += duration;
			}
			if (g_rawHitgroup == HIT_HEAD)
			{
				g_headStreakMs += duration;
				if (g_headStreakMs > g_longestHeadMs)
					g_longestHeadMs = g_headStreakMs;
			}
		}
		if (g_rawHitgroup != HIT_HEAD || duration > 100 || duration < 0)
			g_headStreakMs = 0;
	}
	g_rawHitgroup = hitgroup;
	if (hitgroup != HIT_HEAD)
		g_headStreakMs = 0;
	if (g_request == RequestReset && g_commandSeen && g_commandSerial > g_pendingCommandSerial)
	{
		g_commandSeen = false;
		send_state();
		g_request = RequestNone;
	}
	else if (g_request == RequestStep && g_commandSeen && g_commandSerial > g_pendingCommandSerial)
	{
		g_commandSeen = false;
		if (!g_trialStarted)
		{
			g_trialStarted = true;
			g_trialStartTime = now;
			g_lastScoredMs = 0;
		}
		send_state();
		g_request = RequestNone;
	}
	else if (g_request == RequestAim && g_commandSeen && g_commandSerial > g_pendingCommandSerial)
	{
		g_commandSeen = false;
		if (!g_trialStarted)
		{
			g_trialStarted = true;
			g_trialStartTime = now;
			g_lastScoredMs = 0;
		}
		send_state();
		g_request = RequestNone;
	}
	return HAM_IGNORED;
}

public on_frame()
{
	new Float:now = get_gametime();
	if (g_timingEnabled)
	{
		++g_timingFrameSerial;
		timing_mark_at(TimingFrameEnter, now);
	}
	if (g_lastFrameTime > 0.0)
	{
		new Float:dt = now - g_lastFrameTime;
		if (!g_diagnosticClientControl && !g_diagnosticDirectControl && !g_diagnosticDirectMovement && dt > 0.0 && dt < 0.1 && g_action)
		{
			new Float:scale = (g_action >= 5) ? 0.70710678 : 1.0;
			new Float:yawRate = g_reportMiss ? g_diagnosticPitchRate : g_diagnosticYawRate;
			if (g_action == 1 || g_action == 5 || g_action == 7)
				g_view[1] += yawRate * scale * dt;
			if (g_action == 2 || g_action == 6 || g_action == 8)
				g_view[1] -= yawRate * scale * dt;
			new Float:pitchRate = g_headMode ? g_diagnosticPitchRate : g_diagnosticYawRate;
			if (g_action == 3 || g_action == 5 || g_action == 6)
				g_view[0] -= pitchRate * scale * dt;
			if (g_action == 4 || g_action == 7 || g_action == 8)
				g_view[0] += pitchRate * scale * dt;
			if (g_view[1] > 180.0)
				g_view[1] -= 360.0;
			if (g_view[1] < -180.0)
				g_view[1] += 360.0;
			if (g_view[0] > 89.0)
				g_view[0] = 89.0;
			if (g_view[0] < -89.0)
				g_view[0] = -89.0;
			if (g_timingEnabled && g_timingFirstIntegratePending)
			{
				timing_mark_at(TimingFirstIntegrate, now);
				g_timingFirstIntegratePending = false;
			}
		}
	}
	g_lastFrameTime = now;
	if (g_socket == -1)
	{
		if (now >= g_retryAt)
			open_bridge(now);
		return FMRES_IGNORED;
	}
	if (g_connecting)
	{
		if (socket_is_writable(g_socket, 0))
		{
			g_connecting = false;
			g_directMovementActive = g_diagnosticDirectMovement;
			queue_text("READY^n");
		}
		else if (now >= g_retryAt)
			close_bridge();
		return FMRES_IGNORED;
	}
	if (socket_is_readable(g_socket, 0))
	{
		if (g_timingEnabled)
			timing_mark_at(TimingInputPoll, now);
		read_input();
	}
	if (g_socket != -1)
		flush_output();
	return FMRES_IGNORED;
}

