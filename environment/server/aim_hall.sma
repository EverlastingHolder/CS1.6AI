#include <amxmodx>
#include <cstrike>
#include <fakemeta>
#include <hamsandwich>
#include <sockets>
#include <xs>

#define TRAINING_MAP "cs_counterstrafe"
#define PLAYER_X -128.0
#define PLAYER_Y 0.0
#define PLAYER_Z 36.0
#define TURN_RATE 60.0
#define TORSO_BELOW_EYE 10.0
#define TIMING_CAPACITY 32768

enum TimingRequestKind
{
	TimingNone,
	TimingStatus,
	TimingReset,
	TimingStep,
	TimingSample,
	TimingDump
}

enum TimingEvent
{
	TimingFrameEnter = 1,
	TimingInputPoll,
	TimingInputRead,
	TimingParse,
	TimingStepAccepted,
	TimingStuffCmdSent,
	TimingResetTarget,
	TimingFirstIntegrate,
	TimingCmdStart,
	TimingPostThinkAck,
	TimingPostThinkApplied,
	TimingSampleParsed,
	TimingSnapshot,
	TimingSerialized,
	TimingQueueWriteFirst,
	TimingQueueWriteFull,
	TimingDumpBegin,
	TimingDumpEnd
}

enum RequestKind
{
	RequestNone,
	RequestStatus,
	RequestReset,
	RequestStep,
	RequestSample,
	RequestAim
}

new g_client, g_target, g_socket = -1, g_port;
new bool:g_connecting;
new Float:g_retryAt, g_inputLine[96], g_inputLength, g_output[192], g_outputOffset;
new RequestKind:g_request;
new g_action, g_scenario, g_rawHitgroup;
new bool:g_commandSeen;
new bool:g_headMode;
new bool:g_customResetView;
new Float:g_resetYaw, Float:g_resetPitch;
new g_commandSerial, g_pendingCommandSerial;
new bool:g_trialStarted;
new Float:g_trialStartTime, Float:g_lastFrameTime;
new g_lastScoredMs;
new g_legsMs, g_bodyMs, g_headMs, g_missMs;
new bool:g_reportMiss;
new g_headStreakMs, g_longestHeadMs;
new Float:g_view[3];
new g_trace;
new bool:g_timingEnabled;
new g_timingToken[32];
new g_timingPath[260];
new g_timingFrameSerial, g_timingRequestSerial, g_timingActiveRequest;
new TimingRequestKind:g_timingActiveKind;
new bool:g_timingFirstIntegratePending;
new g_timingCount, g_timingWritten, g_timingOverflow;
new g_timingRequest[TIMING_CAPACITY];
new g_timingMeta[TIMING_CAPACITY];
new g_timingFrame[TIMING_CAPACITY];
new g_timingClockRaw[TIMING_CAPACITY];
new Float:g_timingGameTime[TIMING_CAPACITY];
new Float:g_timingYaw[TIMING_CAPACITY];
new Float:g_timingPitch[TIMING_CAPACITY];
new Float:g_timingOriginX[TIMING_CAPACITY];
new Float:g_timingOriginY[TIMING_CAPACITY];
new Float:g_timingOriginZ[TIMING_CAPACITY];
new Float:g_timingVelocityX[TIMING_CAPACITY];
new Float:g_timingVelocityY[TIMING_CAPACITY];
new Float:g_timingVelocityZ[TIMING_CAPACITY];
new g_outputTimingRequest;
new bool:g_timingCmdStartMarked;
new bool:g_diagnosticClientControl;
new bool:g_diagnosticDirectControl;
new bool:g_diagnosticDirectMovement;
new bool:g_directMovementActive;
new g_diagnosticAction;
new Float:g_diagnosticYawRate = TURN_RATE;
new Float:g_diagnosticPitchRate = 16.0;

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

open_bridge(Float:now)
{
	new error;
	g_retryAt = now + 0.5;
	g_socket = socket_open("127.0.0.1", g_port, SOCKET_TCP, error, SOCK_NON_BLOCKING);
	g_connecting = g_socket != -1;
}
close_bridge()
{
	release_diagnostic_buttons();
	g_directMovementActive = false;
	if (g_socket != -1)
		socket_close(g_socket);
	g_socket = -1;
	g_connecting = false;
	g_retryAt = get_gametime() + 0.5;
	g_inputLength = 0;
	g_output[0] = 0;
	g_outputOffset = 0;
	g_request = RequestNone;
	g_action = 0;
	g_commandSeen = false;
}
read_input()
{
	new bytes[128];
	new count = socket_recv(g_socket, bytes, charsmax(bytes));
	if (count <= 0)
	{
		close_bridge();
		return;
	}
	if (g_timingEnabled)
		timing_mark(TimingInputRead);
	for (new i = 0; i < count; ++i)
	{
		if (bytes[i] == '^r')
			continue;
		if (bytes[i] == '^n')
		{
			g_inputLine[g_inputLength] = 0;
			g_inputLength = 0;
			if (!handle_input())
			{
				close_bridge();
				return;
			}
		}
		else if (bytes[i] < 32 || bytes[i] > 126 || g_inputLength >= charsmax(g_inputLine))
		{
			close_bridge();
			return;
		}
		else
			g_inputLine[g_inputLength++] = bytes[i];
	}
}

bool:handle_input()
{
	if (g_request != RequestNone || g_output[0])
		return false;
	new command[16], first[20], second[20], third[20];
	new fields = parse(g_inputLine,
		command, charsmax(command),
		first, charsmax(first),
		second, charsmax(second),
		third, charsmax(third));
	if (g_timingEnabled)
	{
		++g_timingRequestSerial;
		g_timingActiveRequest = g_timingRequestSerial;
		g_timingActiveKind = TimingNone;
		g_timingCmdStartMarked = false;
		if (equal(command, "STATUS")) g_timingActiveKind = TimingStatus;
		else if (equal(command, "RESET") || equal(command, "HEADRESET") || equal(command, "HEADRESETX")) g_timingActiveKind = TimingReset;
		else if (equal(command, "STEP")) g_timingActiveKind = TimingStep;
		else if (equal(command, "SAMPLE")) g_timingActiveKind = TimingSample;
		else if (equal(command, "TIMINGDUMP")) g_timingActiveKind = TimingDump;
		timing_mark(TimingParse);
	}
	if (equal(command, "TIMINGDUMP") && fields == 1)
	{
		if (!g_timingEnabled)
			return false;
		timing_dump();
		send_state();
		return true;
	}
	if (equal(command, "STATUS") && fields == 1)
	{
		send_status();
		return true;
	}
	if (equal(command, "RESET") && fields == 2)
	{
		new scenario = str_to_num(first);
		if (scenario < 0 || scenario > 12 || !g_client || !is_user_alive(g_client) || !g_target || !is_user_alive(g_target))
			return false;
		g_scenario = scenario;
		release_diagnostic_buttons();
		g_headMode = false;
		g_reportMiss = false;
		g_customResetView = false;
		g_request = RequestReset;
		start_reset();
		return true;
	}
	new bool:reportMiss = equal(command, "HEADRESETX") != 0;
	if ((reportMiss || equal(command, "HEADRESET")) && (fields == 2 || fields == 4))
	{
		new scenario = str_to_num(first);
		if (scenario < 0 || scenario > 12 || !g_client || !is_user_alive(g_client) || !g_target || !is_user_alive(g_target))
			return false;
		g_customResetView = fields == 4;
		if (g_customResetView)
		{
			g_resetYaw = str_to_float(second);
			g_resetPitch = str_to_float(third);
			if (g_resetYaw < -30.0 || g_resetYaw > 30.0
				|| g_resetPitch < -30.0 || g_resetPitch > 30.0)
			{
				g_customResetView = false;
				return false;
			}
		}
		g_scenario = scenario;
		release_diagnostic_buttons();
		g_headMode = true;
		g_reportMiss = reportMiss;
		g_request = RequestReset;
		start_reset();
		return true;
	}
	if (equal(command, "STEP") && fields == 2)
	{
		new action = str_to_num(first);
		if (action < 0 || action > ((g_diagnosticClientControl || g_diagnosticDirectControl || g_diagnosticDirectMovement) ? 4 : 8) || !g_client || !is_user_alive(g_client) || !g_target || !is_user_alive(g_target))
			return false;
		if ((g_diagnosticDirectControl || g_diagnosticDirectMovement) && action != 0)
			return false;
		g_action = action;
		if (g_timingEnabled)
		{
			timing_mark(TimingStepAccepted);
			g_timingFirstIntegratePending = !g_diagnosticClientControl && !g_diagnosticDirectControl && !g_diagnosticDirectMovement && action != 0;
		}
		if (g_diagnosticClientControl)
			set_diagnostic_action(action);
		g_request = RequestStep;
		g_pendingCommandSerial = g_commandSerial;
		g_commandSeen = false;
		return true;
	}
	if (equal(command, "SAMPLE") && fields == 1)
	{
		if (!g_client || !is_user_alive(g_client) || !g_target || !is_user_alive(g_target))
			return false;
		if (g_timingEnabled)
			timing_mark(TimingSampleParsed);
		send_state();
		return true;
	}
	if (equal(command, "AIM") && fields == 3)
	{
		if (!g_client || !is_user_alive(g_client) || !g_target || !is_user_alive(g_target))
			return false;
		g_action = 0;
		g_view[1] = str_to_float(first);
		g_view[0] = str_to_float(second);
		g_view[2] = 0.0;
		g_request = RequestAim;
		g_pendingCommandSerial = g_commandSerial;
		g_commandSeen = false;
		return true;
	}
	return false;
}

set_diagnostic_action(action)
{
	if (!g_diagnosticClientControl || !g_client || !is_user_connected(g_client)
		|| action < 0 || action > 4 || action == g_diagnosticAction)
		return;
	if (g_diagnosticAction)
		diagnostic_button_command(g_diagnosticAction, false);
	if (action)
		diagnostic_button_command(action, true);
	g_diagnosticAction = action;
}

release_diagnostic_buttons()
{
	if (!g_diagnosticClientControl || !g_client || !is_user_connected(g_client))
	{
		g_diagnosticAction = 0;
		return;
	}
	// Fixed allowlist: release every diagnostic key on reset, bridge close, disconnect, or plugin unload.
	client_cmd(g_client, "-left");
	timing_mark_client_command(5);
	client_cmd(g_client, "-right");
	timing_mark_client_command(6);
	client_cmd(g_client, "-lookup");
	timing_mark_client_command(7);
	client_cmd(g_client, "-lookdown");
	timing_mark_client_command(8);
	g_diagnosticAction = 0;
}

diagnostic_button_command(action, bool:pressed)
{
	if (!g_diagnosticClientControl || !g_client || !is_user_connected(g_client))
		return;
	new code = action + (pressed ? 0 : 4);
	switch (code)
	{
		case 1: client_cmd(g_client, "+left");
		case 2: client_cmd(g_client, "+right");
		case 3: client_cmd(g_client, "+lookup");
		case 4: client_cmd(g_client, "+lookdown");
		case 5: client_cmd(g_client, "-left");
		case 6: client_cmd(g_client, "-right");
		case 7: client_cmd(g_client, "-lookup");
		case 8: client_cmd(g_client, "-lookdown");
		default: return;
	}
	timing_mark_client_command(code);
}

timing_mark_client_command(actionCode)
{
	if (!g_timingEnabled)
		return;
	new previousAction = g_action;
	g_action = actionCode;
	timing_mark(TimingStuffCmdSent);
	g_action = previousAction;
}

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

timing_mark(TimingEvent:event)
{
	timing_mark_at(event, get_gametime());
}

timing_mark_at(TimingEvent:event, Float:gameTime)
{
	if (!g_timingEnabled)
		return;
	if (g_timingCount >= TIMING_CAPACITY)
	{
		++g_timingOverflow;
		return;
	}
	new index = g_timingCount++;
	g_timingMeta[index] = (_:event & 0xff) | ((_:g_timingActiveKind & 0xf) << 8) | ((g_action & 0xf) << 12);
	g_timingRequest[index] = g_timingActiveRequest;
	g_timingFrame[index] = g_timingFrameSerial;
	g_timingClockRaw[index] = tickcount();
	g_timingGameTime[index] = gameTime;
	g_timingYaw[index] = g_view[1];
	g_timingPitch[index] = g_view[0];
	g_timingOriginX[index] = 0.0;
	g_timingOriginY[index] = 0.0;
	g_timingOriginZ[index] = 0.0;
	g_timingVelocityX[index] = 0.0;
	g_timingVelocityY[index] = 0.0;
	g_timingVelocityZ[index] = 0.0;
	if (event == TimingPostThinkApplied && g_client && is_user_alive(g_client))
	{
		new Float:origin[3], Float:velocity[3];
		pev(g_client, pev_origin, origin);
		pev(g_client, pev_velocity, velocity);
		g_timingOriginX[index] = origin[0];
		g_timingOriginY[index] = origin[1];
		g_timingOriginZ[index] = origin[2];
		g_timingVelocityX[index] = velocity[0];
		g_timingVelocityY[index] = velocity[1];
		g_timingVelocityZ[index] = velocity[2];
	}
}

timing_mark_for(request, TimingEvent:event)
{
	new previousRequest = g_timingActiveRequest;
	g_timingActiveRequest = request;
	timing_mark(event);
	g_timingActiveRequest = previousRequest;
}

timing_request_name(TimingRequestKind:kind, output[], length)
{
	switch (TimingRequestKind:kind)
	{
		case TimingStatus: copy(output, length, "STATUS");
		case TimingReset: copy(output, length, "RESET");
		case TimingStep: copy(output, length, "STEP");
		case TimingSample: copy(output, length, "SAMPLE");
		case TimingDump: copy(output, length, "TIMINGDUMP");
		default: copy(output, length, "NONE");
	}
}

timing_event_name(TimingEvent:event, output[], length)
{
	switch (event)
	{
		case TimingFrameEnter: copy(output, length, "FRAME_ENTER");
		case TimingInputPoll: copy(output, length, "INPUT_POLL");
		case TimingInputRead: copy(output, length, "INPUT_READ");
		case TimingParse: copy(output, length, "PARSE");
		case TimingStepAccepted: copy(output, length, "STEP_ACCEPTED");
		case TimingStuffCmdSent: copy(output, length, "STUFF_CMD_SENT");
		case TimingResetTarget: copy(output, length, "RESET_TARGET");
		case TimingFirstIntegrate: copy(output, length, "FIRST_INTEGRATE");
		case TimingCmdStart: copy(output, length, "CMDSTART");
		case TimingPostThinkAck: copy(output, length, "POSTTHINK_ACK");
		case TimingPostThinkApplied: copy(output, length, "POSTTHINK_APPLIED");
		case TimingSampleParsed: copy(output, length, "SAMPLE_PARSED");
		case TimingSnapshot: copy(output, length, "SNAPSHOT");
		case TimingSerialized: copy(output, length, "SERIALIZED");
		case TimingQueueWriteFirst: copy(output, length, "SOCKET_WRITE_FIRST");
		case TimingQueueWriteFull: copy(output, length, "SOCKET_WRITE_FULL");
		case TimingDumpBegin: copy(output, length, "DUMP_BEGIN");
		case TimingDumpEnd: copy(output, length, "DUMP_END");
		default: copy(output, length, "UNKNOWN");
	}
}

timing_dump()
{
	if (!g_timingEnabled)
		return;
	timing_mark(TimingDumpBegin);
	new file = fopen(g_timingPath, "a");
	if (!file)
	{
		server_print("[aim_hall] Could not open timing dump: %s", g_timingPath);
		return;
	}
	if (g_timingWritten == 0)
		fprintf(file, "request_id,request_kind,event,server_frame,action,yaw,pitch,get_gametime_seconds,tickcount_raw,origin_x,origin_y,origin_z,velocity_x,velocity_y,velocity_z^n");
	new requestName[16], eventName[24];
	for (new i = g_timingWritten; i < g_timingCount; ++i)
	{
		new meta = g_timingMeta[i];
		timing_request_name(TimingRequestKind:((meta >> 8) & 0xf), requestName, charsmax(requestName));
		timing_event_name(TimingEvent:(meta & 0xff), eventName, charsmax(eventName));
		fprintf(file, "%d,%s,%s,%d,%d,%.3f,%.3f,%.6f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f^n",
			g_timingRequest[i], requestName, eventName,
			g_timingFrame[i], (meta >> 12) & 0xf, g_timingYaw[i], g_timingPitch[i],
			g_timingGameTime[i], g_timingClockRaw[i],
			g_timingOriginX[i], g_timingOriginY[i], g_timingOriginZ[i],
			g_timingVelocityX[i], g_timingVelocityY[i], g_timingVelocityZ[i]);
	}
	fclose(file);
	g_timingWritten = g_timingCount;
	timing_mark(TimingDumpEnd);
	server_print("[aim_hall] Timing dump wrote %d rows to %s (overflow=%d).", g_timingWritten, g_timingPath, g_timingOverflow);
}
