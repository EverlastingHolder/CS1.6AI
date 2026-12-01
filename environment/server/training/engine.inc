// Engine adapter for the v2 coordinator. No legacy scoring globals are used here.
#define V2_MAP "cs_counterstrafe"
#define V2_PLAYER_X -128.0
#define V2_PLAYER_Y 0.0
#define V2_PLAYER_Z 36.0
#define V2_TORSO_BELOW_EYE 10.0
#define V2_TURN_RATE 60.0

enum V2Pending
{
	V2PendingNone,
	V2PendingReset,
	V2PendingStart,
	V2PendingControl
}

new g_v2Client, g_v2Target, g_v2Trace;
new g_v2ClientUserid, g_v2TargetUserid;
new g_v2CommandSerial, g_v2BarrierSerial;
new g_v2Scenario, g_v2Action;
new TrainingMode:g_v2Mode;
new V2Pending:g_v2Pending;
new bool:g_v2CmdSeen, bool:g_v2ControlClient, bool:g_v2ControlDirect, bool:g_v2ControlMovement;
new bool:g_v2DirectMovementActive, bool:g_v2TimingEnabled, bool:g_v2Prepared;
new g_v2DiagnosticAction;
new Float:g_v2Desired[3], Float:g_v2Applied[3], Float:g_v2ResetDeadline;
new Float:g_v2ResetPosition[2][3];
new Float:g_v2ConfiguredYawRate = V2_TURN_RATE, Float:g_v2ConfiguredPitchRate = 16.0;
new g_v2ResetUserid[2];
new g_v2ResetCmdSerial;

engine_session_started()
{
	g_v2CommandSerial = 0;
	g_v2BarrierSerial = 0;
	g_v2Scenario = 0;
	g_v2Mode = TrainingNormal;
	engine_stop();
}

engine_is_prepared() { return g_v2Prepared; }
engine_reset_pending() { return g_v2Pending == V2PendingReset; }
engine_start_pending() { return g_v2Pending == V2PendingStart; }
engine_control_pending() { return g_v2Pending == V2PendingControl; }
Float:engine_reset_deadline() { return g_v2ResetDeadline; }
engine_request_start()
{
	g_v2Pending = V2PendingStart;
	g_v2CmdSeen = false;
}

engine_acknowledge_start()
{
	g_v2Pending = V2PendingNone;
	g_v2CmdSeen = false;
}

bool:engine_control_barrier_ready()
{
	return g_v2Pending == V2PendingControl && g_v2CmdSeen
		&& g_v2CommandSerial > g_v2BarrierSerial;
}

engine_acknowledge_control()
{
	g_v2Pending = V2PendingNone;
	g_v2CmdSeen = false;
}

bool:engine_confirm_reset_barrier(&Float:yawResidual, &Float:pitchResidual,
	&Float:clientPositionResidual, &Float:targetPositionResidual)
{
	if (g_v2Pending != V2PendingReset
		|| !g_v2CmdSeen || g_v2CommandSerial <= g_v2ResetCmdSerial)
		return false;
	if (!engine_verify_reset(yawResidual, pitchResidual, clientPositionResidual, targetPositionResidual))
		return false;
	g_v2Pending = V2PendingNone;
	g_v2CmdSeen = false;
	return true;
}

bool:engine_reset_identity_valid()
{
	return g_v2Pending == V2PendingReset
		&& get_user_userid(g_v2Client) == g_v2ResetUserid[0]
		&& get_user_userid(g_v2Target) == g_v2ResetUserid[1];
}

engine_read_sample(&TrainingMode:mode, &scenario, &Float:yaw, &Float:pitch, &hitgroup)
{
	mode = g_v2Mode;
	scenario = g_v2Scenario;
	yaw = g_v2Applied[1];
	pitch = g_v2Applied[0];
	hitgroup = engine_trace_target();
}

engine_init()
{
	new map[32];
	get_mapname(map, charsmax(map));
	if (!equal(map, V2_MAP))
	{
		pause("ad");
		return;
	}
	g_v2Trace = create_tr2();
	new text[24];
	get_localinfo("aim_hall_diag_client_control", text, charsmax(text));
	g_v2ControlClient = equal(text, "1") != 0;
	get_localinfo("aim_hall_diag_direct_control", text, charsmax(text));
	g_v2ControlDirect = equal(text, "1") != 0;
	get_localinfo("aim_hall_diag_direct_movement", text, charsmax(text));
	g_v2ControlMovement = equal(text, "1") != 0;
	if ((g_v2ControlClient && g_v2ControlDirect) || (g_v2ControlClient && g_v2ControlMovement)
		|| (g_v2ControlDirect && g_v2ControlMovement))
		set_fail_state("Choose one v2 control mode.");
	get_localinfo("aim_hall_timing_probe", text, charsmax(text));
	g_v2TimingEnabled = text[0] != 0;
	get_localinfo("aim_hall_diag_yawrate", text, charsmax(text));
	if (text[0])
	{
		new value = str_to_num(text);
		if (value < 1 || value > 1000) set_fail_state("aim_hall_diag_yawrate must be 1..1000.");
		else g_v2ConfiguredYawRate = float(value);
	}
	get_localinfo("aim_hall_diag_pitchrate", text, charsmax(text));
	if (text[0])
	{
		new value = str_to_num(text);
		if (value < 1 || value > 1000) set_fail_state("aim_hall_diag_pitchrate must be 1..1000.");
		else g_v2ConfiguredPitchRate = float(value);
	}
	register_forward(FM_StartFrame, "v2_on_frame");
	register_forward(FM_CmdStart, "v2_on_command");
	RegisterHamPlayer(Ham_Player_PostThink, "v2_on_postthink", 1);
	register_message(get_user_msgid("MOTD"), "v2_hide_motd");
	server_print("[training_v2] Engine initialized; waiting for v2 bridge.");
}

engine_end()
{
	if (g_v2Trace) free_tr2(g_v2Trace);
	engine_release_buttons();
}

public v2_hide_motd() return PLUGIN_HANDLED;

public v2_client_putinserver(id)
{
	if (is_user_bot(id) || g_v2Client)
		return;
	new ip[48];
	get_user_ip(id, ip, charsmax(ip), 1);
	if ((!g_v2ControlClient && !g_v2ControlDirect && !g_v2ControlMovement) || equal(ip, "127.0.0.1"))
	{
		g_v2Client = id;
		g_v2ClientUserid = get_user_userid(id);
		g_v2Prepared = false;
		v2_on_engine_client_joined();
	}
}

public v2_client_disconnected(id)
{
	if (id == g_v2Client)
	{
		engine_stop();
		g_v2Client = 0;
		g_v2ClientUserid = 0;
		v2_on_engine_entities_lost("CLIENT");
	}
	if (id == g_v2Target)
	{
		g_v2Target = 0;
		g_v2TargetUserid = 0;
		g_v2Prepared = false;
		v2_on_engine_entities_lost("TARGET");
	}
}

public v2_ensure_target()
{
	if (!g_v2Client || !is_user_connected(g_v2Client)) return;
	if (g_v2Target && is_user_connected(g_v2Target)) return;
	new const name[] = "Aim Target";
	g_v2Target = engfunc(EngFunc_CreateFakeClient, name);
	if (!g_v2Target) return;
	new rejection[128];
	if (!dllfunc(DLLFunc_ClientConnect, g_v2Target, name, "127.0.0.1", rejection))
	{
		server_cmd("kick #%d", get_user_userid(g_v2Target));
		g_v2Target = 0;
		return;
	}
	dllfunc(DLLFunc_ClientPutInServer, g_v2Target);
	set_pev(g_v2Target, pev_flags, pev(g_v2Target, pev_flags) | FL_FAKECLIENT);
	engclient_cmd(g_v2Target, "jointeam", "1");
	set_ent_data(g_v2Target, "CBasePlayer", "m_iJoiningState", 4);
	engclient_cmd(g_v2Target, "joinclass", "1");
	engfunc(EngFunc_RunPlayerMove, g_v2Target, Float:{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0, 0, 1);
	set_ent_data(g_v2Target, "CBasePlayer", "m_iJoiningState", 0);
	g_v2TargetUserid = get_user_userid(g_v2Target);
	set_task(0.25, "v2_freeze_target");
}

public v2_freeze_target()
{
	if (!g_v2Target || !is_user_connected(g_v2Target)) return;
	set_pev(g_v2Target, pev_movetype, MOVETYPE_NONE);
	set_pev(g_v2Target, pev_takedamage, DAMAGE_NO);
	set_pev(g_v2Target, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_v2Target, pev_button, 0);
	set_pev(g_v2Target, pev_flags, pev(g_v2Target, pev_flags) | FL_FROZEN);
	if (cs_get_user_team(g_v2Target) != CS_TEAM_T)
		server_print("[training_v2] Target team is not T.");
}

bool:engine_entities_ready()
{
	return g_v2Client && is_user_alive(g_v2Client) && g_v2Target && is_user_alive(g_v2Target)
		&& get_user_userid(g_v2Client) == g_v2ClientUserid
		&& get_user_userid(g_v2Target) == g_v2TargetUserid;
}

bool:engine_prepare()
{
	if (g_v2Client && is_user_connected(g_v2Client) && !is_user_alive(g_v2Client))
	{
		cs_set_user_team(g_v2Client, CS_TEAM_CT);
		set_ent_data(g_v2Client, "CBasePlayer", "m_iJoiningState", 0);
		ExecuteHamB(Ham_CS_RoundRespawn, g_v2Client);
	}
	if (!g_v2Target || !is_user_connected(g_v2Target))
		v2_ensure_target();
	else if (!is_user_alive(g_v2Target))
	{
		cs_set_user_team(g_v2Target, CS_TEAM_T);
		set_ent_data(g_v2Target, "CBasePlayer", "m_iJoiningState", 0);
		ExecuteHamB(Ham_CS_RoundRespawn, g_v2Target);
	}
	g_v2Prepared = true;
	return true;
}

bool:engine_reset(TrainingMode:mode, scenario, bool:custom, Float:yaw, Float:pitch, Float:now)
{
	if (!engine_entities_ready() || scenario < 0 || scenario > 12) return false;
	static const Float:distances[13] =
	{
		368.0, 320.0, 280.0, 360.0, 400.0, 420.0, 500.0, 540.0, 460.0, 390.0, 510.0, 340.0, 480.0
	};
	g_v2Mode = mode;
	g_v2Scenario = scenario;
	g_v2ResetUserid[0] = get_user_userid(g_v2Client);
	g_v2ResetUserid[1] = get_user_userid(g_v2Target);
	g_v2ResetCmdSerial = g_v2CommandSerial;
	g_v2Pending = V2PendingReset;
	g_v2CmdSeen = false;
	g_v2Action = 0;
	engine_release_buttons();
	new Float:player[3] = {V2_PLAYER_X, V2_PLAYER_Y, V2_PLAYER_Z};
	new Float:target[3] = {V2_PLAYER_X, V2_PLAYER_Y, V2_PLAYER_Z};
	target[0] += distances[scenario];
	engfunc(EngFunc_SetOrigin, g_v2Client, player);
	engfunc(EngFunc_SetOrigin, g_v2Target, target);
	for (new axis = 0; axis < 3; ++axis)
	{
		g_v2ResetPosition[0][axis] = player[axis];
		g_v2ResetPosition[1][axis] = target[axis];
	}
	set_pev(g_v2Client, pev_movetype, MOVETYPE_WALK);
	set_pev(g_v2Client, pev_takedamage, DAMAGE_NO);
	set_pev(g_v2Client, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_v2Client, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_v2Client, pev_avelocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_v2Target, pev_movetype, MOVETYPE_NONE);
	set_pev(g_v2Target, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(g_v2Target, pev_takedamage, DAMAGE_NO);
	g_v2Desired[0] = floatatan(V2_TORSO_BELOW_EYE / distances[scenario], degrees);
	g_v2Desired[1] = 0.0;
	if (custom)
	{
		g_v2Desired[0] = pitch;
		g_v2Desired[1] = yaw;
	}
	g_v2Desired[2] = 0.0;
	new Float:targetAngles[3] = {0.0, 180.0, 0.0};
	set_pev(g_v2Target, pev_v_angle, targetAngles);
	set_pev(g_v2Target, pev_angles, targetAngles);
	set_pev(g_v2Client, pev_v_angle, g_v2Desired);
	set_pev(g_v2Client, pev_angles, g_v2Desired);
	set_pev(g_v2Client, pev_fixangle, 1);
	g_v2ResetDeadline = now + engine_reset_timeout();
	return true;
}

Float:engine_reset_timeout()
{
	new text[24];
	get_localinfo("aim_hall_reset_timeout", text, charsmax(text));
	new Float:value = text[0] ? str_to_float(text) : 2.0;
	if (!(value >= 0.25 && value <= 10.0)) value = 2.0;
	return value;
}

Float:engine_position_tolerance()
{
	new text[24];
	get_localinfo("aim_hall_reset_position_tolerance", text, charsmax(text));
	new Float:value = text[0] ? str_to_float(text) : 1.0;
	if (!(value >= 0.0 && value <= 8.0)) value = 1.0;
	return value;
}

Float:engine_angle_tolerance()
{
	new text[24];
	get_localinfo("aim_hall_reset_angle_tolerance", text, charsmax(text));
	new Float:value = text[0] ? str_to_float(text) : 0.1;
	if (!(value >= 0.01 && value <= 5.0)) value = 0.1;
	return value;
}

bool:engine_verify_reset(&Float:yawResidual, &Float:pitchResidual,
	&Float:clientPositionResidual, &Float:targetPositionResidual)
{
	new Float:angles[3], Float:clientOrigin[3], Float:targetOrigin[3];
	pev(g_v2Client, pev_v_angle, angles);
	pev(g_v2Client, pev_origin, clientOrigin);
	pev(g_v2Target, pev_origin, targetOrigin);
	yawResidual = angle_distance(angles[1], g_v2Desired[1]);
	pitchResidual = floatabs(angles[0] - g_v2Desired[0]);
	clientPositionResidual = vector_distance(clientOrigin, g_v2ResetPosition[0]);
	targetPositionResidual = vector_distance(targetOrigin, g_v2ResetPosition[1]);
	new Float:angleLimit = engine_angle_tolerance();
	new Float:positionLimit = engine_position_tolerance();
	return yawResidual <= angleLimit && pitchResidual <= angleLimit
		&& clientPositionResidual <= positionLimit && targetPositionResidual <= positionLimit;
}

Float:angle_distance(Float:a, Float:b)
{
	new Float:delta = floatabs(a - b);
	while (delta > 360.0) delta -= 360.0;
	if (delta > 180.0) delta = 360.0 - delta;
	return delta;
}

Float:engine_watchdog_timeout()
{
	new text[24];
	get_localinfo("aim_hall_watchdog_timeout", text, charsmax(text));
	new Float:value = text[0] ? str_to_float(text) : 1.0;
	if (!(value >= 0.25 && value <= 10.0)) value = 1.0;
	return value;
}

public v2_on_command(id, command, seed)
{
	if (id == g_v2Client)
	{
		if (g_v2ControlMovement && g_v2DirectMovementActive)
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
		if (!g_v2ControlClient && !g_v2ControlDirect && !g_v2ControlMovement)
			set_uc(command, UC_ViewAngles, g_v2Desired);
		if (g_v2Pending != V2PendingNone)
		{
			++g_v2CommandSerial;
			g_v2CmdSeen = true;
			diagnostics_v2_mark(V2TimingCmdStart, get_gametime());
		}
	}
	if (id == g_v2Target)
	{
		set_uc(command, UC_Buttons, 0);
		set_uc(command, UC_ForwardMove, 0.0);
		set_uc(command, UC_SideMove, 0.0);
		set_uc(command, UC_UpMove, 0.0);
	}
	return FMRES_IGNORED;
}

bool:engine_postthink_prepare(id)
{
	if (id == g_v2Target && is_user_alive(id))
	{
		set_pev(id, pev_velocity, Float:{0.0, 0.0, 0.0});
		set_pev(id, pev_button, 0);
		return false;
	}
	if (id != g_v2Client || !engine_entities_ready()) return false;
	if (g_v2ControlClient || g_v2ControlDirect || g_v2ControlMovement)
		pev(id, pev_v_angle, g_v2Applied);
	else
	{
		set_pev(id, pev_v_angle, g_v2Desired);
		set_pev(id, pev_angles, g_v2Desired);
		set_pev(id, pev_fixangle, 1);
		pev(id, pev_v_angle, g_v2Applied);
	}
	if (!g_v2ControlMovement || !g_v2DirectMovementActive)
	{
		set_pev(id, pev_velocity, Float:{0.0, 0.0, 0.0});
		set_pev(id, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	}
	return true;
}

engine_frame_control(Float:now, Float:lastIntegrate)
{
	if (!g_v2ControlClient && !g_v2ControlDirect && !g_v2ControlMovement && g_v2Action && now > lastIntegrate)
	{
		new Float:dt = now - lastIntegrate;
		new Float:scale = g_v2Action >= 5 ? 0.70710678 : 1.0;
		new Float:yawRate, Float:pitchRate;
		training_control_rates(g_v2Mode, g_v2ConfiguredYawRate, g_v2ConfiguredPitchRate,
			yawRate, pitchRate);
		if (dt < 0.1)
		{
			if (g_v2Action == 1 || g_v2Action == 5 || g_v2Action == 7) g_v2Desired[1] += yawRate * scale * dt;
			if (g_v2Action == 2 || g_v2Action == 6 || g_v2Action == 8) g_v2Desired[1] -= yawRate * scale * dt;
			if (g_v2Action == 3 || g_v2Action == 5 || g_v2Action == 6) g_v2Desired[0] -= pitchRate * scale * dt;
			if (g_v2Action == 4 || g_v2Action == 7 || g_v2Action == 8) g_v2Desired[0] += pitchRate * scale * dt;
			while (g_v2Desired[1] > 180.0) g_v2Desired[1] -= 360.0;
			while (g_v2Desired[1] < -180.0) g_v2Desired[1] += 360.0;
			if (g_v2Desired[0] > 89.0) g_v2Desired[0] = 89.0;
			if (g_v2Desired[0] < -89.0) g_v2Desired[0] = -89.0;
		}
	}
}

engine_trace_target()
{
	new Float:start[3], Float:offset[3], Float:end[3], Float:angles[3];
	new Float:forwardVec[3], Float:right[3], Float:up[3], Float:ray[3];
	pev(g_v2Client, pev_origin, start);
	pev(g_v2Client, pev_view_ofs, offset);
	xs_vec_add(start, offset, start);
	pev(g_v2Client, pev_v_angle, angles);
	xs_anglevectors(angles, forwardVec, right, up);
	xs_vec_mul_scalar(forwardVec, 8192.0, ray);
	xs_vec_add(start, ray, end);
	engfunc(EngFunc_TraceLine, start, end, DONT_IGNORE_MONSTERS, g_v2Client, g_v2Trace);
	if (get_tr2(g_v2Trace, TR_pHit) != g_v2Target) return 0;
	return get_tr2(g_v2Trace, TR_iHitgroup);
}

bool:engine_control(action)
{
	new maximum = (g_v2ControlClient || g_v2ControlDirect || g_v2ControlMovement) ? 4 : 8;
	if (action < 0 || action > maximum || !engine_entities_ready()) return false;
	if ((g_v2ControlDirect || g_v2ControlMovement) && action != 0) return false;
	g_v2Action = action;
	if (g_v2ControlClient) engine_client_action(action);
	g_v2Pending = V2PendingControl;
	g_v2BarrierSerial = g_v2CommandSerial;
	g_v2CmdSeen = false;
	return true;
}

engine_stop()
{
	g_v2Action = 0;
	g_v2Pending = V2PendingNone;
	g_v2CmdSeen = false;
	engine_release_buttons();
}

engine_transport_connected()
{
	g_v2DirectMovementActive = g_v2ControlMovement;
}

engine_transport_closed()
{
	g_v2DirectMovementActive = false;
}

engine_client_action(action)
{
	if (!g_v2ControlClient || !g_v2Client || !is_user_connected(g_v2Client)
		|| action < 0 || action > 4 || action == g_v2DiagnosticAction)
		return;
	if (g_v2DiagnosticAction == 1) client_cmd(g_v2Client, "-left");
	else if (g_v2DiagnosticAction == 2) client_cmd(g_v2Client, "-right");
	else if (g_v2DiagnosticAction == 3) client_cmd(g_v2Client, "-lookup");
	else if (g_v2DiagnosticAction == 4) client_cmd(g_v2Client, "-lookdown");
	if (action == 1) client_cmd(g_v2Client, "+left");
	else if (action == 2) client_cmd(g_v2Client, "+right");
	else if (action == 3) client_cmd(g_v2Client, "+lookup");
	else if (action == 4) client_cmd(g_v2Client, "+lookdown");
	g_v2DiagnosticAction = action;
}

engine_release_buttons()
{
	g_v2DiagnosticAction = 0;
	if (!g_v2ControlClient || !g_v2Client || !is_user_connected(g_v2Client)) return;
	client_cmd(g_v2Client, "-left");
	client_cmd(g_v2Client, "-right");
	client_cmd(g_v2Client, "-lookup");
	client_cmd(g_v2Client, "-lookdown");
}
