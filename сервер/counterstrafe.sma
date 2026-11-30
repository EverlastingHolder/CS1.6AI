#include <amxmodx>
#include <fakemeta>
#include <hamsandwich>

#define TRAINING_MAP "cs_counterstrafe"
#define SIGNAL_TARGETNAME "counterstrafe_signal"
#define PLANAR_SPEED_THRESHOLD 120.0
#define RETRY_ORIGIN_X -128.0
#define RETRY_ORIGIN_Y 0.0
#define RETRY_ORIGIN_Z 36.0

enum TrialState
{
	TrialIdle,
	TrialWaitingForSignal,
	TrialSignalVisible
}

new g_owner;
new g_signalEntity;
new TrialState:g_trialState;
new Float:g_signalDeadline;
new bool:g_testMode;
new g_testCyclesRemaining;

public plugin_init()
{
	register_plugin("Counter-Strafe Signal", "1.0", "Codex");

	new mapName[32];
	get_mapname(mapName, charsmax(mapName));
	if (!equal(mapName, TRAINING_MAP))
	{
		pause("ad");
		return;
	}

	g_signalEntity = engfunc(EngFunc_FindEntityByString, 0, "targetname", SIGNAL_TARGETNAME);
	if (!g_signalEntity || !pev_valid(g_signalEntity))
	{
		set_fail_state("Map is missing the func_wall_toggle named counterstrafe_signal.");
		return;
	}

	RegisterHam(Ham_Spawn, "player", "on_player_spawn_post", 1);
	RegisterHam(Ham_Killed, "player", "on_player_killed_post", 1);
	RegisterHamPlayer(Ham_Player_PostThink, "on_player_postthink", 1);
	register_clcmd("counterstrafe_retry", "cmd_retry");
	register_srvcmd("counterstrafe_test", "cmd_test");
	register_forward(FM_StartFrame, "on_start_frame");

	set_signal_visible(false, 0);
	log_amx("Counter-strafe signal ready on %s, panel entity %d.", mapName, g_signalEntity);
}

public client_putinserver(id)
{
	if (!g_owner && !is_user_bot(id))
		g_owner = id;
}

public client_disconnected(id)
{
	if (id != g_owner)
		return;

	clear_trial(id);
	g_owner = 0;
}

public on_player_spawn_post(id)
{
	if (!is_user_alive(id) || is_user_bot(id))
		return HAM_IGNORED;

	if (!g_owner)
		g_owner = id;
	if (id != g_owner)
		return HAM_IGNORED;

	clear_trial(id);
	g_trialState = TrialIdle;
	log_amx("trial armed at %.3f s after player spawn, client %d.", get_gametime(), id);
	return HAM_IGNORED;
}

public on_player_killed_post(id, attacker, shouldgib)
{
	if (id == g_owner)
		clear_trial(id);
	return HAM_IGNORED;
}

public on_player_postthink(id)
{
	if (id != g_owner || !is_user_alive(id) || g_testMode || g_trialState != TrialIdle)
		return HAM_IGNORED;

	if (!(pev(id, pev_flags) & FL_ONGROUND))
		return HAM_IGNORED;

	new Float:velocity[3];
	pev(id, pev_velocity, velocity);
	new Float:speed = floatsqroot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
	if (speed < PLANAR_SPEED_THRESHOLD)
		return HAM_IGNORED;

	new Float:delay = random_float(0.65, 1.75);
	g_signalDeadline = get_gametime() + delay;
	g_trialState = TrialWaitingForSignal;
	log_amx("trial started at %.3f s, planar speed %.1f, signal delay %.3f s.",
		get_gametime(), speed, delay);
	return HAM_IGNORED;
}

public on_start_frame()
{
	new Float:now = get_gametime();
	if (g_trialState == TrialWaitingForSignal && now >= g_signalDeadline)
	{
		new Float:speed;
		if (g_owner && is_user_alive(g_owner))
		{
			new Float:velocity[3];
			pev(g_owner, pev_velocity, velocity);
			speed = floatsqroot(velocity[0] * velocity[0] + velocity[1] * velocity[1]);
		}
		set_signal_visible(true, g_owner);
		g_trialState = TrialSignalVisible;
		if (g_testMode)
			g_signalDeadline = now + 0.8;
		log_amx("signal shown at %.3f s, planar speed %.1f, panel visible %d.",
			now, speed, signal_is_visible());
	}

	if (!g_testMode)
		return FMRES_IGNORED;

	if (g_trialState == TrialSignalVisible && now >= g_signalDeadline)
	{
		set_signal_visible(false, g_owner);
		g_trialState = TrialIdle;
		--g_testCyclesRemaining;
		log_amx("test signal hidden at %.3f s, panel visible %d, cycles remaining %d.",
			now, signal_is_visible(), g_testCyclesRemaining);
		if (g_testCyclesRemaining > 0)
		{
			g_signalDeadline = now + random_float(0.65, 1.75);
			g_trialState = TrialWaitingForSignal;
		}
		else
		{
			g_testMode = false;
		}
	}
	return FMRES_IGNORED;
}

public cmd_retry(id)
{
	if (!id || id != g_owner || !is_user_alive(id))
		return PLUGIN_HANDLED;

	clear_trial(id);
	new Float:origin[3] = { RETRY_ORIGIN_X, RETRY_ORIGIN_Y, RETRY_ORIGIN_Z };
	new Float:angles[3] = { 0.0, 0.0, 0.0 };
	new Float:zero[3] = { 0.0, 0.0, 0.0 };
	engfunc(EngFunc_SetOrigin, id, origin);
	set_pev(id, pev_angles, angles);
	set_pev(id, pev_v_angle, angles);
	set_pev(id, pev_fixangle, 1);
	set_pev(id, pev_velocity, zero);
	set_pev(id, pev_avelocity, zero);
	g_trialState = TrialIdle;
	log_amx("trial rearmed at %.3f s by client %d.", get_gametime(), id);
	return PLUGIN_HANDLED;
}

public cmd_test()
{
	if (g_owner && is_user_alive(g_owner))
	{
		server_print("counterstrafe_test requires the owner client to be absent or dead.");
		return PLUGIN_HANDLED;
	}

	clear_trial(0);
	g_testMode = true;
	g_testCyclesRemaining = 2;
	g_signalDeadline = get_gametime() + random_float(0.65, 1.75);
	g_trialState = TrialWaitingForSignal;
	log_amx("signal smoke test armed at %.3f s for two cycles.", get_gametime());
	return PLUGIN_HANDLED;
}

stock clear_trial(activator)
{
	if (g_signalEntity && pev_valid(g_signalEntity))
		set_signal_visible(false, activator);
	g_trialState = TrialIdle;
	g_testMode = false;
	g_testCyclesRemaining = 0;
	g_signalDeadline = 0.0;
}

stock set_signal_visible(bool:visible, activator)
{
	new useType = visible ? USE_ON : USE_OFF;
	ExecuteHam(Ham_Use, g_signalEntity, activator, activator, useType, 0.0);
}

stock signal_is_visible()
{
	return !(pev(g_signalEntity, pev_effects) & EF_NODRAW);
}
