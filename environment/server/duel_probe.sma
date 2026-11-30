#include <amxmodx>
#include <cstrike>
#include <fakemeta>
#include <fun>
#include <hamsandwich>

#define MAX_TRIALS 100
#define DUEL_SECONDS 30.0
#define AK47_CLIP 30
#define AK47_RESERVE 60

enum TrialData
{
	Float:CtOrigin[3],
	Float:CtYaw,
	Float:TOrigin[3],
	Float:TYaw
}

new g_trials[MAX_TRIALS][TrialData];
new g_trialIds[MAX_TRIALS][32];
new g_trialCount;
new g_nextTrial;
new g_ct;
new g_terrorist;
new g_ctUserId;
new g_tUserId;
new g_activeTrial = -1;
new g_startTaskPending;
new g_resultPending;
new Float:g_startedAt;
new Float:g_deadline;
new bool:g_active;
new bool:g_engaged;
new bool:g_ctHit;
new bool:g_tHit;

public plugin_init()
{
	register_plugin("Local Duel Probe", "0.1", "Codex");
	register_srvcmd("duel_probe_add", "command_add_trial");
	register_logevent("on_round_start", 2, "1=Round_Start");
	register_logevent("on_round_end", 2, "1=Round_End");
	RegisterHam(Ham_TakeDamage, "player", "on_take_damage", 0, true);
	register_forward(FM_StartFrame, "on_start_frame");
}

public command_add_trial()
{
	if (g_trialCount >= MAX_TRIALS)
	{
		server_print("DUEL_QUEUE_ERROR reason=full capacity=%d", MAX_TRIALS);
		return PLUGIN_HANDLED;
	}
	if (read_argc() != 10)
	{
		server_print("DUEL_QUEUE_ERROR reason=usage command=duel_probe_add_args_9");
		return PLUGIN_HANDLED;
	}

	new argument[48];
	new index = g_trialCount;
	read_argv(1, argument, charsmax(argument));
	copy(g_trialIds[index], charsmax(g_trialIds[]), argument);
	read_argv(2, argument, charsmax(argument));
	g_trials[index][CtOrigin][0] = str_to_float(argument);
	read_argv(3, argument, charsmax(argument));
	g_trials[index][CtOrigin][1] = str_to_float(argument);
	read_argv(4, argument, charsmax(argument));
	g_trials[index][CtOrigin][2] = str_to_float(argument);
	read_argv(5, argument, charsmax(argument));
	g_trials[index][CtYaw] = str_to_float(argument);
	read_argv(6, argument, charsmax(argument));
	g_trials[index][TOrigin][0] = str_to_float(argument);
	read_argv(7, argument, charsmax(argument));
	g_trials[index][TOrigin][1] = str_to_float(argument);
	read_argv(8, argument, charsmax(argument));
	g_trials[index][TOrigin][2] = str_to_float(argument);
	read_argv(9, argument, charsmax(argument));
	g_trials[index][TYaw] = str_to_float(argument);
	++g_trialCount;

	server_print("DUEL_QUEUED id=%s position=%d", g_trialIds[index], index + 1);
	if (!g_active && !g_startTaskPending)
	{
		server_cmd("sv_restart 1");
		server_exec();
	}
	return PLUGIN_HANDLED;
}

public on_round_start()
{
	if (g_active || g_startTaskPending || g_trialCount == 0)
	{
		return;
	}
	g_startTaskPending = 1;
	set_task(0.1, "begin_trial");
}

public begin_trial()
{
	g_startTaskPending = 0;
	if (g_active || g_trialCount == 0)
	{
		return;
	}
	new ctPlayer;
	new tPlayer;
	if (!find_duel_players(ctPlayer, tPlayer) || !is_user_alive(ctPlayer) || !is_user_alive(tPlayer))
	{
		server_print("DUEL_SKIP id=%s reason=expected_one_live_bot_per_team", g_trialIds[g_nextTrial]);
		set_task(2.0, "restart_for_next_trial");
		return;
	}

	g_ct = ctPlayer;
	g_terrorist = tPlayer;
	g_ctUserId = get_user_userid(g_ct);
	g_tUserId = get_user_userid(g_terrorist);
	g_activeTrial = g_nextTrial;
	g_startedAt = get_gametime();
	g_deadline = g_startedAt + DUEL_SECONDS;
	g_engaged = false;
	g_ctHit = false;
	g_tHit = false;
	g_active = true;
	prepare_player(g_ct, g_trials[g_activeTrial][CtOrigin], g_trials[g_activeTrial][CtYaw]);
	prepare_player(g_terrorist, g_trials[g_activeTrial][TOrigin], g_trials[g_activeTrial][TYaw]);

	new Float:ctActual[3];
	new Float:tActual[3];
	pev(g_ct, pev_origin, ctActual);
	pev(g_terrorist, pev_origin, tActual);
	new ctClip;
	new ctAmmo;
	new tClip;
	new tAmmo;
	new ctWeapon = cs_get_user_weapon(g_ct, ctClip, ctAmmo);
	new tWeapon = cs_get_user_weapon(g_terrorist, tClip, tAmmo);
	new Float:ctAngles[3];
	new Float:tAngles[3];
	pev(g_ct, pev_v_angle, ctAngles);
	pev(g_terrorist, pev_v_angle, tAngles);
	server_print("DUEL_START id=%s ct=%d ct_origin=%.1f,%.1f,%.1f ct_angles=%.1f,%.1f,%.1f ct_hp=%d ct_armor=%d ct_weapon=%d ct_clip=%d ct_ammo=%d t=%d t_origin=%.1f,%.1f,%.1f t_angles=%.1f,%.1f,%.1f t_hp=%d t_armor=%d t_weapon=%d t_clip=%d t_ammo=%d",
		g_trialIds[g_activeTrial], g_ct, ctActual[0], ctActual[1], ctActual[2], ctAngles[0], ctAngles[1], ctAngles[2],
		get_user_health(g_ct), get_user_armor(g_ct), ctWeapon, ctClip, cs_get_user_bpammo(g_ct, CSW_AK47),
		g_terrorist, tActual[0], tActual[1], tActual[2], tAngles[0], tAngles[1], tAngles[2],
		get_user_health(g_terrorist), get_user_armor(g_terrorist), tWeapon, tClip,
		cs_get_user_bpammo(g_terrorist, CSW_AK47));
}

bool:find_duel_players(&ctPlayer, &tPlayer)
{
	for (new player = 1; player <= get_maxplayers(); ++player)
	{
		if (!is_user_connected(player))
		{
			continue;
		}
		switch (cs_get_user_team(player))
		{
			case CS_TEAM_CT:
			{
				if (ctPlayer || !is_user_bot(player))
				{
					return false;
				}
				ctPlayer = player;
			}
			case CS_TEAM_T:
			{
				if (tPlayer || !is_user_bot(player))
				{
					return false;
				}
				tPlayer = player;
			}
		}
	}
	return ctPlayer != 0 && tPlayer != 0;
}

prepare_player(player, const Float:origin[3], Float:yaw)
{
	strip_user_weapons(player);
	new weapon = give_item(player, "weapon_ak47");
	if (weapon > 0)
	{
		cs_set_weapon_ammo(weapon, AK47_CLIP);
	}
	cs_set_user_bpammo(player, CSW_AK47, AK47_RESERVE);
	engclient_cmd(player, "weapon_ak47");
	set_user_health(player, 100);
	set_user_armor(player, 0);

	new Float:angles[3];
	angles[1] = yaw;
	engfunc(EngFunc_SetOrigin, player, origin);
	set_pev(player, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_angles, angles);
	set_pev(player, pev_v_angle, angles);
	set_pev(player, pev_fixangle, 1);
}

public on_take_damage(victim, inflictor, attacker, Float:damage, damageBits)
{
	if (!g_active || damage <= 0.0 || !is_user_connected(attacker))
	{
		return HAM_IGNORED;
	}
	if ((victim == g_ct && attacker == g_terrorist) || (victim == g_terrorist && attacker == g_ct))
	{
		if (!g_engaged)
		{
			g_engaged = true;
			server_print("DUEL_ENGAGE id=%s elapsed=%.3f", g_trialIds[g_activeTrial],
				get_gametime() - g_startedAt);
		}
		if (attacker == g_ct && !g_ctHit)
		{
			g_ctHit = true;
			server_print("DUEL_HIT id=%s side=ct elapsed=%.3f", g_trialIds[g_activeTrial],
				get_gametime() - g_startedAt);
		}
		else if (attacker == g_terrorist && !g_tHit)
		{
			g_tHit = true;
			server_print("DUEL_HIT id=%s side=t elapsed=%.3f", g_trialIds[g_activeTrial],
				get_gametime() - g_startedAt);
		}
	}
	return HAM_IGNORED;
}

public on_start_frame()
{
	if (!g_active || g_resultPending)
	{
		return FMRES_IGNORED;
	}
	new ctPlayer;
	new tPlayer;
	if (!find_duel_players(ctPlayer, tPlayer) || ctPlayer != g_ct || tPlayer != g_terrorist ||
		get_user_userid(g_ct) != g_ctUserId || get_user_userid(g_terrorist) != g_tUserId)
	{
		finish_trial("invalid");
		return FMRES_IGNORED;
	}

	new ctAlive = is_user_alive(g_ct);
	new tAlive = is_user_alive(g_terrorist);
	if (!ctAlive && !tAlive)
	{
		finish_trial("draw");
	}
	else if (!tAlive)
	{
		finish_trial("win");
	}
	else if (!ctAlive)
	{
		finish_trial("loss");
	}
	else if (get_gametime() >= g_deadline)
	{
		finish_trial("timeout");
	}
	return FMRES_IGNORED;
}

public on_round_end()
{
	finish_trial("invalid");
}

finish_trial(const outcome[])
{
	if (!g_active || g_resultPending)
	{
		return;
	}
	g_resultPending = 1;
	new Float:elapsed = get_gametime() - g_startedAt;
	server_print("DUEL_RESULT id=%s outcome=%s elapsed=%.3f", g_trialIds[g_activeTrial],
		outcome, elapsed);
	if (!equal(outcome, "invalid"))
	{
		g_nextTrial = (g_activeTrial + 1) % g_trialCount;
	}
	g_active = false;
	set_task(2.0, "restart_for_next_trial");
}

public restart_for_next_trial()
{
	g_resultPending = 0;
	g_activeTrial = -1;
	if (g_trialCount > 0)
	{
		server_cmd("sv_restart 1");
		server_exec();
	}
}
