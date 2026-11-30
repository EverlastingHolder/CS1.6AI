#include <amxmodx>
#include <cstrike>
#include <fakemeta>
#include <fun>
#include <hamsandwich>
#include <sockets>
#include <xs>

#define BRIDGE_PORT 27016
#define MAX_SCENARIOS 100
#define MAX_SAVED_TARGETS 512
#define SAVED_TARGETS_FILE "duel_saved_targets_aim_ak-colt.txt"
#define SAVED_TARGET_CENTER_X 768.0
#define SAVED_TARGET_CENTER_Y -768.0
#define SAVED_TARGET_CENTER_Z 37.0
#define SAVED_TARGET_EYE_HEIGHT 28.0
#define SAVED_TARGET_MIN_DISTANCE 64.0
#define SAVED_TARGET_MAX_DISTANCE 1500.0
#define SAVED_TARGET_DUPLICATE_DISTANCE 16.0
#define STEP_MSEC 100
#define PITCH_STEP 5.0
#define PITCH_LIMIT 89.0
#define AK47_CLIP 30
#define AK47_RESERVE 60
#define DUEL_SECONDS 30.0
#define WEAPON_PREP_MSEC 1100
// A 90-degree horizontal field of view at the reference 4:3 aspect ratio.
#define VIEW_VERTICAL_SLOPE 0.75
// ReGameDLL's JoinState values for the normal fake-client join sequence.
#define JOINED 0
#define PICKINGTEAM 4

enum Scenario
{
	ScenarioId[32],
	Float:CtOrigin[3],
	Float:CtYaw,
	Float:CtPitch,
	Float:TOrigin[3],
	Float:TYaw
}

enum Outcome { Ongoing, Win, Loss, Draw, Timeout }
new const OUTCOME_NAMES[Outcome][] = { "ongoing", "win", "loss", "draw", "timeout" };

new g_scenarios[MAX_SCENARIOS][Scenario];
new g_scenarioCount;
new g_scenario = -1;
new g_agent;
new g_opponent;
new g_weapon;
new g_round;
new g_step;
new g_request;
new g_resetScenario = -1;
new bool:g_restartPending;
new bool:g_roundStarted;
new Float:g_restartAt;
new Float:g_resetDeadline;
new g_remainingMsec;
new Float:g_startedAt;
new Outcome:g_outcome;
new g_observation[256];
new g_damageDealt;
new g_damageHealthBefore;
new bool:g_damageCapture;
new bool:g_agentKilledAllen;
new g_shotsFired;
new g_shotsHit;
new g_headHits;
new g_headAimedShots;
new g_excessSprayMisses;
new g_longestBurst;
new g_fireBurstShots;
new g_fireBurstMisses;
new g_previousShotClip = -1;
new g_primaryClipBefore;
new bool:g_primaryCapture;
new bool:g_primaryHit;
new bool:g_primaryHeadHit;
new bool:g_primaryAimHead;
new bool:g_primaryAimContact;
new g_primaryAimHitgroup;
new Float:g_primaryDamage;
new g_trace;
new g_traceSight;
new g_traceWeaponReady;
new g_visionInputCommands;
new g_visionForwardCommands;
new g_visionBackCommands;
new g_visionLeftCommands;
new g_visionRightCommands;
new bool:g_visionInputAxesInitialized;
new g_visionPreviousForward;
new g_visionPreviousStrafe;
new bool:g_agentSeesAllen;
new bool:g_allenSeesAgent;
new Float:g_allenTraceOrigin[3];
new g_allenTraceClip;
new g_allenBlockedAttacks;
new Float:g_view[3];
new Float:g_forwardMove;
new Float:g_sideMove;
new g_buttons;

new g_socket = -1;
new g_bridgePort = BRIDGE_PORT;
new bool:g_mapSpawns;
new bool:g_agentCeasefire;
new bool:g_aimOnly;
new bool:g_aimShooting;
new bool:g_aimMovement;
new bool:g_readyWeapons;
new bool:g_visionAgent;
new bool:g_visionInputEnabled;
new bool:g_visionMovingDrill;
new Float:g_duelSeconds = DUEL_SECONDS;
new bool:g_weaponPrepActive;
new g_weaponPrepRemainingMsec;
new Float:g_weaponPrepAgentOrigin[3];
new Float:g_weaponPrepOpponentOrigin[3];
new Float:g_weaponPrepAgentAngles[3];
new Float:g_weaponPrepOpponentAngles[3];
new bool:g_humanOpponent;
new g_visionAgentCount;
new g_opponentName[32] = "Allen";
new bool:g_aimOpponentFire;
new bool:g_opponentCeasefire;
new bool:g_movingTarget;
new bool:g_recordTargets;
new bool:g_savedTargetMode;
new g_savedTargetsFile[64];
new bool:g_savedTargetSelected;
new g_savedTargetCount;
new Float:g_savedTargetRows[MAX_SAVED_TARGETS][3];
new Float:g_savedTargetOrigin[3];
new g_activeTargetSource[16];
new bool:g_aimOpponentAnchored;
new g_humanOpponentCount;
new g_pendingDuelError[32];
new Float:g_aimAgentOrigin[3];
new Float:g_aimOpponentOrigin[3];
new Float:g_aimOpponentAngles[3];
new Float:g_retryAt;
new bool:g_connecting;
new g_line[128];
new g_lineLength;
new g_output[512];
new g_sent;

public plugin_init()
{
	register_plugin("Local Duel Bridge", "0.2", "Codex");
	new bridgePortText[8];
	get_localinfo("duel_bridge_port", bridgePortText, charsmax(bridgePortText));
	if (bridgePortText[0])
	{
		if (is_str_num(bridgePortText) && str_to_num(bridgePortText) >= 1
			&& str_to_num(bridgePortText) <= 65535)
			g_bridgePort = str_to_num(bridgePortText);
		else
			log_amx("Invalid duel_bridge_port localinfo '%s'; using default port %d.", bridgePortText, BRIDGE_PORT);
	}
	new mapSpawns[2], agentCeasefire[2], aimOnly[2], opponentCeasefire[2];
	new recordTargets[2], savedTargetMode[2], movingTarget[2], aimShooting[2], aimMovement[2];
	new aimOpponentFire[2], humanOpponent[2], readyWeapons[16], mapName[32];
	new visionRoundSeconds[8];
	copy(g_savedTargetsFile, charsmax(g_savedTargetsFile), SAVED_TARGETS_FILE);
	get_localinfo("duel_bridge_map_spawns", mapSpawns, charsmax(mapSpawns));
	get_localinfo("duel_bridge_agent_ceasefire", agentCeasefire, charsmax(agentCeasefire));
	get_localinfo("duel_bridge_aim_only", aimOnly, charsmax(aimOnly));
	get_localinfo("duel_bridge_opponent_ceasefire", opponentCeasefire, charsmax(opponentCeasefire));
	get_localinfo("duel_moving_target", movingTarget, charsmax(movingTarget));
	get_localinfo("duel_bridge_aim_shooting", aimShooting, charsmax(aimShooting));
	get_localinfo("duel_bridge_aim_movement", aimMovement, charsmax(aimMovement));
	get_localinfo("duel_bridge_aim_opponent_fire", aimOpponentFire, charsmax(aimOpponentFire));
	get_localinfo("duel_bridge_human_opponent", humanOpponent, charsmax(humanOpponent));
	get_localinfo("duel_bridge_ready_weapons", readyWeapons, charsmax(readyWeapons));
	get_localinfo("duel_record_targets", recordTargets, charsmax(recordTargets));
	get_localinfo("duel_saved_targets", savedTargetMode, charsmax(savedTargetMode));
	g_recordTargets = bool:equal(recordTargets, "1");
	g_savedTargetMode = bool:equal(savedTargetMode, "1");
	if (g_savedTargetMode)
	{
		new savedTargetsFilename[64];
		get_localinfo("duel_saved_targets_file", savedTargetsFilename, charsmax(savedTargetsFilename));
		if (savedTargetsFilename[0])
		{
			if (is_saved_target_filename(savedTargetsFilename))
				copy(g_savedTargetsFile, charsmax(g_savedTargetsFile), savedTargetsFilename);
			else
				server_print("BRIDGE_TARGET_FILE_ERROR invalid_filename='%s'; using canonical pool", savedTargetsFilename);
		}
	}
	get_mapname(mapName, charsmax(mapName));
	if (g_recordTargets || g_savedTargetMode)
	{
		if (!equal(mapName, "aim_ak-colt"))
		{
			server_print("BRIDGE_TARGET_MODE_ERROR map=%s required=aim_ak-colt", mapName);
			return;
		}
		if (g_recordTargets)
		{
			g_trace = create_tr2();
			register_clcmd("duel_save_position", "save_target_position");
			server_print("BRIDGE_TARGET_RECORDER enabled=1 command=duel_save_position");
			return;
		}
	}
	g_mapSpawns = bool:equal(mapSpawns, "1") && !g_savedTargetMode;
	g_agentCeasefire = bool:equal(agentCeasefire, "1");
	g_aimOnly = bool:equal(aimOnly, "1") || g_savedTargetMode;
	g_movingTarget = g_aimOnly && bool:equal(movingTarget, "1");
	g_aimShooting = bool:equal(aimShooting, "1");
	g_aimMovement = bool:equal(aimMovement, "1");
	g_humanOpponent = bool:equal(humanOpponent, "1");
	new opponentProfile[32];
	get_localinfo("duel_bridge_opponent_profile", opponentProfile, charsmax(opponentProfile));
	if (equal(opponentProfile, "Gunner"))
		copy(g_opponentName, charsmax(g_opponentName), opponentProfile);
	g_visionAgent = bool:equal(readyWeapons, "vision") || bool:equal(readyWeapons, "vision_", 7);
	if (bool:equal(readyWeapons, "vision_", 7))
	{
		if (strlen(readyWeapons) < 11 || (readyWeapons[7] != '0' && readyWeapons[7] != '1')
			|| (readyWeapons[8] != '0' && readyWeapons[8] != '1')
			|| (readyWeapons[9] != '0' && readyWeapons[9] != '1'))
		{
			server_print("BRIDGE_VISION_CONFIG_ERROR expected=vision_<agent_ceasefire><opponent_ceasefire><moving_drill><seconds>");
			return;
		}
		g_agentCeasefire = bool:(readyWeapons[7] == '1');
		g_opponentCeasefire = bool:(readyWeapons[8] == '1');
		g_visionMovingDrill = bool:(readyWeapons[9] == '1');
		new roundSecondsLength = strlen(readyWeapons) - 10;
		for (new i = 0; i < roundSecondsLength && i < charsmax(visionRoundSeconds); i++)
			visionRoundSeconds[i] = readyWeapons[10 + i];
		if (!is_str_num(visionRoundSeconds))
		{
			server_print("BRIDGE_VISION_CONFIG_ERROR invalid_round_seconds");
			return;
		}
		new roundSeconds = str_to_num(visionRoundSeconds);
		if (roundSeconds < 1 || roundSeconds > floatround(DUEL_SECONDS))
		{
			server_print("BRIDGE_VISION_ROUND_ERROR expected=1..%d_seconds", floatround(DUEL_SECONDS));
			return;
		}
		g_duelSeconds = float(roundSeconds);
	}
	new bool:customRound = bool:equal(readyWeapons, "round_", 6);
	if (customRound)
	{
		new roundSeconds = str_to_num(readyWeapons[7]);
		if ((readyWeapons[6] != '0' && readyWeapons[6] != '1') || !is_str_num(readyWeapons[7])
			|| roundSeconds < 1 || roundSeconds > floatround(DUEL_SECONDS))
		{
			server_print("BRIDGE_DUEL_LIMIT_ERROR expected=1..%d_seconds", floatround(DUEL_SECONDS));
			return;
		}
		g_duelSeconds = float(roundSeconds);
		server_print("BRIDGE_DUEL_LIMIT seconds=%d", roundSeconds);
	}
	g_readyWeapons = g_visionAgent || bool:equal(readyWeapons, "1") || (customRound && readyWeapons[6] == '1');
	g_visionInputEnabled = false;
	if (!g_visionAgent)
		g_opponentCeasefire = bool:equal(opponentCeasefire, "1");
	g_aimOpponentFire = g_aimShooting && g_movingTarget && bool:equal(aimOpponentFire, "1");
	if (g_aimShooting && !g_aimOnly)
	{
		server_print("BRIDGE_AIM_SHOOTING_ERROR requires=aim_only");
		return;
	}
	if (g_aimMovement && (!g_aimOnly || !g_aimShooting))
	{
		server_print("BRIDGE_AIM_MOVEMENT_ERROR requires=aim_only,aim_shooting");
		return;
	}
	if (g_readyWeapons && (!g_aimMovement || !g_aimShooting))
	{
		server_print("BRIDGE_READY_WEAPONS_ERROR requires=aim_movement,aim_shooting");
		return;
	}
	if (g_visionAgent && (!g_aimMovement || !g_aimShooting || !g_readyWeapons || g_humanOpponent || g_recordTargets
		|| (g_visionMovingDrill && !g_movingTarget)))
	{
		server_print("BRIDGE_VISION_AGENT_ERROR requires=aim_movement,aim_shooting,ready_weapons and forbids=human_opponent,record_targets; moving_drill_requires=moving_target");
		return;
	}
	if (bool:equal(aimOpponentFire, "1") && !g_aimOpponentFire)
	{
		server_print("BRIDGE_AIM_OPPONENT_FIRE_ERROR requires=aim_shooting,moving_target");
		return;
	}
	if (g_humanOpponent && (!g_aimMovement || !g_movingTarget || !g_aimOpponentFire))
	{
		server_print("BRIDGE_HUMAN_OPPONENT_ERROR requires=aim_movement,moving_target,opponent_fire");
		return;
	}
	register_srvcmd("duel_probe_add", "add_scenario");
	g_traceSight = register_cvar("duel_bridge_trace_sight", "0");
	g_traceWeaponReady = register_cvar("duel_bridge_trace_weapon_ready", "0");
	register_logevent("on_restart_scheduled", 2, "1=Restart_Round_(1_second)");
	register_logevent("on_round_start", 2, "1=Round_Start");
	register_forward(FM_StartFrame, "on_frame");
	if (g_readyWeapons || g_humanOpponent || g_visionAgent || equal(opponentCeasefire, "1") || (g_aimOnly && !g_aimOpponentFire))
	{
		register_forward(FM_CmdStart, "on_cmd_start");
		if (equal(opponentCeasefire, "1"))
			server_print("BRIDGE_OPPONENT_CEASEFIRE enabled=1");
	}
	if (g_aimOnly)
	{
		RegisterHamPlayer(Ham_Player_PostThink, "on_aim_only_postthink", 1);
		server_print("BRIDGE_AIM_ONLY enabled=1 moving_target=%d shooting=%d opponent_fire=%d",
			g_movingTarget, g_aimShooting, g_aimOpponentFire);
		if (g_aimMovement)
			server_print("BRIDGE_AIM_MOVEMENT enabled=1");
		if (g_humanOpponent)
			server_print("BRIDGE_HUMAN_OPPONENT enabled=1");
		if (g_visionAgent)
			server_print("BRIDGE_VISION_AGENT enabled=1 player=real_ct controls=client wait_only=1 agent_ceasefire=%d round_seconds=%.0f moving_drill=%d",
				g_agentCeasefire, g_duelSeconds, g_visionMovingDrill);
		if (g_visionMovingDrill)
			server_print("BRIDGE_VISION_MOVING_DRILL enabled=1 opponent=Gunner side_period=0.80");
	}
	RegisterHamPlayer(Ham_TakeDamage, "on_damage_pre", 0);
	RegisterHamPlayer(Ham_TakeDamage, "on_damage_post", 1);
	RegisterHamPlayer(Ham_Killed, "on_player_killed", 1);
	if (g_aimShooting)
		RegisterHamPlayer(Ham_Player_PostThink, "trace_weapon_readiness", 0);
	RegisterHam(Ham_Weapon_PrimaryAttack, "weapon_ak47", "on_ak_primary_pre", 0);
	RegisterHam(Ham_Weapon_PrimaryAttack, "weapon_ak47", "on_ak_primary_post", 1);
	RegisterHamPlayer(Ham_TraceAttack, "on_trace_attack", 0);
	g_trace = create_tr2();
}

public on_cmd_start(player, command, seed)
{
	if (g_visionAgent && is_user_connected(player) && !is_user_bot(player)
		&& cs_get_user_team(player) == CS_TEAM_CT)
	{
		if (player != g_agent || !g_visionInputEnabled || g_weaponPrepActive)
		{
			set_uc(command, UC_Buttons, 0);
			set_uc(command, UC_ForwardMove, 0.0);
			set_uc(command, UC_SideMove, 0.0);
			set_uc(command, UC_UpMove, 0.0);
			set_uc(command, UC_WeaponSelect, 0);
			set_uc(command, UC_Impulse, 0);
			set_uc(command, UC_ViewAngles, g_weaponPrepAgentAngles);
		}
		else if (g_scenario == -1 || g_outcome != Ongoing)
		{
			set_uc(command, UC_Buttons, 0);
			set_uc(command, UC_ForwardMove, 0.0);
			set_uc(command, UC_SideMove, 0.0);
			set_uc(command, UC_UpMove, 0.0);
			set_uc(command, UC_WeaponSelect, 0);
			set_uc(command, UC_Impulse, 0);
		}
		else
		{
			new buttons = get_uc(command, UC_Buttons);
			if (g_agentCeasefire && (buttons & (IN_ATTACK | IN_ATTACK2)))
			{
				buttons &= ~(IN_ATTACK | IN_ATTACK2);
				set_uc(command, UC_Buttons, buttons);
			}
			if ((buttons & (IN_ATTACK | IN_ATTACK2)) && get_user_weapon(player) != CSW_AK47)
				set_uc(command, UC_Buttons, buttons & ~(IN_ATTACK | IN_ATTACK2));
			if (get_pcvar_num(g_traceSight))
			{
				new Float:forwardMove, Float:sideMove;
				get_uc(command, UC_ForwardMove, forwardMove);
				get_uc(command, UC_SideMove, sideMove);
				++g_visionInputCommands;
				if (forwardMove > 0.0)
					++g_visionForwardCommands;
				else if (forwardMove < 0.0)
					++g_visionBackCommands;
				if (sideMove < 0.0)
					++g_visionLeftCommands;
				else if (sideMove > 0.0)
					++g_visionRightCommands;
				new forwardAxis = forwardMove > 0.0 ? 1 : (forwardMove < 0.0 ? -1 : 0);
				new strafeAxis = sideMove > 0.0 ? 1 : (sideMove < 0.0 ? -1 : 0);
				if (!g_visionInputAxesInitialized || forwardAxis != g_visionPreviousForward
					|| strafeAxis != g_visionPreviousStrafe)
				{
					server_print("BRIDGE_VISION_INPUT_EDGE round=%d time=%.3f forward=%d strafe=%d",
						g_round, get_gametime() - g_startedAt, forwardAxis, strafeAxis);
					g_visionInputAxesInitialized = true;
					g_visionPreviousForward = forwardAxis;
					g_visionPreviousStrafe = strafeAxis;
				}
			}
		}
		return FMRES_IGNORED;
	}
	if (g_weaponPrepActive && player == g_opponent)
	{
		set_uc(command, UC_Buttons, 0);
		set_uc(command, UC_ForwardMove, 0.0);
		set_uc(command, UC_SideMove, 0.0);
		set_uc(command, UC_UpMove, 0.0);
		set_uc(command, UC_WeaponSelect, 0);
		set_uc(command, UC_Impulse, 0);
		set_uc(command, UC_ViewAngles, g_weaponPrepOpponentAngles);
		return FMRES_IGNORED;
	}
	if (g_humanOpponent && player == g_opponent && g_scenario != -1
		&& g_outcome == Ongoing && valid_roster())
		log_human_input(command);

	if (g_opponent && player == g_opponent)
	{
		new buttons = get_uc(command, UC_Buttons);
		new blockedButtons = (g_aimOpponentFire && !g_opponentCeasefire) ? 0 : IN_ATTACK | IN_ATTACK2;
		if (g_aimOnly && g_aimOpponentAnchored)
			blockedButtons |= IN_FORWARD | IN_BACK | IN_MOVELEFT | IN_MOVERIGHT | IN_JUMP | IN_DUCK;
		if (buttons & blockedButtons)
		{
			set_uc(command, UC_Buttons, buttons & ~blockedButtons);
			if ((!g_aimOpponentFire || g_opponentCeasefire) && (buttons & (IN_ATTACK | IN_ATTACK2)))
				++g_allenBlockedAttacks;
		}
		if (g_visionMovingDrill && g_scenario != -1 && g_outcome == Ongoing)
		{
			new Float:elapsed = get_gametime() - g_startedAt;
			new sideDirection = floatround(elapsed / 0.80, floatround_floor) % 2;
			set_uc(command, UC_SideMove, sideDirection ? -250.0 : 250.0);
		}
		if (g_aimOnly && g_aimOpponentAnchored)
		{
			set_uc(command, UC_ForwardMove, 0.0);
			set_uc(command, UC_SideMove, 0.0);
			set_uc(command, UC_UpMove, 0.0);
			set_uc(command, UC_ViewAngles, g_aimOpponentAngles);
		}
	}
	return FMRES_IGNORED;
}

log_human_input(command)
{
	new buttons = get_uc(command, UC_Buttons);
	new msec = get_uc(command, UC_Msec);
	new impulse = get_uc(command, UC_Impulse);
	new weaponSelect = get_uc(command, UC_WeaponSelect);
	new clip, reserve, weapon = get_user_weapon(g_opponent, clip, reserve);
	new Float:forwardMove, Float:sideMove, Float:upMove;
	new Float:viewAngles[3], Float:origin[3], Float:velocity[3];
	get_uc(command, UC_ForwardMove, forwardMove);
	get_uc(command, UC_SideMove, sideMove);
	get_uc(command, UC_UpMove, upMove);
	get_uc(command, UC_ViewAngles, viewAngles);
	pev(g_opponent, pev_origin, origin);
	pev(g_opponent, pev_velocity, velocity);
	server_print("BRIDGE_HUMAN_INPUT round=%d scenario=%s time=%.3f msec=%d forward=%.1f side=%.1f up=%.1f yaw=%.2f pitch=%.2f buttons=%d impulse=%d origin=%.2f,%.2f,%.2f velocity=%.2f,%.2f,%.2f select=%d weapon=%d clip=%d reserve=%d",
		g_round, g_scenarios[g_scenario][ScenarioId], get_gametime() - g_startedAt, msec,
		forwardMove, sideMove, upMove, viewAngles[1], viewAngles[0], buttons, impulse,
		origin[0], origin[1], origin[2], velocity[0], velocity[1], velocity[2], weaponSelect, weapon, clip, reserve);
}

public plugin_end()
{
	close_bridge();
	if (g_trace)
		free_tr2(g_trace);
}

public add_scenario()
{
	new argc = read_argc();
	if ((argc != 10 && argc != 11) || g_scenarioCount == MAX_SCENARIOS)
	{
		log_amx("Cannot load duel scenario. Expected nine or ten arguments and space in the scenario table.");
		return PLUGIN_HANDLED;
	}

	new index = g_scenarioCount++;
	read_argv(1, g_scenarios[index][ScenarioId], charsmax(g_scenarios[][ScenarioId]));
	new argument[32];
	for (new axis = 0; axis < 3; ++axis)
	{
		read_argv(axis + 2, argument, charsmax(argument));
		g_scenarios[index][CtOrigin][axis] = str_to_float(argument);
		read_argv(axis + 6, argument, charsmax(argument));
		g_scenarios[index][TOrigin][axis] = str_to_float(argument);
	}
	read_argv(5, argument, charsmax(argument));
	g_scenarios[index][CtYaw] = str_to_float(argument);
	g_scenarios[index][CtPitch] = 0.0;
	if (argc == 11)
	{
		read_argv(10, argument, charsmax(argument));
		g_scenarios[index][CtPitch] = str_to_float(argument);
	}
	read_argv(9, argument, charsmax(argument));
	g_scenarios[index][TYaw] = str_to_float(argument);
	return PLUGIN_HANDLED;
}

public save_target_position(id, level, cid)
{
	if (!g_recordTargets || !is_user_connected(id) || is_user_bot(id) || !is_user_alive(id))
		return PLUGIN_HANDLED;

	new flags = pev(id, pev_flags);
	if (!(flags & FL_ONGROUND) || (flags & FL_DUCKING))
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: stand on the ground first.");
		return PLUGIN_HANDLED;
	}

	new Float:origin[3];
	pev(id, pev_origin, origin);
	if (!valid_saved_target(origin))
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: outside range or blocked from the center.");
		return PLUGIN_HANDLED;
	}
	new Float:storedOrigin[3];
	storedOrigin[0] = float(floatround(origin[0]));
	storedOrigin[1] = float(floatround(origin[1]));
	storedOrigin[2] = float(floatround(origin[2]));
	if (!valid_saved_target(storedOrigin))
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: rounded position is invalid.");
		return PLUGIN_HANDLED;
	}

	load_saved_targets();
	for (new i = 0; i < g_savedTargetCount; ++i)
	{
		if (get_distance_f(storedOrigin, g_savedTargetRows[i]) < SAVED_TARGET_DUPLICATE_DISTANCE)
		{
			client_print(id, print_chat, "[AimTargets] Position not saved: a nearby target already exists.");
			return PLUGIN_HANDLED;
		}
	}
	if (g_savedTargetCount >= MAX_SAVED_TARGETS)
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: target file is full.");
		return PLUGIN_HANDLED;
	}

	new file = fopen(SAVED_TARGETS_FILE, "at");
	if (!file)
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: could not open the target file.");
		return PLUGIN_HANDLED;
	}
	new row[64];
	formatex(row, charsmax(row), "%d %d %d^n", floatround(storedOrigin[0]),
		floatround(storedOrigin[1]), floatround(storedOrigin[2]));
	new writeResult = fputs(file, row);
	fclose(file);
	if (writeResult != 0)
	{
		client_print(id, print_chat, "[AimTargets] Position not saved: could not write the target file.");
		return PLUGIN_HANDLED;
	}
	client_print(id, print_chat, "[AimTargets] Position saved: %.1f %.1f %.1f.",
		storedOrigin[0], storedOrigin[1], storedOrigin[2]);
	return PLUGIN_HANDLED;
}

load_saved_targets()
{
	g_savedTargetCount = 0;
	new file = fopen(g_savedTargetMode ? g_savedTargetsFile : SAVED_TARGETS_FILE, "rt");
	if (!file)
		return 0;

	new line[128], xText[16], yText[16], zText[16], extra[2];
	while (!feof(file) && g_savedTargetCount < MAX_SAVED_TARGETS)
	{
		if (!fgets(file, line, charsmax(line)))
			break;
		new fields = parse(line, xText, charsmax(xText), yText, charsmax(yText),
			zText, charsmax(zText), extra, charsmax(extra));
		new Float:origin[3];
		if (fields != 3 || !parse_target_number(xText, origin[0])
			|| !parse_target_number(yText, origin[1]) || !parse_target_number(zText, origin[2]))
			continue;
		if (!valid_saved_target(origin))
			continue;

		new bool:duplicate;
		for (new i = 0; i < g_savedTargetCount; ++i)
		{
			if (get_distance_f(origin, g_savedTargetRows[i]) < SAVED_TARGET_DUPLICATE_DISTANCE)
			{
				duplicate = true;
				break;
			}
		}
		if (!duplicate)
		{
			g_savedTargetRows[g_savedTargetCount][0] = origin[0];
			g_savedTargetRows[g_savedTargetCount][1] = origin[1];
			g_savedTargetRows[g_savedTargetCount][2] = origin[2];
			++g_savedTargetCount;
		}
	}
	fclose(file);
	return g_savedTargetCount;
}

bool:is_saved_target_filename(const filename[])
{
	new length = strlen(filename);
	if (length < 24 || length >= 64 || !equal(filename, "duel_saved_targets_", 19)
		|| !equal(filename[length - 4], ".txt"))
		return false;
	for (new i = 19; i < length - 4; ++i)
	{
		if (filename[i] < '0' || filename[i] > '9')
			return false;
	}
	return true;
}

bool:parse_target_number(const text[], &Float:value)
{
	new length = strlen(text);
	if (!length || length > 10)
		return false;
	new index, bool:negative;
	if (text[index] == '-')
	{
		negative = true;
		++index;
	}
	if (index == length)
		return false;

	new whole, fraction, fractionDigits, bool:decimal;
	for (; index < length; ++index)
	{
		new character = text[index];
		if (character == '.' && !decimal)
		{
			decimal = true;
			continue;
		}
		if (character < '0' || character > '9')
			return false;
		if (decimal)
		{
			if (++fractionDigits > 3)
				return false;
			fraction = fraction * 10 + character - '0';
		}
		else
		{
			if (whole > 9999)
				return false;
			whole = whole * 10 + character - '0';
		}
	}
	if (fractionDigits > 0)
	{
		if (fractionDigits == 1)
			fraction *= 100;
		else if (fractionDigits == 2)
			fraction *= 10;
	}
	new Float:parsed = float(whole) + float(fraction) / 1000.0;
	value = negative ? -parsed : parsed;
	return true;
}

bool:valid_saved_target(const Float:origin[3])
{
	if (origin[0] < -4096.0 || origin[0] > 4096.0
		|| origin[1] < -4096.0 || origin[1] > 4096.0
		|| origin[2] < -128.0 || origin[2] > 512.0)
		return false;

	new Float:center[3];
	center[0] = SAVED_TARGET_CENTER_X;
	center[1] = SAVED_TARGET_CENTER_Y;
	center[2] = SAVED_TARGET_CENTER_Z;
	new Float:distance = get_distance_f(center, origin);
	if (distance < SAVED_TARGET_MIN_DISTANCE || distance > SAVED_TARGET_MAX_DISTANCE)
		return false;

	return saved_target_visible_from_center(origin);
}

bool:saved_target_visible_from_center(const Float:origin[3])
{
	new Float:start[3], Float:end[3];
	start[0] = SAVED_TARGET_CENTER_X;
	start[1] = SAVED_TARGET_CENTER_Y;
	start[2] = SAVED_TARGET_CENTER_Z + SAVED_TARGET_EYE_HEIGHT;
	end[0] = origin[0];
	end[1] = origin[1];
	end[2] = origin[2] + SAVED_TARGET_EYE_HEIGHT;
	engfunc(EngFunc_TraceLine, start, end, IGNORE_MONSTERS, 0, g_trace);
	new Float:fraction;
	get_tr2(g_trace, TR_flFraction, fraction);
	return fraction >= 0.9999
		&& !get_tr2(g_trace, TR_StartSolid) && !get_tr2(g_trace, TR_AllSolid);
}

public on_frame()
{
	if (!g_scenarioCount)
	{
		return FMRES_IGNORED;
	}
	new Float:now = get_gametime();
	update_duel(now);
	if (g_weaponPrepActive)
		enforce_weapon_preparation();
	if (g_aimOnly)
		enforce_aim_only_positions();
	if (g_socket == -1)
	{
		if (now >= g_retryAt)
		{
			new error;
			g_retryAt = now + 0.5;
			g_socket = socket_open("127.0.0.1", g_bridgePort, SOCKET_TCP, error, SOCK_NON_BLOCKING);
			g_connecting = g_socket != -1;
		}
		return FMRES_IGNORED;
	}
	if (g_connecting)
	{
		if (socket_is_writable(g_socket, 0))
			g_connecting = false;
		else if (now >= g_retryAt)
			close_bridge();
		return FMRES_IGNORED;
	}

	if (socket_is_readable(g_socket, 0))
	{
		read_commands();
	}
	if (g_socket != -1)
	{
		advance_request();
		flush_output();
	}
	return FMRES_IGNORED;
}

public on_aim_only_postthink(player)
{
	if (g_weaponPrepActive && (player == g_agent || player == g_opponent))
	{
		enforce_weapon_preparation();
		return HAM_IGNORED;
	}
	enforce_aim_only_position(player);
	return HAM_IGNORED;
}

enforce_aim_only_positions()
{
	enforce_aim_only_position(g_agent);
	enforce_aim_only_position(g_opponent);
}

enforce_aim_only_position(player)
{
	if (!g_aimOnly || !player || !is_user_alive(player))
		return;

	new Float:anchor[3], Float:currentOrigin[3];
	if (player == g_agent)
	{
		if (g_aimMovement)
			return;
		if (g_scenario == -1 || g_outcome != Ongoing)
			return;
		anchor[0] = g_aimAgentOrigin[0];
		anchor[1] = g_aimAgentOrigin[1];
		anchor[2] = g_aimAgentOrigin[2];
	}
	else if (player == g_opponent)
	{
		if (!g_aimOpponentAnchored)
			return;
		anchor[0] = g_aimOpponentOrigin[0];
		anchor[1] = g_aimOpponentOrigin[1];
		anchor[2] = g_aimOpponentOrigin[2];
		set_pev(player, pev_movetype, MOVETYPE_NONE);
	}
	else
		return;

	set_pev(player, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	pev(player, pev_origin, currentOrigin);
	if (get_distance_f(currentOrigin, anchor) > 0.01)
		engfunc(EngFunc_SetOrigin, player, anchor);
	if (player == g_opponent)
	{
		set_pev(player, pev_angles, g_aimOpponentAngles);
		set_pev(player, pev_v_angle, g_aimOpponentAngles);
	}
}

close_bridge()
{
	if (g_socket != -1)
	{
		socket_close(g_socket);
		g_socket = -1;
	}
	g_lineLength = 0;
	g_connecting = false;
	g_output[0] = 0;
	g_sent = 0;
	g_request = 0;
	g_resetScenario = -1;
	g_roundStarted = false;
	g_scenario = -1;
	g_aimOpponentAnchored = false;
	g_damageDealt = 0;
	g_damageHealthBefore = 0;
	g_damageCapture = false;
	reset_shot_metrics(-1);
	g_remainingMsec = 0;
	g_weaponPrepActive = false;
	g_weaponPrepRemainingMsec = 0;
}

flush_output()
{
	if (!g_output[0] || !socket_is_writable(g_socket, 0))
	{
		return;
	}
	new length = strlen(g_output);
	new sent = socket_send(g_socket, g_output[g_sent], length - g_sent);
	if (sent <= 0)
	{
		close_bridge();
		return;
	}
	g_sent += sent;
	if (g_sent == length)
	{
		g_output[0] = 0;
		g_sent = 0;
	}
}

read_commands()
{
	new bytes[128];
	new count = socket_recv(g_socket, bytes, charsmax(bytes));
	if (count <= 0)
	{
		close_bridge();
		return;
	}
	for (new i = 0; i < count; ++i)
	{
		if (bytes[i] == '^n')
		{
			if (g_request || g_output[0])
			{
				close_bridge();
				return;
			}
			g_line[g_lineLength] = 0;
			g_lineLength = 0;
			handle_command();
			if (g_socket == -1)
			{
				return;
			}
		}
		else if (bytes[i] < 32 || bytes[i] > 126 || g_lineLength == charsmax(g_line))
		{
			close_bridge();
			return;
		}
		else
		{
			g_line[g_lineLength++] = bytes[i];
		}
	}
}

handle_command()
{
	new request[16], command[16], argument[32], extra[2];
	new fields = parse(g_line, request, charsmax(request), command, charsmax(command),
		argument, charsmax(argument), extra, charsmax(extra));
	new id = str_to_num(request);
	if (!is_str_num(request) || id <= 0)
	{
		close_bridge();
	}
	else if (fields == 2 && equal(command, "ping"))
	{
		formatex(g_output, charsmax(g_output), "%d ok pong^n", id);
	}
	else if (fields == 3 && equal(command, "reset"))
	{
		reset_duel(id, argument);
	}
	else if (fields == 3 && equal(command, "step"))
	{
		start_step(id, argument);
	}
	else
	{
		send_error(id, "bad_command");
	}
}

send_error(id, const code[])
{
	formatex(g_output, charsmax(g_output), "%d error %s^n", id, code);
}

reset_duel(id, const scenario[])
{
	if (g_visionAgent)
		g_visionInputEnabled = false;
	reset_vision_input_counts();
	g_pendingDuelError[0] = 0;
	new selected = -1;
	for (new i = 0; i < g_scenarioCount; ++i)
	{
		if (equal(scenario, g_scenarios[i][ScenarioId]))
		{
			selected = i;
			break;
		}
	}
	if (selected == -1)
	{
		send_error(id, "unknown_scenario");
		return;
	}
	g_savedTargetSelected = false;
	if (g_savedTargetMode && load_saved_targets() > 0)
	{
		new selectedTarget = random_num(0, g_savedTargetCount - 1);
		g_savedTargetOrigin[0] = g_savedTargetRows[selectedTarget][0];
		g_savedTargetOrigin[1] = g_savedTargetRows[selectedTarget][1];
		g_savedTargetOrigin[2] = g_savedTargetRows[selectedTarget][2];
		g_savedTargetSelected = true;
	}

	g_scenario = -1;
	g_damageDealt = 0;
	g_damageHealthBefore = 0;
	g_damageCapture = false;
	reset_shot_metrics(-1);
	if (g_visionAgent)
	{
		g_agent = find_vision_agent();
		if (g_visionAgentCount != 1)
		{
			g_agent = 0;
			send_error(id, g_visionAgentCount > 1 ? "vision_agent_ambiguous" : "vision_agent_waiting");
			return;
		}
	}
	else if (!get_or_create_agent())
	{
		send_error(id, "agent_unavailable");
		return;
	}
	g_opponent = find_opponent();
	if (!g_opponent)
	{
		if (g_humanOpponent)
		{
			send_error(id, g_humanOpponentCount > 1 ? "opponent_ambiguous" : "opponent_waiting");
			return;
		}
		server_cmd("bot_add_t %s", g_opponentName);
		server_exec();
	}
	g_request = id;
	g_resetScenario = selected;
	g_roundStarted = false;
	g_resetDeadline = get_gametime() + 8.0;
}

public on_restart_scheduled()
{
	if (g_restartPending)
		g_restartAt = get_gametime() + 1.0 + get_cvar_float("mp_freezetime");
}

public on_round_start()
{
	if (g_weaponPrepActive)
		finish_weapon_preparation_error("round_restarted");
	invalidate_duel("round_restarted");
	if (g_restartPending && g_restartAt > 0.0 && get_gametime() >= g_restartAt)
	{
		g_restartPending = false;
		g_roundStarted = g_resetScenario != -1;
	}
}

advance_reset()
{
	if (g_weaponPrepActive)
	{
		advance_weapon_preparation();
		return;
	}
	if (g_humanOpponent && g_resetScenario != -1)
	{
		new currentOpponent = find_opponent();
		if (currentOpponent != g_opponent)
		{
			new error[32];
			if (!g_opponent || !is_user_connected(g_opponent))
				copy(error, charsmax(error), "opponent_disconnected");
			else if (cs_get_user_team(g_opponent) != CS_TEAM_T)
				copy(error, charsmax(error), "opponent_team_changed");
			else if (g_humanOpponentCount > 1)
				copy(error, charsmax(error), "opponent_ambiguous");
			else
				copy(error, charsmax(error), "opponent_changed");
			invalidate_duel(error);
			return;
		}
	}
	if (!g_agent || !is_user_connected(g_agent))
		send_error(g_request, "agent_unavailable");
	else if (get_gametime() >= g_resetDeadline)
	{
		g_restartPending = false;
		send_error(g_request, g_opponent ? "round_start_timeout" : "opponent_unavailable");
	}
	else if (g_roundStarted)
	{
		finish_reset(g_request, g_resetScenario);
		if (g_weaponPrepActive)
			return;
	}
	else
	{
		g_opponent = find_opponent();
		if (!g_restartPending && g_opponent)
		{
			// A cold map may still be in its initial freeze. Restart it immediately.
			g_restartPending = true;
			g_restartAt = 0.0;
			server_cmd("sv_restart 1");
			server_exec();
		}
		return;
	}
	g_resetScenario = -1;
	g_request = 0;
}

finish_reset(id, selected)
{
	if (!valid_roster())
	{
		send_error(id, "invalid_roster");
		return;
	}
	if (!is_user_alive(g_agent) || !is_user_alive(g_opponent))
	{
		send_error(id, "spawn_failed");
		return;
	}
	new Float:ctOrigin[3], Float:allenOrigin[3], Float:allenYaw = g_scenarios[selected][TYaw];
	ctOrigin[0] = g_scenarios[selected][CtOrigin][0];
	ctOrigin[1] = g_scenarios[selected][CtOrigin][1];
	ctOrigin[2] = g_scenarios[selected][CtOrigin][2];
	allenOrigin[0] = g_scenarios[selected][TOrigin][0];
	allenOrigin[1] = g_scenarios[selected][TOrigin][1];
	allenOrigin[2] = g_scenarios[selected][TOrigin][2];
	copy(g_activeTargetSource, charsmax(g_activeTargetSource), g_mapSpawns ? "map" : "scenario");
	if (g_savedTargetMode)
	{
		ctOrigin[0] = SAVED_TARGET_CENTER_X;
		ctOrigin[1] = SAVED_TARGET_CENTER_Y;
		ctOrigin[2] = SAVED_TARGET_CENTER_Z;
		if (g_savedTargetSelected)
		{
			allenOrigin[0] = g_savedTargetOrigin[0];
			allenOrigin[1] = g_savedTargetOrigin[1];
			allenOrigin[2] = g_savedTargetOrigin[2];
			allenYaw = floatatan2(SAVED_TARGET_CENTER_Y - allenOrigin[1],
				SAVED_TARGET_CENTER_X - allenOrigin[0], degrees);
			copy(g_activeTargetSource, charsmax(g_activeTargetSource), "saved");
		}
		else
			copy(g_activeTargetSource, charsmax(g_activeTargetSource), "fallback");
	}
	g_weapon = prepare_player(g_agent, ctOrigin, g_scenarios[selected][CtYaw],
		g_scenarios[selected][CtPitch]);
	new opponentWeapon = prepare_player(g_opponent, allenOrigin, allenYaw, 0.0);
	if (g_weapon <= 0 || opponentWeapon <= 0)
	{
		send_error(id, "weapon_unavailable");
		return;
	}
	if (g_readyWeapons)
	{
		start_weapon_preparation();
		return;
	}
	begin_duel(id, selected);
}


start_weapon_preparation()
{
	pev(g_agent, pev_origin, g_weaponPrepAgentOrigin);
	pev(g_opponent, pev_origin, g_weaponPrepOpponentOrigin);
	pev(g_agent, pev_v_angle, g_weaponPrepAgentAngles);
	pev(g_opponent, pev_v_angle, g_weaponPrepOpponentAngles);
	g_weaponPrepRemainingMsec = WEAPON_PREP_MSEC;
	g_weaponPrepActive = true;
	if (g_visionAgent)
		set_client_view(g_agent, g_weaponPrepAgentAngles);
	enforce_weapon_preparation();
}


advance_weapon_preparation()
{
	if (!g_agent || !is_user_connected(g_agent))
	{
		finish_weapon_preparation_error("agent_unavailable");
		return;
	}
	if (!g_opponent || !is_user_connected(g_opponent))
	{
		finish_weapon_preparation_error(g_humanOpponent ? "opponent_disconnected" : "opponent_unavailable");
		return;
	}
	if (!valid_roster())
	{
		finish_weapon_preparation_error("invalid_roster");
		return;
	}
	if (!is_user_alive(g_agent) || !is_user_alive(g_opponent))
	{
		finish_weapon_preparation_error("spawn_failed");
		return;
	}
	new Float:now = get_gametime();
	if (now >= g_resetDeadline)
	{
		finish_weapon_preparation_error("round_start_timeout");
		return;
	}
	new Float:frameTime;
	global_get(glb_frametime, frameTime);
	new msec = clamp(floatround(frameTime * 1000.0), 1, g_weaponPrepRemainingMsec);
	enforce_weapon_preparation();
	if (!g_visionAgent)
		engfunc(EngFunc_RunPlayerMove, g_agent, g_weaponPrepAgentAngles,
			0.0, 0.0, 0.0, 0, 0, msec);
	g_weaponPrepRemainingMsec -= msec;
	if (g_weaponPrepRemainingMsec > 0)
		return;

	g_weaponPrepActive = false;
	new opponentClip, opponentReserve;
	get_user_weapon(g_opponent, opponentClip, opponentReserve);
	server_print("BRIDGE_WEAPONS_PREPARED round=%d duration=%.3f agent_clip=%d opponent_clip=%d",
		g_round + 1, float(WEAPON_PREP_MSEC) / 1000.0,
		cs_get_weapon_ammo(g_weapon), opponentClip);
	begin_duel(g_request, g_resetScenario);
	g_resetScenario = -1;
	g_request = 0;
}


finish_weapon_preparation_error(const reason[])
{
	g_weaponPrepActive = false;
	g_weaponPrepRemainingMsec = 0;
	if (g_request)
		send_error(g_request, reason);
	g_resetScenario = -1;
	g_request = 0;
	g_restartPending = false;
	g_roundStarted = false;
}


enforce_weapon_preparation()
{
	if (!g_weaponPrepActive)
		return;
	if (g_agent && is_user_alive(g_agent))
		hold_weapon_prep_player(g_agent, g_weaponPrepAgentOrigin, g_weaponPrepAgentAngles);
	if (g_opponent && is_user_alive(g_opponent))
		hold_weapon_prep_player(g_opponent, g_weaponPrepOpponentOrigin, g_weaponPrepOpponentAngles);
}


hold_weapon_prep_player(player, const Float:anchor[3], const Float:angles[3])
{
	new Float:currentOrigin[3], Float:entityAngles[3];
	set_pev(player, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	pev(player, pev_origin, currentOrigin);
	if (get_distance_f(currentOrigin, anchor) > 0.01)
		engfunc(EngFunc_SetOrigin, player, anchor);
	entityAngles[1] = angles[1];
	if (g_visionAgent && player == g_agent)
		entityAngles[0] = angles[0];
	set_pev(player, pev_angles, entityAngles);
	set_pev(player, pev_v_angle, angles);
}


begin_duel(id, selected)
{
	reset_vision_input_counts();
	g_visionInputAxesInitialized = false;
	g_visionPreviousForward = 0;
	g_visionPreviousStrafe = 0;
	if (g_mapSpawns)
		pev(g_agent, pev_v_angle, g_view);
	else
	{
		g_view[0] = g_scenarios[selected][CtPitch];
		g_view[1] = g_scenarios[selected][CtYaw];
		g_view[2] = 0.0;
	}
	if (g_visionAgent)
		set_client_view(g_agent, g_view);
	g_scenario = selected;
	g_step = 0;
	++g_round;
	g_outcome = Ongoing;
	g_damageDealt = 0;
	g_damageHealthBefore = 0;
	g_damageCapture = false;
	g_agentKilledAllen = false;
	g_allenBlockedAttacks = 0;
	reset_shot_metrics(cs_get_weapon_ammo(g_weapon));
	g_startedAt = get_gametime();
	if (g_aimOnly)
	{
		pev(g_agent, pev_origin, g_aimAgentOrigin);
		pev(g_opponent, pev_origin, g_aimOpponentOrigin);
		pev(g_opponent, pev_v_angle, g_aimOpponentAngles);
		g_aimOpponentAnchored = !g_movingTarget;
		if (g_aimOpponentAnchored)
			set_pev(g_opponent, pev_movetype, MOVETYPE_NONE);
		else
			set_pev(g_opponent, pev_movetype, MOVETYPE_WALK);
		enforce_aim_only_positions();
	}
	save_observation(0.0);
	send_state(id);
	new Float:actualCtOrigin[3], Float:actualAllenOrigin[3], Float:actualAllenAngles[3];
	pev(g_agent, pev_origin, actualCtOrigin);
	pev(g_opponent, pev_origin, actualAllenOrigin);
	pev(g_opponent, pev_v_angle, actualAllenAngles);
	if (!g_humanOpponent)
		server_print("BRIDGE_DUEL_OPPONENT round=%d name=%s difficulty=%d", g_round, g_opponentName, get_cvar_num("bot_difficulty"));
	server_print("BRIDGE_DUEL_START round=%d scenario=%s target_source=%s ct=%.2f,%.2f,%.2f allen=%.2f,%.2f,%.2f allen_yaw=%.2f",
		g_round, g_scenarios[selected][ScenarioId], g_activeTargetSource,
		actualCtOrigin[0], actualCtOrigin[1], actualCtOrigin[2], actualAllenOrigin[0],
		actualAllenOrigin[1], actualAllenOrigin[2], actualAllenAngles[1]);
	if (g_mapSpawns)
	{
		new Float:agentOrigin[3], Float:agentAngles[3], Float:opponentOrigin[3], Float:opponentAngles[3];
		pev(g_agent, pev_origin, agentOrigin);
		pev(g_agent, pev_v_angle, agentAngles);
		pev(g_opponent, pev_origin, opponentOrigin);
		pev(g_opponent, pev_v_angle, opponentAngles);
		server_print("BRIDGE_DUEL_SPAWN round=%d scenario=%s mode=map agent=%.2f,%.2f,%.2f/%.2f,%.2f allen=%.2f,%.2f,%.2f/%.2f,%.2f",
			g_round, g_scenarios[selected][ScenarioId], agentOrigin[0], agentOrigin[1], agentOrigin[2],
			agentAngles[0], agentAngles[1], opponentOrigin[0], opponentOrigin[1], opponentOrigin[2],
			opponentAngles[0], opponentAngles[1]);
	}
}

prepare_player(player, const Float:origin[3], Float:yaw, Float:pitch)
{
	new Float:spawnAngles[3], Float:spawnViewAngles[3];
	if (g_mapSpawns)
	{
		pev(player, pev_angles, spawnAngles);
		pev(player, pev_v_angle, spawnViewAngles);
	}
	strip_user_weapons(player);
	new weapon = give_item(player, "weapon_ak47");
	if (weapon <= 0)
		return weapon;
	cs_set_weapon_ammo(weapon, AK47_CLIP);
	cs_set_user_bpammo(player, CSW_AK47, AK47_RESERVE);
	engclient_cmd(player, "weapon_ak47");
	set_user_health(player, 100);
	set_user_armor(player, 0);

	new Float:angles[3], Float:entityAngles[3];
	angles[0] = pitch;
	angles[1] = yaw;
	entityAngles[1] = yaw;
	if (!g_mapSpawns)
		engfunc(EngFunc_SetOrigin, player, origin);
	if (player == g_agent && g_aimMovement)
		set_pev(player, pev_movetype, MOVETYPE_WALK);
	set_pev(player, pev_velocity, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_punchangle, Float:{0.0, 0.0, 0.0});
	set_pev(player, pev_button, 0);
	set_pev(player, pev_oldbuttons, 0);
	if (!g_mapSpawns)
	{
		set_pev(player, pev_angles, entityAngles);
		set_pev(player, pev_v_angle, angles);
		set_pev(player, pev_fixangle, player == g_agent ? 0 : 1);
	}
	else
	{
		set_pev(player, pev_angles, spawnAngles);
		set_pev(player, pev_v_angle, spawnViewAngles);
	}
	return weapon;
}

find_opponent()
{
	g_humanOpponentCount = 0;
	if (g_humanOpponent)
	{
		new selected;
		for (new player = 1; player <= get_maxplayers(); ++player)
		{
			if (is_user_connected(player) && !is_user_bot(player)
				&& cs_get_user_team(player) == CS_TEAM_T)
			{
				++g_humanOpponentCount;
				selected = player;
			}
		}
		return g_humanOpponentCount == 1 ? selected : 0;
	}
	new player = get_user_index(g_opponentName);
	return player && is_user_bot(player) && cs_get_user_team(player) == CS_TEAM_T ? player : 0;
}

find_vision_agent()
{
	g_visionAgentCount = 0;
	new selected;
	for (new player = 1; player <= get_maxplayers(); ++player)
	{
		if (is_user_connected(player) && !is_user_bot(player)
			&& cs_get_user_team(player) == CS_TEAM_CT)
		{
			++g_visionAgentCount;
			selected = player;
		}
	}
	return g_visionAgentCount == 1 ? selected : 0;
}

set_client_view(player, const Float:angles[3])
{
	set_pev(player, pev_v_angle, angles);
	set_pev(player, pev_angles, angles);
	set_pev(player, pev_fixangle, 1);
}

bool:valid_roster()
{
	if (!g_agent || !is_user_connected(g_agent) || cs_get_user_team(g_agent) != CS_TEAM_CT
		|| !g_opponent || !is_user_connected(g_opponent) || cs_get_user_team(g_opponent) != CS_TEAM_T)
		return false;

	for (new player = 1; player <= get_maxplayers(); ++player)
	{
		if (player == g_agent || player == g_opponent || !is_user_connected(player))
			continue;
		new CsTeams:team = cs_get_user_team(player);
		if (team == CS_TEAM_CT || team == CS_TEAM_T)
			return false;
	}
	return true;
}

bool:get_or_create_agent()
{
	if (g_agent && is_user_connected(g_agent))
	{
		return cs_get_user_team(g_agent) == CS_TEAM_CT
			&& get_ent_data(g_agent, "CBasePlayer", "m_iJoiningState") == JOINED;
	}

	new const name[] = "Python Agent";
	g_agent = engfunc(EngFunc_CreateFakeClient, name);
	if (!g_agent)
	{
		return false;
	}
	new rejection[128];
	if (!dllfunc(DLLFunc_ClientConnect, g_agent, name, "127.0.0.1", rejection))
	{
		server_cmd("kick #%d", get_user_userid(g_agent));
		g_agent = 0;
		return false;
	}
	dllfunc(DLLFunc_ClientPutInServer, g_agent);
	set_pev(g_agent, pev_flags, pev(g_agent, pev_flags) | FL_FAKECLIENT);
	engclient_cmd(g_agent, "jointeam", "2");
	// Fake clients do not advance through the client UI to the team menu.
	set_ent_data(g_agent, "CBasePlayer", "m_iJoiningState", PICKINGTEAM);
	engclient_cmd(g_agent, "joinclass", "1");
	// Complete the game DLL's join state before teleporting to a scenario.
	engfunc(EngFunc_RunPlayerMove, g_agent, Float:{0.0, 0.0, 0.0}, 0.0, 0.0, 0.0, 0, 0, 1);
	return cs_get_user_team(g_agent) == CS_TEAM_CT
		&& get_ent_data(g_agent, "CBasePlayer", "m_iJoiningState") == JOINED;
}

public client_disconnected(id)
{
	if (g_weaponPrepActive && (id == g_agent || id == g_opponent))
		finish_weapon_preparation_error(id == g_agent ? "agent_unavailable" : "opponent_disconnected");
	if (id == g_agent)
		g_agent = 0;
	else if (id == g_opponent)
	{
		g_opponent = 0;
		g_aimOpponentAnchored = false;
		if (g_humanOpponent)
		{
			invalidate_duel("opponent_disconnected");
			return;
		}
	}
	else
		return;
	invalidate_duel("participant_disconnected");
}

reset_shot_metrics(initialClip)
{
	g_shotsFired = 0;
	g_shotsHit = 0;
	g_headHits = 0;
	g_headAimedShots = 0;
	g_excessSprayMisses = 0;
	g_longestBurst = 0;
	g_fireBurstShots = 0;
	g_fireBurstMisses = 0;
	g_previousShotClip = initialClip;
	g_primaryCapture = false;
	g_primaryHit = false;
	g_primaryHeadHit = false;
	g_primaryAimHead = false;
	g_primaryAimContact = false;
	g_primaryAimHitgroup = 0;
	g_primaryDamage = 0.0;
}

bool:is_active_agent_ak(weapon)
{
	return g_scenario != -1 && g_outcome == Ongoing && weapon == g_weapon
		&& g_agent && is_user_alive(g_agent) && pev_valid(weapon)
		&& pev(weapon, pev_owner) == g_agent;
}

public trace_weapon_readiness(player)
{
	if (player != g_agent || g_scenario == -1 || g_weaponPrepActive || g_outcome != Ongoing
		|| !get_pcvar_num(g_traceWeaponReady) || !is_user_alive(player))
		return HAM_IGNORED;

	new weapon = get_ent_data_entity(player, "CBasePlayer", "m_pActiveItem");
	new bool:activeAk = is_active_agent_ak(weapon);
	new clip = -1, reloading = 0;
	new Float:primaryAttack;
	if (activeAk)
	{
		clip = cs_get_weapon_ammo(weapon);
		reloading = get_ent_data(weapon, "CBasePlayerWeapon", "m_fInReload");
		primaryAttack = get_ent_data_float(weapon, "CBasePlayerWeapon", "m_flNextPrimaryAttack");
	}
	// This ReGameDLL build uses decrementing weapon timers (CLIENT_WEAPONS).
	new Float:playerAttack = get_ent_data_float(player, "CBaseMonster", "m_flNextAttack");
	new buttons = pev(player, pev_button);
	new bool:allowed = !g_agentCeasefire && get_ent_data(player, "CBasePlayer", "m_bCanShoot")
		&& !get_ent_data(player, "CBasePlayer", "m_bIsDefusing")
		&& !get_ent_data(player, "CBasePlayer", "m_bShieldDrawn");
	new bool:ready = activeAk && clip > 0 && !reloading && allowed
		&& playerAttack <= 0.0 && primaryAttack <= 0.0 && !(buttons & IN_ATTACK2);
	new hitgroup, Float:velocity[3];
	pev(player, pev_velocity, velocity);
	new bool:contact = trace_aim_at_opponent(hitgroup);
	server_print("BRIDGE_DUEL_WEAPON_READY round=%d step=%d shots=%d ready=%d ak=%d clip=%d reload=%d allowed=%d player_timer=%.6f primary_timer=%.6f attack=%d attack2=%d contact=%d speed=%.3f",
		g_round, g_step + 1, g_shotsFired, ready, activeAk, clip, reloading, allowed, playerAttack, primaryAttack,
		(buttons & IN_ATTACK) != 0, (buttons & IN_ATTACK2) != 0, contact,
		floatsqroot(velocity[0] * velocity[0] + velocity[1] * velocity[1]));
	return HAM_IGNORED;
}

public on_ak_primary_pre(weapon)
{
	if (g_visionAgent && g_agentCeasefire && g_agent
		&& pev_valid(weapon) && pev(weapon, pev_owner) == g_agent)
		return HAM_SUPERCEDE;
	if (g_aimOnly && (!g_aimOpponentFire || g_opponentCeasefire)
		&& g_opponent && pev_valid(weapon) && pev(weapon, pev_owner) == g_opponent)
		return HAM_SUPERCEDE;
	g_primaryCapture = is_active_agent_ak(weapon);
	if (!g_primaryCapture)
		return HAM_IGNORED;

	g_primaryClipBefore = cs_get_weapon_ammo(weapon);
	g_primaryHit = false;
	g_primaryHeadHit = false;
	g_primaryDamage = 0.0;
	g_primaryAimContact = g_primaryClipBefore > 0 && trace_aim_at_opponent(g_primaryAimHitgroup);
	g_primaryAimHead = g_primaryAimContact && g_primaryAimHitgroup == HIT_HEAD;
	return HAM_IGNORED;
}

public on_ak_primary_post(weapon)
{
	if (g_primaryCapture && is_active_agent_ak(weapon))
	{
		new clipAfter = cs_get_weapon_ammo(weapon);
		if (clipAfter < g_primaryClipBefore)
		{
			if (g_previousShotClip >= 0 && g_primaryClipBefore > g_previousShotClip)
			{
				g_fireBurstShots = 0;
				g_fireBurstMisses = 0;
			}

			++g_shotsFired;
			++g_fireBurstShots;
			if (g_fireBurstShots > g_longestBurst)
				g_longestBurst = g_fireBurstShots;
			if (g_primaryAimHead)
				++g_headAimedShots;

			if (g_primaryHit)
			{
				++g_shotsHit;
				if (g_primaryHeadHit)
					++g_headHits;
			}
			else
			{
				++g_fireBurstMisses;
				if (g_fireBurstMisses > 3)
					++g_excessSprayMisses;
			}
			g_previousShotClip = clipAfter;
			if (get_pcvar_num(g_traceSight))
			{
				new Float:shotAngles[3];
				if (g_visionAgent)
					pev(g_agent, pev_v_angle, shotAngles);
				else
					xs_vec_copy(g_view, shotAngles);
				server_print("BRIDGE_DUEL_SHOT round=%d step=%d clip=%d hit=%d head=%d damage=%.1f aim_contact=%d aim_head=%d yaw=%.2f pitch=%.2f elapsed=%.3f",
					g_round, g_step + 1, clipAfter, g_primaryHit, g_primaryHeadHit, g_primaryDamage,
					g_primaryAimContact, g_primaryAimHead, shotAngles[1], shotAngles[0],
					get_gametime() - g_startedAt);
			}
		}
	}
	g_primaryCapture = false;
	return HAM_IGNORED;
}

public on_trace_attack(victim, attacker, Float:damage, Float:direction[3], tracehandle, damagebits)
{
	if (g_primaryCapture && !g_primaryHit && g_scenario != -1 && g_outcome == Ongoing
		&& victim == g_opponent && attacker == g_agent && (damagebits & DMG_BULLET))
	{
		g_primaryHit = true;
		g_primaryHeadHit = get_tr2(tracehandle, TR_iHitgroup) == HIT_HEAD;
		g_primaryDamage += damage;
	}
	return HAM_IGNORED;
}

bool:trace_aim_at_opponent(&hitgroup)
{
	new Float:start[3], Float:offset[3], Float:end[3];
	new Float:angles[3], Float:punch[3], Float:aimForward[3], Float:right[3], Float:up[3], Float:ray[3];
	pev(g_agent, pev_origin, start);
	pev(g_agent, pev_view_ofs, offset);
	xs_vec_add(start, offset, start);
	pev(g_agent, pev_v_angle, angles);
	pev(g_agent, pev_punchangle, punch);
	xs_vec_add(angles, punch, angles);
	xs_anglevectors(angles, aimForward, right, up);
	xs_vec_mul_scalar(aimForward, 8192.0, ray);
	xs_vec_add(start, ray, end);
	engfunc(EngFunc_TraceLine, start, end, DONT_IGNORE_MONSTERS, g_agent, g_trace);
	if (get_tr2(g_trace, TR_pHit) != g_opponent)
		return false;
	hitgroup = get_tr2(g_trace, TR_iHitgroup);
	return true;
}

start_step(id, const action[])
{
	if (g_visionAgent && !equal(action, "wait"))
	{
		send_error(id, "vision_agent_wait_only");
		return;
	}
	if (g_scenario == -1)
	{
		if (g_pendingDuelError[0])
		{
			formatex(g_output, charsmax(g_output), "%d error %s^n", id, g_pendingDuelError);
			g_pendingDuelError[0] = 0;
		}
		else
			send_error(id, "reset_required");
		return;
	}
	if (g_outcome != Ongoing)
	{
		++g_step;
		send_state(id);
		g_scenario = -1;
		return;
	}
	if (g_visionAgent)
		g_visionInputEnabled = true;
	g_forwardMove = 0.0;
	g_sideMove = 0.0;
	g_buttons = 0;
	if (equal(action, "forward"))
	{
		if (!g_aimOnly)
			g_forwardMove = 250.0;
	}
	else if (equal(action, "backward"))
	{
		if (!g_aimOnly)
			g_forwardMove = -250.0;
	}
	else if (equal(action, "left"))
	{
		if (!g_aimOnly)
			g_sideMove = -250.0;
	}
	else if (equal(action, "right"))
	{
		if (!g_aimOnly)
			g_sideMove = 250.0;
	}
	else if (equal(action, "aimf_", 5))
	{
		new Float:yawDelta, Float:pitchDelta;
		if (!parse_aimf(action, yawDelta, pitchDelta))
		{
			send_error(id, "unknown_action");
			return;
		}
		g_view[1] += yawDelta;
		g_view[0] = floatclamp(g_view[0] + pitchDelta, -PITCH_LIMIT, PITCH_LIMIT);
	}
	else if (equal(action, "aims_", 5))
	{
		new Float:yawDelta, Float:pitchDelta, fire;
		if (!g_aimShooting || !parse_aims(action, yawDelta, pitchDelta, fire))
		{
			send_error(id, "unknown_action");
			return;
		}
		g_view[1] += yawDelta;
		g_view[0] = floatclamp(g_view[0] + pitchDelta, -PITCH_LIMIT, PITCH_LIMIT);
		if (fire && !g_agentCeasefire)
			g_buttons = IN_ATTACK;
	}
	else if (equal(action, "aimm_", 5))
	{
		new Float:yawDelta, Float:pitchDelta, fire, move;
		if (!g_aimMovement || !parse_aimm(action, yawDelta, pitchDelta, fire, move))
		{
			send_error(id, "unknown_action");
			return;
		}
		g_view[1] += yawDelta;
		g_view[0] = floatclamp(g_view[0] + pitchDelta, -PITCH_LIMIT, PITCH_LIMIT);
		if (fire)
		{
			if (!g_agentCeasefire)
				g_buttons = IN_ATTACK;
		}
		else if (move == 1)
			g_forwardMove = 250.0;
		else if (move == 2)
			g_forwardMove = -250.0;
		else if (move == 3)
			g_sideMove = -250.0;
		else if (move == 4)
			g_sideMove = 250.0;
	}
	else if (strlen(action) == 6 && action[0] == 'a' && action[1] == 'i'
		&& action[2] == 'm' && action[3] == '_'
		&& action[4] >= '0' && action[4] <= '4'
		&& action[5] >= '0' && action[5] <= '4')
	{
		new yawAxis = action[4] - '0';
		new pitchAxis = action[5] - '0';
		new Float:yawDelta, Float:pitchDelta;
		if (yawAxis == 1)
			yawDelta = 15.0;
		else if (yawAxis == 2)
			yawDelta = -15.0;
		else if (yawAxis == 3)
			yawDelta = 1.0;
		else if (yawAxis == 4)
			yawDelta = -1.0;

		if (pitchAxis == 1)
			pitchDelta = -PITCH_STEP;
		else if (pitchAxis == 2)
			pitchDelta = PITCH_STEP;
		else if (pitchAxis == 3)
			pitchDelta = -1.0;
		else if (pitchAxis == 4)
			pitchDelta = 1.0;

		g_view[1] += yawDelta;
		g_view[0] = floatclamp(g_view[0] + pitchDelta, -PITCH_LIMIT, PITCH_LIMIT);
	}
	else if (equal(action, "turn_left"))
		g_view[1] += 15.0;
	else if (equal(action, "turn_right"))
		g_view[1] -= 15.0;
	else if (equal(action, "turn_left_fine"))
		g_view[1] += 1.0;
	else if (equal(action, "turn_right_fine"))
		g_view[1] -= 1.0;
	else if (equal(action, "look_up"))
		g_view[0] = floatclamp(g_view[0] - PITCH_STEP, -PITCH_LIMIT, PITCH_LIMIT);
	else if (equal(action, "look_down"))
		g_view[0] = floatclamp(g_view[0] + PITCH_STEP, -PITCH_LIMIT, PITCH_LIMIT);
	else if (equal(action, "look_up_fine"))
		g_view[0] = floatclamp(g_view[0] - 1.0, -PITCH_LIMIT, PITCH_LIMIT);
	else if (equal(action, "look_down_fine"))
		g_view[0] = floatclamp(g_view[0] + 1.0, -PITCH_LIMIT, PITCH_LIMIT);
	else if (equal(action, "fire"))
	{
		if (!g_agentCeasefire && !g_aimOnly)
			g_buttons = IN_ATTACK;
	}
	else if (!equal(action, "wait"))
	{
		send_error(id, "unknown_action");
		return;
	}
	if (!equal(action, "fire") || g_aimOnly)
	{
		g_fireBurstShots = 0;
		g_fireBurstMisses = 0;
	}
	g_view[1] = wrap_yaw(g_view[1]);
	g_request = id;
	g_remainingMsec = STEP_MSEC;
}

bool:parse_aims(const action[], &Float:yawDelta, &Float:pitchDelta, &fire)
{
	new length = strlen(action);
	if (length < 10 || length > 31)
		return false;

	new firstSeparator = -1, secondSeparator = -1;
	for (new i = 5; i < length; ++i)
	{
		if (action[i] == '_')
		{
			if (firstSeparator == -1)
				firstSeparator = i;
			else if (secondSeparator == -1)
				secondSeparator = i;
			else
				return false;
		}
	}
	if (firstSeparator == -1 || secondSeparator != length - 2)
		return false;

	new yawUnits, pitchUnits;
	if (!parse_microdegrees(action, 5, firstSeparator, 15000000, yawUnits)
		|| !parse_microdegrees(action, firstSeparator + 1, secondSeparator, 5000000, pitchUnits))
		return false;
	if (action[secondSeparator + 1] != '0' && action[secondSeparator + 1] != '1')
		return false;

	yawDelta = float(yawUnits) / 1000000.0;
	pitchDelta = float(pitchUnits) / 1000000.0;
	fire = action[secondSeparator + 1] - '0';
	return true;
}

bool:parse_aimm(const action[], &Float:yawDelta, &Float:pitchDelta, &fire, &move)
{
	new length = strlen(action);
	if (length < 12 || length > 31)
		return false;

	new firstSeparator = -1, secondSeparator = -1, thirdSeparator = -1;
	for (new i = 5; i < length; ++i)
	{
		if (action[i] == '_')
		{
			if (firstSeparator == -1)
				firstSeparator = i;
			else if (secondSeparator == -1)
				secondSeparator = i;
			else if (thirdSeparator == -1)
				thirdSeparator = i;
			else
				return false;
		}
	}
	if (firstSeparator == -1 || secondSeparator == -1 || thirdSeparator != length - 2)
		return false;

	new yawUnits, pitchUnits;
	if (!parse_microdegrees(action, 5, firstSeparator, 15000000, yawUnits)
		|| !parse_microdegrees(action, firstSeparator + 1, secondSeparator, 5000000, pitchUnits))
		return false;
	if ((action[secondSeparator + 1] != '0' && action[secondSeparator + 1] != '1')
		|| action[thirdSeparator + 1] < '0' || action[thirdSeparator + 1] > '4')
		return false;

	yawDelta = float(yawUnits) / 1000000.0;
	pitchDelta = float(pitchUnits) / 1000000.0;
	fire = action[secondSeparator + 1] - '0';
	move = action[thirdSeparator + 1] - '0';
	return true;
}

bool:parse_aimf(const action[], &Float:yawDelta, &Float:pitchDelta)
{
	new length = strlen(action);
	if (length < 8 || length > 24)
		return false;

	new separator = -1;
	for (new i = 5; i < length; ++i)
	{
		if (action[i] == '_')
		{
			if (separator != -1)
				return false;
			separator = i;
		}
	}
	if (separator == -1)
		return false;

	new yawUnits, pitchUnits;
	if (!parse_microdegrees(action, 5, separator, 15000000, yawUnits)
		|| !parse_microdegrees(action, separator + 1, length, 5000000, pitchUnits))
		return false;

	yawDelta = float(yawUnits) / 1000000.0;
	pitchDelta = float(pitchUnits) / 1000000.0;
	return true;
}

bool:parse_microdegrees(const value[], start, end, maxAbs, &result)
{
	new negative = false;
	if (start < end && value[start] == '-')
	{
		negative = true;
		++start;
	}
	if (start == end || end - start > 8)
		return false;

	new magnitude;
	for (new i = start; i < end; ++i)
	{
		if (value[i] < '0' || value[i] > '9')
			return false;
		magnitude = magnitude * 10 + value[i] - '0';
	}
	if (magnitude > maxAbs)
		return false;

	result = negative ? -magnitude : magnitude;
	return true;
}

advance_request()
{
	if (!g_request)
	{
		return;
	}
	if (g_resetScenario != -1)
	{
		advance_reset();
		return;
	}
	if (g_scenario == -1)
	{
		send_error(g_request, "reset_required");
		g_request = 0;
		return;
	}
	// Complete on the next frame so the opponent's response to the last input counts.
	if (!g_remainingMsec || g_outcome != Ongoing)
	{
		++g_step;
		if (g_outcome == Ongoing)
			save_observation(get_gametime() - g_startedAt);
		send_state(g_request);
		if (g_outcome != Ongoing)
			g_scenario = -1;
		g_request = 0;
		return;
	}
	new Float:frameTime;
	global_get(glb_frametime, frameTime);
	new msec = clamp(floatround(frameTime * 1000.0), 1, g_remainingMsec);
	if (g_aimOnly && !g_aimMovement)
	{
		set_pev(g_agent, pev_velocity, Float:{0.0, 0.0, 0.0});
		set_pev(g_agent, pev_basevelocity, Float:{0.0, 0.0, 0.0});
	}
	if (!g_visionAgent)
		engfunc(EngFunc_RunPlayerMove, g_agent, g_view, g_forwardMove, g_sideMove, 0.0, g_buttons, 0, msec);
	if (g_aimShooting && (g_buttons & IN_ATTACK))
		g_buttons &= ~IN_ATTACK;
	g_remainingMsec -= msec;
}

update_duel(Float:now)
{
	if (g_scenario == -1 || g_outcome != Ongoing)
		return;
	if (!valid_roster() || get_gamerules_int("CGameRules", "m_bFreezePeriod"))
	{
		if (g_humanOpponent && (!g_opponent || !is_user_connected(g_opponent)))
			invalidate_duel("opponent_disconnected");
		else if (g_humanOpponent && cs_get_user_team(g_opponent) != CS_TEAM_T)
			invalidate_duel("opponent_team_changed");
		else
			invalidate_duel("roster_or_round_changed");
		return;
	}

	new bool:agentAlive = bool:is_user_alive(g_agent);
	new bool:opponentAlive = bool:is_user_alive(g_opponent);
	new Float:elapsed = now - g_startedAt;
	if (!agentAlive && !opponentAlive)
		g_outcome = Draw;
	else if (!opponentAlive)
		g_outcome = Win;
	else if (!agentAlive)
		g_outcome = Loss;
	else if (elapsed >= g_duelSeconds)
		g_outcome = Timeout;
	else
		return;

	save_observation(elapsed);
	server_print("BRIDGE_DUEL_RESULT round=%d scenario=%s outcome=%s elapsed=%.3f", g_round,
		g_scenarios[g_scenario][ScenarioId], OUTCOME_NAMES[g_outcome], elapsed);
}

invalidate_duel(const reason[])
{
	if (g_weaponPrepActive)
		finish_weapon_preparation_error(reason);
	g_damageCapture = false;
	if (g_humanOpponent && (equal(reason, "opponent_disconnected")
		|| equal(reason, "opponent_team_changed") || equal(reason, "opponent_changed")
		|| equal(reason, "opponent_ambiguous")))
	{
		if (g_request)
		{
			send_error(g_request, reason);
			g_request = 0;
		}
		else
			copy(g_pendingDuelError, charsmax(g_pendingDuelError), reason);
		g_remainingMsec = 0;
		g_resetScenario = -1;
		g_restartPending = false;
		g_roundStarted = false;
	}
	if (g_scenario != -1 && g_outcome == Ongoing)
	{
		server_print("BRIDGE_DUEL_INVALID round=%d scenario=%s reason=%s",
			g_round, g_scenarios[g_scenario][ScenarioId], reason);
		g_scenario = -1;
	}
}

public on_damage_pre(victim, inflictor, attacker, Float:damage, damagebits)
{
	g_damageCapture = g_scenario != -1 && g_outcome == Ongoing
		&& victim == g_opponent && attacker == g_agent;
	if (g_damageCapture)
		g_damageHealthBefore = max(0, get_user_health(victim));
	return HAM_IGNORED;
}

public on_damage_post(victim, inflictor, attacker, Float:damage, damagebits)
{
	if (g_damageCapture && g_scenario != -1 && g_outcome == Ongoing
		&& victim == g_opponent && attacker == g_agent)
	{
		new healthAfter = max(0, get_user_health(victim));
		g_damageDealt = min(g_damageDealt + max(0, g_damageHealthBefore - healthAfter), 100);
	}
	g_damageCapture = false;
	return HAM_IGNORED;
}

public on_player_killed(victim, attacker, shouldGib)
{
	if (g_scenario != -1 && g_outcome == Ongoing && victim == g_opponent && attacker == g_agent
		&& !is_user_alive(victim) && !g_agentKilledAllen)
	{
		g_agentKilledAllen = true;
		server_print("BRIDGE_DUEL_KILL round=%d scenario=%s elapsed=%.3f", g_round,
			g_scenarios[g_scenario][ScenarioId], get_gametime() - g_startedAt);
	}
	return HAM_IGNORED;
}

Float:wrap_yaw(Float:yaw)
{
	if (yaw > 180.0)
		return yaw - 360.0;
	if (yaw < -180.0)
		return yaw + 360.0;
	return yaw;
}

bool:observe_opponent(const Float:origin[3], const Float:angles[3], &Float:bearing,
	&Float:distance, &Float:screenDistance)
{
	new Float:target[3];
	if (!player_in_view_distance(g_agent, g_opponent, origin, angles, target, screenDistance))
		return false;

	bearing = wrap_yaw(floatatan2(target[1] - origin[1], target[0] - origin[0], degrees) - wrap_yaw(angles[1]));
	distance = get_distance_f(origin, target);
	return true;
}

bool:player_in_view(observer, subject, const Float:origin[3], const Float:angles[3], Float:target[3])
{
	new Float:screenDistance;
	return player_in_view_distance(observer, subject, origin, angles, target, screenDistance);
}

bool:player_in_view_distance(observer, subject, const Float:origin[3], const Float:angles[3],
	Float:target[3], &Float:screenDistance)
{
	screenDistance = 1.0;
	if (!is_user_alive(observer) || !is_user_alive(subject))
		return false;

	new Float:eye[3], Float:head[3];
	pev(subject, pev_origin, target);
	pev(observer, pev_view_ofs, eye);
	xs_vec_add(eye, origin, eye);
	pev(subject, pev_view_ofs, head);
	xs_vec_add(head, target, head);
	new Float:fwd[3], Float:right[3], Float:up[3];
	xs_anglevectors(angles, fwd, right, up);
	new Float:pointDistance;
	new bool:bodyVisible = in_sight(observer, subject, eye, target, fwd, right, up, pointDistance);
	if (bodyVisible)
		screenDistance = pointDistance;
	new bool:headVisible = in_sight(observer, subject, eye, head, fwd, right, up, pointDistance);
	if (headVisible && pointDistance < screenDistance)
		screenDistance = pointDistance;
	return bodyVisible || headVisible;
}

bool:in_sight(observer, subject, const Float:eye[3], const Float:target[3], const Float:fwd[3],
	const Float:right[3], const Float:up[3], &Float:screenDistance)
{
	screenDistance = 1.0;
	new Float:offset[3];
	xs_vec_sub(target, eye, offset);
	new Float:depth = xs_vec_dot(offset, fwd);
	if (depth <= 0.0)
		return false;
	new Float:nx = xs_vec_dot(offset, right) / depth;
	new Float:ny = xs_vec_dot(offset, up) / (depth * VIEW_VERTICAL_SLOPE);
	new Float:absX = floatabs(nx), Float:absY = floatabs(ny);
	if (absX > 1.0 || absY > 1.0)
		return false;

	engfunc(EngFunc_TraceLine, eye, target, DONT_IGNORE_MONSTERS, observer, g_trace);
	if (get_tr2(g_trace, TR_pHit) != subject)
		return false;
	screenDistance = absX > absY ? absX : absY;
	return true;
}

Float:opponent_head_pitch()
{
	if (!is_user_alive(g_agent) || !is_user_alive(g_opponent))
		return 0.0;

	new Float:agentOrigin[3], Float:agentEyeOffset[3], Float:agentEye[3];
	new Float:opponentOrigin[3], Float:opponentEyeOffset[3], Float:opponentHead[3];
	new Float:aimAngles[3], Float:punch[3];
	pev(g_agent, pev_origin, agentOrigin);
	pev(g_agent, pev_view_ofs, agentEyeOffset);
	xs_vec_add(agentOrigin, agentEyeOffset, agentEye);
	pev(g_opponent, pev_origin, opponentOrigin);
	pev(g_opponent, pev_view_ofs, opponentEyeOffset);
	xs_vec_add(opponentOrigin, opponentEyeOffset, opponentHead);
	pev(g_agent, pev_v_angle, aimAngles);
	pev(g_agent, pev_punchangle, punch);

	new Float:dx = opponentHead[0] - agentEye[0];
	new Float:dy = opponentHead[1] - agentEye[1];
	new Float:dz = opponentHead[2] - agentEye[2];
	new Float:horizontal = floatsqroot(dx * dx + dy * dy);
	// This is the signed pitch correction from the current recoil-adjusted aim
	// axis to the opponent's head, using GoldSrc's positive-down pitch convention.
	new Float:desiredPitch = -floatatan2(dz, horizontal, degrees);
	new Float:currentAimPitch = aimAngles[0] + punch[0];
	return floatclamp(wrap_yaw(desiredPitch - currentAimPitch), -180.0, 180.0);
}

save_observation(Float:elapsed)
{
	new Float:origin[3], Float:angles[3];
	pev(g_agent, pev_origin, origin);
	pev(g_agent, pev_v_angle, angles);
	new clip;
	if (is_user_alive(g_agent) && g_weapon > get_maxplayers() && pev_valid(g_weapon)
		&& pev(g_weapon, pev_owner) == g_agent)
		clip = cs_get_weapon_ammo(g_weapon);
	new Float:bearing = 0.0, Float:distance = 0.0, Float:aimScreenDistance = 1.0;
	new bool:visible = observe_opponent(origin, angles, bearing, distance, aimScreenDistance);
	new bool:aimOnOpponent = false, bool:aimOnHead = false;
	if (is_user_alive(g_agent) && is_user_alive(g_opponent))
	{
		new hitgroup;
		aimOnOpponent = trace_aim_at_opponent(hitgroup);
		aimOnHead = aimOnOpponent && hitgroup == HIT_HEAD;
	}
	if (aimOnOpponent)
	{
		new Float:target[3];
		pev(g_opponent, pev_origin, target);
		visible = true;
		aimScreenDistance = 0.0;
		bearing = wrap_yaw(floatatan2(target[1] - origin[1], target[0] - origin[0], degrees)
			- wrap_yaw(angles[1]));
		distance = get_distance_f(origin, target);
	}
	if (get_pcvar_num(g_traceSight))
	{
		new Float:allenAngles[3], Float:agentTarget[3];
		pev(g_opponent, pev_origin, g_allenTraceOrigin);
		pev(g_opponent, pev_v_angle, allenAngles);
		g_allenTraceClip = 0;
		get_user_weapon(g_opponent, g_allenTraceClip);
		g_agentSeesAllen = visible;
		g_allenSeesAgent = player_in_view(g_opponent, g_agent, g_allenTraceOrigin, allenAngles, agentTarget);
	}
	new Float:headPitch = visible ? opponent_head_pitch() : 0.0;
	formatex(g_observation, charsmax(g_observation), "%.3f %.3f %.3f %.3f %.3f %d %d %d %d %.3f %.3f %.3f %s %d %d %d %d %d %d %d %.3f %d %d %.3f %d",
		origin[0], origin[1], origin[2], angles[0], angles[1], max(0, get_user_health(g_agent)), clip,
		cs_get_user_bpammo(g_agent, CSW_AK47), visible, bearing, distance, elapsed, OUTCOME_NAMES[g_outcome],
		g_damageDealt, g_shotsFired, g_shotsHit, g_headHits, g_headAimedShots, g_excessSprayMisses,
		g_longestBurst, headPitch, g_agentKilledAllen, aimOnOpponent, aimScreenDistance, aimOnHead);
}

send_state(id)
{
	if (g_visionAgent && g_scenario != -1)
	{
		if (get_pcvar_num(g_traceSight))
			server_print("BRIDGE_VISION_INPUT round=%d step=%d cmds=%d forward=%d back=%d left=%d right=%d",
				g_round, g_step, g_visionInputCommands, g_visionForwardCommands,
				g_visionBackCommands, g_visionLeftCommands, g_visionRightCommands);
		reset_vision_input_counts();
	}
	if (get_pcvar_num(g_traceSight))
	{
		if (g_aimMovement)
		{
			new Float:agentOrigin[3];
			pev(g_agent, pev_origin, agentOrigin);
			server_print("BRIDGE_DUEL_MOVE round=%d step=%d agent_pos=%.3f,%.3f,%.3f forward=%.0f side=%.0f",
				g_round, g_step, agentOrigin[0], agentOrigin[1], agentOrigin[2], g_forwardMove, g_sideMove);
		}
		new Float:allenAngles[3], Float:allenViewAngles[3], Float:allenFrameRate, Float:allenFrame;
		new allenSequence = pev(g_opponent, pev_sequence);
		new allenGaitSequence = pev(g_opponent, pev_gaitsequence);
		pev(g_opponent, pev_angles, allenAngles);
		pev(g_opponent, pev_v_angle, allenViewAngles);
		pev(g_opponent, pev_framerate, allenFrameRate);
		pev(g_opponent, pev_frame, allenFrame);
		server_print("BRIDGE_DUEL_SIGHT round=%d step=%d agent=%d allen=%d allen_pos=%.3f,%.3f,%.3f allen_clip=%d blocked_attacks=%d allen_yaw=%.2f allen_pitch=%.2f allen_frame=%.2f allen_sequence=%d allen_gait=%d allen_framerate=%.2f",
			g_round, g_step, g_agentSeesAllen, g_allenSeesAgent, g_allenTraceOrigin[0], g_allenTraceOrigin[1],
			g_allenTraceOrigin[2], g_allenTraceClip, g_allenBlockedAttacks, allenAngles[1], allenViewAngles[0],
			allenFrame, allenSequence, allenGaitSequence, allenFrameRate);
	}
	formatex(g_output, charsmax(g_output), "%d ok state %d %s %d %s^n",
		id, g_round, g_scenarios[g_scenario][ScenarioId], g_step, g_observation);
}

reset_vision_input_counts()
{
	g_visionInputCommands = 0;
	g_visionForwardCommands = 0;
	g_visionBackCommands = 0;
	g_visionLeftCommands = 0;
	g_visionRightCommands = 0;
}
