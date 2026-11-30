#include <amxmodx>
#include <cstrike>
#include <fakemeta>
#include <hamsandwich>
#include <sockets>

#define TRAINING_MAP "cs_counterstrafe"
#define SIGNAL_NAME "counterstrafe_signal"
#define START_X -128.0
#define START_Y 0.0
#define START_Z 36.0
#define MOVE_INPUT 400.0
#define INV_SQRT2 0.70710678

enum RequestKind
{
	RequestNone,
	RequestStatus,
	RequestReset,
	RequestStep,
	RequestSample
}

new g_client;
new g_panel;
new g_socket = -1;
new g_port;
new bool:g_connecting;
new Float:g_retryAt;
new g_inputLine[96];
new g_inputLength;
new g_output[192];
new g_outputOffset;
new RequestKind:g_request;
new g_resetDirection;
new g_signalDelay;
new g_action;
new bool:g_resetPending;
new bool:g_stepPending;
new g_commandSerial;
new g_pendingCommandSerial;
new bool:g_commandSeen;
new bool:g_trialStarted;
new Float:g_trialStartTime;
new bool:g_signalShown;
new g_cueMs = -1;
new g_lastAppliedMs = -1;
new Float:g_minProjection;
new bool:g_haveProjection;
new Float:g_view[3];

public plugin_init()
{
	register_plugin("Counter-strafe Training Bridge", "2.0", "Codex");

	new mapName[32];
	get_mapname(mapName, charsmax(mapName));
	if (!equal(mapName, TRAINING_MAP))
	{
		pause("ad");
		return;
	}

	g_panel = engfunc(EngFunc_FindEntityByString, 0, "targetname", SIGNAL_NAME);
	if (!g_panel || !pev_valid(g_panel))
	{
		set_fail_state("Map is missing counterstrafe_signal.");
		return;
	}

	new portText[12];
	get_localinfo("counterstrafe_train_port", portText, charsmax(portText));
	g_port = str_to_num(portText);
	if (g_port < 1024 || g_port > 65535)
	{
		set_fail_state("Set localinfo counterstrafe_train_port to a valid TCP port.");
		return;
	}

	register_forward(FM_StartFrame, "on_frame");
	register_forward(FM_CmdStart, "on_command");
	RegisterHamPlayer(Ham_Player_PostThink, "on_player_postthink", 1);
	register_message(get_user_msgid("MOTD"), "hide_motd");
	set_signal(false, 0);
	server_print("[counterstrafe_train] Waiting for Python on 127.0.0.1:%d", g_port);
}

public hide_motd()
{
	return PLUGIN_HANDLED;
}

public client_putinserver(id)
{
	if (!is_user_bot(id) && !g_client)
		g_client = id;
}

public client_disconnected(id)
{
	if (id != g_client)
		return;

	g_client = 0;
	g_action = 0;
	g_request = RequestNone;
	g_resetPending = false;
	g_stepPending = false;
	g_commandSeen = false;
	g_signalShown = false;
	g_trialStarted = false;
	set_signal(false, id);
}

public on_command(id, command, seed)
{
	if (id != g_client)
		return FMRES_IGNORED;

	new Float:forwardMove = 0.0;
	new Float:sideMove = 0.0;
	if (is_user_alive(id))
	{
		if (g_stepPending)
		{
			if (!g_trialStarted)
			{
				g_trialStarted = true;
				g_trialStartTime = get_gametime();
			}
			g_stepPending = false;
			g_lastAppliedMs = elapsed_ms();
		}

		if (g_action != 0)
		{
			sideMove = MOVE_INPUT * float(g_action);
			if (g_resetDirection)
				forwardMove = sideMove;
		}

		if (g_request == RequestStep || g_request == RequestReset)
		{
			g_commandSerial++;
			g_commandSeen = true;
		}
	}

	set_uc(command, UC_Buttons, 0);
	set_uc(command, UC_ForwardMove, forwardMove);
	set_uc(command, UC_SideMove, sideMove);
	set_uc(command, UC_UpMove, 0.0);
	set_uc(command, UC_ViewAngles, g_view);
	return FMRES_IGNORED;
}

public on_player_postthink(id)
{
	if (id != g_client || !is_user_alive(id))
		return HAM_IGNORED;

	set_pev(id, pev_v_angle, g_view);
	set_pev(id, pev_angles, g_view);

	if (g_trialStarted)
	{
		update_signal();
		track_projection();
	}

	if (g_resetPending && (pev(id, pev_flags) & FL_ONGROUND))
	{
		g_resetPending = false;
		send_state();
		g_request = RequestNone;
		return HAM_IGNORED;
	}

	if (g_request == RequestStep && g_commandSeen
		&& g_commandSerial > g_pendingCommandSerial)
	{
		g_commandSeen = false;
		send_state();
		g_request = RequestNone;
	}
	return HAM_IGNORED;
}

public on_frame()
{
	new Float:now = get_gametime();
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
			queue_text("READY^n");
		}
		else if (now >= g_retryAt)
		{
			close_bridge();
		}
		return FMRES_IGNORED;
	}

	if (socket_is_readable(g_socket, 0))
		read_input();

	if (g_socket == -1)
		return FMRES_IGNORED;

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
	g_resetPending = false;
	g_stepPending = false;
	g_commandSeen = false;
	g_signalShown = false;
	g_trialStarted = false;
	set_signal(false, 0);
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
		{
			g_inputLine[g_inputLength++] = bytes[i];
		}
	}
}

bool:handle_input()
{
	if (g_request != RequestNone || g_output[0])
		return false;

	new command[16], first[20], second[20];
	new fields = parse(g_inputLine,
		command, charsmax(command),
		first, charsmax(first),
		second, charsmax(second));

	if (equal(command, "STATUS") && fields == 1)
	{
		send_status();
		return true;
	}

	if (equal(command, "RESET") && fields == 3)
	{
		g_resetDirection = str_to_num(first);
		g_signalDelay = str_to_num(second);
		if ((g_resetDirection != 0 && g_resetDirection != 1)
			|| (g_signalDelay < 0 && g_signalDelay != -1)
			|| !g_client || !is_user_alive(g_client))
			return false;

		g_request = RequestReset;
		start_reset();
		return true;
	}

	if (equal(command, "STEP") && fields == 2)
	{
		new action = str_to_num(first);
		if ((action < -1 || action > 1)
			|| !g_client || !is_user_alive(g_client))
			return false;

		g_action = action;
		g_request = RequestStep;
		g_stepPending = true;
		g_pendingCommandSerial = g_commandSerial;
		g_commandSeen = false;
		return true;
	}

	if (equal(command, "SAMPLE") && fields == 1)
	{
		if (!g_client || !is_user_alive(g_client))
			return false;
		send_state();
		g_haveProjection = false;
		return true;
	}

	return false;
}

start_reset()
{
	set_signal(false, g_client);
	g_action = 0;
	g_signalShown = false;
	g_cueMs = -1;
	g_lastAppliedMs = -1;
	g_trialStarted = false;
	g_trialStartTime = 0.0;
	g_haveProjection = false;
	g_minProjection = 0.0;
	g_stepPending = false;
	g_commandSeen = false;

	new Float:origin[3] = { START_X, START_Y, START_Z };
	new Float:zero[3] = { 0.0, 0.0, 0.0 };
	g_view[0] = 0.0;
	g_view[1] = 0.0;
	g_view[2] = 0.0;

	set_pev(g_client, pev_movetype, MOVETYPE_WALK);
	engfunc(EngFunc_SetOrigin, g_client, origin);
	set_pev(g_client, pev_velocity, zero);
	set_pev(g_client, pev_basevelocity, zero);
	set_pev(g_client, pev_avelocity, zero);
	set_pev(g_client, pev_v_angle, g_view);
	set_pev(g_client, pev_angles, g_view);
	set_pev(g_client, pev_fixangle, 1);
	g_resetPending = true;
}

update_signal()
{
	if (g_signalDelay < 0 || g_signalShown)
		return;

	if (get_gametime() - g_trialStartTime < float(g_signalDelay) / 1000.0)
		return;

	set_signal(true, g_client);
	g_signalShown = true;
	g_cueMs = elapsed_ms();
}

track_projection()
{
	new Float:velocity[3];
	pev(g_client, pev_velocity, velocity);
	new Float:projection = movement_projection(velocity);
	if (!g_haveProjection || projection < g_minProjection)
		g_minProjection = projection;
	g_haveProjection = true;
}

Float:movement_projection(const Float:velocity[3])
{
	if (g_resetDirection)
		return (velocity[0] - velocity[1]) * INV_SQRT2;
	return -velocity[1];
}

elapsed_ms()
{
	if (!g_trialStarted)
		return 0;
	return max(0, floatround((get_gametime() - g_trialStartTime) * 1000.0, floatround_floor));
}

send_status()
{
	new response[32];
	formatex(response, charsmax(response), "STATUS %d^n",
		(g_client && is_user_alive(g_client)) ? 1 : 0);
	queue_text(response);
}

send_state()
{
	new Float:origin[3], Float:velocity[3];
	new elapsed = elapsed_ms();
	new Float:projection;
	if (g_client && is_user_alive(g_client))
	{
		pev(g_client, pev_origin, origin);
		pev(g_client, pev_velocity, velocity);
		projection = g_haveProjection ? g_minProjection : movement_projection(velocity);
	}

	new response[192];
	formatex(response, charsmax(response), "STATE %d %.3f %.3f %.3f %.3f %d %d %d %d %.3f^n",
		elapsed, origin[0], origin[1], velocity[0], velocity[1],
		g_signalShown ? 1 : 0, (pev(g_client, pev_flags) & FL_ONGROUND) ? 1 : 0,
		g_cueMs, g_lastAppliedMs, projection);
	queue_text(response);
}

set_signal(bool:visible, activator)
{
	ExecuteHam(Ham_Use, g_panel, activator, activator, visible ? USE_ON : USE_OFF, 0.0);
}

queue_text(const message[])
{
	copy(g_output, charsmax(g_output), message);
	g_outputOffset = 0;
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

	g_outputOffset += sent;
	if (g_outputOffset >= length)
	{
		g_output[0] = 0;
		g_outputOffset = 0;
	}
}
