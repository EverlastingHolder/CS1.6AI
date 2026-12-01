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

