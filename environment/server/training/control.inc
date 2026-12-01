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

