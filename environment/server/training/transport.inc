new g_tSocket = -1, g_tPort, g_tInput[TRAINING_LINE_MAX + 1], g_tInputLength;
new g_tOutput[TRAINING_LINE_MAX + 1], g_tOutputOffset;
new bool:g_tConnecting, bool:g_tHandshaken, bool:g_tQuitAfterWrite, bool:g_tInFlight;
new Float:g_tRetryAt, Float:g_tDeadline, Float:g_tInputDeadline;
new V2Command:g_tCommand;
new g_tDiagnosticEnabled, g_tDiagnosticToken[32], g_tDiagnosticPath[260];

transport_init()
{
	new text[32];
	get_localinfo("aim_hall_port", text, charsmax(text));
	if (!training_parse_uint(text, g_tPort) || g_tPort < 1024 || g_tPort > 65535)
	{
		set_fail_state("Set localinfo aim_hall_port to a valid TCP port.");
		return;
	}
	get_localinfo("aim_hall_timing_probe", text, charsmax(text));
	g_tDiagnosticEnabled = text[0] != 0;
	if (g_tDiagnosticEnabled)
	{
		copy(g_tDiagnosticToken, charsmax(g_tDiagnosticToken), text);
		formatex(g_tDiagnosticPath, charsmax(g_tDiagnosticPath),
			"addons/amxmodx/logs/cs16_timing_%s.csv", g_tDiagnosticToken);
		server_print("[training_v2] Timing probe enabled: %s", g_tDiagnosticPath);
	}
}

transport_frame(Float:now)
{
	if (g_tSocket == -1)
	{
		if (now >= g_tRetryAt) transport_open(now);
		return;
	}
	if (g_tConnecting)
	{
		if (socket_is_writable(g_tSocket, 0))
		{
			g_tConnecting = false;
			g_tHandshaken = false;
			g_tInFlight = false;
			v2_on_transport_connected();
			transport_queue("READY 2^n");
			g_tDeadline = now + 3.0;
		}
		else if (now >= g_tDeadline) transport_close_retry(now);
		return;
	}
	if (!g_tHandshaken && now >= g_tDeadline)
	{
		transport_close_retry(now);
		return;
	}
	if (g_tInputLength && now >= g_tInputDeadline)
	{
		transport_close_retry(now);
		return;
	}
	if (g_tCommand != V2CommandNone && now >= g_tDeadline)
	{
		v2_abort("COMMAND_TIMEOUT");
		return;
	}
	if (g_tOutput[0] && now >= g_tDeadline)
	{
		transport_close_retry(now);
		return;
	}
	if (socket_is_readable(g_tSocket, 0)) transport_read();
	if (g_tSocket != -1) transport_flush();
}

transport_open(Float:now)
{
	new error;
	g_tRetryAt = now + 0.5;
	g_tDeadline = now + 3.0;
	g_tSocket = socket_open("127.0.0.1", g_tPort, SOCKET_TCP, error, SOCK_NON_BLOCKING);
	g_tConnecting = g_tSocket != -1;
}

transport_close_retry(Float:now)
{
	transport_close();
	g_tRetryAt = now + 0.5;
}

transport_close()
{
	if (g_tSocket != -1) socket_close(g_tSocket);
	g_tSocket = -1;
	g_tConnecting = false;
	g_tHandshaken = false;
	g_tInputLength = 0;
	g_tInputDeadline = 0.0;
	g_tInput[0] = 0;
	g_tOutput[0] = 0;
	g_tOutputOffset = 0;
	g_tInFlight = false;
	g_tQuitAfterWrite = false;
	g_tCommand = V2CommandNone;
	v2_on_transport_closed();
}

transport_read()
{
	diagnostics_v2_mark(V2TimingInputPoll, get_gametime());
	new bytes[128];
	new count = socket_recv(g_tSocket, bytes, charsmax(bytes));
	if (count <= 0)
	{
		transport_close_retry(get_gametime());
		return;
	}
	diagnostics_v2_mark(V2TimingInputRead, get_gametime());
	for (new i = 0; i < count; ++i)
	{
		new ch = bytes[i];
		if (ch == '^n')
		{
			g_tInput[g_tInputLength] = 0;
			g_tInputLength = 0;
			g_tInputDeadline = 0.0;
			if (g_tInFlight || !transport_handle_line())
			{
				server_print("[training_v2] TCP rejected frame/busy=%d pending=%d", g_tInFlight, _:g_tCommand);
				transport_close_retry(get_gametime());
				return;
			}
		}
		else if (ch < 32 || ch > 126 || g_tInputLength >= TRAINING_LINE_MAX - 1)
		{
			transport_close_retry(get_gametime());
			return;
		}
		else
		{
			if (!g_tInputLength) g_tInputDeadline = get_gametime() + 3.0;
			g_tInput[g_tInputLength++] = ch;
		}
	}
	// A second request already buffered behind the first one is protocol pipelining.
	if (g_tOutput[0] && g_tInputLength)
		transport_close_retry(get_gametime());
}

bool:transport_handle_line()
{
	new token[5][TRAINING_TOKEN_MAX + 1], count;
	if (!g_tHandshaken)
	{
		if (!training_split_tokens(g_tInput, token, count, 5)) return false;
		if (count != 2 || !equal(token[0], "HELLO") || strlen(token[1]) != TRAINING_SESSION_LEN)
			return false;
		if (!telemetry_begin_session(token[1])) return false;
		v2_on_session_started(get_gametime());
		new response[48];
		formatex(response, charsmax(response), "HELLO_OK %s^n", token[1]);
		g_tHandshaken = true;
		g_tDeadline = get_gametime() + 30.0;
		transport_queue(response);
		return true;
	}
	if (g_tCommand != V2CommandNone) return false;
	if (!training_split_tokens(g_tInput, token, count, 5))
		return transport_error("INVALID");
	if (count <= 0) return false;
	diagnostics_v2_begin_request(token[0]);
	if (equal(token[0], "TIMINGDUMP"))
	{
		if (count != 1) return transport_error("INVALID");
		if (!g_tDiagnosticEnabled) return transport_error("UNSUPPORTED");
		diagnostics_v2_dump(g_tDiagnosticPath);
		transport_queue("DIAG DUMPED^n");
		return true;
	}
	if (equal(token[0], "STATUS"))
	{
		if (count != 1) return transport_error("INVALID");
		transport_status();
		return true;
	}
	if (equal(token[0], "PREPARE"))
	{
		if (count != 1) return transport_error("INVALID");
		if (!v2_dispatch_prepare()) return transport_error("PHASE");
		transport_status();
		return true;
	}
	if (equal(token[0], "RESET"))
	{
		new TrainingMode:mode, scenario, bool:custom;
		new Float:yaw, Float:pitch;
		if (!training_parse_reset(g_tInput, mode, scenario, custom, yaw, pitch))
			return transport_error("INVALID");
		new Float:gameNow = get_gametime();
		if (!v2_dispatch_reset(mode, scenario, custom, yaw, pitch, gameNow))
			return transport_error("NOT_READY");
		return true;
	}
	if (equal(token[0], "START"))
	{
		if (count != 1) return transport_error("INVALID");
		if (!v2_dispatch_start(get_gametime())) return transport_error("PHASE");
		return true;
	}
	if (equal(token[0], "CONTROL"))
	{
		new action;
		if (count != 2 || !training_parse_uint(token[1], action)) return transport_error("INVALID");
		if (!v2_dispatch_control(action, get_gametime())) return transport_error("CONTROL");
		return true;
	}
	if (equal(token[0], "SAMPLE"))
	{
		if (count != 1) return transport_error("INVALID");
		diagnostics_v2_mark(V2TimingSampleParsed, get_gametime());
		if (episode_phase() == EpisodeAborted) return transport_error("ABORTED");
		new payload[TRAINING_LINE_MAX + 1];
		if (!telemetry_read_latest(payload, charsmax(payload))) return transport_error("NOT_READY");
		transport_queue(payload);
		return true;
	}
	if (equal(token[0], "STOP"))
	{
		if (count != 1) return transport_error("INVALID");
		v2_dispatch_stop();
		transport_queue("OK STOP^n");
		return true;
	}
	if (equal(token[0], "QUIT"))
	{
		if (count != 1) return transport_error("INVALID");
		v2_dispatch_quit();
		transport_queue("OK QUIT^n");
		g_tQuitAfterWrite = true;
		return true;
	}
	return transport_error("COMMAND");
}

bool:transport_error(const code[])
{
	if (g_tSocket == -1) return false;
	new phase[20], response[64];
	transport_phase_name(phase, charsmax(phase));
	formatex(response, charsmax(response), "ERR %s %s %d^n", code, phase, episode_id());
	transport_queue(response);
	return true;
}

transport_defer(V2Command:command, Float:deadline)
{
	g_tCommand = command;
	g_tDeadline = deadline;
}

transport_status()
{
	new phase[20], response[96], ready = (engine_is_prepared() && engine_entities_ready()) ? 1 : 0;
	transport_phase_name(phase, charsmax(phase));
	formatex(response, charsmax(response), "STATUS %s %d %d %s^n", phase, ready,
		episode_id(), g_v2Reason[0] ? g_v2Reason : "NONE");
	transport_queue(response);
}

transport_phase_name(output[], length)
{
	switch (episode_phase())
	{
		case EpisodeUnavailable: copy(output, length, "UNAVAILABLE");
		case EpisodeResetting: copy(output, length, "RESETTING");
		case EpisodeReady: copy(output, length, "READY");
		case EpisodeRunning: copy(output, length, "RUNNING");
		case EpisodeTerminal: copy(output, length, "TERMINAL");
		case EpisodeAborted: copy(output, length, "ABORTED");
	}
}

transport_complete(error)
{
	if (g_tCommand == V2CommandNone) return;
	if (error)
	{
		transport_error("ABORTED");
		g_tCommand = V2CommandNone;
		return;
	}
	new payload[TRAINING_LINE_MAX + 1];
	if (!telemetry_read_latest(payload, charsmax(payload)))
	{
		transport_error("NOT_READY");
		g_tCommand = V2CommandNone;
		return;
	}
	transport_queue(payload);
	g_tCommand = V2CommandNone;
}

transport_queue(const response[])
{
	if (g_tOutput[0])
	{
		server_print("[training_v2] TCP response collision.");
		transport_close_retry(get_gametime());
		return;
	}
	new length = strlen(response);
	if (length <= 0 || length > TRAINING_LINE_MAX || response[length - 1] != '^n')
	{
		transport_close_retry(get_gametime());
		return;
	}
	copy(g_tOutput, charsmax(g_tOutput), response);
	g_tOutputOffset = 0;
	g_tInFlight = true;
	g_tDeadline = get_gametime() + 3.0;
	diagnostics_v2_mark(V2TimingSerialized, get_gametime());
}

transport_flush()
{
	if (!g_tOutput[0] || !socket_is_writable(g_tSocket, 0)) return;
	new length = strlen(g_tOutput);
	new sent = socket_send(g_tSocket, g_tOutput[g_tOutputOffset], length - g_tOutputOffset);
	new previousOffset = g_tOutputOffset;
	new TrainingWriteProgress:progress = training_advance_write(sent, length, g_tOutputOffset);
	if (progress == TrainingWriteFailed)
	{
		transport_close_retry(get_gametime());
		return;
	}
	if (previousOffset == 0) diagnostics_v2_mark(V2TimingQueueWriteFirst, get_gametime());
	if (progress == TrainingWriteComplete)
	{
		diagnostics_v2_mark(V2TimingQueueWriteFull, get_gametime());
		g_tOutput[0] = 0;
		g_tOutputOffset = 0;
		g_tInFlight = false;
		if (g_tQuitAfterWrite)
			transport_close_retry(get_gametime());
	}
}
