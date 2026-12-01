#define V2_TIMING_CAPACITY 32768
new g_d2Count, g_d2Written, g_d2Overflow, g_d2Request;
new g_d2RequestIds[V2_TIMING_CAPACITY], g_d2Events[V2_TIMING_CAPACITY];
new g_d2Frames[V2_TIMING_CAPACITY], g_d2Actions[V2_TIMING_CAPACITY], g_d2Clock[V2_TIMING_CAPACITY];
new Float:g_d2Time[V2_TIMING_CAPACITY], Float:g_d2Yaw[V2_TIMING_CAPACITY], Float:g_d2Pitch[V2_TIMING_CAPACITY];
new Float:g_d2Origin[3][V2_TIMING_CAPACITY], Float:g_d2Velocity[3][V2_TIMING_CAPACITY];
new g_d2RequestKind[16], g_d2Kinds[V2_TIMING_CAPACITY];

diagnostics_v2_begin_request(const command[])
{
	++g_d2Request;
	if (equal(command, "RESET")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "RESET");
	else if (equal(command, "START")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "START");
	else if (equal(command, "CONTROL")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "CONTROL");
	else if (equal(command, "PREPARE")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "PREPARE");
	else if (equal(command, "SAMPLE")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "SAMPLE");
	else if (equal(command, "TIMINGDUMP")) copy(g_d2RequestKind, charsmax(g_d2RequestKind), "TIMINGDUMP");
	else copy(g_d2RequestKind, charsmax(g_d2RequestKind), "STATUS");
	diagnostics_v2_mark(V2TimingParse, get_gametime());
}

diagnostics_v2_mark(V2TimingEvent:event, Float:time)
{
	if (!g_v2TimingEnabled) return;
	if (g_d2Count >= V2_TIMING_CAPACITY)
	{
		++g_d2Overflow;
		return;
	}
	new i = g_d2Count++;
	g_d2RequestIds[i] = g_d2Request;
	g_d2Events[i] = _:event;
	if (equal(g_d2RequestKind, "RESET")) g_d2Kinds[i] = 1;
	else if (equal(g_d2RequestKind, "START")) g_d2Kinds[i] = 2;
	else if (equal(g_d2RequestKind, "SAMPLE")) g_d2Kinds[i] = 3;
	else if (equal(g_d2RequestKind, "TIMINGDUMP")) g_d2Kinds[i] = 4;
	else if (equal(g_d2RequestKind, "CONTROL")) g_d2Kinds[i] = 5;
	else if (equal(g_d2RequestKind, "PREPARE")) g_d2Kinds[i] = 6;
	else g_d2Kinds[i] = 0;
	g_d2Frames[i] = g_v2Frame;
	g_d2Actions[i] = g_v2Action;
	g_d2Clock[i] = tickcount();
	g_d2Time[i] = time;
	g_d2Yaw[i] = g_v2Applied[1];
	g_d2Pitch[i] = g_v2Applied[0];
	if (event == V2TimingResetTarget)
	{
		g_d2Yaw[i] = g_v2Desired[1];
		g_d2Pitch[i] = g_v2Desired[0];
	}
	for (new axis = 0; axis < 3; ++axis)
	{
		g_d2Origin[axis][i] = 0.0;
		g_d2Velocity[axis][i] = 0.0;
	}
	if (event == V2TimingPostThinkApplied && engine_entities_ready())
	{
		new Float:origin[3], Float:velocity[3];
		pev(g_v2Client, pev_origin, origin);
		pev(g_v2Client, pev_velocity, velocity);
		for (new axis = 0; axis < 3; ++axis)
		{
			g_d2Origin[axis][i] = origin[axis];
			g_d2Velocity[axis][i] = velocity[axis];
		}
	}
}

diagnostics_v2_dump(const path[])
{
	if (!g_v2TimingEnabled) return;
	diagnostics_v2_mark(V2TimingDumpBegin, get_gametime());
	new file = fopen(path, "a");
	if (!file)
	{
		server_print("[training_v2] Could not open timing dump: %s", path);
		return;
	}
	if (!g_d2Written)
		fprintf(file, "request_id,request_kind,event,server_frame,action,yaw,pitch,get_gametime_seconds,tickcount_raw,origin_x,origin_y,origin_z,velocity_x,velocity_y,velocity_z^n");
	new requestName[16], eventName[24];
	for (new i = g_d2Written; i < g_d2Count; ++i)
	{
		diagnostics_v2_request_name(g_d2Kinds[i], requestName, charsmax(requestName));
		diagnostics_v2_event_name(V2TimingEvent:g_d2Events[i], eventName, charsmax(eventName));
		fprintf(file, "%d,%s,%s,%d,%d,%.3f,%.3f,%.6f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f^n",
			g_d2RequestIds[i], requestName, eventName, g_d2Frames[i], g_d2Actions[i],
			g_d2Yaw[i], g_d2Pitch[i], g_d2Time[i], g_d2Clock[i],
			g_d2Origin[0][i], g_d2Origin[1][i], g_d2Origin[2][i],
			g_d2Velocity[0][i], g_d2Velocity[1][i], g_d2Velocity[2][i]);
	}
	fclose(file);
	g_d2Written = g_d2Count;
	diagnostics_v2_mark(V2TimingDumpEnd, get_gametime());
	server_print("[training_v2] Timing dump wrote %d rows to %s (overflow=%d).", g_d2Written, path, g_d2Overflow);
}

diagnostics_v2_request_name(kind, output[], length)
{
	switch (kind)
	{
		case 1: copy(output, length, "RESET");
		case 2: copy(output, length, "START");
		case 3: copy(output, length, "SAMPLE");
		case 4: copy(output, length, "TIMINGDUMP");
		case 5: copy(output, length, "CONTROL");
		case 6: copy(output, length, "PREPARE");
		default: copy(output, length, "STATUS");
	}
}

diagnostics_v2_event_name(V2TimingEvent:event, output[], length)
{
	switch (event)
	{
		case V2TimingFrameEnter: copy(output, length, "FRAME_ENTER");
		case V2TimingInputPoll: copy(output, length, "INPUT_POLL");
		case V2TimingInputRead: copy(output, length, "INPUT_READ");
		case V2TimingParse: copy(output, length, "PARSE");
		case V2TimingStepAccepted: copy(output, length, "STEP_ACCEPTED");
		case V2TimingStuffCmdSent: copy(output, length, "STUFF_CMD_SENT");
		case V2TimingResetTarget: copy(output, length, "RESET_TARGET");
		case V2TimingFirstIntegrate: copy(output, length, "FIRST_INTEGRATE");
		case V2TimingCmdStart: copy(output, length, "CMDSTART");
		case V2TimingPostThinkAck: copy(output, length, "POSTTHINK_ACK");
		case V2TimingPostThinkApplied: copy(output, length, "POSTTHINK_APPLIED");
		case V2TimingSampleParsed: copy(output, length, "SAMPLE_PARSED");
		case V2TimingSnapshot: copy(output, length, "SNAPSHOT");
		case V2TimingSerialized: copy(output, length, "SERIALIZED");
		case V2TimingQueueWriteFirst: copy(output, length, "SOCKET_WRITE_FIRST");
		case V2TimingQueueWriteFull: copy(output, length, "SOCKET_WRITE_FULL");
		case V2TimingDumpBegin: copy(output, length, "DUMP_BEGIN");
		case V2TimingDumpEnd: copy(output, length, "DUMP_END");
		case V2TimingControlAccepted: copy(output, length, "CONTROL_ACCEPTED");
		case V2TimingStartAccepted: copy(output, length, "START_ACCEPTED");
		default: copy(output, length, "UNKNOWN");
	}
}
