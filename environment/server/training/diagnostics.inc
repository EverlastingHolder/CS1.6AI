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
