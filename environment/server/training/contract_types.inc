// M-1.4.4 contract core. Kept separate from legacy migration globals.
#define TRAINING_ATTEMPT_MS 3200
#define TRAINING_ID_MAX 2147483647
#define TRAINING_SESSION_LEN 32
#define TRAINING_LINE_MAX 512
#define TRAINING_TOKEN_MAX 64

enum TrainingWriteProgress
{
	TrainingWriteFailed,
	TrainingWritePartial,
	TrainingWriteComplete
}

TrainingWriteProgress:training_advance_write(sent, length, &offset)
{
	if (length <= 0 || length > TRAINING_LINE_MAX || offset < 0 || offset >= length
		|| sent <= 0 || sent > length - offset)
		return TrainingWriteFailed;
	offset += sent;
	return offset == length ? TrainingWriteComplete : TrainingWritePartial;
}

enum TrainingTimeDomainEvent
{
	TrainingTimeValid,
	TrainingTimeExhausted,
	TrainingTimeBlocked,
	TrainingTimeRecovered
}

// Once exhausted, keep transport stopped until the engine exposes a valid
// domain again (normally map/server restart). Do not retry every server frame.
TrainingTimeDomainEvent:training_check_time_domain(Float:now, &bool:blocked)
{
	if (!(now >= 0.0 && now < 2000000.0))
	{
		if (blocked) return TrainingTimeBlocked;
		blocked = true;
		return TrainingTimeExhausted;
	}
	if (blocked)
	{
		blocked = false;
		return TrainingTimeRecovered;
	}
	return TrainingTimeValid;
}

enum EpisodePhase
{
	EpisodeUnavailable,
	EpisodeResetting,
	EpisodeReady,
	EpisodeRunning,
	EpisodeTerminal,
	EpisodeAborted
}

enum TrainingMode
{
	TrainingNormal,
	TrainingHead,
	TrainingHeadX
}

enum V2Command
{
	V2CommandNone,
	V2CommandReset,
	V2CommandStart,
	V2CommandControl
}

enum V2TimingEvent
{
	V2TimingFrameEnter = 1,
	V2TimingInputPoll,
	V2TimingInputRead,
	V2TimingParse,
	V2TimingStepAccepted,
	V2TimingStuffCmdSent,
	V2TimingResetTarget,
	V2TimingFirstIntegrate,
	V2TimingCmdStart,
	V2TimingPostThinkAck,
	V2TimingPostThinkApplied,
	V2TimingSampleParsed,
	V2TimingSnapshot,
	V2TimingSerialized,
	V2TimingQueueWriteFirst,
	V2TimingQueueWriteFull,
	V2TimingDumpBegin,
	V2TimingDumpEnd,
	V2TimingControlAccepted,
	V2TimingStartAccepted
}

// Pure clock predicate: the caller supplies both clocks so tests can model a
// stalled PostThink without reading live engine time or fabricating a SNAP.
bool:training_watchdog_expired(Float:now, Float:lastPostThink, Float:timeout)
{
	return now >= lastPostThink && timeout > 0.0 && now - lastPostThink >= timeout;
}

training_control_rates(TrainingMode:mode, Float:configuredYaw, Float:configuredPitch,
	&Float:yawRate, &Float:pitchRate)
{
	yawRate = mode == TrainingHeadX ? configuredPitch : configuredYaw;
	pitchRate = mode == TrainingNormal ? configuredYaw : configuredPitch;
}
