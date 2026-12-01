#include <amxmodx>
#include <cstrike>
#include <fakemeta>
#include <hamsandwich>
#include <sockets>
#include <xs>

#define TRAINING_MAP "cs_counterstrafe"
#define PLAYER_X -128.0
#define PLAYER_Y 0.0
#define PLAYER_Z 36.0
#define TURN_RATE 60.0
#define TORSO_BELOW_EYE 10.0
#define TIMING_CAPACITY 32768

enum TimingRequestKind
{
	TimingNone,
	TimingStatus,
	TimingReset,
	TimingStep,
	TimingSample,
	TimingDump
}

enum TimingEvent
{
	TimingFrameEnter = 1,
	TimingInputPoll,
	TimingInputRead,
	TimingParse,
	TimingStepAccepted,
	TimingStuffCmdSent,
	TimingResetTarget,
	TimingFirstIntegrate,
	TimingCmdStart,
	TimingPostThinkAck,
	TimingPostThinkApplied,
	TimingSampleParsed,
	TimingSnapshot,
	TimingSerialized,
	TimingQueueWriteFirst,
	TimingQueueWriteFull,
	TimingDumpBegin,
	TimingDumpEnd
}

enum RequestKind
{
	RequestNone,
	RequestStatus,
	RequestReset,
	RequestStep,
	RequestSample,
	RequestAim
}

new g_client, g_target, g_socket = -1, g_port;
new bool:g_connecting;
new Float:g_retryAt, g_inputLine[96], g_inputLength, g_output[192], g_outputOffset;
new RequestKind:g_request;
new g_action, g_scenario, g_rawHitgroup;
new bool:g_commandSeen;
new bool:g_headMode;
new bool:g_customResetView;
new Float:g_resetYaw, Float:g_resetPitch;
new g_commandSerial, g_pendingCommandSerial;
new bool:g_trialStarted;
new Float:g_trialStartTime, Float:g_lastFrameTime;
new g_lastScoredMs;
new g_legsMs, g_bodyMs, g_headMs, g_missMs;
new bool:g_reportMiss;
new g_headStreakMs, g_longestHeadMs;
new Float:g_view[3];
new g_trace;
new bool:g_timingEnabled;
new g_timingToken[32];
new g_timingPath[260];
new g_timingFrameSerial, g_timingRequestSerial, g_timingActiveRequest;
new TimingRequestKind:g_timingActiveKind;
new bool:g_timingFirstIntegratePending;
new g_timingCount, g_timingWritten, g_timingOverflow;
new g_timingRequest[TIMING_CAPACITY];
new g_timingMeta[TIMING_CAPACITY];
new g_timingFrame[TIMING_CAPACITY];
new g_timingClockRaw[TIMING_CAPACITY];
new Float:g_timingGameTime[TIMING_CAPACITY];
new Float:g_timingYaw[TIMING_CAPACITY];
new Float:g_timingPitch[TIMING_CAPACITY];
new Float:g_timingOriginX[TIMING_CAPACITY];
new Float:g_timingOriginY[TIMING_CAPACITY];
new Float:g_timingOriginZ[TIMING_CAPACITY];
new Float:g_timingVelocityX[TIMING_CAPACITY];
new Float:g_timingVelocityY[TIMING_CAPACITY];
new Float:g_timingVelocityZ[TIMING_CAPACITY];
new g_outputTimingRequest;
new bool:g_timingCmdStartMarked;
new bool:g_diagnosticClientControl;
new bool:g_diagnosticDirectControl;
new bool:g_diagnosticDirectMovement;
new bool:g_directMovementActive;
new g_diagnosticAction;
new Float:g_diagnosticYawRate = TURN_RATE;
new Float:g_diagnosticPitchRate = 16.0;

