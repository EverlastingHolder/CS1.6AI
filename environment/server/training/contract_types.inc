// M-1.4.4 contract core. Kept separate from legacy migration globals.
#define TRAINING_ATTEMPT_MS 3200
#define TRAINING_ID_MAX 2147483647
#define TRAINING_SESSION_LEN 32
#define TRAINING_LINE_MAX 512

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
