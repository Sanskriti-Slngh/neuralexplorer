"""Dataset config for srsi-env-p0-v1 (Task 5A pilot), consumed by srsi_data.loader / evaluator."""
DATASET_VERSION = "srsi-env-p0-v1"
TRAINABLE = {("train", "train")}
SEALED_SPLITS = {"eval"}           # independent evaluation pool: sealed, not to be scored by trained models
FEEDBACK = {}
DEFAULT_FEEDBACK = "none"          # dev diagnostics: scores only through the evaluator control port
