"""Compatibility imports and CLI for the shared Zone A model trainer."""

from src.training import trainer_zone_a_new as _trainer

ArmAdapter = _trainer.ModelAdapter
ArmTrainer = _trainer.ModelTrainer
ExampleProvider = _trainer.ExampleProvider
Prepared = _trainer.Prepared
RunResult = _trainer.RunResult
WorkflowConfig = _trainer.WorkflowConfig
WorkflowError = _trainer.WorkflowError
CheckpointMismatchError = _trainer.CheckpointMismatchError
ExampleRejected = _trainer.ExampleRejected
Interrupted = _trainer.Interrupted
NonFiniteGradientError = _trainer.NonFiniteGradientError
NothingToTrainError = _trainer.NothingToTrainError

CHECKPOINT_SCHEMA = _trainer.CHECKPOINT_SCHEMA
CONNECTOR_GROUP = _trainer.CONNECTOR_GROUP
LOG_FILE = _trainer.LOG_FILE
MATCHED_FIELDS = _trainer.MATCHED_FIELDS
META_FILE = _trainer.META_FILE
PLAN_FILE = _trainer.PLAN_FILE
RUN_FILE = _trainer.RUN_FILE
RUN_SCHEMA = _trainer.RUN_SCHEMA
STATE_FILE = _trainer.STATE_FILE

build_adapter = _trainer.build_adapter
build_plan = _trainer.build_plan
build_provider = _trainer.build_provider
build_streams = _trainer.build_streams
canonical_json = _trainer.canonical_json
check_matched = _trainer.check_matched
check_same_data = _trainer.check_same_data
copy_config = _trainer.copy_config
cosine_schedule = _trainer.cosine_schedule
digest_of = _trainer.digest_of
excluded_tasks = _trainer.excluded_tasks
iter_arm_configs = _trainer.iter_arm_configs
load_config = _trainer.load_config
load_manifest = _trainer.load_manifest
main = _trainer.main
read_config_file = _trainer.read_config_file
trace_fingerprint = _trainer.trace_fingerprint
train = _trainer.train
verify_trace_dir = _trainer.verify_trace_dir

_resolve = _trainer._resolve
_text_route_mixture = _trainer._text_route_mixture
load_arm_mixture = _trainer.load_arm_mixture
nn = _trainer.nn

if __name__ == "__main__":
    raise SystemExit(main())
