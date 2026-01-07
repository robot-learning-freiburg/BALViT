import os
from datetime import datetime
from contextlib import contextmanager

import wandb


@contextmanager
def wandb_run(project_name, exp_id, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    run = wandb.init(
        project=project_name,
        sync_tensorboard=True,
        settings=wandb.Settings(start_method='fork'),
        group=exp_id,
        dir=str(output_dir),
    )

    try:
        yield run
    finally:
        print("Closing wandb run")
        run.finish()


def get_distributed_training_grouping(group_key: str = "WANDB_RUN_GROUP", timeframe_s: int = 3):
    current_ts = int(datetime.now().timestamp())
    last_run_group = os.environ.get(group_key, None)
    if last_run_group is None or current_ts - int(last_run_group) > timeframe_s:
        # This is the first run in the group, so we create a new group.
        os.environ[group_key] = str(current_ts)

    return os.environ[group_key]
