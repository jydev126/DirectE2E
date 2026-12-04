_base_ = './bev_planner_ppu4.py'

# Storage and sampler policy only. Select the checkpoint with --resume-from.
# EMA elapsed updates are derived from runner.iter; --ema-checkpoint restores
# a matching EMA when available, otherwise it starts from the resumed raw model.
data = dict(train=dict(serialized_infos=True),
            val=dict(serialized_infos=True), test=dict(serialized_infos=True))
resume_sampler_progress = True
