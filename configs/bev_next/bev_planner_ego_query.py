_base_ = './bev_planner.py'

# Ego state conditions the planning query after Command MLN.
model = dict(
    with_ego_status=False,
    planner_head=dict(
        with_ego_status=True,
        ego_status_fusion='query',
    ),
)
