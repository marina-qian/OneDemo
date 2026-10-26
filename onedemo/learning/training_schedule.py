"""Training-component and exploration schedules for constrained Option-PPO."""


VALID_TRAIN_COMPONENTS = ("auto", "segmentation", "warp", "alternating")


def validate_training_schedule(args):
    component = str(args.train_component)
    if component not in VALID_TRAIN_COMPONENTS:
        raise ValueError(
            "train_component must be one of {}".format(VALID_TRAIN_COMPONENTS)
        )
    for name in (
        "frozen_warp_rollout_mode",
        "alternating_warmup_frozen_warp_rollout_mode",
    ):
        if getattr(args, name) not in {"mean", "sample"}:
            raise ValueError("{} must be 'mean' or 'sample'".format(name))
    if args.alternating_warmup_seg_updates < 0:
        raise ValueError("alternating_warmup_seg_updates must be non-negative")
    if args.alternating_seg_updates < 0 or args.alternating_warp_updates < 0:
        raise ValueError(
            "alternating_seg_updates and alternating_warp_updates must be non-negative"
        )
    if args.alternating_seg_updates_final < -1:
        raise ValueError("alternating_seg_updates_final must be -1 or non-negative")
    if not 0.0 <= args.alternating_seg_decay_frac <= 1.0:
        raise ValueError("alternating_seg_decay_frac must be in [0, 1]")
    if component == "alternating":
        if args.alternating_seg_updates + args.alternating_warp_updates <= 0:
            raise ValueError(
                "alternating requires a non-empty segmentation/warp cycle"
            )
        if (
            args.alternating_seg_updates_final >= 0
            and args.alternating_seg_updates_final
            + args.alternating_warp_updates
            <= 0
        ):
            raise ValueError("alternating schedule must end with a non-empty cycle")
    if not 0.0 <= args.explore_eps_start <= 1.0:
        raise ValueError("explore_eps_start must be in [0, 1]")
    if not 0.0 <= args.explore_eps_end <= 1.0:
        raise ValueError("explore_eps_end must be in [0, 1]")
    if not 0.0 <= args.explore_anneal_frac <= 1.0:
        raise ValueError("explore_anneal_frac must be in [0, 1]")


def alternating_schedule_counts(args, update):
    """Return the active segmentation and warp run lengths for an update."""
    seg_updates = max(0, int(args.alternating_seg_updates))
    warp_updates = max(0, int(args.alternating_warp_updates))
    seg_updates_final = int(args.alternating_seg_updates_final)
    if seg_updates_final >= 0:
        warmup_updates = max(0, int(args.alternating_warmup_seg_updates))
        schedule_horizon = getattr(args, "schedule_num_updates", None)
        if schedule_horizon is None:
            schedule_horizon = args.num_updates
        post_warmup_updates = max(1, int(schedule_horizon) - warmup_updates)
        decay_updates = max(
            1,
            int(round(float(args.alternating_seg_decay_frac) * post_warmup_updates)),
        )
        if args.alternating_seg_decay_frac <= 0.0 or decay_updates <= 1:
            progress = 1.0
        else:
            elapsed = min(
                max(int(update) - warmup_updates - 1, 0),
                decay_updates - 1,
            )
            progress = elapsed / float(decay_updates - 1)
        seg_value = seg_updates + (seg_updates_final - seg_updates) * progress
        seg_updates = max(0, int(round(seg_value)))
    if seg_updates + warp_updates <= 0:
        raise ValueError("alternating schedule produced an empty cycle")
    return seg_updates, warp_updates


def active_train_component(args, update):
    """Resolve auto/fixed/alternating configuration for one PPO update."""
    component = str(args.train_component)
    if component != "alternating":
        return component
    warmup_updates = max(0, int(args.alternating_warmup_seg_updates))
    if int(update) <= warmup_updates:
        return "segmentation"
    seg_updates, warp_updates = alternating_schedule_counts(args, update)
    cycle = seg_updates + warp_updates
    position = (int(update) - warmup_updates - 1) % cycle
    return "segmentation" if position < seg_updates else "warp"


def frozen_residual_rollout_mode(args, update, active_component):
    """Choose mean/sample behavior for a residual frozen by segmentation."""
    if active_component != "segmentation":
        return str(args.frozen_warp_rollout_mode)
    if (
        args.train_component == "alternating"
        and int(update) <= max(0, int(args.alternating_warmup_seg_updates))
    ):
        return str(args.alternating_warmup_frozen_warp_rollout_mode)
    return str(args.frozen_warp_rollout_mode)


def exploration_epsilon(args, update):
    """Linearly anneal epsilon, then hold it at the configured endpoint."""
    schedule_horizon = getattr(args, "schedule_num_updates", None)
    if schedule_horizon is None:
        schedule_horizon = args.num_updates
    anneal_updates = max(1, int(args.explore_anneal_frac * schedule_horizon))
    fraction = min(1.0, (int(update) - 1) / float(anneal_updates))
    return args.explore_eps_start + (
        args.explore_eps_end - args.explore_eps_start
    ) * fraction


def set_component_requires_grad(agent, component):
    """Apply RoboDex's component-specific parameter freezing."""
    if component not in {"auto", "segmentation", "warp"}:
        raise ValueError("unsupported active train component {!r}".format(component))
    for parameter in agent.manager.parameters():
        parameter.requires_grad_(True)
    if component == "warp":
        frozen_modules = (
            agent.manager.net,
            agent.manager.transform_head,
            agent.manager.duration_head,
        )
        if getattr(agent.manager, "num_demo_ids", 0) > 0:
            frozen_modules = frozen_modules + (agent.manager.demo_embedding,)
        for module in frozen_modules:
            for parameter in module.parameters():
                parameter.requires_grad_(False)
    elif component == "segmentation" and agent.manager.residual_dim > 0:
        for parameter in agent.manager.residual_head.parameters():
            parameter.requires_grad_(False)
        agent.manager.residual_logstd.requires_grad_(False)
