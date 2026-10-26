"""Simulator-independent decision-level Option-PPO components."""

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical, Normal

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard is optional for library use and tests
    SummaryWriter = None


def override_requests_session_user_agent(user_agent):
    """Set the User-Agent on requests sessions created after this call."""
    if user_agent is None:
        return
    user_agent = str(user_agent).strip()
    if not user_agent:
        raise ValueError("swanlab-user-agent must not be empty")

    import requests

    current_init = requests.Session.__init__
    original_init = getattr(
        current_init, "_option_ppo_original_init", current_init
    )

    def session_init_with_user_agent(session, *args, **kwargs):
        original_init(session, *args, **kwargs)
        session.headers["User-Agent"] = user_agent

    session_init_with_user_agent._option_ppo_original_init = original_init
    requests.Session.__init__ = session_init_with_user_agent


def pin_hostname_to_ip(hostname, ip_address):
    """Resolve one hostname to a specific IP without changing its TLS name."""
    if ip_address is None:
        return

    import ipaddress
    import socket

    hostname = str(hostname).strip().rstrip(".").lower()
    if not hostname:
        raise ValueError("hostname must not be empty")
    try:
        pinned_ip = str(ipaddress.ip_address(str(ip_address).strip()))
    except ValueError as exc:
        raise ValueError("swanlab-api-ip must be a valid IP address") from exc

    current_getaddrinfo = socket.getaddrinfo
    original_getaddrinfo = getattr(
        current_getaddrinfo,
        "_option_ppo_original_getaddrinfo",
        current_getaddrinfo,
    )

    def getaddrinfo_with_pinned_host(host, port, *args, **kwargs):
        results = original_getaddrinfo(host, port, *args, **kwargs)
        normalized_host = str(host).strip().rstrip(".").lower()
        if normalized_host != hostname:
            return results
        pinned_results = [
            result for result in results if result[4][0] == pinned_ip
        ]
        if not pinned_results:
            raise socket.gaierror(
                "pinned IP {} is not currently returned for {}".format(
                    pinned_ip, hostname
                )
            )
        return pinned_results

    getaddrinfo_with_pinned_host._option_ppo_original_getaddrinfo = (
        original_getaddrinfo
    )
    socket.getaddrinfo = getaddrinfo_with_pinned_host


class _ScalarLogger(object):
    """Small local adapter for the scalar API used by RoboDex's logger."""

    def __init__(self, writer=None, log_swanlab=False):
        self.writer = writer
        self.log_swanlab = bool(log_swanlab)
        self.swanlab = None
        if self.log_swanlab:
            try:
                import swanlab
            except ImportError as exc:
                raise RuntimeError(
                    "SwanLab tracking requested; install it with `pip install swanlab`"
                ) from exc
            self.swanlab = swanlab

    def add_scalar(self, name, value, step):
        if torch.is_tensor(value):
            value = value.detach().item()
        value = float(value)
        if self.swanlab is not None:
            self.swanlab.log({name: value}, step=int(step))
        if self.writer is not None:
            self.writer.add_scalar(name, value, step)

    def add_scalars(self, values, step):
        values = {
            name: float(value.detach().item() if torch.is_tensor(value) else value)
            for name, value in values.items()
        }
        if self.swanlab is not None:
            self.swanlab.log(values, step=int(step))
        if self.writer is not None:
            for name, value in values.items():
                self.writer.add_scalar(name, value, step)

    def close(self):
        if self.writer is not None:
            self.writer.close()


class PhaseManager(nn.Module):
    """Semi-MDP manager over transform, duration, residual, and value.

    The transform and duration policies share a two-layer trunk. The residual
    policy owns an additional MLP over ``[trunk_features, raw_observation]`` and
    has one Gaussian head and state-independent log standard deviation per
    transform.
    """

    def __init__(
        self,
        obs_dim,
        num_transforms,
        num_duration_bins,
        residual_dim=0,
        residual_logstd_init=-0.7,
        hidden_dim=256,
        num_arms=1,
        num_demo_ids=0,
        demo_embedding_dim=16,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.num_transforms = int(num_transforms)
        self.num_duration_bins = int(num_duration_bins)
        self.residual_dim = int(residual_dim)
        self.num_arms = int(num_arms)
        self.num_demo_ids = int(num_demo_ids)
        self.demo_embedding_dim = int(demo_embedding_dim)
        if self.num_arms <= 0:
            raise ValueError("num_arms must be positive")
        if self.num_demo_ids < 0:
            raise ValueError("num_demo_ids must be non-negative")
        if self.num_demo_ids > 0 and self.demo_embedding_dim <= 0:
            raise ValueError("demo_embedding_dim must be positive")
        trunk_input_dim = int(obs_dim)
        if self.num_demo_ids > 0:
            self.demo_embedding = nn.Embedding(
                self.num_demo_ids, self.demo_embedding_dim
            )
            nn.init.normal_(self.demo_embedding.weight, mean=0.0, std=0.02)
            trunk_input_dim += self.demo_embedding_dim
        self.net = nn.Sequential(
            nn.Linear(trunk_input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.transform_head = nn.Linear(hidden_dim, self.num_transforms)
        self.duration_head = nn.Linear(
            hidden_dim, self.num_arms * self.num_duration_bins
        )
        self.critic = nn.Linear(hidden_dim, 1)
        for head in (self.transform_head, self.duration_head):
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

        if self.residual_dim > 0:
            self.residual_head = nn.Sequential(
                nn.Linear(hidden_dim + obs_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, self.num_transforms * self.residual_dim),
            )
            nn.init.orthogonal_(self.residual_head[-1].weight, gain=0.01)
            nn.init.zeros_(self.residual_head[-1].bias)
            self.residual_logstd = nn.Parameter(
                torch.full(
                    (self.num_transforms, self.residual_dim),
                    float(residual_logstd_init),
                )
            )

    def _features(self, obs, demo_ids=None):
        if self.num_demo_ids > 0:
            if demo_ids is None:
                raise ValueError("demo_ids are required when demo embedding is enabled")
            demo_ids = demo_ids.long().reshape(-1)
            if demo_ids.shape[0] != obs.shape[0]:
                raise ValueError("demo_ids must contain one id per observation")
            if torch.any(demo_ids < 0) or torch.any(demo_ids >= self.num_demo_ids):
                raise IndexError("demo_ids contain an out-of-range id")
            obs = torch.cat([obs, self.demo_embedding(demo_ids)], dim=-1)
        return self.net(obs)

    def forward(self, obs, demo_ids=None):
        features = self._features(obs, demo_ids)
        duration_logits = self.duration_head(features).view(
            -1, self.num_arms, self.num_duration_bins
        )
        if self.num_arms == 1:
            duration_logits = duration_logits[:, 0]
        return (
            self.transform_head(features),
            duration_logits,
            self.critic(features).squeeze(-1),
        )

    def _duration_dist_from_features(self, features, arm_ids=None):
        logits = self.duration_head(features).view(
            -1, self.num_arms, self.num_duration_bins
        )
        if arm_ids is None:
            if self.num_arms == 1:
                logits = logits[:, 0]
        else:
            arm_ids = arm_ids.long().reshape(-1)
            if arm_ids.shape[0] != logits.shape[0]:
                raise ValueError("arm_ids must contain one arm per observation")
            if torch.any(arm_ids < 0) or torch.any(arm_ids >= self.num_arms):
                raise IndexError("arm_ids contain an out-of-range arm")
            index = arm_ids.view(-1, 1, 1).expand(
                -1, 1, self.num_duration_bins
            )
            logits = logits.gather(1, index).squeeze(1)
        return Categorical(logits=logits)

    def duration_dist(self, obs, arm_ids=None, demo_ids=None):
        return self._duration_dist_from_features(
            self._features(obs, demo_ids), arm_ids
        )

    def dists(self, obs, arm_ids=None, demo_ids=None):
        features = self._features(obs, demo_ids)
        transform_logits = self.transform_head(features)
        duration_dist = self._duration_dist_from_features(features, arm_ids)
        value = self.critic(features).squeeze(-1)
        return (
            Categorical(logits=transform_logits),
            duration_dist,
            value,
        )

    def decision_dists(
        self,
        obs,
        arm_ids,
        transform_ids,
        demo_ids=None,
    ):
        """Build all distributions needed for one batch of phase decisions.

        Unlike separate calls to :meth:`duration_dist` and
        :meth:`residual_dist`, this evaluates the shared trunk only once. The
        transform IDs are supplied by the fixed task phase program; they are
        used only to select the matching residual head.
        """

        features = self._features(obs, demo_ids)
        duration_dist = self._duration_dist_from_features(features, arm_ids)
        value = self.critic(features).squeeze(-1)
        residual_dist = None
        if self.residual_dim > 0:
            residual_dist = self._residual_dist_from_features(
                features, obs, transform_ids
            )
        return duration_dist, residual_dist, value

    def _residual_dist_from_features(self, features, obs, transform):
        if self.residual_dim <= 0:
            raise RuntimeError("The residual head is disabled")
        mean = self.residual_head(torch.cat([features, obs], dim=-1))
        mean = mean.view(-1, self.num_transforms, self.residual_dim)
        index = transform.long().view(-1, 1, 1).expand(-1, 1, self.residual_dim)
        selected_mean = mean.gather(1, index).squeeze(1)
        selected_logstd = self.residual_logstd[transform.long()]
        return Normal(selected_mean, selected_logstd.exp())

    def residual_dist(self, obs, transform, demo_ids=None):
        """Gaussian over normalized residuals for the selected transform."""
        return self._residual_dist_from_features(
            self._features(obs, demo_ids), obs, transform
        )

    def evaluate_actions(
        self, obs, transform, duration, residual=None, arm_ids=None, demo_ids=None
    ):
        """Recompute action log probabilities, entropies, and values."""
        features = self._features(obs, demo_ids)
        transform_dist = Categorical(logits=self.transform_head(features))
        duration_dist = self._duration_dist_from_features(features, arm_ids)
        value = self.critic(features).squeeze(-1)
        schedule_logp = (
            transform_dist.log_prob(transform) + duration_dist.log_prob(duration)
        )
        schedule_entropy = transform_dist.entropy() + duration_dist.entropy()
        residual_logp = None
        residual_entropy = None
        if self.residual_dim > 0 and residual is not None:
            residual_dist = self._residual_dist_from_features(
                features, obs, transform
            )
            residual_logp = residual_dist.log_prob(residual).sum(-1)
            residual_entropy = residual_dist.entropy().sum(-1)
        return (
            schedule_logp,
            schedule_entropy,
            value,
            residual_logp,
            residual_entropy,
        )


class OptionPPOAgent(nn.Module):
    """RoboDex-compatible decision-level clipped-PPO agent."""

    def __init__(
        self,
        args,
        obs_dim,
        num_transforms,
        num_duration_bins,
        run_name,
        enable_logging=True,
        num_arms=1,
    ):
        super().__init__()
        self.args = args
        self.obs_dim = int(obs_dim)
        self.residual_dim = int(getattr(args, "residual_dim", 0))
        self.num_arms = int(num_arms)
        self.train_residual_only = bool(
            getattr(args, "train_residual_only", False)
        )
        self.manager = PhaseManager(
            obs_dim,
            num_transforms,
            num_duration_bins,
            residual_dim=self.residual_dim,
            residual_logstd_init=float(
                getattr(args, "residual_logstd_init", -0.7)
            ),
            hidden_dim=int(getattr(args, "hidden_dim", 256)),
            num_arms=self.num_arms,
            num_demo_ids=int(getattr(args, "num_demo_ids", 0)),
            demo_embedding_dim=int(getattr(args, "demo_embedding_dim", 16)),
        )

        if self.train_residual_only:
            if self.residual_dim <= 0:
                raise ValueError(
                    "train_residual_only requires residual_dim > 0"
                )
            frozen_modules = (
                self.manager.net,
                self.manager.transform_head,
                self.manager.duration_head,
            )
            if self.manager.num_demo_ids > 0:
                frozen_modules = frozen_modules + (self.manager.demo_embedding,)
            for module in frozen_modules:
                for parameter in module.parameters():
                    parameter.requires_grad_(False)
            trainable = [
                *self.manager.residual_head.parameters(),
                self.manager.residual_logstd,
                *self.manager.critic.parameters(),
            ]
        else:
            trainable = list(self.manager.parameters())
        self.optimizer = optim.Adam(
            trainable, lr=args.learning_rate, eps=1e-5
        )

        writer = None
        if enable_logging:
            if SummaryWriter is None:
                raise RuntimeError(
                    "TensorBoard is required when enable_logging=True"
                )
            writer = SummaryWriter(
                str(Path(getattr(args, "output_dir", "runs")) / str(run_name))
            )
            writer.add_text(
                "hyperparameters",
                "|param|value|\n|-|-|\n%s"
                % "\n".join(
                    "|{}|{}|".format(key, value)
                    for key, value in vars(args).items()
                ),
            )
        self.logger = _ScalarLogger(
            writer, log_swanlab=getattr(args, "track", False)
        )

        if getattr(args, "checkpoint", None):
            self.load(args.checkpoint)

    def load(self, path):
        payload = torch.load(
            path, map_location="cpu", weights_only=False
        )
        state = (
            payload["model"]
            if isinstance(payload, dict) and "model" in payload
            else payload
        )
        checkpoint_demo_indices = getattr(
            self.args, "checkpoint_demo_indices", None
        )
        if checkpoint_demo_indices is not None and "demo_embedding.weight" in state:
            state = dict(state)
            source_embedding = state["demo_embedding.weight"]
            indices = torch.as_tensor(
                checkpoint_demo_indices, dtype=torch.long, device=source_embedding.device
            )
            state["demo_embedding.weight"] = source_embedding.index_select(0, indices)
        current = self.manager.state_dict()
        skipped_shape = []
        filtered_state = {}
        for key, value in state.items():
            if key in current and tuple(current[key].shape) != tuple(value.shape):
                skipped_shape.append(
                    (key, tuple(value.shape), tuple(current[key].shape))
                )
                continue
            filtered_state[key] = value
        missing, unexpected = self.manager.load_state_dict(
            filtered_state, strict=False
        )
        residual_keys = [
            key for key in missing if key.startswith("residual_")
        ]
        if residual_keys:
            print(
                "loaded manager from {} (residual head fresh-initialized: {} tensors)".format(
                    path, len(residual_keys)
                )
            )
        else:
            print("loaded manager from {}".format(path))
        if skipped_shape:
            print(
                "  warning: skipped {} checkpoint tensors with incompatible shapes:".format(
                    len(skipped_shape)
                )
            )
            for key, old_shape, new_shape in skipped_shape:
                print(
                    "    {}: checkpoint {} -> current {}".format(
                        key, old_shape, new_shape
                    )
                )
        if unexpected:
            print(
                "  warning: unexpected keys in checkpoint ignored: {}".format(
                    unexpected
                )
            )
        return payload

    def save(self, model_path, **extra):
        model_path = Path(model_path)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model": self.manager.state_dict(),
            "obs_dim": self.obs_dim,
            "args": vars(self.args),
        }
        payload.update(extra)
        torch.save(payload, str(model_path))
        print("model saved to {}".format(model_path))

    def update(
        self,
        global_step,
        flat_obs,
        flat_trans,
        flat_dur,
        flat_res,
        flat_sched_logp,
        flat_res_logp,
        flat_returns,
        flat_adv,
        flat_mask,
        flat_duration_valid_bins=None,
        schedule_logp_mode="joint",
        train_component_override=None,
        flat_arm_ids=None,
        flat_demo_ids=None,
    ):
        """Run the RoboDex decision-level clipped-PPO update."""
        if schedule_logp_mode not in {"joint", "duration"}:
            raise ValueError(
                "schedule_logp_mode must be 'joint' or 'duration', got {!r}".format(
                    schedule_logp_mode
                )
            )
        args = self.args
        train_component = train_component_override or getattr(
            args, "train_component", "auto"
        )
        residual_only_update = (
            self.train_residual_only or train_component == "warp"
        )
        self.manager.train()
        residual_active = (
            self.residual_dim > 0
            and flat_res is not None
            and train_component != "segmentation"
        )
        if residual_only_update and not residual_active:
            raise ValueError(
                "Warp/residual-only PPO update requires residual actions"
            )
        total = flat_obs.shape[0]
        minibatch = max(1, total // args.num_minibatches)
        indices = torch.randperm(total, device=flat_obs.device)
        policy_loss_item = 0.0
        value_loss_item = 0.0
        entropy_item = 0.0
        residual_entropy_item = 0.0
        for _ in range(args.update_epochs):
            for start in range(0, total, minibatch):
                mb = indices[start : start + minibatch]
                mb_residual = flat_res[mb] if residual_active else None
                (
                    new_schedule_logp,
                    schedule_entropy,
                    new_value,
                    new_residual_logp,
                    residual_entropy,
                ) = self.manager.evaluate_actions(
                    flat_obs[mb],
                    flat_trans[mb],
                    flat_dur[mb],
                    residual=mb_residual,
                    arm_ids=(
                        flat_arm_ids[mb] if flat_arm_ids is not None else None
                    ),
                    demo_ids=(
                        flat_demo_ids[mb] if flat_demo_ids is not None else None
                    ),
                )
                if schedule_logp_mode == "duration":
                    duration_dist = self.manager.duration_dist(
                        flat_obs[mb],
                        flat_arm_ids[mb] if flat_arm_ids is not None else None,
                        flat_demo_ids[mb] if flat_demo_ids is not None else None,
                    )
                    if flat_duration_valid_bins is not None:
                        valid_bins = flat_duration_valid_bins[mb].long().clamp(
                            min=1, max=duration_dist.logits.shape[-1]
                        )
                        bin_ids = torch.arange(
                            duration_dist.logits.shape[-1],
                            device=duration_dist.logits.device,
                        )
                        valid_mask = (
                            bin_ids.unsqueeze(0) < valid_bins.unsqueeze(-1)
                        )
                        duration_dist = Categorical(
                            logits=duration_dist.logits.masked_fill(
                                ~valid_mask, -torch.inf
                            )
                        )
                    new_schedule_logp = duration_dist.log_prob(flat_dur[mb])
                    schedule_entropy = duration_dist.entropy()
                if residual_only_update:
                    new_logp = new_residual_logp
                    old_logp = flat_res_logp[mb]
                    entropy = residual_entropy
                    entropy_coef = float(
                        getattr(args, "residual_ent_coef", 0.0)
                    )
                elif residual_active:
                    new_logp = new_schedule_logp + new_residual_logp
                    old_logp = (
                        flat_sched_logp[mb] + flat_res_logp[mb]
                    )
                    entropy = schedule_entropy + residual_entropy
                    entropy_coef = args.ent_coef
                else:
                    new_logp = new_schedule_logp
                    old_logp = flat_sched_logp[mb]
                    entropy = schedule_entropy
                    entropy_coef = args.ent_coef
                ratio = (new_logp - old_logp).exp()
                policy_loss_1 = -flat_adv[mb] * ratio
                policy_loss_2 = -flat_adv[mb] * torch.clamp(
                    ratio, 1 - args.clip_coef, 1 + args.clip_coef
                )
                minibatch_mask = flat_mask[mb]
                denominator = minibatch_mask.sum().clamp(min=1.0)
                policy_loss = (
                    torch.max(policy_loss_1, policy_loss_2)
                    * minibatch_mask
                ).sum() / denominator
                entropy_loss = (entropy * minibatch_mask).sum() / denominator
                value_loss = (
                    (new_value - flat_returns[mb]).pow(2)
                    * minibatch_mask
                ).sum() / denominator
                loss = (
                    policy_loss
                    + args.vf_coef * value_loss
                    - entropy_coef * entropy_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.manager.parameters(), args.max_grad_norm
                )
                self.optimizer.step()
                policy_loss_item = float(policy_loss.detach().item())
                value_loss_item = float(value_loss.detach().item())
                entropy_item = float(entropy_loss.detach().item())
                if residual_entropy is not None:
                    residual_entropy_item = float(
                        (residual_entropy * minibatch_mask)
                        .sum()
                        .div(denominator)
                        .detach()
                        .item()
                    )

        self.logger.add_scalar(
            "charts/learning_rate",
            self.optimizer.param_groups[0]["lr"],
            global_step,
        )
        self.logger.add_scalar(
            "losses/policy_loss", policy_loss_item, global_step
        )
        self.logger.add_scalar(
            "losses/value_loss", value_loss_item, global_step
        )
        self.logger.add_scalar(
            "losses/entropy", entropy_item, global_step
        )
        if residual_active:
            self.logger.add_scalar(
                "residual/entropy", residual_entropy_item, global_step
            )
            self.logger.add_scalar(
                "residual/logstd_mean",
                float(self.manager.residual_logstd.mean().item()),
                global_step,
            )
        return {
            "policy_loss": policy_loss_item,
            "value_loss": value_loss_item,
            "entropy": entropy_item,
            "residual_entropy": residual_entropy_item,
        }

    def close(self):
        self.logger.close()
