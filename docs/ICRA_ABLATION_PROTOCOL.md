# ICRA ablation protocol

The paper experiment is limited to validating the contribution of the
continuous, time-hysteretic struggle gate as a whole. It does not separately
claim or ablate the internal terms of the support reward.

All learned methods use the same robot, composite terrain, reset distribution,
261-dimensional observation, PPO network and hyperparameters, 130 s horizon,
environment count and training budget.

## Main comparison

| Method | Policy actions | Work-device assistance |
|---|---:|---|
| Chassis PPO (`chassis_only`) | 2 | Work device held at its default target |
| Ungated Joint PPO (`ungated_joint`) | 6 | All assistance terms use `reward_gate = 1` |
| SAGE (`sage`) | 6 | All assistance terms use the measured continuous gate `reward_gate = g_t` |

The primary ablation is the paired comparison between `ungated_joint` and
`sage`. Both retain the same outcome-coupled support reward: reward requires
the appropriate combination of obstruction gating, bucket contact, alignment,
and actual lift or goal-directed motion. The only experimental factor is
whether the obstruction gate is continuously open or supplied by HSE.

`chassis_only` is a capacity baseline showing what can be achieved without
work-device control. It is not part of the gate-only causal contrast.

## Fixed-policy batch evaluation

Freeze every selected checkpoint before evaluation. For every matched training
seed, evaluate `ungated_joint` and `sage` with deterministic mean actions on
the same test seeds. Each test seed must produce the same terrain, initial
position, initial yaw and velocity command for both methods, and only the first
complete episode from each parallel environment is recorded.

Do not select the best checkpoint or best training seed after observing test
performance. Predeclare checkpoint iteration, training seeds and test seeds.
Report seed-level results and paired scene-level differences.

The primary outcomes are completion rate, terrain-stage pass rates, completion
time and passage distance. Stability is reported as per-episode root-roll RMS.
Mechanism diagnostics are:

- non-struggling contact rate, measuring unnecessary dragging or support;
- effective-contact rate, measuring whether contact produces lift or forward motion;
- struggle-recovery rate, measuring completion of the detection-support-recovery chain.

Evidence for the gate is the joint pattern that SAGE improves completion or
recovery while reducing non-struggling contact and roll RMS relative to the
ungated policy. Invalid simulator or finite-terrain episodes remain auditable
and are excluded only according to the common evaluation protocol; timeouts
remain in the denominator.
