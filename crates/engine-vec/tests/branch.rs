#![allow(clippy::unwrap_used, clippy::expect_used)]
//! D15: branch ordering, float bits, events and observations are independent
//! of worker count and agree with an envelope-fork, per-tick reference loop.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use engine_core::{
    ActionSpec, AdvanceOutcome, CoreError, EntityId, EnvError, ObservationSpec, SimEnv, SimEvent,
    Snapshotable, StepOutcome, WorldHash,
};
use engine_envs::{AnyEnv, EnvKind};
use engine_vec::{
    validate_until, Branch, BranchError, BranchInput, BranchResult, BranchRunner, DistanceTarget,
    EventKind, RolloutOptions, Segment, StopReason, TickedEvent, UntilCondition,
    MAX_UNTIL_CONDITIONS,
};

const K: usize = 16;
const T: usize = 50;

fn branches(root: &AnyEnv) -> Vec<Branch> {
    let agent = root.agent_entity(0).unwrap();
    (0..K)
        .map(|index| {
            let action = |tick: usize| {
                (0..root.action_spec().dim)
                    .map(|slot| ((index * 13 + tick * 7 + slot * 3) % 17) as f32 / 8.0 - 1.0)
                    .collect::<Vec<_>>()
            };
            let input = if index % 2 == 0 {
                BranchInput::Schedule(
                    (0..5)
                        .map(|segment| Segment {
                            action: action(segment),
                            ticks: (T / 5) as u64,
                        })
                        .collect(),
                )
            } else {
                BranchInput::Actions((0..T).map(action).collect())
            };
            let until = match index % 8 {
                0 => vec![],
                1 => vec![UntilCondition::Tick { value: 27 }],
                2 => vec![UntilCondition::Event {
                    event: EventKind::Collision,
                    entity: None,
                }],
                3 => vec![UntilCondition::Distance {
                    a: agent,
                    target: DistanceTarget::Entity(agent),
                    lte: 0.0,
                }],
                4 => vec![UntilCondition::RewardSum {
                    gte: Some(-100.0),
                    lte: Some(100.0),
                }],
                5 => vec![UntilCondition::Distance {
                    a: agent,
                    target: DistanceTarget::Point(root.entity_translation(agent).unwrap()),
                    lte: 100.0,
                }],
                6 => vec![
                    UntilCondition::Tick { value: 17 },
                    UntilCondition::RewardSum {
                        gte: None,
                        lte: Some(-1_000.0),
                    },
                ],
                _ => vec![
                    UntilCondition::Tick { value: 1 },
                    UntilCondition::Distance {
                        a: agent,
                        target: DistanceTarget::Entity(agent),
                        lte: 0.0,
                    },
                ],
            };
            Branch { input, until }
        })
        .collect()
}

fn manual_reason(env: &AnyEnv, conditions: &[UntilCondition], reward: f32) -> Option<StopReason> {
    let mut hits = Vec::new();
    for condition in conditions {
        let reason = match condition {
            UntilCondition::Event { event, entity } => {
                assert!(entity.is_none());
                if env.events().iter().any(|item| {
                    matches!(
                        (event, item),
                        (EventKind::Collision, SimEvent::Collision { .. })
                    )
                }) {
                    Some(StopReason::UntilEvent)
                } else {
                    None
                }
            }
            UntilCondition::Distance { a, target, lte } => {
                let a = env.entity_translation(*a).unwrap();
                let b = match target {
                    DistanceTarget::Entity(id) => env.entity_translation(*id).unwrap(),
                    DistanceTarget::Point(point) => *point,
                };
                let distance = (0..3).fold(0.0f64, |sum, component| {
                    let delta = f64::from(b[component]) - f64::from(a[component]);
                    sum + delta * delta
                });
                if distance <= f64::from(*lte) * f64::from(*lte) {
                    Some(StopReason::UntilDistance)
                } else {
                    None
                }
            }
            UntilCondition::RewardSum { gte, lte } => {
                if gte.is_none_or(|value| reward >= value)
                    && lte.is_none_or(|value| reward <= value)
                {
                    Some(StopReason::UntilRewardSum)
                } else {
                    None
                }
            }
            UntilCondition::Tick { value } => {
                if env.tick() >= *value {
                    Some(StopReason::UntilTick)
                } else {
                    None
                }
            }
        };
        if let Some(reason) = reason {
            hits.push(reason);
        }
    }
    [
        StopReason::UntilEvent,
        StopReason::UntilDistance,
        StopReason::UntilRewardSum,
        StopReason::UntilTick,
    ]
    .into_iter()
    .find(|reason| hits.contains(reason))
}

fn manual(root: &AnyEnv, branch: &Branch, options: &RolloutOptions) -> BranchResult {
    let sealed = root.snapshot().unwrap();
    let mut env = AnyEnv::from_snapshot(&sealed).unwrap();
    let segments = match &branch.input {
        BranchInput::Schedule(segments) => segments.clone(),
        BranchInput::Actions(actions) => actions
            .iter()
            .map(|action| Segment {
                action: action.clone(),
                ticks: 1,
            })
            .collect(),
    };
    let mut result = BranchResult {
        reward_sum: 0.0,
        discounted_return: 0.0,
        steps: 0,
        tick: root.tick(),
        terminated: false,
        truncated: false,
        stop_reason: StopReason::TicksExhausted,
        final_hash: None,
        events: Some(Vec::new()),
        events_truncated: false,
        final_obs: None,
        final_snapshot: None,
    };
    let mut discount = 1.0f64;
    'segments: for segment in segments {
        let mut reward = 0.0f32;
        for _ in 0..segment.ticks {
            let outcome = env.step(&segment.action).unwrap();
            reward += outcome.reward;
            result.discounted_return += discount * f64::from(outcome.reward);
            discount *= options.gamma;
            result.steps += 1;
            result.tick = outcome.tick;
            result.terminated = outcome.terminated;
            result.truncated = outcome.truncated;
            for event in env.events() {
                let events = result.events.as_mut().unwrap();
                if events.len() < options.max_events {
                    events.push(TickedEvent {
                        tick: outcome.tick,
                        event: event.clone(),
                    });
                } else {
                    result.events_truncated = true;
                }
            }
            let reason = manual_reason(&env, &branch.until, result.reward_sum + reward).or(
                if outcome.terminated {
                    Some(StopReason::Terminated)
                } else if outcome.truncated {
                    Some(StopReason::Truncated)
                } else {
                    None
                },
            );
            if let Some(reason) = reason {
                result.reward_sum += reward;
                result.stop_reason = reason;
                break 'segments;
            }
        }
        result.reward_sum += reward;
    }
    result.final_hash = Some(env.world_hash());
    result.final_obs = Some(env.observation().to_vec());
    result
}

fn u64_bytes(out: &mut Vec<u8>, value: u64) {
    out.extend(value.to_le_bytes());
}
fn f32_bytes(out: &mut Vec<u8>, value: f32) {
    out.extend(value.to_bits().to_le_bytes());
}

fn event_bytes(out: &mut Vec<u8>, event: &SimEvent) {
    match event {
        SimEvent::GoalReached { entity, target } => {
            out.push(0);
            u64_bytes(out, entity.raw());
            u64_bytes(out, target.raw());
        }
        SimEvent::Collision { entity, other } => {
            out.push(1);
            u64_bytes(out, entity.raw());
            u64_bytes(out, other.raw());
        }
        SimEvent::ResourceCollected {
            agent,
            resource,
            amount,
        } => {
            out.push(2);
            u64_bytes(out, agent.raw());
            u64_bytes(out, resource.raw());
            f32_bytes(out, *amount);
        }
        SimEvent::ResourceDeposited {
            agent,
            amount,
            team_total,
        } => {
            out.push(3);
            u64_bytes(out, agent.raw());
            f32_bytes(out, *amount);
            f32_bytes(out, *team_total);
        }
        SimEvent::EpisodeEnded {
            terminated,
            truncated,
            tick,
        } => {
            out.push(4);
            out.extend([u8::from(*terminated), u8::from(*truncated)]);
            u64_bytes(out, *tick);
        }
        SimEvent::ContactStopped { entity, other } => {
            out.push(5);
            u64_bytes(out, entity.raw());
            u64_bytes(out, other.raw());
        }
        SimEvent::SensorEnter { entity, other } => {
            out.push(6);
            u64_bytes(out, entity.raw());
            u64_bytes(out, other.raw());
        }
        SimEvent::SensorExit { entity, other } => {
            out.push(7);
            u64_bytes(out, entity.raw());
            u64_bytes(out, other.raw());
        }
        SimEvent::Custom {
            name,
            entity,
            other,
            values,
        } => {
            out.push(8);
            u64_bytes(out, name.len() as u64);
            out.extend(name.as_bytes());
            u64_bytes(out, entity.raw());
            out.push(u8::from(other.is_some()));
            if let Some(other) = other {
                u64_bytes(out, other.raw());
            }
            u64_bytes(out, values.len() as u64);
            for value in values {
                f32_bytes(out, *value);
            }
        }
    }
}

fn canonical(results: &[BranchResult]) -> Vec<u8> {
    let mut out = Vec::new();
    u64_bytes(&mut out, results.len() as u64);
    for result in results {
        f32_bytes(&mut out, result.reward_sum);
        out.extend(result.discounted_return.to_bits().to_le_bytes());
        u64_bytes(&mut out, result.steps);
        u64_bytes(&mut out, result.tick);
        out.extend([u8::from(result.terminated), u8::from(result.truncated)]);
        let stop = result.stop_reason.as_str().as_bytes();
        u64_bytes(&mut out, stop.len() as u64);
        out.extend(stop);
        out.push(u8::from(result.final_hash.is_some()));
        if let Some(hash) = result.final_hash {
            out.extend(hash.as_bytes());
        }
        out.push(u8::from(result.events.is_some()));
        if let Some(events) = &result.events {
            u64_bytes(&mut out, events.len() as u64);
            for event in events {
                u64_bytes(&mut out, event.tick);
                event_bytes(&mut out, &event.event);
            }
        }
        out.push(u8::from(result.events_truncated));
        out.push(u8::from(result.final_obs.is_some()));
        if let Some(observation) = &result.final_obs {
            u64_bytes(&mut out, observation.len() as u64);
            for value in observation {
                f32_bytes(&mut out, *value);
            }
        }
    }
    out
}

fn check_parity(kind: EnvKind) {
    let mut root = AnyEnv::new(kind).unwrap();
    root.reset(79).unwrap();
    let inputs = branches(&root);
    assert_eq!(inputs.len(), K);
    let options = RolloutOptions {
        gamma: 0.97,
        max_total_ticks: (K * T) as u64,
        max_events: 3,
        return_events: true,
        return_final_obs: true,
        return_final_hash: true,
        keep: Vec::new(),
    };
    let expected = inputs
        .iter()
        .map(|branch| manual(&root, branch, &options))
        .collect::<Vec<_>>();
    assert_eq!(expected[0].steps, T as u64);
    assert_eq!(expected[1].steps, 27);
    assert_eq!(expected[3].stop_reason, StopReason::UntilDistance);
    assert_eq!(expected[4].stop_reason, StopReason::UntilRewardSum);
    assert_eq!(expected[7].stop_reason, StopReason::UntilDistance);
    let bytes = canonical(&expected);
    let before = root.snapshot().unwrap();
    for threads in [1, 2, 8] {
        let mut runner = BranchRunner::new(threads).unwrap();
        for _ in 0..2 {
            let actual = runner.rollout(&root, &inputs, &options).unwrap();
            assert_eq!(
                canonical(&actual),
                bytes,
                "{} threads {threads}",
                kind.label()
            );
            assert_eq!(root.snapshot().unwrap(), before);
        }
    }
}

#[test]
fn branch_results_match_threads_and_manual_arena() {
    check_parity(EnvKind::PhysicsArena3d);
}

#[test]
fn branch_results_match_threads_and_manual_forage() {
    check_parity(EnvKind::MultiAgentForage);
}

struct Counted {
    env: AnyEnv,
    steps: Arc<AtomicU64>,
    forks: Arc<AtomicU64>,
    restores: Arc<AtomicU64>,
    panic_at: Arc<AtomicU64>,
    fail: bool,
}

impl Snapshotable for Counted {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        self.env.snapshot()
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        self.env.restore(bytes)
    }
    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> {
        Ok(Self {
            env: AnyEnv::from_snapshot(bytes)?,
            steps: Arc::default(),
            forks: Arc::default(),
            restores: Arc::default(),
            panic_at: Arc::default(),
            fail: false,
        })
    }
    fn fork_in_memory(&self) -> Result<Self, CoreError> {
        self.forks.fetch_add(1, Ordering::SeqCst);
        Ok(Self {
            env: self.env.fork_in_memory()?,
            steps: self.steps.clone(),
            forks: self.forks.clone(),
            restores: self.restores.clone(),
            panic_at: self.panic_at.clone(),
            fail: self.fail,
        })
    }
    fn restore_from(&mut self, source: &Self) -> Result<(), CoreError> {
        self.restores.fetch_add(1, Ordering::SeqCst);
        self.fail = source.fail;
        self.env.restore_from(&source.env)
    }
}

impl SimEnv for Counted {
    fn kind(&self) -> &'static str {
        self.env.kind()
    }
    fn observation_spec(&self) -> &ObservationSpec {
        self.env.observation_spec()
    }
    fn action_spec(&self) -> &ActionSpec {
        self.env.action_spec()
    }
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        self.env.reset(seed)
    }
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        self.steps.fetch_add(1, Ordering::SeqCst);
        self.env.step(action)
    }
    fn advance(&mut self, action: &[f32]) -> Result<AdvanceOutcome, EnvError> {
        if self.fail {
            return Err(EnvError::BadState("injected branch error".to_string()));
        }
        let count = self.steps.fetch_add(1, Ordering::SeqCst) + 1;
        let outcome = self.env.advance(action);
        assert_ne!(
            count,
            self.panic_at.load(Ordering::SeqCst),
            "injected branch panic after mutation"
        );
        outcome
    }
    fn observation(&self) -> &[f32] {
        self.env.observation()
    }
    fn events(&self) -> &[SimEvent] {
        self.env.events()
    }
    fn is_done(&self) -> bool {
        self.env.is_done()
    }
    fn entity_translation(&self, entity: EntityId) -> Option<[f32; 3]> {
        self.env.entity_translation(entity)
    }
    fn tick(&self) -> u64 {
        self.env.tick()
    }
    fn world_hash(&self) -> WorldHash {
        self.env.world_hash()
    }
}

fn counted() -> Counted {
    let mut env = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
    env.reset(7).unwrap();
    Counted {
        env,
        steps: Arc::default(),
        forks: Arc::default(),
        restores: Arc::default(),
        panic_at: Arc::default(),
        fail: false,
    }
}

#[test]
fn invalid_late_branch_does_not_step() {
    let root = counted();
    let mut inputs = branches(&root.env);
    inputs[K - 1].input = BranchInput::Schedule(vec![Segment {
        action: vec![0.0],
        ticks: 1,
    }]);
    let before = root.snapshot().unwrap();
    for threads in [1, 2, 8] {
        let mut runner = BranchRunner::new(threads).unwrap();
        let error = runner
            .rollout(&root, &inputs, &RolloutOptions::default())
            .unwrap_err();
        assert!(matches!(error, BranchError::Invalid { branch: 15, .. }));
        assert_eq!(root.steps.load(Ordering::SeqCst), 0);
        assert_eq!(root.forks.load(Ordering::SeqCst), 0);
        assert_eq!(root.snapshot().unwrap(), before);
    }
}

#[test]
fn oversized_until_lists_are_rejected_before_stepping() {
    assert_eq!(MAX_UNTIL_CONDITIONS, 64);
    let root = counted();
    let agent = root.env.agent_entity(0).unwrap();
    let distance = UntilCondition::Distance {
        a: agent,
        target: DistanceTarget::Point([0.0, 0.0, 0.0]),
        lte: 0.0,
    };
    let at_cap = vec![distance.clone(); MAX_UNTIL_CONDITIONS];
    let over_cap = vec![distance; MAX_UNTIL_CONDITIONS + 1];
    validate_until(&root, &at_cap, 4).unwrap();
    assert!(matches!(
        validate_until(&root, &over_cap, 4),
        Err(BranchError::Invalid { branch: 4, .. })
    ));
    let before = root.snapshot().unwrap();
    for threads in [1, 2, 8] {
        let mut inputs = branches(&root.env);
        inputs[K - 1].until = over_cap.clone();
        let mut runner = BranchRunner::new(threads).unwrap();
        let error = runner
            .rollout(&root, &inputs, &RolloutOptions::default())
            .unwrap_err();
        assert!(matches!(error, BranchError::Invalid { branch: 15, .. }));
        assert_eq!(root.steps.load(Ordering::SeqCst), 0);
        assert_eq!(root.forks.load(Ordering::SeqCst), 0);
        assert_eq!(root.snapshot().unwrap(), before);
        inputs[K - 1].until = at_cap.clone();
        runner
            .rollout(&root, &inputs, &RolloutOptions::default())
            .unwrap();
        assert!(root.steps.load(Ordering::SeqCst) > 0);
        root.steps.store(0, Ordering::SeqCst);
        root.forks.store(0, Ordering::SeqCst);
    }
}

#[test]
fn scratch_is_reused_hashes_are_optional_and_kept_states_match() {
    let root = counted();
    let input = vec![
        Branch {
            input: BranchInput::Schedule(vec![Segment {
                action: vec![0.0; 3],
                ticks: 5
            }]),
            until: vec![]
        };
        K
    ];
    let mut runner = BranchRunner::new(1).unwrap();
    let mut options = RolloutOptions {
        return_final_hash: false,
        ..RolloutOptions::default()
    };
    let results = runner.rollout(&root, &input, &options).unwrap();
    assert!(results
        .iter()
        .all(|result| result.final_hash.is_none() && result.final_snapshot.is_none()));
    options.keep = vec![3];
    let results = runner.rollout(&root, &input, &options).unwrap();
    assert_eq!(root.forks.load(Ordering::SeqCst), 1);
    assert_eq!(root.restores.load(Ordering::SeqCst), 2 * K as u64 - 1);
    assert_eq!(root.steps.load(Ordering::SeqCst), 2 * K as u64 * 5);
    let kept = &results[3];
    let restored = AnyEnv::from_snapshot(kept.final_snapshot.as_ref().unwrap()).unwrap();
    assert_eq!(Some(restored.world_hash()), kept.final_hash);
    assert_eq!(restored.tick(), 5);
    assert!(results
        .iter()
        .enumerate()
        .all(|(index, result)| index == 3 || result.final_hash.is_none()));
}

#[test]
fn validates_limits_and_done_snapshot_before_stepping() {
    let root = counted();
    let branch = Branch {
        input: BranchInput::Schedule(vec![Segment {
            action: vec![0.0; 3],
            ticks: 2,
        }]),
        until: vec![],
    };
    let mut runner = BranchRunner::new(8).unwrap();
    let options = RolloutOptions {
        max_total_ticks: 1,
        ..RolloutOptions::default()
    };
    assert!(matches!(
        runner.rollout(&root, std::slice::from_ref(&branch), &options),
        Err(BranchError::Limit { branch: 0, .. })
    ));
    let options = RolloutOptions {
        gamma: f64::NAN,
        ..RolloutOptions::default()
    };
    assert!(matches!(
        runner.rollout(&root, std::slice::from_ref(&branch), &options),
        Err(BranchError::Invalid { branch: 0, .. })
    ));
    assert_eq!(root.steps.load(Ordering::SeqCst), 0);
    let mut done = AnyEnv::from_dyn(Box::new(
        engine_envs::PhysicsArena::new(engine_envs::ArenaConfig {
            max_episode_ticks: 1,
            ..engine_envs::ArenaConfig::default()
        })
        .unwrap(),
    ));
    done.reset(7).unwrap();
    done.step(&[0.0; 3]).unwrap();
    let done = AnyEnv::from_snapshot(&done.snapshot().unwrap()).unwrap();
    assert!(done.events().is_empty());
    assert!(done.is_done());
    assert!(matches!(
        BranchRunner::new(1)
            .unwrap()
            .rollout(&done, &[branch], &RolloutOptions::default()),
        Err(BranchError::Done { branch: 0 })
    ));
}

#[test]
fn panicked_scratch_is_discarded_and_runner_is_reusable() {
    for threads in [1, 8] {
        let root = counted();
        let before = root.snapshot().unwrap();
        root.panic_at.store(3, Ordering::SeqCst);
        let inputs = branches(&root.env);
        let options = RolloutOptions {
            return_events: true,
            return_final_obs: true,
            ..RolloutOptions::default()
        };
        let mut runner = BranchRunner::new(threads).unwrap();
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            runner.rollout(&root, &inputs, &options)
        }));
        assert!(panic.is_err());
        assert_eq!(root.snapshot().unwrap(), before);
        root.panic_at.store(0, Ordering::SeqCst);
        let expected = inputs
            .iter()
            .map(|input| manual(&root.env, input, &options))
            .collect::<Vec<_>>();
        let actual = runner.rollout(&root, &inputs, &options).unwrap();
        assert_eq!(canonical(&actual), canonical(&expected));
        assert_eq!(root.snapshot().unwrap(), before);
    }
}

#[test]
fn execution_errors_use_lowest_branch_index() {
    let mut root = counted();
    root.fail = true;
    let inputs = branches(&root.env);
    let expected = BranchError::Execution {
        branch: 0,
        message: "environment is in an invalid state: injected branch error".to_string(),
    };
    for threads in [1, 2, 8] {
        let mut runner = BranchRunner::new(threads).unwrap();
        for _ in 0..5 {
            let error = runner
                .rollout(&root, &inputs, &RolloutOptions::default())
                .unwrap_err();
            assert_eq!(error, expected, "threads {threads}");
        }
    }
}

fn marker_role(kind: EnvKind) -> &'static str {
    match kind {
        EnvKind::PhysicsArena3d => "goal",
        EnvKind::MultiAgentForage => "drop_site",
    }
}

fn squared_distance(a: [f32; 3], b: [f32; 3]) -> f64 {
    (0..3).fold(0.0f64, |sum, axis| {
        let delta = f64::from(b[axis]) - f64::from(a[axis]);
        sum + delta * delta
    })
}

/// The arena goal and the forage drop site carry a position in the ECS but no
/// rigid body; distance conditions must read that position, in either operand.
fn check_marker_distance(kind: EnvKind) {
    let mut root = AnyEnv::new(kind).unwrap();
    root.reset(79).unwrap();
    let agent = root.agent_entity(0).unwrap();
    let marker_of = |env: &AnyEnv| {
        env.entity_descriptions()
            .into_iter()
            .find(|desc| desc.role == marker_role(kind))
            .unwrap()
    };
    let marker = marker_of(&root);
    let marker_position = marker.position.unwrap();
    assert!(
        root.physics().unwrap().translation(marker.entity).is_none(),
        "{} marker must be body-less for this test to mean anything",
        kind.label()
    );
    assert_eq!(
        root.entity_translation(marker.entity),
        Some(marker_position)
    );
    assert_eq!(
        root.entity_translation(agent),
        root.physics().unwrap().translation(agent)
    );

    let dim = root.action_spec().dim;
    let action: Vec<f32> = (0..dim)
        .map(|slot| if slot == 0 { 1.0 } else { 0.0 })
        .collect();
    let mut probe = AnyEnv::from_snapshot(&root.snapshot().unwrap()).unwrap();
    let distances = (0..T)
        .map(|_| {
            probe.step(&action).unwrap();
            squared_distance(
                probe.physics().unwrap().translation(agent).unwrap(),
                marker_of(&probe).position.unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let nearest = distances[..20].iter().copied().fold(f64::MAX, f64::min);
    let mut lte = nearest.sqrt() as f32;
    while f64::from(lte) * f64::from(lte) < nearest {
        lte = f32::from_bits(lte.to_bits() + 1);
    }
    let limit = f64::from(lte) * f64::from(lte);
    let expected_steps = distances.iter().position(|d| *d <= limit).unwrap() as u64 + 1;
    assert!(
        expected_steps > 1 && expected_steps <= 20,
        "{} the stop must be mid-run, got {expected_steps}",
        kind.label()
    );

    let schedule = || {
        BranchInput::Schedule(vec![Segment {
            action: action.clone(),
            ticks: T as u64,
        }])
    };
    let mut offset = marker_position;
    offset[0] += 3.0;
    let until = |a, target, lte| vec![UntilCondition::Distance { a, target, lte }];
    let inputs = [
        // agent to marker, then marker to agent: the same squared distance
        until(agent, DistanceTarget::Entity(marker.entity), lte),
        until(marker.entity, DistanceTarget::Entity(agent), lte),
        // the marker sits exactly on its own position, 3 units from `offset`
        until(marker.entity, DistanceTarget::Point(marker_position), 0.0),
        until(marker.entity, DistanceTarget::Point(offset), 2.9),
        until(marker.entity, DistanceTarget::Point(offset), 3.1),
    ]
    .into_iter()
    .map(|until| Branch {
        input: schedule(),
        until,
    })
    .collect::<Vec<_>>();
    let options = RolloutOptions {
        gamma: 0.97,
        max_total_ticks: (inputs.len() * T) as u64,
        max_events: 3,
        return_events: true,
        return_final_obs: true,
        return_final_hash: true,
        keep: Vec::new(),
    };
    let expected = inputs
        .iter()
        .map(|branch| manual(&root, branch, &options))
        .collect::<Vec<_>>();
    for index in [0, 1] {
        assert_eq!(expected[index].steps, expected_steps, "{index}");
        assert_eq!(expected[index].stop_reason, StopReason::UntilDistance);
    }
    for index in [2, 4] {
        assert_eq!(expected[index].steps, 1, "{index}");
        assert_eq!(expected[index].stop_reason, StopReason::UntilDistance);
    }
    assert_ne!(expected[3].stop_reason, StopReason::UntilDistance);
    assert!(expected[3].steps > 1);
    let bytes = canonical(&expected);
    let before = root.snapshot().unwrap();
    for threads in [1, 2, 8] {
        let mut runner = BranchRunner::new(threads).unwrap();
        for _ in 0..2 {
            let actual = runner.rollout(&root, &inputs, &options).unwrap();
            assert_eq!(canonical(&actual), bytes, "{} {threads}", kind.label());
            assert_eq!(root.snapshot().unwrap(), before);
        }
    }
}

#[test]
fn distance_to_bodyless_marker_matches_threads_and_manual_arena() {
    check_marker_distance(EnvKind::PhysicsArena3d);
}

#[test]
fn distance_to_bodyless_marker_matches_threads_and_manual_forage() {
    check_marker_distance(EnvKind::MultiAgentForage);
}

#[test]
fn distance_rejects_entities_with_no_position() {
    let mut root = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
    root.reset(79).unwrap();
    let agent = root.agent_entity(0).unwrap();
    let score = root
        .entity_descriptions()
        .into_iter()
        .find(|desc| desc.role == "team_score")
        .unwrap();
    assert!(score.position.is_none());
    assert!(root.entity_translation(score.entity).is_none());
    let mut runner = BranchRunner::new(2).unwrap();
    for (a, b) in [(score.entity, agent), (agent, score.entity)] {
        let branch = Branch {
            input: BranchInput::Actions(vec![vec![0.0; root.action_spec().dim]]),
            until: vec![UntilCondition::Distance {
                a,
                target: DistanceTarget::Entity(b),
                lte: 1.0,
            }],
        };
        match runner.rollout(&root, &[branch], &RolloutOptions::default()) {
            Err(BranchError::Invalid { branch: 0, message }) => {
                assert!(message.contains("no position"), "{message}");
            }
            other => panic!("expected an invalid branch, got {other:?}"),
        }
    }
}
