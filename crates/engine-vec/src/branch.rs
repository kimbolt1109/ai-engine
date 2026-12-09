//! Independent branch search with a stable numeric contract.
//!
//! Rewards use an `f32` left fold inside each segment, then an `f32` left
//! fold of segment totals. Each entry of an action array is one segment.
//! Discounted return is a per-tick `f64` left fold of `g * f64::from(reward)`,
//! with `g = 1` initially and `g *= gamma` after each tick. No arithmetic is
//! reduced across branches. Stopping precedence is event, distance, reward
//! sum, absolute tick, terminated, truncated, then exhausted input.

use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::{Arc, Mutex};

use engine_core::{EntityId, SimEnv, SimEvent, WorldHash};
use rayon::prelude::*;
use rayon::ThreadPool;

/// One repeated action, and the number of ticks for which to apply it.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub action: Vec<f32>,
    pub ticks: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum BranchInput {
    Schedule(Vec<Segment>),
    Actions(Vec<Vec<f32>>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Branch {
    pub input: BranchInput,
    pub until: Vec<UntilCondition>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventKind {
    GoalReached,
    Collision,
    ContactStopped,
    SensorEnter,
    SensorExit,
    ResourceCollected,
    ResourceDeposited,
    EpisodeEnded,
}

impl EventKind {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "goal_reached" => Some(Self::GoalReached),
            "collision" => Some(Self::Collision),
            "contact_stopped" => Some(Self::ContactStopped),
            "sensor_enter" => Some(Self::SensorEnter),
            "sensor_exit" => Some(Self::SensorExit),
            "resource_collected" => Some(Self::ResourceCollected),
            "resource_deposited" => Some(Self::ResourceDeposited),
            "episode_ended" => Some(Self::EpisodeEnded),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::GoalReached => "goal_reached",
            Self::Collision => "collision",
            Self::ContactStopped => "contact_stopped",
            Self::SensorEnter => "sensor_enter",
            Self::SensorExit => "sensor_exit",
            Self::ResourceCollected => "resource_collected",
            Self::ResourceDeposited => "resource_deposited",
            Self::EpisodeEnded => "episode_ended",
        }
    }

    fn matches(self, event: &SimEvent, entity: Option<EntityId>) -> bool {
        // `Custom` events match no `EventKind`: their name is data, not a kind,
        // so no `until` event condition can select (or be satisfied by) one.
        let matched = match event {
            SimEvent::GoalReached { entity, target } => {
                Some((Self::GoalReached, Some(*entity), Some(*target)))
            }
            SimEvent::Collision { entity, other } => {
                Some((Self::Collision, Some(*entity), Some(*other)))
            }
            SimEvent::ContactStopped { entity, other } => {
                Some((Self::ContactStopped, Some(*entity), Some(*other)))
            }
            SimEvent::SensorEnter { entity, other } => {
                Some((Self::SensorEnter, Some(*entity), Some(*other)))
            }
            SimEvent::SensorExit { entity, other } => {
                Some((Self::SensorExit, Some(*entity), Some(*other)))
            }
            SimEvent::ResourceCollected {
                agent, resource, ..
            } => Some((Self::ResourceCollected, Some(*agent), Some(*resource))),
            SimEvent::ResourceDeposited { agent, .. } => {
                Some((Self::ResourceDeposited, Some(*agent), None))
            }
            SimEvent::EpisodeEnded { .. } => Some((Self::EpisodeEnded, None, None)),
            SimEvent::Custom { .. } => None,
        };
        matched.is_some_and(|(kind, first, second)| {
            kind == self && entity.is_none_or(|id| first == Some(id) || second == Some(id))
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum DistanceTarget {
    Entity(EntityId),
    Point([f32; 3]),
}

#[derive(Clone, Debug, PartialEq)]
pub enum UntilCondition {
    Event {
        event: EventKind,
        entity: Option<EntityId>,
    },
    Distance {
        a: EntityId,
        target: DistanceTarget,
        lte: f32,
    },
    RewardSum {
        gte: Option<f32>,
        lte: Option<f32>,
    },
    Tick {
        value: u64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    UntilEvent,
    UntilDistance,
    UntilRewardSum,
    UntilTick,
    Terminated,
    Truncated,
    TicksExhausted,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UntilEvent => "until_event",
            Self::UntilDistance => "until_distance",
            Self::UntilRewardSum => "until_reward_sum",
            Self::UntilTick => "until_tick",
            Self::Terminated => "terminated",
            Self::Truncated => "truncated",
            Self::TicksExhausted => "ticks_exhausted",
        }
    }
}

#[derive(Clone, Debug)]
pub struct RolloutOptions {
    pub gamma: f64,
    pub max_total_ticks: u64,
    pub max_events: usize,
    pub return_events: bool,
    pub return_final_obs: bool,
    pub return_final_hash: bool,
    /// Branch indices whose final state must also be encoded as a snapshot.
    pub keep: Vec<usize>,
}

impl Default for RolloutOptions {
    fn default() -> Self {
        Self {
            gamma: 1.0,
            max_total_ticks: 100_000,
            max_events: 4_096,
            return_events: false,
            return_final_obs: false,
            return_final_hash: true,
            keep: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TickedEvent {
    pub tick: u64,
    pub event: SimEvent,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BranchResult {
    pub reward_sum: f32,
    pub discounted_return: f64,
    pub steps: u64,
    pub tick: u64,
    pub terminated: bool,
    pub truncated: bool,
    pub stop_reason: StopReason,
    pub final_hash: Option<WorldHash>,
    pub events: Option<Vec<TickedEvent>>,
    pub events_truncated: bool,
    pub final_obs: Option<Vec<f32>>,
    pub final_snapshot: Option<Vec<u8>>,
}

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BranchError {
    #[error("invalid branch {branch}: {message}")]
    Invalid { branch: usize, message: String },
    #[error("branch {branch} exceeds tick limit {limit} (requested {total})")]
    Limit {
        branch: usize,
        total: u64,
        limit: u64,
    },
    #[error("branch {branch}: root episode has ended")]
    Done { branch: usize },
    #[error("branch {branch} failed: {message}")]
    Execution { branch: usize, message: String },
    #[error("invalid branch runner configuration: {0}")]
    Config(String),
}

fn invalid(branch: usize, message: impl Into<String>) -> BranchError {
    BranchError::Invalid {
        branch,
        message: message.into(),
    }
}

/// Most conditions one `until` list may hold. Every condition is evaluated after
/// every tick, and a distance condition costs two entity lookups, so the list
/// length multiplies the per-tick cost that the tick budget does not count.
/// 64 conditions measured about 1.35x the per-tick cost of none, while 4,096
/// measured 24x; no arena or forage stop grammar needs more than a handful.
pub const MAX_UNTIL_CONDITIONS: usize = 64;

/// Validates stopping conditions without stepping or allocating tick buffers.
pub fn validate_until<E: SimEnv>(
    root: &E,
    conditions: &[UntilCondition],
    branch: usize,
) -> Result<(), BranchError> {
    if conditions.len() > MAX_UNTIL_CONDITIONS {
        return Err(invalid(
            branch,
            format!(
                "until lists {} conditions, at most {MAX_UNTIL_CONDITIONS} are allowed",
                conditions.len()
            ),
        ));
    }
    for condition in conditions {
        match condition {
            UntilCondition::Event { event, entity } => {
                if *event == EventKind::EpisodeEnded && entity.is_some() {
                    return Err(invalid(branch, "episode_ended has no entity filter"));
                }
            }
            UntilCondition::Distance { a, target, lte } => {
                if !lte.is_finite() || *lte < 0.0 {
                    return Err(invalid(
                        branch,
                        "distance lte must be finite and nonnegative",
                    ));
                }
                if root.entity_translation(*a).is_none() {
                    return Err(invalid(
                        branch,
                        "distance entity a does not exist or has no position",
                    ));
                }
                match target {
                    DistanceTarget::Entity(id) if root.entity_translation(*id).is_none() => {
                        return Err(invalid(
                            branch,
                            "distance entity b does not exist or has no position",
                        ));
                    }
                    DistanceTarget::Point(point)
                        if point.iter().any(|value| !value.is_finite()) =>
                    {
                        return Err(invalid(branch, "distance point must be finite"));
                    }
                    _ => {}
                }
            }
            UntilCondition::RewardSum { gte, lte } => {
                if gte.is_none() && lte.is_none() {
                    return Err(invalid(branch, "reward_sum needs gte or lte"));
                }
                if gte.iter().chain(lte.iter()).any(|value| !value.is_finite()) {
                    return Err(invalid(branch, "reward thresholds must be finite"));
                }
                if matches!((gte, lte), (Some(lower), Some(upper)) if lower > upper) {
                    return Err(invalid(branch, "reward_sum gte exceeds lte"));
                }
            }
            UntilCondition::Tick { .. } => {}
        }
    }
    Ok(())
}

/// Checks all branches before any worker is allowed to advance the root copy.
pub fn validate_branches<E: SimEnv>(
    root: &E,
    branches: &[Branch],
    opts: &RolloutOptions,
) -> Result<(), BranchError> {
    if branches.is_empty() || branches.len() > 4_096 {
        return Err(invalid(0, "branch count must be in [1, 4096]"));
    }
    if !opts.gamma.is_finite() || !(0.0..=1.0).contains(&opts.gamma) {
        return Err(invalid(0, "gamma must be finite and in [0, 1]"));
    }
    if root.is_done() {
        return Err(BranchError::Done { branch: 0 });
    }
    for (position, index) in opts.keep.iter().enumerate() {
        if *index >= branches.len() || opts.keep[..position].contains(index) {
            return Err(invalid(*index, "keep indices must be unique and in range"));
        }
    }
    let mut total = 0u64;
    for (index, branch) in branches.iter().enumerate() {
        let count = match &branch.input {
            BranchInput::Schedule(segments) => segments.len(),
            BranchInput::Actions(actions) => actions.len(),
        };
        if count == 0 {
            return Err(invalid(index, "branch input must not be empty"));
        }
        for segment in 0..count {
            let (action, ticks) = input_segment(&branch.input, segment);
            if action.len() != root.action_spec().dim {
                return Err(invalid(
                    index,
                    format!(
                        "segment {segment} action length: expected {}, got {}",
                        root.action_spec().dim,
                        action.len()
                    ),
                ));
            }
            if action.iter().any(|value| !value.is_finite()) {
                return Err(invalid(
                    index,
                    format!("segment {segment} action must be finite"),
                ));
            }
            if ticks == 0 {
                return Err(invalid(
                    index,
                    format!("segment {segment} ticks must be >= 1"),
                ));
            }
            total = total.checked_add(ticks).ok_or(BranchError::Limit {
                branch: index,
                total: u64::MAX,
                limit: opts.max_total_ticks,
            })?;
            if total > opts.max_total_ticks {
                return Err(BranchError::Limit {
                    branch: index,
                    total,
                    limit: opts.max_total_ticks,
                });
            }
        }
        validate_until(root, &branch.until, index)?;
    }
    Ok(())
}

fn input_segment(input: &BranchInput, index: usize) -> (&[f32], u64) {
    match input {
        BranchInput::Schedule(segments) => (&segments[index].action, segments[index].ticks),
        BranchInput::Actions(actions) => (&actions[index], 1),
    }
}

/// Evaluates all predicates after a tick, with fixed type precedence rather
/// than request-list order. Distance arithmetic widens the exact `f32` inputs
/// to `f64` before squaring, avoiding overflow for any finite `f32` coordinate.
pub fn until_reason<E: SimEnv>(
    env: &E,
    conditions: &[UntilCondition],
    reward_sum: f32,
) -> Option<StopReason> {
    let mut matched = [false; 4];
    for condition in conditions {
        match condition {
            UntilCondition::Event { event, entity } => {
                matched[0] |= env.events().iter().any(|item| event.matches(item, *entity));
            }
            UntilCondition::Distance { a, target, lte } => {
                let b = match target {
                    DistanceTarget::Entity(id) => env.entity_translation(*id),
                    DistanceTarget::Point(point) => Some(*point),
                };
                if let (Some(a), Some(b)) = (env.entity_translation(*a), b) {
                    let x = f64::from(b[0]) - f64::from(a[0]);
                    let y = f64::from(b[1]) - f64::from(a[1]);
                    let z = f64::from(b[2]) - f64::from(a[2]);
                    let limit = f64::from(*lte);
                    matched[1] |= x * x + y * y + z * z <= limit * limit;
                }
            }
            UntilCondition::RewardSum { gte, lte } => {
                matched[2] |= gte.is_none_or(|value| reward_sum >= value)
                    && lte.is_none_or(|value| reward_sum <= value);
            }
            UntilCondition::Tick { value } => matched[3] |= env.tick() >= *value,
        }
    }
    matched.iter().position(|value| *value).map(|index| {
        [
            StopReason::UntilEvent,
            StopReason::UntilDistance,
            StopReason::UntilRewardSum,
            StopReason::UntilTick,
        ][index]
    })
}

/// Dedicated lazy pool and one persistent scratch environment per worker.
pub struct BranchRunner<E: SimEnv> {
    threads: usize,
    pool: Option<Arc<ThreadPool>>,
    scratch: Vec<Mutex<Option<E>>>,
}

impl<E: SimEnv> Default for BranchRunner<E> {
    fn default() -> Self {
        let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(8));
        Self {
            threads,
            pool: None,
            scratch: (0..threads).map(|_| Mutex::new(None)).collect(),
        }
    }
}

impl<E: SimEnv> BranchRunner<E> {
    pub fn new(threads: usize) -> Result<Self, BranchError> {
        if !(1..=256).contains(&threads) {
            return Err(BranchError::Config(
                "threads must be in [1, 256]".to_string(),
            ));
        }
        Ok(Self {
            threads,
            pool: None,
            scratch: (0..threads).map(|_| Mutex::new(None)).collect(),
        })
    }

    /// Runs other independent work, such as protocol batches, on this runner's
    /// pool. A one-thread runner executes inline and never constructs a pool.
    pub fn install<R: Send>(&mut self, op: impl FnOnce() -> R + Send) -> Result<R, BranchError> {
        self.ensure_pool()?;
        Ok(match &self.pool {
            Some(pool) => pool.install(op),
            None => op(),
        })
    }

    /// The same lazily-created pool used by rollouts, or `None` for inline work.
    pub fn pool(&mut self) -> Result<Option<Arc<ThreadPool>>, BranchError> {
        self.ensure_pool()?;
        Ok(self.pool.clone())
    }

    fn ensure_pool(&mut self) -> Result<(), BranchError> {
        if self.threads > 1 && self.pool.is_none() {
            self.pool = Some(Arc::new(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(self.threads)
                    .thread_name(|index| format!("engine-branch-{index}"))
                    .build()
                    .map_err(|error| BranchError::Config(error.to_string()))?,
            ));
        }
        Ok(())
    }
}

impl<E: SimEnv + Sync> BranchRunner<E> {
    pub fn rollout(
        &mut self,
        root: &E,
        branches: &[Branch],
        opts: &RolloutOptions,
    ) -> Result<Vec<BranchResult>, BranchError> {
        validate_branches(root, branches, opts)?;
        self.ensure_pool()?;
        let execute = |index: usize, branch: &Branch| {
            let worker = if self.threads == 1 {
                0
            } else {
                rayon::current_thread_index().unwrap_or(0)
            };
            let mut scratch = self.scratch[worker]
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let result = catch_unwind(AssertUnwindSafe(|| {
                match scratch.as_mut() {
                    Some(env) if env.kind() == root.kind() => env.restore_from(root),
                    _ => root.fork_in_memory().map(|env| *scratch = Some(env)),
                }
                .map_err(|error| BranchError::Execution {
                    branch: index,
                    message: error.to_string(),
                })?;
                let env = scratch.as_mut().ok_or_else(|| BranchError::Execution {
                    branch: index,
                    message: "scratch environment missing".to_string(),
                })?;
                run_branch(env, branch, opts, index)
            }));
            match result {
                Ok(result) => result,
                Err(payload) => {
                    *scratch = None;
                    resume_unwind(payload)
                }
            }
        };
        let results: Vec<Result<BranchResult, BranchError>> = match &self.pool {
            Some(pool) => pool.install(|| {
                branches
                    .par_iter()
                    .enumerate()
                    .map(|(index, branch)| execute(index, branch))
                    .collect()
            }),
            None => branches
                .iter()
                .enumerate()
                .map(|(index, branch)| execute(index, branch))
                .collect(),
        };
        results.into_iter().collect()
    }
}

fn run_branch<E: SimEnv>(
    env: &mut E,
    branch: &Branch,
    opts: &RolloutOptions,
    index: usize,
) -> Result<BranchResult, BranchError> {
    let mut result = BranchResult {
        reward_sum: 0.0,
        discounted_return: 0.0,
        steps: 0,
        tick: env.tick(),
        terminated: false,
        truncated: false,
        stop_reason: StopReason::TicksExhausted,
        final_hash: None,
        events: opts.return_events.then(Vec::new),
        events_truncated: false,
        final_obs: None,
        final_snapshot: None,
    };
    let mut discount = 1.0f64;
    let count = match &branch.input {
        BranchInput::Schedule(segments) => segments.len(),
        BranchInput::Actions(actions) => actions.len(),
    };
    'segments: for segment in 0..count {
        let (action, ticks) = input_segment(&branch.input, segment);
        let mut segment_reward = 0.0f32;
        for _ in 0..ticks {
            let outcome = env
                .advance(action)
                .map_err(|error| BranchError::Execution {
                    branch: index,
                    message: error.to_string(),
                })?;
            segment_reward += outcome.reward;
            result.discounted_return += discount * f64::from(outcome.reward);
            discount *= opts.gamma;
            result.steps += 1;
            result.tick = outcome.tick;
            result.terminated = outcome.terminated;
            result.truncated = outcome.truncated;
            if let Some(events) = result.events.as_mut() {
                for event in env.events() {
                    if events.len() < opts.max_events {
                        events.push(TickedEvent {
                            tick: outcome.tick,
                            event: event.clone(),
                        });
                    } else {
                        result.events_truncated = true;
                    }
                }
            }
            let reason = until_reason(env, &branch.until, result.reward_sum + segment_reward).or(
                if outcome.terminated {
                    Some(StopReason::Terminated)
                } else if outcome.truncated {
                    Some(StopReason::Truncated)
                } else {
                    None
                },
            );
            if let Some(reason) = reason {
                result.reward_sum += segment_reward;
                result.stop_reason = reason;
                break 'segments;
            }
        }
        result.reward_sum += segment_reward;
    }
    let keep = opts.keep.contains(&index);
    if opts.return_final_hash || keep {
        result.final_hash = Some(env.world_hash());
    }
    if opts.return_final_obs {
        result.final_obs = Some(env.observation().to_vec());
    }
    if keep {
        result.final_snapshot = Some(env.snapshot().map_err(|error| BranchError::Execution {
            branch: index,
            message: error.to_string(),
        })?);
    }
    Ok(result)
}
