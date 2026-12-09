//! JSON configuration of the reference environments (serde, P4-M1).
//!
//! `ArenaConfig`/`ForageConfig` derive `Deserialize` with
//! `deny_unknown_fields` and struct-level defaults, so a config object is
//! their JSON form: omitted keys take the Rust defaults, unknown keys and
//! wrongly typed values are rejected, and the range/cross-field rules stay
//! in each config's `validate`. Parsing keeps the pre-serde error contract
//! where clients could observe it: unknown keys are listed before parsing
//! (`unknown`/`allowed` data), integral floats for integer fields still
//! count as integers (`8.0` for `num_agents`), and a `validate` rejection
//! names its key. The stdio protocol (`env/create`) and the C ABI
//! (`ai_engine_vec_create_ex`) accept the same `config` object through this
//! code and the registry, so a request that passes here can never reach a
//! physics panic through an extreme value.

use serde_json::{json, Map, Value};

use engine_core::EnvError;

use crate::{default_registry, AnyEnv, ArenaConfig, EnvKind, ForageConfig};

/// A rejected configuration: a human-readable message plus structured data
/// (`key`/`expected`/`got`, or `unknown`/`allowed` for unknown keys).
#[derive(Clone, Debug, PartialEq)]
pub struct ConfigError {
    pub message: String,
    pub data: Value,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ConfigError {}

/// A validated configuration of one of the reference environments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EnvConfig {
    Arena(ArenaConfig),
    Forage(ForageConfig),
}

impl EnvConfig {
    /// The default configuration of `kind`.
    pub fn default_for(kind: EnvKind) -> Self {
        match kind {
            EnvKind::PhysicsArena3d => Self::Arena(ArenaConfig::default()),
            EnvKind::MultiAgentForage => Self::Forage(ForageConfig::default()),
        }
    }

    /// Parses and validates a JSON `config` value for `kind`. `null` selects the
    /// defaults.
    pub fn parse(kind: EnvKind, value: &Value) -> Result<Self, ConfigError> {
        match kind {
            EnvKind::PhysicsArena3d => parse_arena_config(value).map(Self::Arena),
            EnvKind::MultiAgentForage => parse_forage_config(value).map(Self::Forage),
        }
    }

    pub fn kind(&self) -> EnvKind {
        match self {
            Self::Arena(_) => EnvKind::PhysicsArena3d,
            Self::Forage(_) => EnvKind::MultiAgentForage,
        }
    }

    /// Builds a fresh, un-reset environment with this configuration, through
    /// the default registry.
    pub fn build(&self) -> Result<AnyEnv, EnvError> {
        let (label, value) = match self {
            Self::Arena(config) => (
                EnvKind::PhysicsArena3d.label(),
                serde_json::to_value(config)
                    .map_err(|error| EnvError::Config(error.to_string()))?,
            ),
            Self::Forage(config) => (
                EnvKind::MultiAgentForage.label(),
                serde_json::to_value(config)
                    .map_err(|error| EnvError::Config(error.to_string()))?,
            ),
        };
        Ok(AnyEnv::from_dyn(
            default_registry()
                .create(label, &value)
                .map_err(|error| EnvError::Config(error.message))?,
        ))
    }
}

fn config_error(key: &str, expected: &str, got: &Value) -> ConfigError {
    ConfigError {
        message: format!("`{key}` must be {expected}"),
        data: json!({"key": key, "expected": expected, "got": got}),
    }
}

fn config_keys(map: &Map<String, Value>, allowed: &[&str]) -> Result<(), ConfigError> {
    let mut allowed = allowed.to_vec();
    allowed.sort_unstable();
    let mut unknown: Vec<_> = map
        .keys()
        .filter(|key| !allowed.contains(&key.as_str()))
        .cloned()
        .collect();
    unknown.sort_unstable();
    if !unknown.is_empty() {
        return Err(ConfigError {
            message: format!("unknown config keys; allowed keys: {}", allowed.join(", ")),
            data: json!({"unknown": unknown, "allowed": allowed}),
        });
    }
    Ok(())
}

/// Rewrites integral floats (`8.0`) for integer fields as JSON integers, so
/// serde's strict integer types accept exactly the values the hand-written
/// parser accepted while anything fractional still fails to parse.
fn normalize_integral_floats(map: &mut Map<String, Value>, int_keys: &[&str]) {
    for key in int_keys {
        let Some(value) = map.get(*key).cloned() else {
            continue;
        };
        if let Some(number) = value.as_f64().filter(|number| {
            number.is_finite()
                && *number >= 0.0
                && number.fract() == 0.0
                && *number < u64::MAX as f64
        }) {
            map.insert((*key).to_string(), json!(number as u64));
        }
    }
}

/// Maps a `validate` rejection (whose message names its field first) onto
/// the `key`/`expected`/`got` data shape.
fn validate_error(error: EnvError, map: &Map<String, Value>, key: &str) -> ConfigError {
    let message = error.to_string();
    let raw = message
        .strip_prefix("invalid environment configuration: ")
        .unwrap_or(&message)
        .to_string();
    ConfigError {
        message: raw.clone(),
        data: json!({
            "key": key,
            "expected": raw,
            "got": map.get(key).cloned().unwrap_or(Value::Null),
        }),
    }
}

fn parse_with_serde<C>(value: &Value) -> Result<C, ConfigError>
where
    C: serde::de::DeserializeOwned,
{
    serde_json::from_value(value.clone()).map_err(|error| ConfigError {
        message: format!("invalid config: {error}"),
        data: json!({"expected": "config object with correctly typed fields", "got": value}),
    })
}

/// Parses a `physics_arena_3d` config object (`null` selects the defaults).
pub fn parse_arena_config(value: &Value) -> Result<ArenaConfig, ConfigError> {
    if value.is_null() {
        return Ok(ArenaConfig::default());
    }
    let map = value
        .as_object()
        .ok_or_else(|| config_error("config", "object", value))?;
    config_keys(
        map,
        &[
            "arena_half_extent",
            "wall_height",
            "wall_thickness",
            "num_static_obstacles",
            "num_dynamic_obstacles",
            "max_episode_ticks",
            "lidar_rays",
            "lidar_max_distance",
            "agent_radius",
            "agent_half_height",
            "goal_radius",
        ],
    )?;
    let mut normalized = map.clone();
    normalize_integral_floats(
        &mut normalized,
        &[
            "num_static_obstacles",
            "num_dynamic_obstacles",
            "max_episode_ticks",
            "lidar_rays",
        ],
    );
    let config: ArenaConfig = parse_with_serde(&Value::Object(normalized))?;
    config
        .validate()
        .map_err(|error| validate_error(error, map, culprit_arena(&config)))?;
    Ok(config)
}

/// First arena field (in the pre-serde parser's order) violating its rule;
/// used only to name the key in a `validate` rejection, whose grouped
/// messages (`agent dimensions must be ...`) do not.
fn culprit_arena(config: &ArenaConfig) -> &'static str {
    let positive = |value: f32| value.is_normal() && value > 0.0 && value <= 1e4;
    if !config.arena_half_extent.is_finite() || !(4.0..=1e4).contains(&config.arena_half_extent) {
        "arena_half_extent"
    } else if !positive(config.wall_height) {
        "wall_height"
    } else if !positive(config.wall_thickness) {
        "wall_thickness"
    } else if config.num_static_obstacles > 4_000 {
        "num_static_obstacles"
    } else if config.num_dynamic_obstacles > 64 {
        "num_dynamic_obstacles"
    } else if config.max_episode_ticks == 0 {
        "max_episode_ticks"
    } else if config.lidar_rays < 4
        || config.lidar_rays > 128
        || !config.lidar_rays.is_multiple_of(2)
    {
        "lidar_rays"
    } else if !positive(config.lidar_max_distance) {
        "lidar_max_distance"
    } else if !positive(config.agent_radius) {
        "agent_radius"
    } else if !positive(config.agent_half_height) {
        "agent_half_height"
    } else if !positive(config.goal_radius) {
        "goal_radius"
    } else {
        "arena_half_extent"
    }
}

/// Parses a `multi_agent_forage` config object (`null` selects the defaults).
pub fn parse_forage_config(value: &Value) -> Result<ForageConfig, ConfigError> {
    if value.is_null() {
        return Ok(ForageConfig::default());
    }
    let map = value
        .as_object()
        .ok_or_else(|| config_error("config", "object", value))?;
    config_keys(
        map,
        &[
            "num_agents",
            "num_resources",
            "arena_half_extent",
            "max_episode_ticks",
            "target_deposits",
            "agent_radius",
            "agent_half_height",
            "resource_radius",
            "pickup_margin",
            "dropoff_radius",
        ],
    )?;
    let mut normalized = map.clone();
    normalize_integral_floats(
        &mut normalized,
        &[
            "num_agents",
            "num_resources",
            "max_episode_ticks",
            "target_deposits",
        ],
    );
    // Serde's u32 overflow error does not name the field; keep the old
    // keyed rejection for `target_deposits` above `u32::MAX`.
    if let Some(value) = normalized.get("target_deposits") {
        if value
            .as_u64()
            .is_some_and(|number| number > u64::from(u32::MAX))
        {
            return Err(config_error(
                "target_deposits",
                "integer in [1, 4294967295]",
                value,
            ));
        }
    }
    let config: ForageConfig = parse_with_serde(&Value::Object(normalized))?;
    config
        .validate()
        .map_err(|error| validate_error(error, map, culprit_forage(&config)))?;
    Ok(config)
}

/// First forage field violating its rule (see `culprit_arena`).
fn culprit_forage(config: &ForageConfig) -> &'static str {
    let positive = |value: f32| value.is_normal() && value > 0.0 && value <= 1e4;
    if !(2..=8).contains(&config.num_agents) {
        "num_agents"
    } else if !(2..=64).contains(&config.num_resources) {
        "num_resources"
    } else if !config.arena_half_extent.is_finite()
        || !(5.0..=1e4).contains(&config.arena_half_extent)
    {
        "arena_half_extent"
    } else if config.max_episode_ticks == 0 {
        "max_episode_ticks"
    } else if config.target_deposits == 0 {
        "target_deposits"
    } else if !positive(config.agent_radius) {
        "agent_radius"
    } else if !positive(config.agent_half_height) {
        "agent_half_height"
    } else if !positive(config.resource_radius) {
        "resource_radius"
    } else if config.pickup_margin != 0.0 && !positive(config.pickup_margin) {
        "pickup_margin"
    } else if !positive(config.dropoff_radius) || config.dropoff_radius <= config.agent_radius {
        "dropoff_radius"
    } else {
        "arena_half_extent"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_selects_defaults_and_unknown_keys_are_listed() {
        assert_eq!(
            EnvConfig::parse(EnvKind::PhysicsArena3d, &Value::Null),
            Ok(EnvConfig::Arena(ArenaConfig::default()))
        );
        let error = EnvConfig::parse(EnvKind::MultiAgentForage, &json!({"num_agent": 8}))
            .expect_err("unknown key");
        assert!(error.message.contains("unknown config keys"));
        assert_eq!(error.data["unknown"], json!(["num_agent"]));
    }

    #[test]
    fn extreme_floats_and_counts_are_rejected_with_the_key() {
        let error = parse_arena_config(&json!({"arena_half_extent": 1e20})).expect_err("1e20");
        assert_eq!(error.data["key"], json!("arena_half_extent"));
        let error = parse_forage_config(&json!({"num_agents": 9})).expect_err("9 agents");
        assert_eq!(error.data["key"], json!("num_agents"));
        let config = parse_forage_config(&json!({"num_agents": 8.0})).expect("8.0 is integral");
        assert_eq!(config.num_agents, 8);
    }

    #[test]
    fn built_environments_match_their_kind() {
        for kind in EnvKind::all() {
            let env = EnvConfig::default_for(kind)
                .build()
                .expect("default config");
            assert_eq!(env.kind_enum(), Some(kind));
        }
    }
}
