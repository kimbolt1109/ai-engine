//! JSON configuration of the reference environments.
//!
//! The stdio protocol (`env/create`) and the C ABI (`ai_engine_vec_create_ex`)
//! accept the same `config` object, validated by the same code: unknown keys,
//! out-of-range numbers and non-integral counts are rejected with a
//! [`ConfigError`] before any environment is built, so a request that passes
//! here can never reach a physics panic through an extreme value.

use serde_json::{json, Map, Value};

use engine_core::EnvError;

use crate::{AnyEnv, ArenaConfig, EnvKind, ForageConfig, MultiAgentForage, PhysicsArena};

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

    /// Builds a fresh, un-reset environment with this configuration.
    pub fn build(&self) -> Result<AnyEnv, EnvError> {
        match self {
            Self::Arena(config) => Ok(AnyEnv::Arena(PhysicsArena::new(*config)?)),
            Self::Forage(config) => Ok(AnyEnv::Forage(MultiAgentForage::new(*config)?)),
        }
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

fn config_int(
    map: &Map<String, Value>,
    key: &str,
    min: u64,
    max: u64,
) -> Result<Option<u64>, ConfigError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    let expected = format!("integer in [{min}, {max}]");
    let number = value.as_u64().or_else(|| {
        value
            .as_f64()
            .filter(|number| {
                number.is_finite()
                    && *number >= 0.0
                    && number.fract() == 0.0
                    && *number < u64::MAX as f64
            })
            .map(|number| number as u64)
    });
    number
        .filter(|number| *number >= min && *number <= max)
        .map(Some)
        .ok_or_else(|| config_error(key, &expected, value))
}

fn config_float(
    map: &Map<String, Value>,
    key: &str,
    min: f64,
    inclusive: bool,
) -> Result<Option<f32>, ConfigError> {
    let Some(value) = map.get(key) else {
        return Ok(None);
    };
    let expected = format!(
        "normal f32{} in {}{min}, 10000]",
        if inclusive && min == 0.0 {
            " or zero"
        } else {
            ""
        },
        if inclusive { "[" } else { "(" }
    );
    let number = value
        .as_f64()
        .filter(|number| {
            let cast = *number as f32;
            number.is_finite()
                && *number <= 10_000.0
                && (if inclusive {
                    *number >= min
                } else {
                    *number > min
                })
                && (cast.is_normal() || (inclusive && min == 0.0 && *number == 0.0))
        })
        .ok_or_else(|| config_error(key, &expected, value))?;
    Ok(Some(number as f32))
}

/// Parses a `physics_arena_3d` config object (`null` selects the defaults).
pub fn parse_arena_config(value: &Value) -> Result<ArenaConfig, ConfigError> {
    let mut config = ArenaConfig::default();
    if value.is_null() {
        return Ok(config);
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
    if let Some(number) = config_float(map, "arena_half_extent", 4.0, true)? {
        config.arena_half_extent = number;
    }
    if let Some(number) = config_float(map, "wall_height", 0.0, false)? {
        config.wall_height = number;
    }
    if let Some(number) = config_float(map, "wall_thickness", 0.0, false)? {
        config.wall_thickness = number;
    }
    if let Some(number) = config_int(map, "num_static_obstacles", 0, 4_000)? {
        config.num_static_obstacles = number as usize;
    }
    if let Some(number) = config_int(map, "num_dynamic_obstacles", 0, 64)? {
        config.num_dynamic_obstacles = number as usize;
    }
    if let Some(number) = config_int(map, "max_episode_ticks", 1, u64::MAX)? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = config_int(map, "lidar_rays", 4, 128)? {
        if !number.is_multiple_of(2) {
            return Err(config_error(
                "lidar_rays",
                "even integer in [4, 128]",
                &json!(number),
            ));
        }
        config.lidar_rays = number as usize;
    }
    if let Some(number) = config_float(map, "lidar_max_distance", 0.0, false)? {
        config.lidar_max_distance = number;
    }
    if let Some(number) = config_float(map, "agent_radius", 0.0, false)? {
        config.agent_radius = number;
    }
    if let Some(number) = config_float(map, "agent_half_height", 0.0, false)? {
        config.agent_half_height = number;
    }
    if let Some(number) = config_float(map, "goal_radius", 0.0, false)? {
        config.goal_radius = number;
    }
    if config.arena_half_extent <= config.wall_thickness + config.agent_radius {
        return Err(config_error(
            "arena_half_extent",
            "> wall_thickness + agent_radius",
            &json!(config.arena_half_extent),
        ));
    }
    Ok(config)
}

/// Parses a `multi_agent_forage` config object (`null` selects the defaults).
pub fn parse_forage_config(value: &Value) -> Result<ForageConfig, ConfigError> {
    let mut config = ForageConfig::default();
    if value.is_null() {
        return Ok(config);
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
    if let Some(number) = config_int(map, "num_agents", 2, 8)? {
        config.num_agents = number as usize;
    }
    if let Some(number) = config_int(map, "num_resources", 2, 64)? {
        config.num_resources = number as usize;
    }
    if let Some(number) = config_float(map, "arena_half_extent", 5.0, true)? {
        config.arena_half_extent = number;
    }
    if let Some(number) = config_int(map, "max_episode_ticks", 1, u64::MAX)? {
        config.max_episode_ticks = number;
    }
    if let Some(number) = config_int(map, "target_deposits", 1, u64::MAX)? {
        config.target_deposits = u32::try_from(number).map_err(|_| {
            config_error(
                "target_deposits",
                "integer in [1, 4294967295]",
                &json!(number),
            )
        })?;
    }
    if let Some(number) = config_float(map, "agent_radius", 0.0, false)? {
        config.agent_radius = number;
    }
    if let Some(number) = config_float(map, "agent_half_height", 0.0, false)? {
        config.agent_half_height = number;
    }
    if let Some(number) = config_float(map, "resource_radius", 0.0, false)? {
        config.resource_radius = number;
    }
    if let Some(number) = config_float(map, "pickup_margin", 0.0, true)? {
        config.pickup_margin = number;
    }
    if let Some(number) = config_float(map, "dropoff_radius", 0.0, false)? {
        config.dropoff_radius = number;
    }
    if config.dropoff_radius <= config.agent_radius {
        return Err(config_error(
            "dropoff_radius",
            "> agent_radius and <= 10000",
            &json!(config.dropoff_radius),
        ));
    }
    if config.arena_half_extent <= config.dropoff_radius + 1.0 {
        return Err(config_error(
            "arena_half_extent",
            "> dropoff_radius + 1",
            &json!(config.arena_half_extent),
        ));
    }
    Ok(config)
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
            assert_eq!(env.kind_enum(), kind);
        }
    }
}
