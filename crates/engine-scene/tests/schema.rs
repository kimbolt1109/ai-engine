#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Cross-check: the checked-in `scene.schema.json` covers exactly the
//! `SceneSpec` serde shape (root required fields, struct properties and
//! enum values), so the schema and the types cannot drift apart silently.

use std::collections::BTreeSet;

use serde_json::{json, Value};

fn keys(value: &Value) -> BTreeSet<String> {
    value
        .as_array()
        .expect("array")
        .iter()
        .map(|item| item.as_str().expect("string").to_string())
        .collect()
}

fn set(items: &[&str]) -> BTreeSet<String> {
    items.iter().map(|item| item.to_string()).collect()
}

fn props(schema: &Value, def: &str) -> BTreeSet<String> {
    schema["$defs"][def]["properties"]
        .as_object()
        .expect("properties")
        .keys()
        .cloned()
        .collect()
}

#[test]
fn schema_covers_spec_fields() {
    let schema = engine_scene::schema_json();
    assert_eq!(
        schema["$schema"],
        json!("https://json-schema.org/draft/2020-12/schema")
    );
    assert_eq!(
        keys(&schema["required"]),
        set(&[
            "agents",
            "format",
            "name",
            "observations",
            "room",
            "terminations",
        ])
    );
    let root_props: BTreeSet<String> = schema["properties"]
        .as_object()
        .expect("root properties")
        .keys()
        .cloned()
        .collect();
    assert_eq!(
        root_props,
        set(&[
            "agents",
            "dt",
            "format",
            "gravity",
            "name",
            "observations",
            "rewards",
            "room",
            "spawners",
            "terminations",
        ])
    );
    // Struct defs: exact property sets (the serde field names).
    let struct_defs: Vec<(&str, Vec<&str>)> = vec![
        (
            "RoomSpec",
            vec!["half_extent", "wall_height", "wall_thickness"],
        ),
        (
            "AgentSpec",
            vec![
                "shape",
                "spawn",
                "controller",
                "semantic",
                "friction",
                "damping",
                "lock_rotation_xz",
            ],
        ),
        (
            "BodySpec",
            vec![
                "kind",
                "friction",
                "restitution",
                "density",
                "damping",
                "semantic",
                "lock_rotation_xz",
            ],
        ),
        (
            "SpawnerSpec",
            vec![
                "name",
                "role",
                "shape",
                "body",
                "placement",
                "count",
                "size_random",
                "marker_radius",
            ],
        ),
    ];
    for (def, expected) in &struct_defs {
        assert_eq!(
            props(&schema, def),
            set(expected),
            "{def} properties drifted from spec.rs"
        );
        assert_eq!(schema["$defs"][def]["additionalProperties"], json!(false));
    }
    // Enum defs: exact variant spellings.
    let enum_defs: Vec<(&str, Vec<&str>)> = vec![
        (
            "RoleSpec",
            vec![
                "floor",
                "wall",
                "obstacle",
                "agent",
                "goal",
                "resource",
                "drop_site",
                "team_score",
            ],
        ),
        ("BodyKindSpec", vec!["fixed", "dynamic"]),
        ("AxisSpec", vec!["x", "y", "z"]),
    ];
    for (def, expected) in &enum_defs {
        assert_eq!(
            keys(&schema["$defs"][def]["enum"]),
            set(expected),
            "{def} enum drifted"
        );
    }
    // Tagged term defs: the `kind` discriminator enums.
    let kind_defs: Vec<(&str, Vec<&str>)> = vec![
        ("ShapeSpec", vec!["cuboid", "ball", "capsule_y"]),
        ("PlacementTerm", vec!["fixed", "uniform_box", "rejection"]),
        ("AvoidTerm", vec!["origin_distance", "occupied", "none"]),
        ("FallbackTerm", vec!["spiral", "point"]),
        ("FallbackRadius", vec!["half_minus", "half_scale"]),
        ("SizeRandom", vec!["cuboid_half_extents", "ball_radius"]),
        ("ControllerTerm", vec!["yaw_force", "direct_force"]),
        (
            "ObservationTerm",
            vec![
                "lidar_rings",
                "ego_pose",
                "linvel",
                "yaw_sincos",
                "angvel_axis",
                "relative_vector",
            ],
        ),
        (
            "RewardTerm",
            vec![
                "distance_potential",
                "per_tick",
                "contact_penalty",
                "reach_bonus",
            ],
        ),
        (
            "TerminationTerm",
            vec!["within_distance", "tick_limit", "below_height"],
        ),
    ];
    for (def, expected) in &kind_defs {
        assert_eq!(
            keys(&schema["$defs"][def]["properties"]["kind"]["enum"]),
            set(expected),
            "{def} kind enum drifted"
        );
    }
    // Both checked-in scenes use only schema-known root keys.
    for text in [
        include_str!("../../../scenes/physics_arena_3d.scene.json"),
        include_str!("../../../scenes/push_box.scene.json"),
    ] {
        let scene: Value = serde_json::from_str(text).expect("scene parses");
        for key in scene.as_object().expect("object").keys() {
            assert!(root_props.contains(key), "scene key {key} not in schema");
        }
    }
}
