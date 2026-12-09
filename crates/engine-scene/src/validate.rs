//! SceneSpec validation: structural bounds and cross-references, reported
//! as JSON pointers into the spec (`/room/half_extent`,
//! `/spawners/1/placement/attempts`, …). Validation never panics and never
//! builds anything; a spec that passes here can still fail to *build*
//! (stage 2), but every numeric leaf is at least finite and bounded, so no
//! malformed spec reaches physics through an extreme value.

use crate::spec::{
    AvoidTerm, ControllerTerm, FallbackRadius, FallbackTerm, ObservationTerm, PlacementTerm,
    RewardTerm, RoleSpec, SceneSpec, ShapeSpec, SizeRandom, SpawnerSpec, TerminationTerm,
};

/// The largest magnitude any numeric leaf may take (room/agent sizes in
/// metres, forces, rewards). `dt` and probabilities have tighter bounds.
const MAX_ABS: f32 = 10_000.0;

/// A validation rejection at an exact JSON pointer in the spec.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpecError {
    pub pointer: String,
    pub message: String,
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}: {}", self.pointer, self.message)
    }
}

impl std::error::Error for SpecError {}

fn err(pointer: String, message: impl Into<String>) -> SpecError {
    SpecError {
        pointer,
        message: message.into(),
    }
}

fn finite_bounded(value: f32, pointer: &str) -> Result<(), SpecError> {
    if !value.is_finite() || value.abs() > MAX_ABS {
        return Err(err(
            pointer.into(),
            format!("must be finite with |value| <= {MAX_ABS}"),
        ));
    }
    Ok(())
}

fn positive_bounded(value: f32, pointer: &str) -> Result<(), SpecError> {
    if !value.is_finite() || value <= 0.0 || value > MAX_ABS {
        return Err(err(
            pointer.into(),
            format!("must be finite and in (0, {MAX_ABS}]"),
        ));
    }
    Ok(())
}

fn nonnegative_bounded(value: f32, pointer: &str) -> Result<(), SpecError> {
    if !value.is_finite() || !(0.0..=MAX_ABS).contains(&value) {
        return Err(err(
            pointer.into(),
            format!("must be finite and in [0, {MAX_ABS}]"),
        ));
    }
    Ok(())
}

fn vec3(
    value: [f32; 3],
    pointer: &str,
    check: fn(f32, &str) -> Result<(), SpecError>,
) -> Result<(), SpecError> {
    for (index, component) in value.iter().enumerate() {
        check(*component, &format!("{pointer}/{index}"))?;
    }
    Ok(())
}

fn vec2(
    value: [f32; 2],
    pointer: &str,
    check: fn(f32, &str) -> Result<(), SpecError>,
) -> Result<(), SpecError> {
    for (index, component) in value.iter().enumerate() {
        check(*component, &format!("{pointer}/{index}"))?;
    }
    Ok(())
}

fn validate_shape(shape: &ShapeSpec, pointer: &str) -> Result<(), SpecError> {
    match shape {
        ShapeSpec::Cuboid { half_extents } => vec3(
            *half_extents,
            &format!("{pointer}/half_extents"),
            positive_bounded,
        ),
        ShapeSpec::Ball { radius } => positive_bounded(*radius, &format!("{pointer}/radius")),
        ShapeSpec::CapsuleY {
            half_height,
            radius,
        } => {
            nonnegative_bounded(*half_height, &format!("{pointer}/half_height"))?;
            positive_bounded(*radius, &format!("{pointer}/radius"))
        }
    }
}

fn agent_radius(shape: &ShapeSpec) -> f32 {
    match shape {
        ShapeSpec::Cuboid { half_extents } => half_extents[0],
        ShapeSpec::Ball { radius } => *radius,
        ShapeSpec::CapsuleY { radius, .. } => *radius,
    }
}

fn validate_placement(placement: &PlacementTerm, pointer: &str) -> Result<(), SpecError> {
    match placement {
        PlacementTerm::Fixed { position } => {
            vec3(*position, &format!("{pointer}/position"), finite_bounded)
        }
        PlacementTerm::UniformBox {
            center,
            half_extents,
        } => {
            vec3(*center, &format!("{pointer}/center"), finite_bounded)?;
            vec3(
                *half_extents,
                &format!("{pointer}/half_extents"),
                nonnegative_bounded,
            )
        }
        PlacementTerm::Rejection {
            min,
            max,
            avoid,
            attempts,
            fallback,
        } => {
            vec2(*min, &format!("{pointer}/min"), finite_bounded)?;
            vec2(*max, &format!("{pointer}/max"), finite_bounded)?;
            for axis in 0..2 {
                if min[axis] >= max[axis] {
                    return Err(err(
                        format!("{pointer}/min/{axis}"),
                        "placement min must be below max on every axis",
                    ));
                }
            }
            match avoid {
                AvoidTerm::OriginDistance { min_distance } => {
                    nonnegative_bounded(*min_distance, &format!("{pointer}/avoid/min_distance"))
                }
                AvoidTerm::Occupied { clearance_sq } => {
                    nonnegative_bounded(*clearance_sq, &format!("{pointer}/avoid/clearance_sq"))
                }
                AvoidTerm::None => Ok(()),
            }?;
            if *attempts == 0 || *attempts > 4096 {
                return Err(err(
                    format!("{pointer}/attempts"),
                    "attempts must be in [1, 4096]",
                ));
            }
            match fallback {
                FallbackTerm::Spiral {
                    angle_per_index,
                    angle_offset,
                    radius,
                } => {
                    finite_bounded(
                        *angle_per_index,
                        &format!("{pointer}/fallback/angle_per_index"),
                    )?;
                    finite_bounded(*angle_offset, &format!("{pointer}/fallback/angle_offset"))?;
                    match radius {
                        FallbackRadius::HalfMinus { amount } => nonnegative_bounded(
                            *amount,
                            &format!("{pointer}/fallback/radius/amount"),
                        ),
                        FallbackRadius::HalfScale { scale } => {
                            nonnegative_bounded(*scale, &format!("{pointer}/fallback/radius/scale"))
                        }
                    }
                }
                FallbackTerm::Point { position } => vec3(
                    *position,
                    &format!("{pointer}/fallback/position"),
                    finite_bounded,
                ),
            }
        }
    }
}

fn validate_size_random(size: &SizeRandom, pointer: &str) -> Result<(), SpecError> {
    match size {
        SizeRandom::CuboidHalfExtents { min, max } => {
            vec3(*min, &format!("{pointer}/min"), positive_bounded)?;
            vec3(*max, &format!("{pointer}/max"), positive_bounded)?;
            for axis in 0..3 {
                if min[axis] > max[axis] {
                    return Err(err(
                        format!("{pointer}/min/{axis}"),
                        "size min must not exceed max on any axis",
                    ));
                }
            }
            Ok(())
        }
        SizeRandom::BallRadius {
            radius_min,
            radius_max,
            height_min,
            height_max,
        } => {
            positive_bounded(*radius_min, &format!("{pointer}/radius_min"))?;
            positive_bounded(*radius_max, &format!("{pointer}/radius_max"))?;
            if radius_min > radius_max {
                return Err(err(
                    format!("{pointer}/radius_max"),
                    "radius_max must be at least radius_min",
                ));
            }
            nonnegative_bounded(*height_min, &format!("{pointer}/height_min"))?;
            nonnegative_bounded(*height_max, &format!("{pointer}/height_max"))?;
            if height_min > height_max {
                return Err(err(
                    format!("{pointer}/height_max"),
                    "height_max must be at least height_min",
                ));
            }
            Ok(())
        }
    }
}

fn validate_spawner_shape_body(spawner: &SpawnerSpec, pointer: &str) -> Result<(), SpecError> {
    let has_collider = spawner.shape.is_some() || spawner.size_random.is_some();
    if spawner.body.is_some() && !has_collider {
        return Err(err(
            format!("{pointer}/shape"),
            "a body without a shape or size_random cannot be built",
        ));
    }
    if spawner.body.is_none() && has_collider {
        return Err(err(
            format!("{pointer}/body"),
            "a shape without a body would be a marker with a collider",
        ));
    }
    if let Some(shape) = &spawner.shape {
        validate_shape(shape, &format!("{pointer}/shape"))?;
    }
    if let Some(body) = &spawner.body {
        validate_body(body, &format!("{pointer}/body"))?;
    }
    if let Some(size) = &spawner.size_random {
        validate_size_random(size, &format!("{pointer}/size_random"))?;
    }
    let marker_role = matches!(spawner.role, RoleSpec::Goal | RoleSpec::DropSite);
    match (marker_role, spawner.marker_radius) {
        (true, None) => Err(err(
            format!("{pointer}/marker_radius"),
            "Goal/DropSite spawners must declare marker_radius",
        )),
        (true, Some(radius)) => positive_bounded(radius, &format!("{pointer}/marker_radius")),
        (false, Some(_)) => Err(err(
            format!("{pointer}/marker_radius"),
            "only Goal/DropSite spawners may declare marker_radius",
        )),
        (false, None) => Ok(()),
    }
}

fn validate_body(body: &crate::spec::BodySpec, pointer: &str) -> Result<(), SpecError> {
    if !body.friction.is_finite() || body.friction < 0.0 || body.friction > MAX_ABS {
        return Err(err(
            format!("{pointer}/friction"),
            "friction must be finite and nonnegative",
        ));
    }
    if !body.restitution.is_finite() || !(0.0..=1.0).contains(&body.restitution) {
        return Err(err(
            format!("{pointer}/restitution"),
            "restitution must be in [0, 1]",
        ));
    }
    positive_bounded(body.density, &format!("{pointer}/density"))?;
    vec2(
        body.damping,
        &format!("{pointer}/damping"),
        nonnegative_bounded,
    )
}

/// Validates a parsed spec. Errors carry the exact JSON pointer of the
/// offending leaf (or of the missing cross-reference target).
pub fn validate(spec: &SceneSpec) -> Result<(), SpecError> {
    if spec.format != crate::spec::SCENE_FORMAT {
        return Err(err(
            "/format".into(),
            format!("format must be {:?}", crate::spec::SCENE_FORMAT),
        ));
    }
    if spec.name.is_empty() || spec.name.len() > 128 {
        return Err(err("/name".into(), "name must be 1..=128 bytes"));
    }
    if !spec.dt.is_finite() || spec.dt <= 0.0 || spec.dt > 1.0 {
        return Err(err("/dt".into(), "dt must be finite and in (0, 1]"));
    }
    vec3(spec.gravity, "/gravity", finite_bounded)?;
    positive_bounded(spec.room.half_extent, "/room/half_extent")?;
    positive_bounded(spec.room.wall_height, "/room/wall_height")?;
    positive_bounded(spec.room.wall_thickness, "/room/wall_thickness")?;

    if spec.agents.is_empty() {
        return Err(err("/agents".into(), "at least one agent is required"));
    }
    let mut max_agent_radius: f32 = 0.0;
    for (index, agent) in spec.agents.iter().enumerate() {
        let base = format!("/agents/{index}");
        validate_shape(&agent.shape, &format!("{base}/shape"))?;
        max_agent_radius = max_agent_radius.max(agent_radius(&agent.shape));
        validate_placement(&agent.spawn, &format!("{base}/spawn"))?;
        match &agent.controller {
            ControllerTerm::YawForce {
                forward_force,
                strafe_force,
                yaw_torque,
            } => {
                finite_bounded(*forward_force, &format!("{base}/controller/forward_force"))?;
                finite_bounded(*strafe_force, &format!("{base}/controller/strafe_force"))?;
                finite_bounded(*yaw_torque, &format!("{base}/controller/yaw_torque"))?;
            }
            ControllerTerm::DirectForce { scale, yaw_torque } => {
                finite_bounded(*scale, &format!("{base}/controller/scale"))?;
                finite_bounded(*yaw_torque, &format!("{base}/controller/yaw_torque"))?;
            }
        }
        if !agent.friction.is_finite() || agent.friction < 0.0 || agent.friction > MAX_ABS {
            return Err(err(
                format!("{base}/friction"),
                "friction must be finite and nonnegative",
            ));
        }
        vec2(
            agent.damping,
            &format!("{base}/damping"),
            nonnegative_bounded,
        )?;
    }
    if spec.room.half_extent <= spec.room.wall_thickness + max_agent_radius {
        return Err(err(
            "/room/half_extent".into(),
            "half_extent must exceed wall_thickness + agent radius",
        ));
    }

    let mut seen_names: Vec<&str> = Vec::new();
    let mut present_roles: Vec<RoleSpec> = vec![RoleSpec::Agent];
    let mut marker_roles: Vec<RoleSpec> = Vec::new();
    for (index, spawner) in spec.spawners.iter().enumerate() {
        let base = format!("/spawners/{index}");
        if spawner.name.is_empty() || spawner.name.len() > 128 {
            return Err(err(format!("{base}/name"), "name must be 1..=128 bytes"));
        }
        if seen_names.contains(&spawner.name.as_str()) {
            return Err(err(format!("{base}/name"), "duplicate spawner name"));
        }
        seen_names.push(&spawner.name);
        if spawner.count == 0 || spawner.count > 4096 {
            return Err(err(format!("{base}/count"), "count must be in [1, 4096]"));
        }
        validate_spawner_shape_body(spawner, &base)?;
        validate_placement(&spawner.placement, &format!("{base}/placement"))?;
        present_roles.push(spawner.role);
        if spawner.marker_radius.is_some() {
            marker_roles.push(spawner.role);
        }
    }

    if spec.observations.is_empty() {
        return Err(err(
            "/observations".into(),
            "at least one observation term is required",
        ));
    }
    for (index, term) in spec.observations.iter().enumerate() {
        let base = format!("/observations/{index}");
        match term {
            ObservationTerm::LidarRings {
                rays,
                max_distance,
                ring_elevation_step,
                origin_height_offset,
            } => {
                if *rays < 4 || *rays > 1024 || !rays.is_multiple_of(2) {
                    return Err(err(
                        format!("{base}/rays"),
                        "rays must be even and in [4, 1024]",
                    ));
                }
                positive_bounded(*max_distance, &format!("{base}/max_distance"))?;
                finite_bounded(*ring_elevation_step, &format!("{base}/ring_elevation_step"))?;
                finite_bounded(
                    *origin_height_offset,
                    &format!("{base}/origin_height_offset"),
                )?;
            }
            ObservationTerm::RelativeVector { target_role } => {
                if !present_roles.contains(target_role) {
                    return Err(err(
                        format!("{base}/target_role"),
                        "no agent or spawner has this role",
                    ));
                }
            }
            ObservationTerm::EgoPose
            | ObservationTerm::Linvel
            | ObservationTerm::YawSincos
            | ObservationTerm::AngvelAxis { .. } => {}
        }
    }

    for (index, term) in spec.rewards.iter().enumerate() {
        let base = format!("/rewards/{index}");
        match term {
            RewardTerm::DistancePotential { target_role, scale } => {
                if !present_roles.contains(target_role) {
                    return Err(err(
                        format!("{base}/target_role"),
                        "no agent or spawner has this role",
                    ));
                }
                finite_bounded(*scale, &format!("{base}/scale"))?;
            }
            RewardTerm::PerTick { reward } => {
                finite_bounded(*reward, &format!("{base}/reward"))?;
            }
            RewardTerm::ContactPenalty { amount } => {
                finite_bounded(*amount, &format!("{base}/amount"))?;
            }
            RewardTerm::ReachBonus { amount } => {
                finite_bounded(*amount, &format!("{base}/amount"))?;
            }
        }
    }

    if spec.terminations.is_empty() {
        return Err(err(
            "/terminations".into(),
            "at least one termination term is required",
        ));
    }
    for (index, term) in spec.terminations.iter().enumerate() {
        let base = format!("/terminations/{index}");
        match term {
            TerminationTerm::WithinDistance {
                target_role,
                margin,
            } => {
                nonnegative_bounded(*margin, &format!("{base}/margin"))?;
                if !marker_roles.contains(target_role) {
                    return Err(err(
                        format!("{base}/target_role"),
                        "WithinDistance needs a spawner with this role and a marker_radius",
                    ));
                }
            }
            TerminationTerm::TickLimit { ticks } => {
                if *ticks == 0 {
                    return Err(err(format!("{base}/ticks"), "ticks must be at least 1"));
                }
            }
            TerminationTerm::BelowHeight { height } => {
                finite_bounded(*height, &format!("{base}/height"))?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    fn set_pointer(value: &mut Value, pointer: &str, replacement: Value) {
        let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
        fn walk(cursor: &mut Value, parts: &[&str], replacement: Value) {
            if parts.len() == 1 {
                match cursor {
                    Value::Object(map) => {
                        map.insert(parts[0].to_string(), replacement);
                    }
                    Value::Array(items) => {
                        items[parts[0].parse::<usize>().expect("index")] = replacement;
                    }
                    _ => panic!("bad pointer"),
                }
                return;
            }
            match cursor {
                Value::Object(map) => walk(
                    map.get_mut(parts[0]).expect("key"),
                    &parts[1..],
                    replacement,
                ),
                Value::Array(items) => walk(
                    &mut items[parts[0].parse::<usize>().expect("index")],
                    &parts[1..],
                    replacement,
                ),
                _ => panic!("bad pointer"),
            }
        }
        walk(value, &parts, replacement);
    }

    fn remove_pointer(value: &mut Value, pointer: &str) {
        let parts: Vec<&str> = pointer.trim_start_matches('/').split('/').collect();
        let (last, parents) = parts.split_last().expect("non-empty");
        fn walk<'a>(cursor: &'a mut Value, parts: &[&str]) -> &'a mut Value {
            match cursor {
                Value::Object(map) => map.get_mut(parts[0]).expect("key"),
                Value::Array(items) => &mut items[parts[0].parse::<usize>().expect("index")],
                _ => panic!("bad pointer"),
            }
        }
        let mut cursor = value;
        for part in parents {
            cursor = walk(cursor, &[part]);
        }
        match cursor {
            Value::Object(map) => {
                map.remove(*last);
            }
            _ => panic!("remove only supports object keys"),
        }
    }

    #[test]
    fn invalid_specs_report_json_pointer() {
        let base = serde_json::to_value(crate::spec::tests::arena_spec()).expect("base");
        // (mutation description, pointer to set ("" = remove), value, expected pointer)
        let cases: Vec<(&str, &str, Value, &str)> = vec![
            ("wrong format", "/format", json!("other"), "/format"),
            ("empty name", "/name", json!(""), "/name"),
            ("zero dt", "/dt", json!(0), "/dt"),
            ("dt above 1", "/dt", json!(1.5), "/dt"),
            ("gravity extreme", "/gravity/1", json!(1e20), "/gravity/1"),
            (
                "zero half extent",
                "/room/half_extent",
                json!(0),
                "/room/half_extent",
            ),
            (
                "negative wall height",
                "/room/wall_height",
                json!(-1),
                "/room/wall_height",
            ),
            (
                "room too small for agent",
                "/room/wall_thickness",
                json!(9.5),
                "/room/half_extent",
            ),
            (
                "zero agent radius",
                "/agents/0/shape/radius",
                json!(0),
                "/agents/0/shape/radius",
            ),
            (
                "negative capsule half height",
                "/agents/0/shape/half_height",
                json!(-1),
                "/agents/0/shape/half_height",
            ),
            (
                "extreme controller force",
                "/agents/0/controller/forward_force",
                json!(1e20),
                "/agents/0/controller/forward_force",
            ),
            (
                "extreme agent spawn",
                "/agents/0/spawn/position/1",
                json!(1e20),
                "/agents/0/spawn/position/1",
            ),
            (
                "zero spawner count",
                "/spawners/0/count",
                json!(0),
                "/spawners/0/count",
            ),
            (
                "goal without radius",
                "/spawners/0/marker_radius",
                json!(null),
                "/spawners/0/marker_radius",
            ),
            (
                "obstacle with marker radius",
                "/spawners/1/marker_radius",
                json!(1.0),
                "/spawners/1/marker_radius",
            ),
            (
                "zero attempts",
                "/spawners/1/placement/attempts",
                json!(0),
                "/spawners/1/placement/attempts",
            ),
            (
                "inverted placement bounds",
                "/spawners/1/placement/min/0",
                json!(99),
                "/spawners/1/placement/min/0",
            ),
            (
                "negative clearance",
                "/spawners/1/placement/avoid/clearance_sq",
                json!(-1),
                "/spawners/1/placement/avoid/clearance_sq",
            ),
            (
                "size min above max",
                "/spawners/1/size_random/min/1",
                json!(5.0),
                "/spawners/1/size_random/min/1",
            ),
            (
                "zero ball radius min",
                "/spawners/2/size_random/radius_min",
                json!(0),
                "/spawners/2/size_random/radius_min",
            ),
            (
                "restitution above 1",
                "/spawners/2/body/restitution",
                json!(2.0),
                "/spawners/2/body/restitution",
            ),
            (
                "duplicate spawner name",
                "/spawners/1/name",
                json!("goal"),
                "/spawners/1/name",
            ),
            (
                "odd lidar rays",
                "/observations/0/rays",
                json!(15),
                "/observations/0/rays",
            ),
            (
                "zero lidar range",
                "/observations/0/max_distance",
                json!(0),
                "/observations/0/max_distance",
            ),
            (
                "relative vector to absent role",
                "/observations/2/target_role",
                json!("resource"),
                "/observations/2/target_role",
            ),
            (
                "extreme reward scale",
                "/rewards/0/scale",
                json!(1e20),
                "/rewards/0/scale",
            ),
            (
                "potential to absent role",
                "/rewards/0/target_role",
                json!("drop_site"),
                "/rewards/0/target_role",
            ),
            (
                "negative reach margin",
                "/terminations/0/margin",
                json!(-1),
                "/terminations/0/margin",
            ),
            (
                "zero tick limit",
                "/terminations/1/ticks",
                json!(0),
                "/terminations/1/ticks",
            ),
            ("no agents", "/agents", json!([]), "/agents"),
            (
                "no observations",
                "/observations",
                json!([]),
                "/observations",
            ),
            (
                "no terminations",
                "/terminations",
                json!([]),
                "/terminations",
            ),
        ];
        assert!(cases.len() >= 20, "the spec asks for at least 20");
        for (label, pointer, replacement, expected) in cases {
            let mut value = base.clone();
            if pointer == "/spawners/0/marker_radius" {
                remove_pointer(&mut value, pointer);
            } else {
                set_pointer(&mut value, pointer, replacement);
            }
            let spec: SceneSpec = serde_json::from_value(value).unwrap_or_else(|error| {
                panic!("{label}: mutated spec must still deserialize: {error}")
            });
            let error = validate(&spec)
                .err()
                .unwrap_or_else(|| panic!("{label}: must be rejected"));
            assert_eq!(error.pointer, expected, "{label}");
        }
        // A body on a marker spawner (shape-less) is rejected at /shape.
        let mut value = base.clone();
        set_pointer(
            &mut value,
            "/spawners/0/body",
            json!({"kind": "fixed", "friction": 0.5, "semantic": 1}),
        );
        let spec: SceneSpec = serde_json::from_value(value).expect("deserialize");
        let error = validate(&spec).expect_err("body without shape");
        assert_eq!(error.pointer, "/spawners/0/shape");
    }
}
