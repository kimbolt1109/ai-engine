//! Strict rollout grammar shared by search and scheduled environment steps.

use engine_core::EntityId;
use engine_vec::{
    Branch, BranchError, BranchInput, BranchResult, DistanceTarget, EventKind, Segment,
    UntilCondition, MAX_UNTIL_CONDITIONS,
};
use serde_json::{json, Map, Value};

use crate::server::{action_number, as_object, json_u64, required_u64, RpcError};

pub(crate) const DEFAULT_RETURN: &[&str] = &[
    "reward_sum",
    "discounted_return",
    "steps",
    "tick",
    "terminated",
    "truncated",
    "stop_reason",
    "final_hash",
];
const RETURN_FIELDS: &[&str] = &[
    "reward_sum",
    "discounted_return",
    "steps",
    "tick",
    "terminated",
    "truncated",
    "stop_reason",
    "final_hash",
    "events",
    "final_obs",
];

pub(crate) fn keys(map: &Map<String, Value>, allowed: &[&str]) -> Result<(), RpcError> {
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(RpcError::invalid_params(format!("unknown key `{key}`")));
        }
    }
    Ok(())
}

fn finite(value: &Value) -> Result<f32, RpcError> {
    value
        .as_f64()
        .map(|n| n as f32)
        .filter(|n| n.is_finite())
        .ok_or_else(|| RpcError::invalid_params("expected a finite f32"))
}

fn entity(value: &Value) -> Result<EntityId, RpcError> {
    json_u64(value)
        .and_then(EntityId::from_raw)
        .ok_or_else(|| RpcError::invalid_params("entity must be a nonzero integer"))
}

pub(crate) fn parse_until(value: Option<&Value>) -> Result<Vec<UntilCondition>, RpcError> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let map = as_object(value)?;
    keys(map, &["any_of"])?;
    let conditions = map
        .get("any_of")
        .and_then(Value::as_array)
        .filter(|conditions| !conditions.is_empty())
        .ok_or_else(|| RpcError::invalid_params("until.any_of must be a nonempty array"))?;
    // Conditions run after every tick and the tick budget does not count them,
    // so the list is capped here, before anything is parsed or stepped.
    if conditions.len() > MAX_UNTIL_CONDITIONS {
        return Err(RpcError::invalid_params(format!(
            "until.any_of lists at most {MAX_UNTIL_CONDITIONS} conditions"
        ))
        .with_data(json!({"limit":MAX_UNTIL_CONDITIONS,"got":conditions.len()})));
    }
    conditions
        .iter()
        .map(|value| {
            let map = as_object(value)?;
            if let Some(event) = map.get("event") {
                keys(map, &["event", "entity"])?;
                let event = event
                    .as_str()
                    .and_then(EventKind::parse)
                    .ok_or_else(|| RpcError::invalid_params("unknown event type"))?;
                return Ok(UntilCondition::Event {
                    event,
                    entity: map.get("entity").map(entity).transpose()?,
                });
            }
            if let Some(distance) = map.get("distance") {
                keys(map, &["distance"])?;
                let distance = as_object(distance)?;
                keys(distance, &["a", "b", "lte"])?;
                let a = entity(distance.get("a").unwrap_or(&Value::Null))?;
                let target = match distance.get("b") {
                    Some(Value::Array(point)) if point.len() == 3 => DistanceTarget::Point([
                        finite(&point[0])?,
                        finite(&point[1])?,
                        finite(&point[2])?,
                    ]),
                    Some(value) => DistanceTarget::Entity(entity(value)?),
                    None => return Err(RpcError::invalid_params("distance requires b")),
                };
                let lte = finite(distance.get("lte").unwrap_or(&Value::Null))?;
                return Ok(UntilCondition::Distance { a, target, lte });
            }
            if let Some(reward) = map.get("reward_sum") {
                keys(map, &["reward_sum"])?;
                let reward = as_object(reward)?;
                keys(reward, &["gte", "lte"])?;
                return Ok(UntilCondition::RewardSum {
                    gte: reward.get("gte").map(finite).transpose()?,
                    lte: reward.get("lte").map(finite).transpose()?,
                });
            }
            keys(map, &["tick"])?;
            Ok(UntilCondition::Tick {
                value: required_u64(map, "tick")?,
            })
        })
        .collect()
}

pub(crate) fn parse_action(value: &Value, dim: usize) -> Result<Vec<f32>, RpcError> {
    let action = value
        .as_array()
        .ok_or_else(|| RpcError::invalid_params("`action` must be an array"))?;
    if action.len() != dim {
        return Err(RpcError::invalid_params("action length mismatch")
            .with_data(json!({"expected":dim,"got":action.len()})));
    }
    action
        .iter()
        .enumerate()
        .map(|(index, value)| action_number(value, index))
        .collect()
}

pub(crate) fn parse_schedule(value: &Value, dim: usize) -> Result<Vec<Segment>, RpcError> {
    let schedule = value
        .as_array()
        .filter(|s| !s.is_empty())
        .ok_or_else(|| RpcError::invalid_params("schedule must be a nonempty array"))?;
    if schedule.len() > 4096 {
        return Err(RpcError::invalid_params(
            "schedule has more than 4096 segments",
        ));
    }
    schedule
        .iter()
        .map(|segment| {
            let map = as_object(segment)?;
            keys(map, &["action", "ticks"])?;
            let action = parse_action(map.get("action").unwrap_or(&Value::Null), dim)?;
            let ticks = required_u64(map, "ticks")?;
            if ticks == 0 {
                return Err(RpcError::invalid_params("ticks must be >= 1"));
            }
            Ok(Segment { action, ticks })
        })
        .collect()
}

pub(crate) fn parse_branch(value: &Value, dim: usize) -> Result<Branch, RpcError> {
    let map = as_object(value)?;
    keys(map, &["schedule", "actions", "until"])?;
    let input = match (map.get("schedule"), map.get("actions")) {
        (Some(schedule), None) => BranchInput::Schedule(parse_schedule(schedule, dim)?),
        (None, Some(actions)) => {
            let actions = actions
                .as_array()
                .filter(|a| !a.is_empty())
                .ok_or_else(|| RpcError::invalid_params("actions must be a nonempty array"))?;
            BranchInput::Actions(
                actions
                    .iter()
                    .map(|action| parse_action(action, dim))
                    .collect::<Result<_, _>>()?,
            )
        }
        _ => {
            return Err(RpcError::invalid_params(
                "exactly one of schedule or actions is required",
            ))
        }
    };
    Ok(Branch {
        input,
        until: parse_until(map.get("until"))?,
    })
}

pub(crate) fn return_fields(value: Option<&Value>) -> Result<Vec<String>, RpcError> {
    let Some(value) = value else {
        return Ok(DEFAULT_RETURN.iter().map(|s| (*s).to_string()).collect());
    };
    let list = value
        .as_array()
        .ok_or_else(|| RpcError::invalid_params("return must be an array"))?;
    // Each listed field is built once per branch, so the list is bounded by the
    // field set itself: reject oversize and repeated entries before any stepping.
    if list.len() > RETURN_FIELDS.len() {
        return Err(RpcError::invalid_params(format!(
            "return lists at most {} fields",
            RETURN_FIELDS.len()
        )));
    }
    let mut fields: Vec<String> = Vec::with_capacity(list.len());
    for value in list {
        let field = value
            .as_str()
            .filter(|s| RETURN_FIELDS.contains(s))
            .ok_or_else(|| RpcError::invalid_params("unknown return field"))?;
        if fields.iter().any(|seen| seen == field) {
            return Err(RpcError::invalid_params(format!(
                "duplicate return field `{field}`"
            )));
        }
        fields.push(field.to_string());
    }
    Ok(fields)
}

pub(crate) fn branch_error(error: BranchError) -> RpcError {
    match error {
        BranchError::Invalid { branch, message } => {
            RpcError::invalid_params(format!("branch {branch}: {message}"))
                .with_data(json!({"branch":branch}))
        }
        BranchError::Limit {
            branch,
            total,
            limit,
        } => RpcError::limit(limit, total)
            .with_data(json!({"branch":branch,"limit":limit,"current":total})),
        BranchError::Done { branch } => RpcError::new(-32005, "episode finished; call env/reset")
            .with_data(json!({"branch":branch})),
        other => RpcError::internal(other.to_string()),
    }
}

pub(crate) fn result_value(result: &BranchResult, fields: &[String]) -> Result<Value, RpcError> {
    let mut map = Map::new();
    for field in fields {
        let value = match field.as_str() {
            "reward_sum" => json!(result.reward_sum),
            "discounted_return" => json!(result.discounted_return),
            "steps" => json!(result.steps),
            "tick" => json!(result.tick),
            "terminated" => json!(result.terminated),
            "truncated" => json!(result.truncated),
            "stop_reason" => json!(result.stop_reason.as_str()),
            "final_hash" => json!(result.final_hash.map(|hash| hash.to_hex())),
            "final_obs" => json!(result.final_obs),
            "events" => {
                let events = result
                    .events
                    .as_deref()
                    .unwrap_or(&[])
                    .iter()
                    .map(|event| {
                        let mut value = serde_json::to_value(&event.event)
                            .map_err(|error| RpcError::internal(error.to_string()))?;
                        if let Some(map) = value.as_object_mut() {
                            map.insert("tick".to_string(), json!(event.tick));
                        }
                        Ok(value)
                    })
                    .collect::<Result<Vec<_>, RpcError>>()?;
                map.insert(
                    "events_truncated".to_string(),
                    json!(result.events_truncated),
                );
                json!(events)
            }
            _ => return Err(RpcError::internal("unvalidated return field")),
        };
        map.insert(field.clone(), value);
    }
    Ok(Value::Object(map))
}
