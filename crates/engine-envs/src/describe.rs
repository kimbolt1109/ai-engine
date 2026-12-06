//! Flat entity descriptions shared by the protocol and diagnostics.

use engine_core::EntityId;

/// One entity as exposed to tool-use agents. `None` pose means the entity has
/// no rigid body (goals, drop sites, scoreboards).
#[derive(Clone, Debug, PartialEq)]
pub struct EntityDesc {
    pub entity: EntityId,
    pub role: &'static str,
    pub position: Option<[f32; 3]>,
    pub rotation: Option<[f32; 4]>,
    pub linvel: Option<[f32; 3]>,
    pub semantic: u16,
    pub flags: Vec<(&'static str, f32)>,
}

impl EntityDesc {
    pub fn flag(&self, name: &str) -> Option<f32> {
        self.flags
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, value)| *value)
    }
}

#[cfg(test)]
mod tests {
    use crate::{AnyEnv, EnvKind};
    use engine_core::SimEnv;

    #[test]
    fn descriptions_cover_all_roles() {
        let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        arena.reset(7).unwrap();
        let descriptions = arena.entity_descriptions();
        assert!(descriptions.iter().any(|desc| desc.role == "agent"));
        assert!(descriptions.iter().any(|desc| desc.role == "goal"));
        assert!(descriptions.iter().any(|desc| desc.role == "obstacle"));
        assert!(descriptions.iter().all(|desc| desc
            .position
            .is_none_or(|position| position.iter().all(|value| value.is_finite()))));

        let mut forage = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
        forage.reset(7).unwrap();
        let descriptions = forage.entity_descriptions();
        for role in ["agent", "resource", "drop_site", "team_score"] {
            assert!(
                descriptions.iter().any(|desc| desc.role == role),
                "missing {role}"
            );
        }
        assert_eq!(
            descriptions
                .iter()
                .filter(|desc| desc.role == "agent")
                .count(),
            4
        );
    }

    #[test]
    fn camera_poses_are_finite_after_reset() {
        let mut arena = AnyEnv::new(EnvKind::PhysicsArena3d).unwrap();
        arena.reset(1).unwrap();
        let (origin, yaw) = arena.camera_pose(0).unwrap();
        assert!(origin.iter().all(|value| value.is_finite()));
        assert!(yaw.is_finite());

        let mut forage = AnyEnv::new(EnvKind::MultiAgentForage).unwrap();
        forage.reset(1).unwrap();
        assert!(forage.camera_pose(0).is_some());
        assert!(forage.camera_pose(8).is_none());
    }
}
