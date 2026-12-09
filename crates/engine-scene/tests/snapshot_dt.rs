#![allow(clippy::unwrap_used, clippy::expect_used)]
//! A scene's own `dt` must survive snapshot -> restore and snapshot -> fork
//! exactly like the arena's 1/60 does. `SceneSpec` lets `dt` be any value in
//! (0, 1]; the snapshot decoder used to insist on the global 1/60.

use engine_core::{SimEnv, Snapshotable};
use engine_scene::{SceneEnv, SceneSpec};

fn spec_with_dt(dt: f32) -> SceneSpec {
    let text = include_str!("../../../scenes/push_box.scene.json");
    let mut spec: SceneSpec = serde_json::from_str(text).unwrap();
    spec.dt = dt;
    spec
}

fn stepped_env(dt: f32, seed: u64, ticks: usize) -> SceneEnv {
    let mut env = SceneEnv::new(spec_with_dt(dt)).unwrap();
    env.reset(seed).unwrap();
    let action = vec![0.5; env.action_spec().dim];
    for _ in 0..ticks {
        env.step(&action).unwrap();
    }
    env
}

fn step_all(envs: &mut [&mut SceneEnv], ticks: usize) {
    for env in envs.iter_mut() {
        let action = vec![0.5; env.action_spec().dim];
        for _ in 0..ticks {
            env.step(&action).unwrap();
        }
    }
}

#[test]
fn scenes_with_their_own_dt_restore_and_fork_snapshots() {
    for dt in [1.0 / 60.0, 0.01, 1.0 / 120.0, 0.05] {
        let mut env = stepped_env(dt, 3, 30);
        let sealed = env.snapshot().unwrap();

        let mut fork = SceneEnv::from_snapshot(&sealed).unwrap();
        assert_eq!(fork.world_hash(), env.world_hash(), "dt {dt}: fork hash");

        let mut other = stepped_env(dt, 99, 5);
        other.restore(&sealed).unwrap();
        assert_eq!(
            other.world_hash(),
            env.world_hash(),
            "dt {dt}: restore hash"
        );

        step_all(&mut [&mut env, &mut fork, &mut other], 30);
        assert_eq!(fork.world_hash(), env.world_hash(), "dt {dt}: fork replay");
        assert_eq!(
            other.world_hash(),
            env.world_hash(),
            "dt {dt}: restore replay"
        );
    }
}

#[test]
fn restore_adopts_the_snapshots_dt_in_either_direction() {
    // Restoring replaces the whole env, spec and clock included, so an env
    // built at one dt lands exactly on a snapshot taken at another.
    for (from_dt, into_dt) in [(0.05, 1.0 / 60.0), (1.0 / 60.0, 0.05), (0.01, 0.05)] {
        let mut source = stepped_env(from_dt, 7, 20);
        let sealed = source.snapshot().unwrap();
        let mut target = stepped_env(into_dt, 7, 20);
        assert_ne!(target.world_hash(), source.world_hash());
        target.restore(&sealed).unwrap();
        assert_eq!(
            target.world_hash(),
            source.world_hash(),
            "{from_dt} into {into_dt}"
        );
        step_all(&mut [&mut source, &mut target], 20);
        assert_eq!(
            target.world_hash(),
            source.world_hash(),
            "{from_dt} into {into_dt}: replay"
        );
    }
}
