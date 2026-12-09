#![allow(clippy::unwrap_used, clippy::expect_used)]
//! P4-M1 registry acceptance: a third-party env defined in this test file
//! (the `CountingEnv` block below, ≤80 lines) registers with one call and is
//! creatable through the protocol, the registry and `VecWorld<Box<dyn DynEnv>>`.

use engine_core::{CoreError, EntityId, EnvError, SimEnv, Snapshotable, StepOutcome, WorldHash};
use engine_envs::{AnyEnv, EnvFactory, Registry};
use engine_protocol::EngineServer;
use engine_snapshot::envelope::WorldSnapshot;
use engine_vec::VecWorld;
use serde_json::{json, Value};

// ---- CountingEnv: the third-party env (everything down to probe_factory) ---

// `rustfmt::skip`: this fixture is intentionally written compactly so the env
// definition stays within the spec's 80-line budget as one readable screen.
#[rustfmt::skip]
struct CountingEnv {
    seed: u64, tick: u64, obs: Vec<f32>, events: Vec<engine_core::SimEvent>,
    obs_spec: engine_core::ObservationSpec, action_spec: engine_core::ActionSpec,
}
#[rustfmt::skip]
impl CountingEnv {
    fn new(seed: u64) -> Self {
        Self { seed, tick: 0, obs: vec![0.0], events: Vec::new(),
            obs_spec: engine_core::ObservationSpec::new(&[("tick", 1)]),
            action_spec: engine_core::ActionSpec::symmetric(1, 1.0) }
    }
    fn hash(&self) -> WorldHash {
        let mut bytes = self.seed.to_le_bytes().to_vec();
        bytes.extend(self.tick.to_le_bytes());
        WorldHash::of_bytes(&bytes)
    }
}
#[rustfmt::skip]
impl SimEnv for CountingEnv {
    fn kind(&self) -> &'static str { "counting_probe" }
    fn observation_spec(&self) -> &engine_core::ObservationSpec { &self.obs_spec }
    fn action_spec(&self) -> &engine_core::ActionSpec { &self.action_spec }
    fn reset(&mut self, seed: u64) -> Result<StepOutcome, EnvError> {
        self.seed = seed; self.tick = 0; self.obs = vec![0.0]; self.events.clear();
        Ok(StepOutcome { tick: 0, reward: 0.0, terminated: false, truncated: false, world_hash: self.hash() })
    }
    fn step(&mut self, action: &[f32]) -> Result<StepOutcome, EnvError> {
        if action.len() != 1 { return Err(EnvError::ActionShape { expected: 1, got: action.len() }); }
        if !action[0].is_finite() { return Err(EnvError::NonFiniteAction { index: 0 }); }
        self.tick += 1; self.obs = vec![self.tick as f32]; self.events.clear();
        if self.tick == 3 { self.events.push(engine_core::SimEvent::Custom { name: "tick3".into(), entity: EntityId::from_raw(1).unwrap(), other: None, values: vec![3.0] }); }
        Ok(StepOutcome { tick: self.tick, reward: 0.0, terminated: false, truncated: false, world_hash: self.hash() })
    }
    fn observation(&self) -> &[f32] { &self.obs }
    fn events(&self) -> &[engine_core::SimEvent] { &self.events }
    fn tick(&self) -> u64 { self.tick }
    fn world_hash(&self) -> WorldHash { self.hash() }
}
#[rustfmt::skip]
impl Snapshotable for CountingEnv {
    fn snapshot(&self) -> Result<Vec<u8>, CoreError> {
        // Registry-restorable payloads start with the shared header
        // (version byte + env tag string), then the env's own body.
        let mut writer = engine_core::CanonicalWriter::new();
        writer.write_u8(4); writer.write_str("counting_probe");
        writer.write_u64(self.seed); writer.write_u64(self.tick);
        WorldSnapshot::new(self.tick, self.hash(), writer.into_bytes()).encode().map_err(|e| CoreError::Snapshot(e.to_string()))
    }
    fn restore(&mut self, bytes: &[u8]) -> Result<(), CoreError> {
        let opened = WorldSnapshot::decode(bytes).map_err(|e| CoreError::Snapshot(e.to_string()))?;
        let mut reader = engine_core::CanonicalReader::new(&opened.payload);
        let (version, tag) = (reader.read_u8()?, reader.read_str()?);
        if version != 4 || tag != "counting_probe" { return Err(CoreError::Snapshot("not a counting_probe snapshot".into())); }
        let (seed, tick) = (reader.read_u64()?, reader.read_u64()?);
        self.seed = seed; self.tick = tick; self.obs = vec![tick as f32]; self.events.clear(); Ok(())
    }
    fn from_snapshot(bytes: &[u8]) -> Result<Self, CoreError> { let mut env = Self::new(0); env.restore(bytes)?; Ok(env) }
}
fn probe_factory() -> EnvFactory {
    fn describe() -> Result<Value, EnvError> {
        let env = CountingEnv::new(0);
        Ok(
            json!({"env_type": env.kind(), "observation_spec": env.observation_spec(), "action_spec": env.action_spec(), "semantic_labels": {}}),
        )
    }
    fn create(_config: &Value) -> Result<Box<dyn engine_core::DynEnv>, engine_envs::ConfigError> {
        Ok(Box::new(CountingEnv::new(0)))
    }
    fn restore(bytes: &[u8]) -> Result<Box<dyn engine_core::DynEnv>, CoreError> {
        Ok(Box::new(CountingEnv::from_snapshot(bytes)?))
    }
    fn restore_opened(snap: &WorldSnapshot) -> Result<Box<dyn engine_core::DynEnv>, CoreError> {
        restore(
            &snap
                .encode()
                .map_err(|e| CoreError::Snapshot(e.to_string()))?,
        )
    }
    EnvFactory::new("counting_probe", describe, create, restore, restore_opened)
}

// ---- acceptance tests -------------------------------------------------------

fn call(server: &mut EngineServer, method: &str, params: Value) -> Value {
    let request = json!({"jsonrpc": "2.0", "id": 1, "method": method, "params": params});
    let line = server.handle_line(&request.to_string()).expect("response");
    serde_json::from_str(&line).expect("json response")
}

#[test]
fn external_env_is_creatable_everywhere() {
    // Through the registry (one register call makes it creatable).
    let mut registry = Registry::with_builtins();
    registry.register(probe_factory()).expect("register");
    let mut env = AnyEnv::from_dyn(
        registry
            .create("counting_probe", &json!({}))
            .expect("create"),
    );
    env.reset(9).expect("reset");
    let outcome = env.step(&[0.5]).expect("step");
    assert_eq!(outcome.tick, 1);
    assert_eq!(env.observation(), &[1.0]);

    // Through VecWorld<Box<dyn DynEnv>>.
    let mut world = VecWorld::<Box<dyn engine_core::DynEnv>>::new(4, 42, 2, || {
        Ok(Box::new(CountingEnv::new(0)) as Box<dyn engine_core::DynEnv>)
    })
    .expect("vecworld");
    world.step(&[0.25; 4]).expect("vec step");
    assert_eq!(world.env(0).expect("env 0").tick(), 1);
    assert_eq!(world.observations(), &[1.0, 1.0, 1.0, 1.0]);

    // Through the protocol (env/create + env/step + env/close).
    let mut server = EngineServer::new();
    server
        .register_env(probe_factory())
        .expect("register in server");
    let created = call(
        &mut server,
        "env/create",
        json!({"env_type": "counting_probe", "seed": 3}),
    );
    let env_id = created["result"]["env_id"].as_u64().expect("env_id");
    assert_eq!(created["result"]["env_type"], "counting_probe");
    let stepped = call(
        &mut server,
        "env/step",
        json!({"env_id": env_id, "action": [0.75], "ticks": 3}),
    );
    assert_eq!(stepped["result"]["tick"], 3);
    let events = stepped["result"]["events"].as_array().expect("events");
    assert_eq!(events.len(), 1, "the tick-3 Custom event is reported");
    assert_eq!(events[0]["type"], "custom");
    let closed = call(&mut server, "env/close", json!({"env_id": env_id}));
    assert_eq!(closed["result"]["closed"], true);
}

#[test]
fn registry_snapshot_round_trip() {
    let mut registry = Registry::with_builtins();
    registry.register(probe_factory()).expect("register");
    for name in ["physics_arena_3d", "multi_agent_forage", "counting_probe"] {
        let mut env = AnyEnv::from_dyn(registry.create(name, &json!({})).expect("create"));
        env.reset(11).expect("reset");
        let zero = vec![0.0; env.action_spec().dim];
        for _ in 0..5 {
            env.step(&zero).expect("step");
        }
        let sealed = env.snapshot().expect("snapshot");
        // Restores through the string tag in the payload.
        let mut restored = AnyEnv::from_dyn(registry.restore(&sealed).expect("registry restore"));
        assert_eq!(restored.world_hash(), env.world_hash(), "{name} hash");
        assert_eq!(restored.tick(), env.tick(), "{name} tick");
        for _ in 0..3 {
            env.step(&zero).expect("step original");
            restored.step(&zero).expect("step restored");
            assert_eq!(restored.world_hash(), env.world_hash(), "{name} diverges");
        }
    }
}
