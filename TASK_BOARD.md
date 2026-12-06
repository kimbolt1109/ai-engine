# Task Board

Status legend: `[ ]` Todo, `[~]` In Progress (max ONE at a time), `[x]` Verified Done, `[!]` Blocked.

- [x] P0.1 Environment audit & Cargo workspace init | Verify: `cargo check --workspace`
- [x] P0.2 ECS spike (hecs vs bevy_ecs vs custom) & ADR-001 | Verify: `grep -c "ADR-001" docs/RESEARCH_ADR.md`
- [x] P0.3 Physics/determinism spike & ADR-002 (rapier version lock) | Verify: `cargo test -p engine-physics`
- [x] P0.4 Snapshot strategy spike & ADR-003 | Verify: `grep -c "ADR-003" docs/RESEARCH_ADR.md`
- [x] P0.5 Interop & memory-footprint ADRs (004, 005) | Verify: `grep -c "ADR-005" docs/RESEARCH_ADR.md`
- [x] P1.1 Canonical EntityId, SimClock & DeterministicRng | Verify: `cargo test -p engine-core`
- [x] P1.2 Typed ECS world & canonical WorldHash | Verify: `cargo test -p engine-core`
- [x] P1.3 SimEnv / observation / action traits & scripted determinism tests | Verify: `cargo test -p engine-core`
- [x] P2.1 Physics world wrapper & entity-handle sync | Verify: `cargo test -p engine-physics`
- [x] P2.2 Raycast/lidar/overlap queries & sorted contact events | Verify: `cargo test -p engine-physics`
- [x] P2.3 1000-tick reproducibility & physics snapshot descriptors | Verify: `cargo test -p engine-physics`
- [x] P3.1 WorldSnapshot envelope + blake3 checksum | Verify: `cargo test -p engine-snapshot`
- [x] P3.2 SnapshotStore create/restore/fork/evict | Verify: `cargo test -p engine-snapshot`
- [x] P3.3 Rollback replay & 8-way fork isolation tests | Verify: `cargo test -p engine-envs tests::`
- [x] P4.1 physics_arena_3d environment | Verify: `cargo test -p engine-envs`
- [x] P4.2 multi_agent_forage environment | Verify: `cargo test -p engine-envs`
- [x] P4.3 1000+ tick soak tests, NaN guards, reward validation | Verify: `cargo test -p engine-envs`
- [x] P5.1 VecWorld with flat buffers & derived child seeds | Verify: `cargo test -p engine-vec`
- [x] P5.2 Auto-reset semantics & 1-thread vs multi-thread parity | Verify: `cargo test -p engine-vec`
- [x] P6.1 JSON-RPC 2.0 / MCP stdio server methods | Verify: `cargo test -p engine-protocol`
- [x] P6.2 protocol subprocess integration test | Verify: `cargo test -p engine-protocol --test stdio`
- [x] P6.3 engine-ffi C-ABI cdylib, header & Python ctypes test | Verify: `python scripts/test_ffi.py`
- [x] P7.1 vision-cpu deterministic raycast camera | Verify: `cargo test -p engine-vision --features vision-cpu`
- [x] P7.2 Feature isolation checks (default build unaffected) | Verify: `cargo check --workspace`
- [x] P8.1 engine-bench (RSS, throughput, snapshot latency, stability, vision) | Verify: `cargo run --release -p engine-bench`
- [x] P8.2 Headless dependency audit script + hygiene test | Verify: `python scripts/check_headless_deps.py && cargo test --test hygiene`
- [x] P8.3 Architecture, README, research ADRs and persistent state files | Verify: `test -f README.md && test -f docs/ARCHITECTURE.md`
- [x] P8.4 Final 12-gate verification suite on the committed tree | Verify: all gates in `AGENT_PROMPT.md` §8 exit 0
