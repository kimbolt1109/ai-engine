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

## Roadmap: beyond Unreal for agents (see docs/ROADMAP.md)

- [x] P1-M1 Bench harness v2: no writes to the repo, spread reporting, contention-aware gate | Verify: acceptance checks in docs/ROADMAP.md#p1-m1; Windows verified, back-to-back gate 0, burner gates 2/2 (expected inconclusive); gate self-tests: python scripts/test_bench_gate.py
- [x] P1-M2 Truthful sensors, actions and state identity | Verify: acceptance checks in docs/ROADMAP.md#p1-m2; Windows verified, all 9 acceptance tests and 7 CI gates pass, bench gate st.arena.scripted 0.928x >= 0.90x (prior dispatcher session; not rerun in Round 3); Linux pending CI; open: ECS-section NaN panic, narrow-phase caches not hashed, S5 private-field gap (see WORKLOG)
- [x] P1-M3 Protocol session safety and lossless multi-tick stepping | Verify: acceptance checks in docs/ROADMAP.md#p1-m3; Windows verified, all 8 acceptance checks and 7 CI gates pass (134 tests default, 139 with vision-cpu); Linux pending CI; open: sensor/capture non-finite pitch returns -32603, snapshot budget check precedes FIFO eviction (see WORKLOG)
- [x] P1-M4 Cross-OS determinism lock: libm, hygiene rule, exact rapier pin, golden fixtures | Verify: acceptance checks in docs/ROADMAP.md#p1-m4; golden 4/4 on Windows AND on Linux x86_64 (Docker rust:1.95, 2026-12-08), full suite 144/0 on both; libm cost gate inconclusive on this shared host (best evidence 0.976 pooled), re-measure on a quiet host
- [x] P2-M1 Cut tick overhead with identical digests: buffered hashing and distance-only lidar | Windows verified, goldens unchanged, all CI gates pass (153 tests default, 158 with vision-cpu); I8 corrected to the true property (equal values, bit-identical when non-zero, zero distance always +0.0, long-range caveat) with new on-face/axis/long-range parity tests; alloc_budget enforced at <= 9/tick in release (5.778) via new CI step and <= 14 in debug (10.778; Rapier debug validators add 5); micro.hash.arena_us <= 0.35x MISSED at 0.47x and WAIVED by the orchestrator (hash widened to 7,694 bytes in P1-M2; per-tick hash cost goes to P2-M2 OnDemand); lidar 0.436x and st.arena.zero 1.54x meet their targets but bench_gate exit 2 (inconclusive, host load); Linux not run (see WORKLOG P2-M1) | Verify: acceptance checks in docs/ROADMAP.md#p2-m1
- [x] P2-M2 Cheap branches: in-memory clone fork, envelope-path fixes, on-demand hashing | Windows verified, goldens unchanged, all CI gates pass (172 tests default, 177 with vision-cpu); clone_fork_matches_envelope_fork, ondemand_matches_everytick and multi_tick_hashes_once pass; clone_fork/fork 0.180x (<= 0.35, gate PASS) and st.arena.zero.ondemand/zero 1.715x (>= 1.12, gate PASS); NOT MET: first_step_after_restore/steady 1.172-1.183x on the envelope restore path (conclusive FAIL, exit 1, on uncontended runs) (target <= 1.10, same-session pre 1.263x; in-memory restore_from meets it at 1.089x) because decoding an envelope leaves the next tick cold (about 0.7-1.0 us of the roughly 3 us extra is the decode's own cache and allocator footprint, 0.3-0.4 us is Rapier workspaces bincode drops; see WORKLOG P2-M2 follow-up), which workspace reuse cannot remove; WAIVED by the orchestrator (docs/ROADMAP.md Decisions; restore_from, the branch-search path, measures 1.089-1.104); VecWorld stale-hash hole closed in fix pass 2 (env_mut/envs_mut and failed step/reset now clear the cache; under EveryTick world_hashes() is empty after env_mut until compute_world_hashes()); ADR-007 accepted by the orchestrator; D8 wording corrected (OnDemand auto-resets still compute the discarded reset hash); Linux not run (see WORKLOG P2-M2) | Verify: acceptance checks in docs/ROADMAP.md#p2-m2
- [ ] P2-M3 search/rollout: one-call deterministic parallel branch search, step-until, entity-level diff | Verify: acceptance checks in docs/ROADMAP.md#p2-m3
- [ ] P2-M4 MCP conformance: typed schemas, structured results, isError, version negotiation | Verify: acceptance checks in docs/ROADMAP.md#p2-m4
- [ ] P3-M1 FFI v2 and a Python Gymnasium/PettingZoo package | Verify: acceptance checks in docs/ROADMAP.md#p3-m1
- [ ] P3-M2 Semantic world surface for LLM planners: describe, spatial queries, self-describing specs | Verify: acceptance checks in docs/ROADMAP.md#p3-m2
- [ ] P3-M3 Verifiable traces, a pollable event log and a replay-gated agent scorecard | Verify: acceptance checks in docs/ROADMAP.md#p3-m3
- [ ] P4-M1 Open env registry, shared SimCore and serde configs | Verify: acceptance checks in docs/ROADMAP.md#p4-m1
- [ ] P4-M2 SceneSpec v1 and a generic SceneEnv, proven by bit-exact parity with the hand-written arena | Verify: acceptance checks in docs/ROADMAP.md#p4-m2
- [ ] P4-M3 Physics breadth for game-like agent tasks, plus runtime world-edit tools (three PRs) | Verify: acceptance checks in docs/ROADMAP.md#p4-m3
