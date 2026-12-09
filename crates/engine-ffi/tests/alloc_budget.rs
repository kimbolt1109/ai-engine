#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use engine_core::SimEnv;
use engine_envs::{ArenaConfig, PhysicsArena};

thread_local! {
    static ALLOCATIONS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct CountingAllocator;

fn count_allocation() {
    let _ = ALLOCATIONS.try_with(|count| {
        if let Some(value) = count.get() {
            count.set(Some(value + 1));
        }
    });
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count_allocation();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count_allocation();
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

struct Measurement;

impl Drop for Measurement {
    fn drop(&mut self) {
        ALLOCATIONS.with(|count| count.set(None));
    }
}

const SCRIPT_VALUES: [f32; 32] = [
    0.0, 0.25, -0.5, 0.75, -1.0, 0.125, 0.5, -0.75, 1.0, -0.25, 0.375, -0.625, 0.875, -0.125,
    0.625, -0.375, -0.875, 0.5, 0.125, -0.25, 0.75, -0.5, 0.0, 1.0, -0.625, 0.375, -0.125, 0.875,
    -0.75, 0.625, -1.0, 0.25,
];

fn allocations_per_tick(scripted: bool) -> f64 {
    allocations_for(PhysicsArena::new(ArenaConfig::default()).unwrap(), scripted)
}

fn scene_allocations_per_tick(scripted: bool) -> f64 {
    let text = include_str!("../../../scenes/physics_arena_3d.scene.json");
    let spec: engine_scene::SceneSpec = serde_json::from_str(text).unwrap();
    allocations_for(engine_scene::SceneEnv::new(spec).unwrap(), scripted)
}

fn allocations_for<E: SimEnv>(mut env: E, scripted: bool) -> f64 {
    const WARMUP: usize = 100;
    const TICKS: usize = 500;
    env.reset(42).unwrap();
    let mut action = vec![0.0; env.action_spec().dim];
    let step = |env: &mut E, tick: usize, action: &mut [f32]| {
        if scripted {
            for (column, value) in action.iter_mut().enumerate() {
                *value =
                    SCRIPT_VALUES[(tick * 7 + column * 11 + tick * column) % SCRIPT_VALUES.len()];
            }
        }
        let outcome = env.step(action).unwrap();
        assert!(
            !outcome.terminated && !outcome.truncated,
            "episode ended at tick {} (scripted={scripted})",
            outcome.tick
        );
    };
    for tick in 0..WARMUP {
        step(&mut env, tick, &mut action);
    }
    ALLOCATIONS.with(|count| count.set(Some(0)));
    let measurement = Measurement;
    for tick in WARMUP..WARMUP + TICKS {
        step(&mut env, tick, &mut action);
    }
    let allocations = ALLOCATIONS.with(|count| count.get().unwrap());
    drop(measurement);
    allocations as f64 / TICKS as f64
}

const RELEASE_BUDGET: f64 = 9.0;
// Rapier's cfg(debug_assertions) debug_validate_solver_graph and debug_validate_body_qualify_info add exactly 5 allocations per tick.
const RAPIER_DEBUG_VALIDATOR_ALLOCS: f64 = 5.0;
const DEBUG_BUDGET: f64 = RELEASE_BUDGET + RAPIER_DEBUG_VALIDATOR_ALLOCS;

#[test]
fn steady_state_arena_allocations_per_tick_within_budget() {
    let budget = if cfg!(debug_assertions) {
        DEBUG_BUDGET
    } else {
        RELEASE_BUDGET
    };
    let scripted = allocations_per_tick(true);
    let zero = allocations_per_tick(false);
    println!("arena scripted allocations/tick: {scripted:.6} (budget {budget})");
    println!("arena zero-action allocations/tick: {zero:.6} (budget {budget})");
    assert!(
        scripted <= budget,
        "scripted allocations/tick {scripted} > {budget}"
    );
    assert!(
        zero <= budget,
        "zero-action allocations/tick {zero} > {budget}"
    );
}

/// The FFI layer allocates nothing per call: `ai_engine_vec_step2` on one inline
/// thread costs exactly the allocations of the environment's own tick, with the
/// optional `final_obs` buffer requested (M1: no per-tick buffer allocation).
#[test]
fn ffi_step2_adds_no_allocations_to_the_environment_tick() {
    use std::ffi::CString;
    use std::ptr::{null, null_mut};

    use engine_ffi::{ai_engine_vec_create_ex, ai_engine_vec_destroy, ai_engine_vec_step2};

    const WARMUP: usize = 100;
    const TICKS: usize = 500;
    let name = CString::new("physics_arena_3d").unwrap();
    let handle = ai_engine_vec_create_ex(name.as_ptr(), null(), 1, 42, 1);
    assert!(!handle.is_null());
    let actions = [0.0f32; 3];
    let mut obs = vec![0.0f32; 29];
    let mut final_obs = vec![0.0f32; 29];
    let mut reward = [0.0f32];
    let mut terminated = [0u8];
    let mut truncated = [0u8];
    let mut step = || {
        let code = ai_engine_vec_step2(
            handle,
            actions.as_ptr(),
            actions.len(),
            obs.as_mut_ptr(),
            obs.len(),
            reward.as_mut_ptr(),
            1,
            terminated.as_mut_ptr(),
            1,
            truncated.as_mut_ptr(),
            1,
            final_obs.as_mut_ptr(),
            final_obs.len(),
            null_mut(),
            0,
        );
        assert_eq!(code, 0);
        assert!(terminated[0] == 0 && truncated[0] == 0);
    };
    for _ in 0..WARMUP {
        step();
    }
    ALLOCATIONS.with(|count| count.set(Some(0)));
    let measurement = Measurement;
    for _ in 0..TICKS {
        step();
    }
    let allocations = ALLOCATIONS.with(|count| count.get().unwrap());
    drop(measurement);
    ai_engine_vec_destroy(handle);

    let per_call = allocations as f64 / TICKS as f64;
    let environment = allocations_per_tick(false);
    println!("step2 allocations/call: {per_call:.6}; environment tick alone: {environment:.6}");
    assert!(
        (per_call - environment).abs() < 0.05,
        "step2 allocated {per_call}/call against {environment}/tick for the environment alone"
    );
}

/// P4-M2/M1 extension: the generic `SceneEnv` built from the arena scene
/// must not allocate more per tick than the hand-written arena it mirrors
/// (same-run comparison, both action modes, plus the absolute budget).
#[test]
fn scene_env_allocations_per_tick_within_arena() {
    let budget = if cfg!(debug_assertions) {
        DEBUG_BUDGET
    } else {
        RELEASE_BUDGET
    };
    for scripted in [true, false] {
        let arena = allocations_per_tick(scripted);
        let scene = scene_allocations_per_tick(scripted);
        println!("scripted={scripted}: arena allocations/tick {arena:.6}, scene {scene:.6} (budget {budget})");
        assert!(
            scene <= arena,
            "scene allocations/tick {scene} > arena {arena} (scripted={scripted})"
        );
        assert!(
            scene <= budget,
            "scene allocations/tick {scene} > budget {budget} (scripted={scripted})"
        );
    }
}
