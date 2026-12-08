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
    const WARMUP: usize = 100;
    const TICKS: usize = 500;
    let mut env = PhysicsArena::new(ArenaConfig::default()).unwrap();
    env.reset(42).unwrap();
    let mut action = vec![0.0; env.action_spec().dim];
    let step = |env: &mut PhysicsArena, tick: usize, action: &mut [f32]| {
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
