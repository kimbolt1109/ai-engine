#![forbid(unsafe_code)]
//! `engine-server` binary entry point.

fn main() {
    std::process::exit(engine_protocol::server::run_stdio());
}
