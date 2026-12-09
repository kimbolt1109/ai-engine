#![forbid(unsafe_code)]
//! JSON-RPC 2.0 / MCP-compatible stdio server.

mod search;
/// Server implementation.
pub mod server;
mod tools;
mod trace;
mod world;

pub use server::{run_stdio, EngineServer, RpcError};
