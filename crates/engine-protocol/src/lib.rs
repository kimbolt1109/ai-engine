#![forbid(unsafe_code)]
//! JSON-RPC 2.0 / MCP-compatible stdio server.

/// Server implementation.
pub mod server;

pub use server::{run_stdio, EngineServer, RpcError};
