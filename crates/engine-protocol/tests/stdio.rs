#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]
//! End-to-end test against the real `engine-server` subprocess.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use serde_json::{json, Value};

struct Client {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Client {
    fn spawn() -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_engine-server"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        Self {
            child,
            stdin,
            stdout,
        }
    }

    fn call(&mut self, request: Value) -> Value {
        writeln!(self.stdin, "{request}").unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap()
    }

    fn notify(&mut self, request: Value) {
        writeln!(self.stdin, "{request}").unwrap();
        self.stdin.flush().unwrap();
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn result(response: &Value) -> &Value {
    assert!(
        response.get("error").is_none(),
        "server returned an error: {response}"
    );
    &response["result"]
}

#[test]
fn stdio_server_speaks_json_rpc_and_mcp() {
    let mut client = Client::spawn();
    client.notify(json!({"jsonrpc": "2.0", "method": "notifications/initialized"}));

    let initialized = client.call(json!({
        "jsonrpc": "2.0", "id": 1, "method": "initialize",
        "params": {"protocolVersion": "2024-11-05", "capabilities": {}}
    }));
    let initialized = result(&initialized);
    assert_eq!(initialized["serverInfo"]["name"], "ai-engine");
    assert_eq!(initialized["capabilities"]["tools"]["listChanged"], false);

    let tools = client.call(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
    let tools = result(&tools);
    assert!(tools["tools"]
        .as_array()
        .unwrap()
        .iter()
        .any(|tool| tool["name"] == "env_step"));

    let info = client.call(json!({"jsonrpc": "2.0", "id": 3, "method": "engine/info"}));
    let info = result(&info);
    assert_eq!(info["envs"].as_array().unwrap().len(), 2);

    let created = client.call(json!({
        "jsonrpc": "2.0", "id": 4, "method": "env/create",
        "params": {"env_type": "physics_arena_3d", "seed": 77}
    }));
    let env_id = result(&created)["env_id"].as_u64().unwrap();

    let reset = client.call(json!({
        "jsonrpc": "2.0", "id": 5, "method": "env/reset",
        "params": {"env_id": env_id}
    }));
    let reset = result(&reset);
    assert_eq!(reset["tick"], 0);

    let stepped = client.call(json!({
        "jsonrpc": "2.0", "id": 6, "method": "env/step",
        "params": {"env_id": env_id, "action": [0.2, 0.0, 0.1], "ticks": 3}
    }));
    let stepped = result(&stepped);
    assert_eq!(stepped["tick"], 3);

    let batch = client.call(json!({
        "jsonrpc": "2.0", "id": 7, "method": "env/step_batch",
        "params": [{"env_id": env_id, "action": [0.0, 0.0, 0.0]}]
    }));
    assert_eq!(result(&batch)["results"].as_array().unwrap().len(), 1);

    let snapshot = client.call(json!({
        "jsonrpc": "2.0", "id": 8, "method": "snapshot/create",
        "params": {"env_id": env_id}
    }));
    let snapshot = result(&snapshot);
    let snapshot_id = snapshot["snapshot_id"].as_u64().unwrap();
    assert!(snapshot["bytes"].as_u64().unwrap() > 0);
    let hash = snapshot["world_hash"].clone();

    let forked = client.call(json!({
        "jsonrpc": "2.0", "id": 9, "method": "snapshot/fork",
        "params": {"snapshot_id": snapshot_id}
    }));
    let forked = result(&forked);
    assert_eq!(forked["world_hash"], hash);
    assert_ne!(forked["new_env_id"], env_id);

    let restored = client.call(json!({
        "jsonrpc": "2.0", "id": 10, "method": "snapshot/restore",
        "params": {"env_id": env_id, "snapshot_id": snapshot_id}
    }));
    assert_eq!(result(&restored)["world_hash"], hash);

    let query = client.call(json!({
        "jsonrpc": "2.0", "id": 11, "method": "world/query",
        "params": {"env_id": env_id, "component": "agent"}
    }));
    let query = result(&query);
    assert_eq!(query["count"], 1);
    assert_eq!(query["entities"][0]["role"], "agent");

    let metrics = client.call(json!({"jsonrpc": "2.0", "id": 12, "method": "env/metrics"}));
    let metrics = result(&metrics);
    assert!(metrics["process_rss_bytes"].as_u64().unwrap() > 0);
    assert_eq!(metrics["env_count"], 2);

    let captured = client.call(json!({
        "jsonrpc": "2.0", "id": 13, "method": "sensor/capture",
        "params": {"env_id": env_id, "width": 8, "height": 8}
    }));
    #[cfg(feature = "vision-cpu")]
    {
        assert_eq!(result(&captured)["width"], 8);
    }
    #[cfg(not(feature = "vision-cpu"))]
    {
        assert_eq!(captured["error"]["code"], -32001);
    }

    let missing = client.call(json!({"jsonrpc": "2.0", "id": 14, "method": "does/not/exist"}));
    assert_eq!(missing["error"]["code"], -32601);
}

#[test]
fn invalid_config_does_not_kill_server() {
    let mut client = Client::spawn();
    let created = client.call(json!({
        "jsonrpc": "2.0", "id": 1, "method": "env/create",
        "params": {"env_type": "physics_arena_3d", "seed": 1}
    }));
    let env_id = result(&created)["env_id"].as_u64().unwrap();
    for (index, env_type) in ["physics_arena_3d", "multi_agent_forage"]
        .iter()
        .enumerate()
    {
        let response = client.call(json!({
            "jsonrpc": "2.0", "id": index + 2, "method": "env/create",
            "params": {"env_type": env_type, "config": {"arena_half_extent": 1e20}}
        }));
        assert_eq!(response["error"]["code"], -32602);
    }
    let hash = client.call(json!({
        "jsonrpc": "2.0", "id": 4, "method": "world/hash", "params": {"env_id": env_id}
    }));
    assert_eq!(result(&hash)["tick"], 0);
    assert!(client.child.try_wait().unwrap().is_none());
    println!("invalid configs rejected=2; existing env tick=0; child still running");
}

#[test]
fn fork_close_churn_is_bounded() {
    let mut client = Client::spawn();
    let created = client.call(json!({
        "jsonrpc": "2.0", "id": 1, "method": "env/create",
        "params": {"env_type": "physics_arena_3d", "seed": 1}
    }));
    let env_id = result(&created)["env_id"].as_u64().unwrap();
    let snapshot = client.call(json!({
        "jsonrpc": "2.0", "id": 2, "method": "snapshot/create", "params": {"env_id": env_id}
    }));
    let snapshot_id = result(&snapshot)["snapshot_id"].as_u64().unwrap();
    let forked = client.call(json!({
        "jsonrpc": "2.0", "id": 3, "method": "snapshot/fork", "params": {"snapshot_id": snapshot_id}
    }));
    let warmup_env_id = result(&forked)["new_env_id"].as_u64().unwrap();
    let closed = client.call(json!({
        "jsonrpc": "2.0", "id": 4, "method": "env/close", "params": {"env_id": warmup_env_id}
    }));
    assert_eq!(result(&closed)["closed"], true);
    let before = client.call(json!({"jsonrpc": "2.0", "id": 5, "method": "env/metrics"}));
    let baseline_count = result(&before)["env_count"].as_u64().unwrap();
    let rss_before = result(&before)["process_rss_bytes"].as_u64().unwrap();
    for cycle in 0..500 {
        let forked = client.call(json!({
            "jsonrpc": "2.0", "id": 6 + cycle * 2, "method": "snapshot/fork",
            "params": {"snapshot_id": snapshot_id}
        }));
        let new_env_id = result(&forked)["new_env_id"].as_u64().unwrap();
        let closed = client.call(json!({
            "jsonrpc": "2.0", "id": 7 + cycle * 2, "method": "env/close",
            "params": {"env_id": new_env_id}
        }));
        assert_eq!(result(&closed)["closed"], true);
        assert_eq!(result(&closed)["env_count"], baseline_count);
    }
    let after = client.call(json!({"jsonrpc": "2.0", "id": 1006, "method": "env/metrics"}));
    assert_eq!(result(&after)["env_count"], baseline_count);
    let rss_after = result(&after)["process_rss_bytes"].as_u64().unwrap();
    let delta = i128::from(rss_after) - i128::from(rss_before);
    println!("fork/close cycles=500 env_count={baseline_count} rss_before={rss_before} rss_after={rss_after} delta={delta}");
    assert!(delta <= 2_000_000, "RSS grew by {delta} bytes");
}
