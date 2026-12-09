"""MCP conformance check for engine-server (stdlib plus jsonschema).

Run: python -I scripts/check_mcp_conformance.py target/release/engine-server.exe

Starts the server binary as a subprocess and drives it over newline-delimited
JSON-RPC exactly like an MCP client. Exits 0 only when every check passes:

- version negotiation (an unsupported version is never echoed) and the
  stateless `server/discover` / per-request `_meta` era;
- `tools/list` fits 24 KiB in both eras (handshake and stateless); every tool
  has an `inputSchema` and `outputSchema`
  that are valid Draft 2020-12 with resolvable local `$ref`s, a description,
  and at least one described property when it takes parameters; read-only
  tools carry `readOnlyHint`;
- no `inputSchema` has a root `oneOf`, `anyOf` or `allOf`: Anthropic's API
  rejects such a tool with a 400 that fails the whole request, and `jsonschema`
  itself accepts them, so only this check can see one;
- a schema-driven generator builds a schema-valid call for every tool (and for
  every call shape in `CALL_SHAPES`), and the server accepts it; every scripted
  call the server accepts is schema-valid too;
- every `structuredContent` validates against its tool's `outputSchema` and
  matches the text block, across at least 200 scripted calls covering every tool;
- invalid calls (missing required argument, unknown key, wrong type, bad enum,
  out-of-range ticks, a negative handle, a wrong-length action) come back as
  `isError: true` results with `expected`/`got` in the text, never as crashes;
- schema and parser drift (INVARIANTS.md I11), checked two ways so the
  documented gaps are the real gaps. A table of inputs pins which syntactic
  shapes both reject (conflicting `until` keys, extra keys, negative handles, a
  `world_query` filter of the wrong type), which rules only the parser enforces
  (a schema-valid call the server refuses) and where the parser is more lenient
  than the schema. And a sweep (`phase_sweep`) takes a fully populated valid
  call for every tool and breaks it at one node at a time (every wrong type,
  bound, enum, key and item count the schema rules out): the server must refuse
  each break, except the ones in `SWEEP_LENIENT`, and the set it accepts must
  equal that table, so a leniency nobody wrote down fails the run. The
  `sensor_capture` rows need a `vision-cpu` server (CI runs both builds).

The generator reads everything from the schemas except three facts that no
schema can hold: live handle values (`env_id`, `snapshot_id`, `snapshot_a`,
`snapshot_b`), the action length of the env a call targets, and which of the
mutually exclusive arguments a call carries (`CALL_SHAPES`; the schemas have no
root `oneOf` to say so, the descriptions do). Cross-field rules the schemas
cannot express (arena_half_extent > wall_thickness + agent_radius,
dropoff_radius > agent_radius, arena_half_extent > dropoff_radius + 1) are
re-drawn by `semantic_ok` when a random configuration breaks them.
"""

from __future__ import annotations

from pathlib import Path

import json
import os
import random
import subprocess
import sys
import threading
import time

try:
    from jsonschema import Draft202012Validator
except ImportError:  # pragma: no cover - environment problem, not a check result
    sys.stderr.write("check_mcp_conformance.py needs the jsonschema package (pip install jsonschema)\n")
    sys.exit(2)

TOOLS_LIST_LIMIT = 24 * 1024  # INVARIANTS.md I11, raised from 16 KiB in Phase 3
MIN_CALLS = 200
HANDSHAKE_VERSIONS = {"2025-06-18", "2025-11-25"}
MODERN_VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
READ_ONLY = {
    "engine_info", "env_list", "world_query", "world_hash",
    "snapshot_list", "snapshot_diff", "sensor_capture", "env_metrics",
    "world_describe", "world_raycast", "world_overlap", "world_nearest", "world_line_of_sight",
    "events_poll", "trace_export", "trace_verify", "scene_validate", "scene_schema",
}
HANDLES = {"env_id", "snapshot_id", "snapshot_a", "snapshot_b"}
# (schema accepts, server accepts) for each drift class, see Conformance.phase_drift.
DRIFT = {
    "both reject": (False, False),
    "parser only": (True, False),
    "lenient": (False, True),
    "both accept": (True, True),
}
ROOT_COMBINATORS = ("oneOf", "anyOf", "allOf")
ARENA_SCENE = json.loads(
    (Path(__file__).resolve().parent.parent / "scenes" / "physics_arena_3d.scene.json").read_text(
        encoding="utf-8"
    )
)
# Arguments a call must carry exactly one group of, per tool. The input schemas
# state this in prose only (no root combinator), so the generator takes it here.
CALL_SHAPES = {
    "env_step": [["action"], ["schedule"]],
    "search_rollout": [["env_id"], ["snapshot_id"]],
    "world_set": [["translation"], ["rotation"], ["linvel"], ["angvel"], ["enabled"]],
}


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[bool, str, str]] = []

    def check(self, ok: bool, name: str, detail: str = "") -> bool:
        self.rows.append((bool(ok), name, detail))
        if not ok:
            print(f"FAIL {name}: {detail}")
        return bool(ok)

    @property
    def failures(self) -> int:
        return sum(1 for ok, _, _ in self.rows if not ok)


class Server:
    def __init__(self, binary: str) -> None:
        # CreateProcess rejects a relative path written with forward slashes.
        self.proc = subprocess.Popen(
            [os.path.abspath(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0,
        )
        self.next_id = 1
        self.watchdog = threading.Timer(600.0, self.proc.kill)
        self.watchdog.daemon = True
        self.watchdog.start()

    def raw(self, request: dict) -> tuple[dict, int]:
        line = json.dumps(request, separators=(",", ":")).encode("utf-8") + b"\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        reply = self.proc.stdout.readline()
        if not reply:
            raise RuntimeError(f"server closed stdout after {request.get('method')}")
        return json.loads(reply), len(reply.rstrip(b"\r\n"))

    def request(self, method: str, params: dict | None = None) -> dict:
        message = {"jsonrpc": "2.0", "id": self.next_id, "method": method}
        self.next_id += 1
        if params is not None:
            message["params"] = params
        response, _ = self.raw(message)
        return response

    def notify(self, method: str) -> None:
        line = json.dumps({"jsonrpc": "2.0", "method": method}).encode("utf-8") + b"\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def close(self) -> None:
        self.watchdog.cancel()
        try:
            self.proc.stdin.close()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()


# ---- schema helpers -----------------------------------------------------------


def resolve_pointer(root: dict, ref: str):
    node = root
    for part in ref[2:].split("/"):
        node = node[part.replace("~1", "/").replace("~0", "~")]
    return node


def deref(schema, root):
    while isinstance(schema, dict) and "$ref" in schema:
        target = resolve_pointer(root, schema["$ref"])
        merged = {k: v for k, v in schema.items() if k != "$ref"}
        merged.update(target)
        schema = merged
    return schema


def walk(node):
    yield node
    if isinstance(node, dict):
        for value in node.values():
            yield from walk(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk(value)


def refs_resolve(schema: dict) -> str | None:
    for node in walk(schema):
        if isinstance(node, dict) and isinstance(node.get("$ref"), str):
            ref = node["$ref"]
            if not ref.startswith("#/"):
                return f"non-local $ref {ref}"
            try:
                resolve_pointer(schema, ref)
            except (KeyError, TypeError):
                return f"unresolvable $ref {ref}"
    return None


def described_properties(schema: dict) -> int:
    properties = schema.get("properties", {})
    return sum(1 for p in properties.values() if isinstance(p, dict) and p.get("description"))


# ---- schema-driven generator --------------------------------------------------


class Session:
    """Live handles and action lengths: facts no schema can state."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.env: dict | None = None
        self.snapshots: list[int] = []
        self.envs: dict[int, dict] = {}

    def bind(self, name: str):
        if name == "env_id" and self.env:
            return self.env["id"]
        if name == "snapshot_id" and self.snapshots:
            return self.snapshots[-1]
        if name == "snapshot_a" and len(self.snapshots) >= 2:
            return self.snapshots[-2]
        if name == "snapshot_b" and self.snapshots:
            return self.snapshots[-1]
        return None

    def action(self, dim: int, scale: float = 1.0) -> list[float]:
        return [round(self.rng.uniform(-scale, scale), 3) for _ in range(dim)]


def sample_number(schema: dict, rng: random.Random, integer: bool):
    low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
    high = schema.get("maximum", low + 8)
    high = min(high, low + (8 if integer else 3))
    if integer:
        low = int(low) + (1 if "exclusiveMinimum" in schema else 0)
        value = rng.randint(low, max(low, int(high)))
        step = schema.get("multipleOf")
        if step:
            value = max(low + (-low) % step, value - value % step)
        return value
    spread = max(high - low, 0.1)
    return round(low + spread * rng.uniform(0.1, 0.9), 3)


def generate(schema, root, session: Session, name: str = "", alt: int = 0, config_mode: bool = False):
    """Builds a value from `schema`: required properties only, first alternative
    unless `alt` selects another top-level `oneOf` branch."""
    schema = deref(schema, root)
    if name in HANDLES:
        bound = session.bind(name)
        if bound is not None:
            return bound
    if "const" in schema:
        return schema["const"]
    if "enum" in schema:
        return schema["enum"][0]
    if "anyOf" in schema and "type" not in schema:
        return generate(schema["anyOf"][0], root, session, name, 0, config_mode)
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), kind[0])
    if kind is None and "properties" in schema:
        kind = "object"
    if kind == "object":
        properties = schema.get("properties", {})
        wanted = list(schema.get("required", []))
        refined: dict = {}
        alternatives = schema.get("oneOf")
        if alternatives and all(isinstance(a, dict) for a in alternatives):
            chosen = alternatives[alt % len(alternatives)]
            wanted += [k for k in chosen.get("required", []) if k not in wanted]
            for key, sub in chosen.get("properties", {}).items():
                refined[key] = sub
                if key not in wanted:
                    wanted.append(key)
        if config_mode:
            wanted = list(properties)
        result = {}
        for key in wanted:
            sub = refined.get(key, properties.get(key, {}))
            if key in properties and key in refined:
                sub = {**deref(properties[key], root), **deref(sub, root)}
            result[key] = generate(sub, root, session, key, 0, config_mode)
        return result
    if kind == "array":
        if name == "action" and session.env:
            return session.action(session.env["dim"])
        items = schema.get("items", {})
        count = max(schema.get("minItems", 1), 1)
        item_name = {"actions": "action"}.get(name, name)
        return [generate(items, root, session, item_name, 0, config_mode) for _ in range(count)]
    if kind == "integer":
        if config_mode and "default" in schema:
            return schema["default"]
        low = schema.get("minimum", 0)
        return max(low, 1) if low <= 1 else low
    if kind == "number":
        if config_mode:
            return sample_number(schema, session.rng, False)
        low = schema.get("minimum", schema.get("exclusiveMinimum", 0))
        high = schema.get("maximum", 10.0)
        return max(low + (0.5 if "exclusiveMinimum" in schema else 0), min(high, 1.0))
    if kind == "string":
        return "x" * schema.get("minLength", 1)
    if kind == "boolean":
        return True
    return {}


def shaped(name: str, schema: dict) -> dict:
    """The schema as the generator reads it: the root `oneOf` the schemas no
    longer carry is re-created from CALL_SHAPES (generation only, never validation)."""
    groups = CALL_SHAPES.get(name)
    if not groups:
        return schema
    return {**schema, "oneOf": [{"required": group} for group in groups]}


def semantic_ok(kind: str, config: dict) -> bool:
    get = lambda key, default: config.get(key, default)  # noqa: E731
    if kind == "physics_arena_3d":
        return get("arena_half_extent", 9.0) > get("wall_thickness", 0.4) + get("agent_radius", 0.35)
    return (
        get("dropoff_radius", 2.0) > get("agent_radius", 0.35)
        and get("arena_half_extent", 9.0) > get("dropoff_radius", 2.0) + 1.0
    )


# ---- syntactic sweep: one-step breakages of a valid call --------------------------

# Replacements tried at every node of a valid call, whatever its schema says.
BAD_VALUES = (
    ("null", None), ("string", "x"), ("fraction", 1.5), ("negative", -1),
    ("boolean", True), ("empty array", []), ("empty object", {}),
)
SWEEP_ITEMS = 8  # array items broken one by one, per array
# Tools whose success uses up a handle: each mutation gets a fresh one.
CONSUMING = {"env_close", "snapshot_delete", "world_despawn"}
# Optional scalars where `null` means absent (the structured arguments until,
# schedule, action, center, gamma, return and keep refuse null).
NULL_MEANS_ABSENT = {
    ("env_create", "config"), ("env_create", "seed"), ("env_metrics", "env_id"),
    ("env_reset", "seed"), ("env_step", "ticks"), ("env_step_batch", "batch[].ticks"),
    ("sensor_capture", "agent_index"), ("sensor_capture", "width"), ("sensor_capture", "height"),
    ("sensor_capture", "fov_degrees"), ("sensor_capture", "max_distance"), ("sensor_capture", "pitch"),
    ("snapshot_list", "env_id"), ("snapshot_restore", "env_id"),
    ("world_query", "component"), ("world_query", "entity_id"), ("world_query", "limit"),
    ("world_query", "radius"),
}
# Bounded integers the parser clamps into range instead of refusing.
CLAMPED = {("world_query", "limit"), ("sensor_capture", "width"), ("sensor_capture", "height")}
# Schema-invalid inputs the server accepts, as (tool, path, breakage); the sweep
# fails when the set it observes differs from this one. See phase_sweep.
SWEEP_LENIENT: set[tuple[str, str, str]] = (
    {(tool, path, "null") for tool, path in NULL_MEANS_ABSENT}
    | {(tool, path, kind) for tool, path in CLAMPED for kind in ("below minimum", "above maximum")}
)


def path_name(path: tuple) -> str:
    name = ""
    for part in path:
        name += "[]" if isinstance(part, int) else ("." if name else "") + part
    return name or "(arguments)"


def replace_at(node, path: tuple, value):
    if not path:
        return value
    copy = json.loads(json.dumps(node))
    cursor = copy
    for part in path[:-1]:
        cursor = cursor[part]
    cursor[path[-1]] = value
    return copy


def effective(schema, node, root):
    """`schema` with the `oneOf`/`anyOf` alternative that `node` satisfies merged in."""
    schema = deref(schema, root)
    for key in ("oneOf", "anyOf"):
        if not schema.get(key):
            continue
        outer = {k: v for k, v in schema.items() if k != key}
        for alternative in schema[key]:
            alternative = deref(alternative, root)
            if Draft202012Validator({"$defs": root.get("$defs", {}), **alternative}).is_valid(node):
                merged = {**outer, **alternative}
                merged["properties"] = {**outer.get("properties", {}), **alternative.get("properties", {})}
                merged["required"] = sorted(set(outer.get("required", [])) | set(alternative.get("required", [])))
                return merged
    return schema


def sweep_variants(node, schema, root, path: tuple = ()):
    """Yields (path, breakage, replacement): `node`, valid for `schema`, broken at
    one place by a wrong type, a bound, an enum, a key or an item count."""
    schema = effective(schema, node, root)
    broken: list[tuple[str, object]] = []
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        if "minimum" in schema:
            broken.append(("below minimum", schema["minimum"] - 1))
        if "exclusiveMinimum" in schema:
            broken.append(("at exclusive minimum", schema["exclusiveMinimum"]))
        if "maximum" in schema:
            broken.append(("above maximum", schema["maximum"] + 1))
        if "multipleOf" in schema:
            broken.append(("not a multiple", node + 1))
    if isinstance(node, list) and node:
        if schema.get("minItems", 0) >= 1:
            broken.append(("too few items", node[: schema["minItems"] - 1]))
        if "maxItems" in schema and not schema.get("uniqueItems"):
            broken.append(("too many items", node + [node[-1]] * (schema["maxItems"] + 1 - len(node))))
        if schema.get("uniqueItems"):
            broken.append(("duplicate items", node + [node[0]]))
    if "enum" in schema and isinstance(node, str):
        broken.append(("not in enum", "bogus"))
    if isinstance(node, dict):
        if schema.get("additionalProperties") is False or "maxProperties" in schema:
            broken.append(("unknown key", {**node, "bogus": 1}))
        for key in schema.get("required", []):
            if key in node:
                broken.append((f"missing {key}", {k: v for k, v in node.items() if k != key}))
        for key, needs in schema.get("dependentRequired", {}).items():
            for need in needs:
                if key in node and need in node:
                    broken.append((f"{key} without {need}", {k: v for k, v in node.items() if k != need}))
    if path:
        broken.extend(BAD_VALUES)
    seen: set[str] = set()
    for label, bad in broken:
        key = json.dumps(bad, sort_keys=True)
        if key not in seen:
            seen.add(key)
            yield path, label, bad
    if isinstance(node, dict):
        properties = schema.get("properties", {})
        for key, child in node.items():
            if key in properties:
                yield from sweep_variants(child, properties[key], root, path + (key,))
    if isinstance(node, list) and "items" in schema:
        for index, child in enumerate(node[:SWEEP_ITEMS]):
            yield from sweep_variants(child, schema["items"], root, path + (index,))


# ---- scenario -------------------------------------------------------------------


class Conformance:
    def __init__(self, server: Server, report: Report) -> None:
        self.server = server
        self.report = report
        self.rng = random.Random(20261208)
        self.session = Session(self.rng)
        self.tools: dict[str, dict] = {}
        self.validators: dict[str, Draft202012Validator] = {}
        self.calls = 0
        self.structured = 0
        self.errors_seen = 0
        self.covered: set[str] = set()
        self.generated_ok: set[str] = set()
        self.generated_calls = 0
        self.drift_counts: dict[str, int] = {}

    # -- calls --

    def call(self, name: str, arguments: dict | None, meta: dict | None = None) -> dict:
        params: dict = {"name": name, "arguments": arguments if arguments is not None else {}}
        if meta is not None:
            params["_meta"] = meta
        return self.server.request("tools/call", params)

    def ok(self, name: str, arguments: dict | None = None, label: str = "") -> dict | None:
        """Calls a tool that must succeed; validates the structured result."""
        response = self.call(name, arguments)
        self.calls += 1
        self.covered.add(name)
        tag = f"{name}{(' ' + label) if label else ''}"
        result = response.get("result")
        if result is None:
            self.report.check(False, f"call {tag}", f"JSON-RPC error {response.get('error')} for {arguments}")
            return None
        if result.get("isError"):
            text = result["content"][0]["text"] if result.get("content") else ""
            self.report.check(False, f"call {tag}", f"isError for {json.dumps(arguments)[:200]}: {text[:300]}")
            return None
        # The server accepted it, so the schema that advertises the tool must too.
        errors = list(self.validators[name + ":in"].iter_errors(arguments if arguments is not None else {}))
        self.report.check(
            not errors, f"accepted call is schema-valid {tag}",
            f"{errors[0].message[:200]} at {list(errors[0].absolute_path)} for {json.dumps(arguments)[:200]}" if errors else "",
        )
        structured = result.get("structuredContent")
        if not self.report.check(isinstance(structured, dict), f"structuredContent {tag}", "missing"):
            return None
        errors = list(self.validators[name + ":out"].iter_errors(structured))
        if errors:
            self.report.check(False, f"output schema {tag}", f"{errors[0].message} at {list(errors[0].absolute_path)}")
            return None
        text_ok = (
            result.get("content")
            and result["content"][0].get("type") == "text"
            and json.loads(result["content"][0]["text"]) == structured
        )
        self.report.check(bool(text_ok), f"text matches structuredContent {tag}", "text block differs")
        self.structured += 1
        return structured

    def rejected(self, name: str, arguments, label: str) -> dict | None:
        """Calls a tool with invalid input; expects an isError result."""
        response = self.call(name, arguments)
        result = response.get("result")
        good = bool(result) and result.get("isError") is True and "structuredContent" not in result
        self.report.check(good, f"invalid call {name} {label}", f"got {json.dumps(response)[:240]}")
        if good:
            self.errors_seen += 1
        return result

    # -- setup --

    def load_tools(self) -> None:
        response = self.server.request("tools/list")
        listing = response["result"]["tools"]
        for tool in listing:
            self.tools[tool["name"]] = tool
            self.validators[tool["name"] + ":in"] = Draft202012Validator(tool["inputSchema"])
            self.validators[tool["name"] + ":out"] = Draft202012Validator(tool["outputSchema"])

    def valid_input(self, name: str, arguments: dict) -> bool:
        return not list(self.validators[name + ":in"].iter_errors(arguments))

    def track(self, env: dict | None, kind: str | None = None) -> dict | None:
        if env is None:
            return None
        env.setdefault("done", False)
        self.session.envs[env["id"]] = env
        return env

    def create(self, kind: str, config: dict | None = None, seed: int | None = None, label: str = "") -> dict | None:
        arguments: dict = {"env_type": kind}
        if config is not None:
            arguments["config"] = config
        if seed is not None:
            arguments["seed"] = seed
        if not self.valid_input("env_create", arguments):
            self.report.check(False, f"env_create input valid {label}", json.dumps(arguments)[:200])
            return None
        out = self.ok("env_create", arguments, label)
        if out is None:
            return None
        env = {"id": out["env_id"], "kind": kind, "dim": out["action_spec"]["dim"], "tick": out["tick"]}
        return self.track(env)

    def create_arguments(self, schema: dict, index: int, config_mode: bool) -> dict:
        """`env_create` arguments for the `index`-th env_type; `config` is drawn
        from the `index`-th `config` alternative (listed in env_type order)."""
        properties = schema["properties"]
        arguments: dict = {"env_type": properties["env_type"]["enum"][index]}
        if config_mode:
            alternative = properties["config"]["anyOf"][index]
            arguments["config"] = generate(alternative, schema, self.session, "config", 0, True)
        return arguments

    # -- phases --

    def phase_schemas(self) -> None:
        report = self.report
        listing = self.server.request("tools/list")
        raw_line, size = self.server.raw({"jsonrpc": "2.0", "id": 9001, "method": "tools/list"})
        report.check(size <= TOOLS_LIST_LIMIT, "tools/list size", f"{size} bytes (limit {TOOLS_LIST_LIMIT})")
        # The stateless era adds resultType, serverInfo `_meta`, ttlMs and cacheScope.
        modern_meta = {META_VERSION: MODERN_VERSION, META_CAPABILITIES: {}}
        modern_line, modern_size = self.server.raw({
            "jsonrpc": "2.0", "id": 9002, "method": "tools/list", "params": {"_meta": modern_meta},
        })
        report.check(
            modern_line.get("result", {}).get("resultType") == "complete",
            "stateless tools/list request takes the stateless path", json.dumps(modern_line)[:200],
        )
        report.check(
            modern_size <= TOOLS_LIST_LIMIT,
            "stateless tools/list size", f"{modern_size} bytes (limit {TOOLS_LIST_LIMIT})",
        )
        names = [t["name"] for t in listing["result"]["tools"]]
        report.check(len(names) == len(set(names)) and names, "tool names unique", str(names))
        valid_in = valid_out = with_params = described = combinators = 0
        for tool in listing["result"]["tools"]:
            name = tool["name"]
            found = [key for key in ROOT_COMBINATORS if key in tool["inputSchema"]]
            combinators += len(found)
            report.check(
                not found, f"inputSchema {name} has no root oneOf/anyOf/allOf",
                f"root {found}: Anthropic's API rejects the tool definition with a 400 that fails the whole request",
            )
            report.check(bool(tool.get("description")), f"description {name}")
            report.check(bool(tool.get("title")), f"title {name}")
            for key in ("inputSchema", "outputSchema"):
                schema = tool.get(key)
                good = isinstance(schema, dict) and schema.get("type") == "object"
                if good:
                    try:
                        Draft202012Validator.check_schema(schema)
                    except Exception as error:  # jsonschema.SchemaError
                        good = False
                        report.check(False, f"{key} {name} valid 2020-12", str(error)[:200])
                    problem = refs_resolve(schema)
                    if problem:
                        good = False
                        report.check(False, f"{key} {name} refs", problem)
                    if "$schema" in schema and "2020-12" not in schema["$schema"]:
                        good = False
                        report.check(False, f"{key} {name} dialect", schema["$schema"])
                else:
                    report.check(False, f"{key} {name} present", "missing or not an object schema")
                if key == "inputSchema":
                    valid_in += good
                else:
                    valid_out += good
            params = tool["inputSchema"].get("properties", {})
            if params:
                with_params += 1
                described += 1 if described_properties(tool["inputSchema"]) >= 1 else 0
                report.check(described_properties(tool["inputSchema"]) >= 1, f"described property {name}")
            hinted = tool.get("annotations", {}).get("readOnlyHint") is True
            report.check(hinted == (name in READ_ONLY), f"readOnlyHint {name}", f"hint={hinted}")
        total = len(names)
        report.check(valid_in == total, "inputSchema valid for 100% of tools", f"{valid_in}/{total}")
        report.check(valid_out == total, "outputSchema valid for 100% of tools", f"{valid_out}/{total}")
        report.check(described == with_params, "tools with parameters have a described property", f"{described}/{with_params}")
        self.summary = {
            "tools": total, "list_bytes": size, "stateless_bytes": modern_size,
            "with_params": with_params, "combinators": combinators,
        }

    def phase_negotiation(self) -> None:
        report = self.report
        server = self.server
        for requested in ("1900-01-01", "2024-11-05", MODERN_VERSION, "", None):
            params = {"capabilities": {}}
            if requested is not None:
                params["protocolVersion"] = requested
            init = server.request("initialize", params)["result"]
            report.check(init["protocolVersion"] in HANDSHAKE_VERSIONS, f"initialize {requested!r} negotiates a supported version", init["protocolVersion"])
        for version in sorted(HANDSHAKE_VERSIONS):
            init = server.request("initialize", {"protocolVersion": version, "capabilities": {}})["result"]
            report.check(init["protocolVersion"] == version, f"initialize echoes supported {version}", init["protocolVersion"])
        report.check("tools" in init["capabilities"] and init["serverInfo"]["name"], "initialize advertises tools and serverInfo")
        server.notify("notifications/initialized")
        pong = server.request("ping")
        report.check(pong.get("result") == {}, "ping after notification answers its own id", json.dumps(pong))
        info = self.ok("engine_info", {}, "versions")
        if info:
            versions = info["mcp"]["supported_versions"]
            report.check(HANDSHAKE_VERSIONS <= set(versions) and "2024-11-05" not in versions, "engine/info reports the real supported versions", str(versions))

    def phase_stateless(self) -> None:
        report = self.report
        server = self.server
        discover = server.request("server/discover")
        result = discover.get("result", {})
        versions = result.get("supportedVersions", [])
        report.check(len(versions) >= 1 and MODERN_VERSION in versions, "server/discover lists supported versions", json.dumps(discover)[:240])
        report.check(result.get("resultType") == "complete" and isinstance(result.get("ttlMs"), int), "server/discover has resultType and caching hints")
        good_meta = {META_VERSION: MODERN_VERSION, META_CAPABILITIES: {}}
        probed = server.request("server/discover", {"_meta": good_meta})
        report.check(probed.get("result", {}).get("supportedVersions") == versions, "server/discover with _meta")
        bad = server.request("server/discover", {"_meta": {META_VERSION: "1900-01-01"}})
        error = bad.get("error", {})
        supported = error.get("data", {}).get("supported", [])
        report.check(
            error.get("code") == -32022 and len(supported) >= 1 and error["data"].get("requested") == "1900-01-01",
            "unsupported _meta version gets the version error listing supported versions", json.dumps(bad)[:240],
        )
        bad = server.request("tools/list", {"_meta": {META_VERSION: "1900-01-01", META_CAPABILITIES: {}}})
        report.check(bad.get("error", {}).get("code") == -32022, "tools/list rejects an unsupported _meta version", json.dumps(bad)[:200])
        thin = server.request("tools/list", {"_meta": {META_VERSION: MODERN_VERSION}})
        report.check(thin.get("error", {}).get("code") == -32602, "tools/list with _meta lacking clientCapabilities is -32602", json.dumps(thin)[:200])
        modern = server.request("tools/list", {"_meta": good_meta})
        mres = modern.get("result", {})
        report.check(
            mres.get("resultType") == "complete" and len(mres.get("tools", [])) == len(self.tools) and "ttlMs" in mres and "cacheScope" in mres,
            "stateless tools/list has resultType, tools and caching hints", json.dumps(modern)[:200],
        )
        legacy = server.request("tools/list")
        report.check("resultType" not in legacy.get("result", {}), "handshake-era tools/list has no resultType")
        env = self.create("physics_arena_3d", seed=3, label="stateless")
        if env:
            response = server.request("tools/call", {
                "name": "env_step",
                "arguments": {"env_id": env["id"], "action": [0.0] * env["dim"]},
                "_meta": good_meta,
            })
            result = response.get("result", {})
            valid = result.get("isError") is False and not list(self.validators["env_step:out"].iter_errors(result.get("structuredContent", {})))
            report.check(valid and result.get("resultType") == "complete", "stateless tools/call returns resultType and valid structuredContent", json.dumps(response)[:240])
            self.calls += 1
            self.structured += 1 if valid else 0
            self.covered.add("env_step")
            self.close(env)

    def close(self, env: dict) -> None:
        self.ok("env_close", {"env_id": env["id"]}, "cleanup")
        self.session.envs.pop(env["id"], None)

    def phase_generated(self) -> None:
        """One schema-driven call per tool, plus every call shape of CALL_SHAPES
        and every env_type."""
        session = self.session
        order = [
            "engine_info", "env_create", "env_list", "env_reset", "env_step", "env_step_batch",
            "world_query", "world_describe", "world_raycast", "world_overlap", "world_nearest",
            "world_line_of_sight", "world_hash", "world_spawn", "world_set",
            "world_apply_impulse", "world_despawn", "snapshot_create", "snapshot_list", "snapshot_restore",
            "snapshot_fork", "snapshot_diff", "search_rollout", "sensor_capture", "env_metrics",
            "events_poll", "trace_start", "trace_export", "trace_verify", "scene_validate", "scene_schema",
            "snapshot_delete", "env_close",
        ]
        order = [name for name in order if name in self.tools] + [n for n in self.tools if n not in order]
        spare: list[dict] = []
        for name in order:
            tool = self.tools[name]
            schema = shaped(name, tool["inputSchema"])
            if name == "env_create":
                alts = len(schema["properties"]["env_type"]["enum"])
            else:
                alts = len(CALL_SHAPES.get(name, [None]))
            for alt in range(alts):
                if name == "env_create":
                    session.env = None
                if name in ("env_close",):
                    victim = self.create("physics_arena_3d", seed=11, label="for env_close")
                    session.env = victim
                if name in ("snapshot_diff", "snapshot_restore", "snapshot_fork", "snapshot_delete", "search_rollout") and len(session.snapshots) < 2 and session.env:
                    for _ in range(2 - len(session.snapshots)):
                        made = self.ok("snapshot_create", {"env_id": session.env["id"]}, "setup")
                        if made:
                            session.snapshots.append(made["snapshot_id"])
                if name == "env_create":
                    # Each branch gets its schema-sampled config as well as the bare call.
                    for config_mode in (False, True):
                        for _attempt in range(40):
                            arguments = self.create_arguments(schema, alt, config_mode)
                            kind = arguments["env_type"]
                            if not config_mode or semantic_ok(kind, arguments.get("config", {})):
                                break
                        self.generated_calls += 1
                        if not self.valid_input(name, arguments):
                            self.report.check(False, f"generated {name} is schema-valid", json.dumps(arguments)[:200])
                            continue
                        out = self.ok(name, arguments, f"generated alt{alt} config={config_mode}")
                        if out:
                            self.generated_ok.add(name)
                            env = {"id": out["env_id"], "kind": kind, "dim": out["action_spec"]["dim"], "done": False}
                            self.track(env)
                            session.env = env
                            spare.append(env)
                    continue
                if session.env is None and spare:
                    session.env = spare[0]
                if name in ("events_poll", "trace_start", "trace_export") and session.env is None:
                    session.env = self.create("physics_arena_3d", seed=12, label=f"for {name}")
                if name == "trace_export" and session.env is not None:
                    # A generated export needs a live recording on the bound env.
                    self.ok("trace_start", {"env_id": session.env["id"]}, "setup for trace_export")
                arguments = generate(schema, schema, session, "", alt)
                if name == "world_despawn" and session.env is not None:
                    # The generator picks entity 1, the floor, which the env
                    # owns and refuses to despawn: only obstacles can go, so
                    # spawn one to despawn.
                    fresh = self.ok("world_spawn", {"env_id": session.env["id"], "shape": "ball", "size": [0.3]},
                                    "setup for world_despawn")
                    if fresh:
                        arguments["entity"] = fresh["entity"]
                self.generated_calls += 1
                if not self.valid_input(name, arguments):
                    self.report.check(False, f"generated {name} is schema-valid", json.dumps(arguments)[:200])
                    continue
                out = self.ok(name, arguments, f"generated alt{alt}")
                if out is not None:
                    self.generated_ok.add(name)
                    if name == "snapshot_create":
                        session.snapshots.append(out["snapshot_id"])
                    if name == "snapshot_fork":
                        spare.append({"id": out["new_env_id"], "kind": "fork", "dim": session.env["dim"], "done": False})
                        self.track(spare[-1])
                    if name == "env_step":
                        session.env["done"] = out["terminated"] or out["truncated"]
                    if name == "env_close":
                        self.session.envs.pop(arguments["env_id"], None)
                        session.env = None
        report = self.report
        missing = [name for name in self.tools if name not in self.generated_ok]
        report.check(not missing, "schema-driven generator succeeds for 100% of tools", f"{len(self.generated_ok)}/{len(self.tools)}; missing {missing}")
        # Leave a clean slate for the scripted phase.
        for env in list(self.session.envs.values()):
            self.close(env)
        self.session.env = None
        self.session.snapshots = []

    def live_arena(self, seed: int, config: dict | None = None) -> dict | None:
        return self.create("physics_arena_3d", config, seed, f"seed{seed}")

    def random_config(self, kind: str) -> dict:
        schema = self.tools["env_create"]["inputSchema"]
        index = schema["properties"]["env_type"]["enum"].index(kind)
        for _ in range(60):
            arguments = self.create_arguments(schema, index, True)
            if semantic_ok(kind, arguments["config"]):
                return arguments["config"]
        return {}

    def step_args(self, env: dict, variant: int, entities: list[dict]) -> dict:
        action = self.session.action(env["dim"])
        base = {"env_id": env["id"]}
        positioned = [e for e in entities if e.get("position")]
        tick = env.get("tick", 0)
        if variant == 0:
            return {**base, "action": action}
        if variant == 1:
            return {**base, "action": action, "ticks": self.rng.randint(2, 6)}
        if variant == 2:
            return {**base, "schedule": [{"action": action, "ticks": 2}, {"action": self.session.action(env["dim"]), "ticks": 3}]}
        if variant == 3:
            return {**base, "action": action, "ticks": 8, "until": {"any_of": [{"tick": tick + 3}]}}
        if variant == 4 and len(positioned) >= 2:
            return {**base, "action": action, "ticks": 8, "until": {"any_of": [{"distance": {"a": positioned[0]["id"], "b": positioned[1]["id"], "lte": 1000}}]}}
        if variant == 5:
            return {**base, "action": action, "ticks": 8, "until": {"any_of": [{"reward_sum": {"lte": 100000}}, {"event": "episode_ended"}]}}
        if variant == 6 and len(positioned) >= 1:
            return {**base, "action": action, "ticks": 4, "until": {"any_of": [{"event": "collision", "entity": positioned[0]["id"]}]}}
        return {**base, "action": action, "ticks": 2}

    def phase_scripted(self) -> None:
        envs: list[dict] = []
        for index in range(4):
            env = self.live_arena(100 + index, self.random_config("physics_arena_3d") if index else None)
            if env:
                envs.append(env)
        for count in (None, 2, 8):
            config = {} if count is None else {"num_agents": count}
            env = self.create("multi_agent_forage", config or None, 200 + (count or 0), f"agents={count}")
            if env:
                envs.append(env)
        env = self.create("multi_agent_forage", self.random_config("multi_agent_forage"), 301, "sampled")
        if env:
            envs.append(env)
        self.ok("engine_info", {}, "scripted")
        listing = self.ok("env_list", {}, "scripted")
        if listing:
            self.report.check(listing["count"] == len(envs), "env_list counts live envs", f"{listing['count']} vs {len(envs)}")
        for env in envs:
            queried = self.ok("world_query", {"env_id": env["id"]}, f"all {env['kind']}")
            entities = queried["entities"] if queried else []
            self.ok("world_query", {"env_id": env["id"], "component": "agent"}, "agent")
            self.ok("world_query", {"env_id": env["id"], "limit": 2}, "limit")
            if entities and entities[0].get("position"):
                self.ok("world_query", {"env_id": env["id"], "center": entities[0]["position"], "radius": 3.0}, "sphere")
                self.ok("world_query", {"env_id": env["id"], "entity_id": entities[0]["id"]}, "entity")
            positioned = [e for e in entities if e.get("position")]
            self.ok("world_query", {"env_id": env["id"], "fields": ["id", "role", "body"]}, "projection")
            self.ok("world_query", {"env_id": env["id"], "semantic": "structure", "fields": ["role"], "float_format": "f32"}, "semantic")
            self.ok("world_query", {"env_id": env["id"], "component": "wall", "fields": ["id", "position"]}, "wall")
            if len(positioned) >= 2:
                first, second = positioned[0], positioned[1]
                self.ok("world_query", {"env_id": env["id"], "sort_by_distance_from": first["id"], "limit": 5}, "sorted by entity")
                self.ok("world_query", {"env_id": env["id"], "sort_by_distance_from": [0.0, 1.0, 0.0], "fields": ["id", "distance"]}, "sorted by point")
                self.ok("world_nearest", {"env_id": env["id"], "from": first["id"], "k": 3}, "entity")
                self.ok("world_nearest", {"env_id": env["id"], "from": [0.0, 1.0, 0.0], "component": "agent", "k": 2}, "point")
                self.ok("world_line_of_sight", {"env_id": env["id"], "from": first["id"], "to": second["id"]}, "entities")
                self.ok("world_line_of_sight", {"env_id": env["id"], "from": [0.0, 2.0, 0.0], "to": [1.0, 2.0, 0.0]}, "points")
            self.ok("world_describe", {"env_id": env["id"]}, env["kind"])
            self.ok("world_describe", {"env_id": env["id"], "format": "text", "frame": "agent", "k": 3}, "text, agent frame")
            self.ok("world_raycast", {"env_id": env["id"], "origin": [0.0, 2.0, 0.0], "direction": [1.0, 0.0, 0.0], "max_distance": 30.0}, "hit")
            self.ok("world_raycast", {"env_id": env["id"], "origin": [0.0, 200.0, 0.0], "direction": [0.0, 1.0, 0.0]}, "miss")
            self.ok("world_overlap", {"env_id": env["id"], "center": [0.0, 1.0, 0.0], "radius": 3.0}, "sphere")
            self.ok("world_overlap", {"env_id": env["id"], "center": [0.0, 1.0, 0.0], "radius": 1.0, "half_height": 0.5, "limit": 4}, "capsule")
            self.ok("world_hash", {"env_id": env["id"]}, "start")
            for variant in range(7):
                if env.get("done"):
                    reset = self.ok("env_reset", {"env_id": env["id"]}, "after done")
                    env["done"] = False
                    env["tick"] = reset["tick"] if reset else 0
                out = self.ok("env_step", self.step_args(env, variant, entities), f"variant{variant}")
                if out:
                    env["tick"] = out["tick"]
                    env["done"] = out["terminated"] or out["truncated"]
            self.ok("env_reset", {"env_id": env["id"], "seed": 7}, "explicit seed")
            env["done"] = False
            env["tick"] = 0
            self.ok("world_hash", {"env_id": env["id"]}, "after reset")
            self.ok("env_reset", {"env_id": env["id"], "seed": 7, "float_format": "f32"}, "float_format f32")
            stepped = self.ok("env_step", {"env_id": env["id"], "action": self.session.action(env["dim"]), "float_format": "f32"}, "float_format f32")
            if stepped:
                env["tick"] = stepped["tick"]
                env["done"] = stepped["terminated"] or stepped["truncated"]
        # Parallel batches over distinct envs.
        for width in (1, 2, 3, 4):
            chosen = envs[:width]
            batch = [{"env_id": e["id"], "action": self.session.action(e["dim"]), "ticks": 2} for e in chosen]
            if width == 4:
                batch[0] = {"env_id": chosen[0]["id"], "schedule": [{"action": self.session.action(chosen[0]["dim"]), "ticks": 2}]}
            if not self.valid_input("env_step_batch", {"batch": batch}):
                self.report.check(False, "batch input valid", json.dumps(batch)[:200])
            self.ok("env_step_batch", {"batch": batch}, f"width{width}")
            if width == 2:
                self.ok("env_step_batch", {"batch": batch, "float_format": "f32"}, "float_format f32")
        for env in envs:
            env["done"] = False
        # Snapshots, forks, diffs, search.
        snapshots: list[tuple[int, dict]] = []
        for env in envs[:5]:
            for _ in range(2):
                made = self.ok("snapshot_create", {"env_id": env["id"]}, env["kind"])
                if made:
                    snapshots.append((made["snapshot_id"], env))
                self.ok("env_step", {"env_id": env["id"], "action": self.session.action(env["dim"]), "ticks": 3}, "between snapshots")
        self.ok("snapshot_list", {}, "all")
        self.ok("snapshot_list", {"env_id": envs[0]["id"]}, "one env")
        for snapshot_id, env in snapshots[:6]:
            self.ok("snapshot_restore", {"snapshot_id": snapshot_id}, "own env")
            self.ok("snapshot_restore", {"snapshot_id": snapshot_id, "env_id": env["id"]}, "explicit env")
        pairs = [(snapshots[i][0], snapshots[i + 1][0]) for i in range(0, len(snapshots) - 1, 2)]
        for a, b in pairs:
            self.ok("snapshot_diff", {"snapshot_a": a, "snapshot_b": b}, "pair")
        forks = []
        for snapshot_id, env in snapshots[:4]:
            out = self.ok("snapshot_fork", {"snapshot_id": snapshot_id}, env["kind"])
            if out:
                forks.append(out["new_env_id"])
                self.ok("env_step", {"env_id": out["new_env_id"], "action": self.session.action(env["dim"]), "ticks": 2}, "fork step")
        for snapshot_id, env in snapshots[:6:2]:
            roots = (
                {"env_id": env["id"]},
                {"snapshot_id": snapshot_id},
            )
            for root in roots:
                branches = [
                    {"schedule": [{"action": self.session.action(env["dim"]), "ticks": 6}]},
                    {"actions": [self.session.action(env["dim"]) for _ in range(5)]},
                    {"schedule": [{"action": self.session.action(env["dim"]), "ticks": 20}], "until": {"any_of": [{"tick": 40}]}},
                ]
                arguments = {**root, "branches": branches, "gamma": 0.95}
                self.ok("search_rollout", arguments, "plain")
                arguments = {**root, "branches": branches, "return": ["reward_sum", "steps", "stop_reason", "final_hash", "final_obs", "events"], "keep": [0, 2]}
                kept = self.ok("search_rollout", arguments, "keep")
                if kept:
                    for entry in kept["kept"]:
                        self.ok("snapshot_delete", {"snapshot_id": entry["snapshot_id"]}, "kept")
        for snapshot_id, _ in snapshots[:2]:
            self.ok("snapshot_delete", {"snapshot_id": snapshot_id}, "scripted")
        if "sensor_capture" in self.tools:
            for env in envs[:3]:
                self.ok("sensor_capture", {"env_id": env["id"], "width": 8, "height": 8}, env["kind"])
            self.ok("sensor_capture", {"env_id": envs[0]["id"], "width": 4, "height": 4, "pitch": 0.3, "max_distance": 20.0, "fov_degrees": 70.0}, "options")
        self.ok("env_metrics", {}, "all")
        self.ok("env_metrics", {"env_id": envs[0]["id"]}, "one env")
        # Event ring and trace round trip on the first env (P3-M3): a fresh
        # episode, two recorded step calls, then poll/export/verify.
        first = envs[0]
        self.ok("env_reset", {"env_id": first["id"], "seed": 7}, "trace setup")
        self.ok("trace_start", {"env_id": first["id"], "checkpoint_every": 10}, "trace")
        self.ok("env_step", {"env_id": first["id"], "schedule": [
            {"action": self.session.action(first["dim"]), "ticks": 5},
            {"action": self.session.action(first["dim"]), "ticks": 5},
        ]}, "traced schedule")
        self.ok("env_step", {"env_id": first["id"], "action": self.session.action(first["dim"]), "ticks": 3}, "traced step")
        polled = self.ok("events_poll", {"env_id": first["id"], "after_seq": 0, "max": 100}, "trace")
        if polled:
            seqs = [event["seq"] for event in polled["events"]]
            self.report.check(
                seqs == sorted(seqs) and len(seqs) == len(set(seqs)),
                "events_poll seq strictly increasing", str(seqs[:20]),
            )
            self.report.check(
                polled["dropped_before_seq"] <= (seqs[0] if seqs else 1),
                "events_poll dropped_before_seq", json.dumps(polled)[:200],
            )
        exported = self.ok("trace_export", {"env_id": first["id"]}, "trace")
        if exported:
            verified = self.ok("trace_verify", {"trace": exported["trace"]}, "trace")
            self.report.check(
                bool(verified) and verified.get("ok") is True and verified.get("ticks") == 13,
                "trace_verify replays the scripted trace", json.dumps(verified)[:240],
            )
        # SceneSpec path (P4-M2 stage 3): validate/schema tools and a
        # scene-created env stepped through the same protocol.
        validated = self.ok("scene_validate", {"scene": ARENA_SCENE}, "arena scene")
        self.report.check(
            bool(validated) and validated.get("valid") is True,
            "scene_validate accepts the arena scene", json.dumps(validated)[:200],
        )
        bad_scene = dict(ARENA_SCENE)
        bad_scene["format"] = "nope"
        rejected_scene = self.ok("scene_validate", {"scene": bad_scene}, "bad format")
        self.report.check(
            bool(rejected_scene)
            and rejected_scene.get("valid") is False
            and rejected_scene["errors"][0]["pointer"] == "/format",
            "scene_validate reports the format pointer", json.dumps(rejected_scene)[:200],
        )
        schema_out = self.ok("scene_schema", {}, "schema")
        self.report.check(
            bool(schema_out)
            and schema_out["schema"]["properties"]["format"]["const"] == "ai-engine/scene@1",
            "scene_schema returns the checked-in schema", json.dumps(schema_out)[:200],
        )
        scene_env = self.ok("env_create", {"scene": ARENA_SCENE, "seed": 5}, "scene env")
        if scene_env:
            stepped = self.ok(
                "env_step",
                {"env_id": scene_env["env_id"], "action": [0.25, 0.0, 0.0], "ticks": 3},
                "scene env step",
            )
            self.report.check(
                bool(stepped) and stepped.get("tick") == 3,
                "scene-created env steps", json.dumps(stepped)[:200],
            )
            self.ok("env_close", {"env_id": scene_env["env_id"]}, "scene env close")
        for env_id in forks:
            self.ok("env_close", {"env_id": env_id}, "fork")
        self.scripted_envs = envs

    def phase_invalid(self) -> None:
        report = self.report
        env = self.scripted_envs[0]
        dim = env["dim"]
        # The wrong-length action: result.isError with expected/got in the text.
        response = self.call("env_step", {"env_id": env["id"], "action": [0.0] * (dim + 1)})
        result = response.get("result", {})
        text = result["content"][0]["text"] if result.get("content") else ""
        try:
            data = json.loads(text)["data"]
        except Exception:
            data = {}
        report.check(
            result.get("isError") is True and data.get("expected") == dim and data.get("got") == dim + 1
            and "expected" in text and "got" in text,
            "env_step with a wrong-length action returns isError with expected/got",
            json.dumps(response)[:300],
        )
        self.errors_seen += 1
        # Unknown tool and malformed tools/call stay JSON-RPC errors.
        unknown = self.server.request("tools/call", {"name": "no_such_tool", "arguments": {}})
        report.check(unknown.get("error", {}).get("code") == -32602, "unknown tool is a JSON-RPC -32602 error", json.dumps(unknown)[:200])
        malformed = self.server.request("tools/call", {"arguments": {}})
        report.check(malformed.get("error", {}).get("code") == -32602, "tools/call without a name is -32602")
        self.rejected("env_list", "not-an-object", "non-object arguments")
        self.rejected("env_step", {"env_id": env["id"], "action": [0.0] * dim, "ticks": 0}, "ticks=0")
        self.rejected("env_step", {"env_id": env["id"], "action": [0.0] * dim, "ticks": 100001}, "ticks over bound")
        self.rejected("env_step", {"env_id": env["id"], "action": [0.0] * dim, "schedule": [{"action": [0.0] * dim, "ticks": 1}]}, "action and schedule together")
        self.rejected("env_step", {"env_id": 987654, "action": [0.0] * dim}, "unknown env")
        self.rejected("env_create", {"env_type": "physics_arena_3d", "config": {"arena_half_extent": 1e20}}, "extreme config")
        self.rejected("env_create", {"env_type": "physics_arena_3d", "config": {"num_agents": 8}}, "wrong env_type config key")
        self.rejected("env_create", {"env_type": "multi_agent_forage", "config": {"num_agents": 99}}, "config out of range")
        self.rejected("search_rollout", {"env_id": env["id"], "snapshot_id": 1, "branches": [{"actions": [[0.0] * dim]}]}, "both roots")
        # Mutations of a generated minimal call, each checked to be schema-invalid first.
        mutated = rejected = 0
        for name, tool in self.tools.items():
            schema = shaped(name, tool["inputSchema"])
            self.session.env = self.scripted_envs[0]
            self.session.snapshots = []
            made = self.ok("snapshot_create", {"env_id": self.session.env["id"]}, "mutation setup")
            if made:
                self.session.snapshots = [made["snapshot_id"], made["snapshot_id"]]
            base = generate(schema, schema, self.session, "", 0)
            mutations: list[tuple[str, dict]] = []
            for key in schema.get("required", []):
                mutations.append((f"missing {key}", {k: v for k, v in base.items() if k != key}))
            if schema.get("additionalProperties") is False:
                mutations.append(("unknown key", {**base, "bogus": 1}))
            for key, sub in schema.get("properties", {}).items():
                sub = deref(sub, schema)
                if sub.get("type") == "integer" and key in base:
                    mutations.append((f"{key} as string", {**base, key: "x"}))
                    if "minimum" in sub:
                        mutations.append((f"{key} below its minimum", {**base, key: sub["minimum"] - 1}))
                if "enum" in sub and key in base:
                    mutations.append((f"{key} not in enum", {**base, key: "bogus"}))
            for label, arguments in mutations:
                if self.valid_input(name, arguments):
                    continue
                mutated += 1
                response = self.call(name, arguments)
                result = response.get("result")
                good = bool(result) and result.get("isError") is True
                report.check(good, f"schema-invalid {name} ({label}) is isError", json.dumps(response)[:240])
                rejected += 1 if good else 0
                self.errors_seen += 1 if good else 0
            if made:
                self.ok("snapshot_delete", {"snapshot_id": made["snapshot_id"]}, "mutation cleanup")
        report.check(mutated >= len(self.tools) and rejected == mutated, "all schema-invalid mutations are rejected as isError", f"{rejected}/{mutated}")
        self.mutations = (rejected, mutated)
        alive = self.server.request("ping")
        report.check(alive.get("result") == {}, "server still answers after invalid calls")
        for env in self.scripted_envs:
            self.close(env)

    # -- schema/parser drift --

    def probe(self, name: str, arguments: dict) -> tuple[bool, bool]:
        """(schema accepts, server accepts) for one tools/call."""
        schema_valid = self.valid_input(name, arguments)
        result = self.call(name, arguments).get("result") or {}
        return schema_valid, result.get("isError") is False

    def drift(self, kind: str, label: str, name: str, arguments: dict) -> None:
        schema_valid, server_ok = self.probe(name, arguments)
        expected = DRIFT[kind]
        good = (schema_valid, server_ok) == expected
        self.report.check(
            good, f"{kind}: {label}",
            f"{name} schema_valid={schema_valid} server_ok={server_ok}, expected {expected}: {json.dumps(arguments)[:200]}",
        )
        self.drift_counts[kind] = self.drift_counts.get(kind, 0) + (1 if good else 0)

    def accepted(self, name: str, arguments: dict, label: str) -> dict | None:
        """A call that is schema-valid and works: `ok` checks both, this counts it."""
        out = self.ok(name, arguments, label)
        if out is not None:
            self.drift_counts["both accept"] = self.drift_counts.get("both accept", 0) + 1
        return out

    def phase_drift(self) -> None:
        """INVARIANTS.md I11: schema validity is necessary, not sufficient.

        "both reject": a syntactic shape the schema rules out and the parser
        rejects too. "parser only": a schema-valid call the server refuses (a
        cross-field rule, live state, or a nested grammar the schema keeps
        shallow). "lenient": the server accepts what the schema rules out.
        "both accept": the call is valid and works. Each table entry fails the
        run if the gap it documents opens or closes without the docs changing."""
        env = self.create("physics_arena_3d", seed=41, label="drift")
        if env is None:
            return
        env_id, dim = env["id"], env["dim"]
        action = [0.0] * dim
        entities = (self.ok("world_query", {"env_id": env_id}, "drift") or {"entities": []})["entities"]
        e1, e2 = entities[0]["id"], entities[1]["id"]
        step = lambda **extra: {"env_id": env_id, "action": action, **extra}  # noqa: E731
        until = lambda *conditions: {"until": {"any_of": list(conditions)}}  # noqa: E731
        segment = {"action": action, "ticks": 1}
        shapes = {
            "event": {"event": "collision"},
            "event+entity": {"event": "collision", "entity": e1},
            "distance": {"distance": {"a": e1, "b": e2, "lte": 1000}},
            "reward_sum": {"reward_sum": {"lte": 100000}},
            "tick": {"tick": 999999},
        }
        for label, condition in shapes.items():
            self.accepted("env_step", step(**until(condition)), f"until {label}")
        # Conditions that mix shapes, or leave one half-specified.
        keys = ["event", "distance", "reward_sum", "tick"]
        for index, first in enumerate(keys):
            for second in keys[index + 1:]:
                merged = {**shapes[first], **shapes[second]}
                self.drift("both reject", f"until item mixes {first} and {second}", "env_step", step(**until(merged)))
        self.drift("both reject", "until entity without event", "env_step", step(**until({"entity": e1})))
        self.drift("both reject", "until entity next to tick", "env_step", step(**until({"entity": e1, "tick": 3})))
        self.drift("both reject", "until empty condition", "env_step", step(**until({})))
        self.drift("both reject", "until distance extra key", "env_step",
                   step(**until({"distance": {"a": e1, "b": e2, "lte": 1, "x": 1}})))
        self.drift("both reject", "until reward_sum extra key", "env_step",
                   step(**until({"reward_sum": {"gte": 1, "x": 1}})))
        self.drift("both reject", "until event extra key", "env_step", step(**until({"event": "collision", "x": 1})))
        self.drift("both reject", "until distance without lte", "env_step",
                   step(**until({"distance": {"a": e1, "b": e2}})))
        self.drift("both reject", "until any_of empty", "env_step", step(**until()))
        self.drift("both reject", "until any_of over 64 conditions", "env_step", step(**until(*[shapes["tick"]] * 65)))
        self.drift("both reject", "until extra key", "env_step", step(until={"any_of": [shapes["tick"]], "x": 1}))
        self.drift("both reject", "until without any_of", "env_step", step(until={}))
        # Schedules.
        self.drift("both reject", "schedule segment extra key", "env_step",
                   {"env_id": env_id, "schedule": [{**segment, "x": 1}]})
        self.drift("both reject", "schedule segment ticks 0", "env_step",
                   {"env_id": env_id, "schedule": [{"action": action, "ticks": 0}]})
        self.drift("both reject", "schedule empty", "env_step", {"env_id": env_id, "schedule": []})
        # Handles are non-negative integers.
        for name, arguments in (
            ("world_hash", {"env_id": -1}), ("env_close", {"env_id": -1}), ("env_metrics", {"env_id": -1}),
            ("snapshot_list", {"env_id": -1}), ("snapshot_fork", {"snapshot_id": -1}),
            ("snapshot_delete", {"snapshot_id": -1}), ("snapshot_diff", {"snapshot_a": -1, "snapshot_b": 0}),
            ("world_query", {"env_id": env_id, "entity_id": -1}), ("env_reset", {"env_id": -1}),
            ("env_step", step(env_id=-1)), ("search_rollout", {"env_id": -1, "branches": [{"actions": [action]}]}),
            ("events_poll", {"env_id": -1}), ("trace_start", {"env_id": -1}), ("trace_export", {"env_id": -1}),
        ):
            self.drift("both reject", f"negative handle in {name}", name, arguments)
        # Batch entries: exactly one of action and schedule, and schedule excludes ticks.
        for label, entry in (
            ("schedule with ticks", {"env_id": env_id, "schedule": [segment], "ticks": 2}),
            ("action with schedule", {"env_id": env_id, "action": action, "schedule": [segment]}),
            ("neither action nor schedule", {"env_id": env_id}),
            ("negative env_id", {"env_id": -1, "action": action}),
        ):
            self.drift("both reject", f"batch entry {label}", "env_step_batch", {"batch": [entry]})
        self.accepted("env_step_batch", {"batch": [{"env_id": env_id, "schedule": [segment]}]}, "schedule entry")
        # world_query filters: a wrong type is refused, never ignored (a client that
        # asked for one role must not get every entity back).
        for bad in (5, ["agent"], {"role": "agent"}, True, 1.5, -1):
            self.drift("both reject", f"world_query component {json.dumps(bad)}", "world_query",
                       {"env_id": env_id, "component": bad})
        for bad in ("x", [1], {"r": 1}, True, -1):
            self.drift("both reject", f"world_query radius {json.dumps(bad)} without center", "world_query",
                       {"env_id": env_id, "radius": bad})
            self.drift("both reject", f"world_query radius {json.dumps(bad)} with center", "world_query",
                       {"env_id": env_id, "center": [0, 0, 0], "radius": bad})
        self.drift("both reject", "world_query center without radius", "world_query",
                   {"env_id": env_id, "center": [0, 0, 0]})
        self.drift("both reject", "world_query component outside the roles", "world_query",
                   {"env_id": env_id, "component": "bogus"})
        # The P3-M2 query parameters and tools refuse every shape their schemas rule
        # out, including `null` (strict: unlike the older world_query filters, a
        # null here is never read as absent) and, for world_overlap, a `limit` that
        # world_query would clamp.
        point = [0.0, 1.0, 0.0]
        for label, extra in (
            ("fields empty", {"fields": []}),
            ("fields repeating a name", {"fields": ["id", "id"]}),
            ("fields with an unknown name", {"fields": ["bogus"]}),
            ("fields as a string", {"fields": "id"}),
            ("fields null", {"fields": None}),
            ("semantic outside the labels", {"semantic": "bogus"}),
            ("semantic null", {"semantic": None}),
            ("sort_by_distance_from 0", {"sort_by_distance_from": 0}),
            ("sort_by_distance_from with two numbers", {"sort_by_distance_from": [1, 2]}),
            ("sort_by_distance_from null", {"sort_by_distance_from": None}),
            ("float_format f16", {"float_format": "f16"}),
            ("float_format null", {"float_format": None}),
        ):
            self.drift("both reject", f"world_query {label}", "world_query", {"env_id": env_id, **extra})
        for label, extra in (
            ("format xml", {"format": "xml"}), ("format null", {"format": None}),
            ("frame sky", {"frame": "sky"}), ("agent_index -1", {"agent_index": -1}),
            ("k 17", {"k": 17}), ("k -1", {"k": -1}), ("k null", {"k": None}), ("an unknown key", {"bogus": 1}),
        ):
            self.drift("both reject", f"world_describe {label}", "world_describe", {"env_id": env_id, **extra})
        ray = {"env_id": env_id, "origin": point, "direction": [1, 0, 0]}
        for label, arguments in (
            ("without origin", {"env_id": env_id, "direction": [1, 0, 0]}),
            ("without direction", {"env_id": env_id, "origin": point}),
            ("origin of two numbers", {**ray, "origin": [0, 1]}),
            ("max_distance 0", {**ray, "max_distance": 0}),
            ("max_distance 10001", {**ray, "max_distance": 10001}),
            ("max_distance null", {**ray, "max_distance": None}),
            ("exclude 0", {**ray, "exclude": 0}),
            ("exclude null", {**ray, "exclude": None}),
        ):
            self.drift("both reject", f"world_raycast {label}", "world_raycast", arguments)
        sphere = {"env_id": env_id, "center": point, "radius": 1.0}
        for label, arguments in (
            ("without center", {"env_id": env_id, "radius": 1.0}),
            ("without radius", {"env_id": env_id, "center": point}),
            ("radius 0", {**sphere, "radius": 0}),
            ("radius 10001", {**sphere, "radius": 10001}),
            ("half_height -1", {**sphere, "half_height": -1}),
            ("limit 0 is refused, not clamped", {**sphere, "limit": 0}),
            ("limit 4097 is refused, not clamped", {**sphere, "limit": 4097}),
        ):
            self.drift("both reject", f"world_overlap {label}", "world_overlap", arguments)
        for label, arguments in (
            ("without from", {"env_id": env_id}),
            ("from entity 0", {"env_id": env_id, "from": 0}),
            ("from of two numbers", {"env_id": env_id, "from": [1, 2]}),
            ("component outside the roles", {"env_id": env_id, "from": point, "component": "bogus"}),
            ("k 0", {"env_id": env_id, "from": point, "k": 0}),
            ("k 65", {"env_id": env_id, "from": point, "k": 65}),
        ):
            self.drift("both reject", f"world_nearest {label}", "world_nearest", arguments)
        for label, arguments in (
            ("without from", {"env_id": env_id, "to": point}),
            ("without to", {"env_id": env_id, "from": point}),
            ("to of two numbers", {"env_id": env_id, "from": point, "to": [1, 1]}),
        ):
            self.drift("both reject", f"world_line_of_sight {label}", "world_line_of_sight", arguments)
        # The P3-M3 tools are strict like the P3-M2 ones: every bound the
        # schema states is enforced, and null is never read as absent.
        for label, extra in (
            ("max 0", {"max": 0}), ("max 4097", {"max": 4097}), ("max null", {"max": None}),
            ("after_seq -1", {"after_seq": -1}), ("after_seq null", {"after_seq": None}),
            ("after_seq fraction", {"after_seq": 1.5}),
        ):
            self.drift("both reject", f"events_poll {label}", "events_poll", {"env_id": env_id, **extra})
        for label, extra in (
            ("checkpoint_every -1", {"checkpoint_every": -1}),
            ("checkpoint_every 1000001", {"checkpoint_every": 1000001}),
            ("checkpoint_every null", {"checkpoint_every": None}),
            ("checkpoint_every fraction", {"checkpoint_every": 1.5}),
        ):
            self.drift("both reject", f"trace_start {label}", "trace_start", {"env_id": env_id, **extra})
        for label, arguments in (
            ("trace missing", {}), ("trace a number", {"trace": 5}), ("trace null", {"trace": None}),
        ):
            self.drift("both reject", f"trace_verify {label}", "trace_verify", arguments)
        for label, arguments in (
            ("scene missing", {}), ("scene a number", {"scene": 5}), ("scene null", {"scene": None}),
        ):
            self.drift("both reject", f"scene_validate {label}", "scene_validate", arguments)
        # The rules only the parser enforces: schema-valid, still refused.
        self.drift("parser only", "world_describe agent_index past the agents", "world_describe",
                   {"env_id": env_id, "agent_index": 1})
        self.drift("parser only", "world_raycast with a zero direction", "world_raycast", {**ray, "direction": [0, 0, 0]})
        self.drift("parser only", "world_raycast origin number beyond f32", "world_raycast", {**ray, "origin": [1e39, 0, 0]})
        self.drift("parser only", "world_overlap center number beyond f32", "world_overlap", {**sphere, "center": [1e39, 0, 0]})
        # A point is bounded to 100,000 m and a line of sight to 10,000 m: past
        # those f32 cannot resolve the geometry (INVARIANTS I8), and the schemas
        # leave the bounds out to stay inside the tools/list budget (I11).
        self.drift("parser only", "world_raycast origin coordinate beyond 100000 m", "world_raycast",
                   {**ray, "origin": [100001, 0, 0]})
        self.drift("parser only", "world_overlap center coordinate beyond 100000 m", "world_overlap",
                   {**sphere, "center": [0, -100001, 0]})
        self.drift("parser only", "world_nearest from a point beyond 100000 m", "world_nearest",
                   {"env_id": env_id, "from": [0, 0, 2e19]})
        self.drift("parser only", "world_line_of_sight to a point beyond 100000 m", "world_line_of_sight",
                   {"env_id": env_id, "from": point, "to": [5e8, 0.9, 0]})
        self.drift("parser only", "world_line_of_sight segment longer than 10000 m", "world_line_of_sight",
                   {"env_id": env_id, "from": [-6000, 1, 0], "to": [6000, 1, 0]})
        self.drift("parser only", "world_query sort_by_distance_from a point beyond 100000 m", "world_query",
                   {"env_id": env_id, "sort_by_distance_from": [3e38, 3e38, 3e38]})
        self.drift("parser only", "world_nearest from an unknown entity", "world_nearest",
                   {"env_id": env_id, "from": 987654})
        self.drift("parser only", "world_line_of_sight to an unknown entity", "world_line_of_sight",
                   {"env_id": env_id, "from": point, "to": 987654})
        self.drift("parser only", "world_query sort_by_distance_from an unknown entity", "world_query",
                   {"env_id": env_id, "sort_by_distance_from": 987654})
        self.drift("parser only", "events_poll on an unknown env", "events_poll", {"env_id": 987654})
        self.drift("parser only", "trace_export without trace/start", "trace_export", {"env_id": env_id})
        self.drift("parser only", "env_create with neither env_type nor scene", "env_create", {})
        self.drift("parser only", "env_create with env_type and scene", "env_create",
                   {"env_type": "physics_arena_3d", "scene": ARENA_SCENE})
        self.drift("parser only", "env_create with scene and config", "env_create",
                   {"scene": ARENA_SCENE, "config": {}})
        self.drift("parser only", "env_create with a scene missing fields", "env_create",
                   {"scene": {}})
        self.drift("parser only", "env_create with a bad scene format", "env_create",
                   {"scene": {**ARENA_SCENE, "format": "nope"}})
        self.drift("parser only", "env_step with neither action nor schedule", "env_step", {"env_id": env_id})
        self.drift("parser only", "env_step action with schedule", "env_step", step(schedule=[segment]))
        self.drift("parser only", "env_step schedule with ticks", "env_step",
                   {"env_id": env_id, "schedule": [segment], "ticks": 2})
        self.drift("parser only", "env_step action of the wrong length", "env_step",
                   {"env_id": env_id, "action": action + [0.0]})
        self.drift("parser only", "env_step on an unknown env", "env_step", {"env_id": 987654, "action": action})
        self.drift("parser only", "env_step action number beyond f32", "env_step",
                   {"env_id": env_id, "action": [1e39] + action[1:]})
        self.drift("parser only", "rollout keep index past the branches", "search_rollout",
                   {"env_id": env_id, "branches": [{"actions": [action]}], "keep": [5]})
        self.drift("parser only", "rollout without a root", "search_rollout", {"branches": [{"actions": [action]}]})
        self.drift("parser only", "rollout with both roots", "search_rollout",
                   {"env_id": env_id, "snapshot_id": 1, "branches": [{"actions": [action]}]})
        self.drift("parser only", "rollout branch until is shallow", "search_rollout",
                   {"env_id": env_id, "branches": [{"actions": [action], "until": {"any_of": [{"bogus": 1}]}}]})
        self.drift("parser only", "batch entry until is shallow", "env_step_batch",
                   {"batch": [{"env_id": env_id, "action": action, "until": {"bogus": 1}}]})
        self.drift("parser only", "batch entry schedule is shallow", "env_step_batch",
                   {"batch": [{"env_id": env_id, "schedule": [{"bogus": 1}]}]})
        self.drift("parser only", "arena config with a forage key", "env_create",
                   {"env_type": "physics_arena_3d", "config": {"num_agents": 8}})
        self.drift("parser only", "forage config with an arena key", "env_create",
                   {"env_type": "multi_agent_forage", "config": {"wall_height": 1.0}})
        self.drift("parser only", "arena_half_extent not above wall_thickness", "env_create",
                   {"env_type": "physics_arena_3d", "config": {"arena_half_extent": 4, "wall_thickness": 9}})
        self.drift("parser only", "forage arena_half_extent below its own minimum of 5", "env_create",
                   {"env_type": "multi_agent_forage", "config": {"arena_half_extent": 4.999}})
        self.drift("parser only", "batch with a repeated env_id", "env_step_batch",
                   {"batch": [{"env_id": env_id, "action": action}, {"env_id": env_id, "action": action}]})
        # Where the parser is more lenient than the schema.
        self.drift("lenient", "world_query limit 0 is clamped", "world_query", {"env_id": env_id, "limit": 0})
        self.drift("lenient", "world_query limit 99999 is clamped", "world_query", {"env_id": env_id, "limit": 99999})
        self.drift("lenient", "null optional argument means absent", "env_create",
                   {"env_type": "physics_arena_3d", "seed": None})
        self.drift("lenient", "env_metrics env_id null means every env", "env_metrics", {"env_id": None})
        self.drift("lenient", "snapshot_list env_id null means every env", "snapshot_list", {"env_id": None})
        self.drift("lenient", "world_query radius null means absent", "world_query", {"env_id": env_id, "radius": None})
        # The ECS component names are accepted next to the six roles of the schema enum.
        for alias in ("arena::Agent", "arena::Goal", "arena::Obstacle", "forage::Agent",
                      "forage::Resource", "forage::DropSite", "forage::TeamScore"):
            self.drift("lenient", f"world_query component alias {alias}", "world_query",
                       {"env_id": env_id, "component": alias})
        queried = self.call("world_query", {"env_id": env_id, "component": "arena::Agent"}).get("result", {})
        found = queried.get("structuredContent", {})
        self.report.check(
            found.get("count", 0) >= 1 and {e["role"] for e in found["entities"]} == {"agent"},
            "lenient: the alias arena::Agent filters like agent", json.dumps(queried)[:200],
        )
        if "sensor_capture" in self.tools:
            for key, over, under in (("width", 1000, 0), ("height", 1000, 0)):
                for given, clamped in ((over, 256), (under, 1)):
                    arguments = {"env_id": env_id, "width": 2, "height": 2, key: given}
                    self.drift("lenient", f"sensor_capture {key} {given} is clamped", "sensor_capture", arguments)
                    frame = self.call("sensor_capture", arguments).get("result", {}).get("structuredContent", {})
                    self.report.check(frame.get(key) == clamped, f"lenient: sensor_capture {key} {given} gives {clamped}", str(frame.get(key)))
        # The new tools and parameters: schema-valid and working.
        self.accepted("world_describe", {"env_id": env_id, "format": "text", "frame": "world", "agent_index": 0, "k": 0}, "k 0")
        self.accepted("world_raycast", {**ray, "max_distance": 10000, "exclude": e1}, "all options")
        self.accepted("world_overlap", {**sphere, "half_height": 0, "exclude": e1, "limit": 4096}, "all options")
        self.accepted("world_nearest", {"env_id": env_id, "from": e1, "component": "wall", "k": 64}, "all options")
        self.accepted("world_line_of_sight", {"env_id": env_id, "from": e1, "to": e2}, "entities")
        self.accepted("world_query", {"env_id": env_id, "semantic": "structure", "fields": ["id", "distance"],
                                      "sort_by_distance_from": e1, "float_format": "f32"}, "every new parameter")
        # P3-M3: poll, start, record, export, verify (the drift env was reset
        # by the probes above, so first put it at an episode start).
        self.ok("env_reset", {"env_id": env_id, "seed": 41}, "trace setup")
        self.accepted("events_poll", {"env_id": env_id, "after_seq": 0, "max": 10}, "all options")
        self.accepted("trace_start", {"env_id": env_id, "checkpoint_every": 10}, "start")
        self.accepted("env_step", step(ticks=3), "traced step")
        exported = self.accepted("trace_export", {"env_id": env_id}, "export")
        if exported:
            verified = self.accepted("trace_verify", {"trace": exported["trace"]}, "verify")
            self.report.check(
                bool(verified) and verified.get("ok") is True and verified.get("ticks") == 3,
                "both accept: trace_verify replays the exported trace", json.dumps(verified)[:200],
            )
        garbage = self.accepted("trace_verify", {"trace": "x"}, "garbage trace")
        self.report.check(
            bool(garbage) and garbage.get("ok") is False,
            "both accept: a garbage trace verifies false, not an error", json.dumps(garbage)[:200],
        )
        # SceneSpec tools (P4-M2 stage 3): validate/schema answer as data,
        # and a scene-created env is stepped then closed.
        scene_checked = self.accepted("scene_validate", {"scene": ARENA_SCENE}, "arena scene")
        self.report.check(
            bool(scene_checked) and scene_checked.get("valid") is True,
            "both accept: scene_validate accepts the arena scene", json.dumps(scene_checked)[:200],
        )
        self.accepted("scene_schema", {}, "schema")
        scene_created = self.accepted("env_create", {"scene": ARENA_SCENE, "seed": 5}, "scene env")
        if scene_created:
            self.ok("env_close", {"env_id": scene_created["env_id"]}, "scene env close")
        # An empty batch is a no-op: the schema has no minItems, so both accept.
        out = self.accepted("env_step_batch", {"batch": []}, "empty batch")
        if out is not None:
            self.report.check(out["results"] == [], "both accept: an empty batch steps nothing", json.dumps(out)[:200])
        # A JSON Schema integer may be written 2.0.
        out = self.accepted("env_step", {"env_id": float(env_id), "action": action, "ticks": 2.0}, "float integers")
        if out:
            self.report.check(out["ticks_executed"] == 2, "both accept: ticks 2.0 runs 2 ticks", str(out["ticks_executed"]))
        self.accepted("env_step", step(**until({"event": "collision", "entity": float(e1)}, {"tick": 999999.0})), "float until")
        self.accepted("env_step_batch", {"batch": [{"env_id": float(env_id), "action": action, "ticks": 2.0}]}, "float batch")
        # Runtime world edits (P4-M3 PR-c): strict like the P3-M2/P3-M3
        # tools, so null is never absent and every schema bound is a
        # parser bound. A spawned body can be set, impulsed and despawned.
        spawned = self.accepted("world_spawn", {
            "env_id": env_id, "shape": "ball", "size": [0.3], "kind": "dynamic",
            "at": [0.0, 3.0, 0.0], "linvel": [0.0, 0.0, 0.0], "sensor": False, "semantic": 1,
        }, "all options")
        if spawned:
            new_entity = spawned["entity"]
            self.accepted("world_set", {"env_id": env_id, "entity": new_entity,
                                        "translation": [0.5, 3.0, 0.0], "linvel": [0.0, 0.0, 0.0],
                                        "enabled": True}, "set spawned")
            self.accepted("world_apply_impulse", {"env_id": env_id, "entity": new_entity,
                                                  "impulse": [0.0, 1.0, 0.0],
                                                  "angular_impulse": [0.0, 0.0, 0.0]}, "impulse spawned")
            self.accepted("world_despawn", {"env_id": env_id, "entity": new_entity}, "despawn spawned")
        for label, name, arguments in (
            ("spawn without shape", "world_spawn", {"env_id": env_id, "size": [1.0]}),
            ("spawn shape bogus", "world_spawn", {"env_id": env_id, "shape": "bogus", "size": [1.0]}),
            ("spawn size empty", "world_spawn", {"env_id": env_id, "shape": "ball", "size": []}),
            ("spawn size four items", "world_spawn", {"env_id": env_id, "shape": "cuboid", "size": [1, 1, 1, 1]}),
            ("spawn size zero", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [0]}),
            ("spawn size above maximum", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1000001]}),
            ("spawn size beyond f32", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1e39]}),
            ("spawn kind bogus", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0], "kind": "bogus"}),
            ("spawn semantic above maximum", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0], "semantic": 65536}),
            ("spawn at null", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0], "at": None}),
            ("spawn unknown key", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0], "x": 1}),
            ("spawn negative env_id", "world_spawn", {"env_id": -1, "shape": "ball", "size": [1.0]}),
            ("despawn entity 0", "world_despawn", {"env_id": env_id, "entity": 0}),
            ("despawn entity null", "world_despawn", {"env_id": env_id, "entity": None}),
            ("set entity 0", "world_set", {"env_id": env_id, "entity": 0, "linvel": [0, 0, 0]}),
            ("set translation of two numbers", "world_set", {"env_id": env_id, "entity": e1, "translation": [0, 1]}),
            ("set rotation of three numbers", "world_set", {"env_id": env_id, "entity": e1, "rotation": [0, 0, 1]}),
            ("set enabled a string", "world_set", {"env_id": env_id, "entity": e1, "enabled": "yes"}),
            ("impulse without impulse", "world_apply_impulse", {"env_id": env_id, "entity": e1}),
            ("impulse null", "world_apply_impulse", {"env_id": env_id, "entity": e1, "impulse": None}),
            ("impulse of two numbers", "world_apply_impulse", {"env_id": env_id, "entity": e1, "impulse": [1, 2]}),
        ):
            self.drift("both reject", label, name, arguments)
        for label, name, arguments in (
            ("spawn size wrong count for shape", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0, 2.0]}),
            ("spawn at beyond f32", "world_spawn", {"env_id": env_id, "shape": "ball", "size": [1.0], "at": [1e39, 0, 0]}),
            ("despawn unknown entity", "world_despawn", {"env_id": env_id, "entity": 987654}),
            ("set with no fields", "world_set", {"env_id": env_id, "entity": e1}),
            ("set unknown entity", "world_set", {"env_id": env_id, "entity": 987654, "linvel": [0, 0, 0]}),
            ("set translation beyond f32", "world_set", {"env_id": env_id, "entity": e1, "translation": [1e39, 0, 0]}),
            ("set zero rotation", "world_set", {"env_id": env_id, "entity": e1, "rotation": [0, 0, 0, 0]}),
            ("impulse unknown entity", "world_apply_impulse", {"env_id": env_id, "entity": 987654, "impulse": [1, 0, 0]}),
        ):
            self.drift("parser only", label, name, arguments)
        # Created above by the "lenient" and "parser only" probes that the server accepted.
        for created in self.call("env_list", {}).get("result", {}).get("structuredContent", {}).get("envs", []):
            if created["env_id"] != env_id:
                self.ok("env_close", {"env_id": created["env_id"]}, "drift leftover")
        self.close(env)

    # -- syntactic sweep --

    def sweep_context(self) -> dict | None:
        """Two live arena envs, two snapshots of the first and two entity ids."""
        a = self.create("physics_arena_3d", seed=61, label="sweep")
        b = self.create("physics_arena_3d", seed=62, label="sweep")
        if a is None or b is None:
            return None
        queried = self.ok("world_query", {"env_id": a["id"]}, "sweep") or {"entities": []}
        ids = [e["id"] for e in queried["entities"] if e.get("position")][:2]
        snapshots = []
        for _ in range(2):
            made = self.ok("snapshot_create", {"env_id": a["id"]}, "sweep")
            if made is None:
                return None
            snapshots.append(made["snapshot_id"])
            self.ok("env_step", {"env_id": a["id"], "action": [0.1] * a["dim"]}, "sweep")
        if len(ids) < 2:
            return None
        return {"a": a, "b": b, "entities": ids, "snapshots": snapshots}

    def sweep_cleanup(self) -> None:
        for created in self.call("env_list", {}).get("result", {}).get("structuredContent", {}).get("envs", []):
            self.ok("env_close", {"env_id": created["env_id"]}, "sweep cleanup")
        self.session.envs.clear()

    def sweep_bases(self, name: str, ctx: dict) -> list[tuple[str, object]]:
        """Fully populated valid calls: every property of the tool at least once."""
        a, b = ctx["a"], ctx["b"]
        e1, e2 = ctx["entities"]
        s1, s2 = ctx["snapshots"]
        action, other = [0.1] * a["dim"], [0.1] * b["dim"]
        conditions = [
            {"event": "collision", "entity": e1},
            {"event": "episode_ended"},
            {"distance": {"a": e1, "b": e2, "lte": 1000}},
            {"distance": {"a": e1, "b": [0.0, 0.0, 0.0], "lte": 1000}},
            {"reward_sum": {"gte": -100000, "lte": 100000}},
            {"tick": 999999},
        ]
        until = {"any_of": conditions}
        branches = [
            {"schedule": [{"action": action, "ticks": 3}], "until": {"any_of": [{"tick": 999999}]}},
            {"actions": [action, action]},
        ]
        rollout = {"branches": branches, "gamma": 0.9, "return": ["reward_sum", "steps"], "keep": [0, 1]}

        def trace_export_args():
            self.ok("trace_start", {"env_id": a["id"]}, "sweep trace setup")
            return {"env_id": a["id"]}

        def traced_verify_args():
            self.ok("trace_start", {"env_id": a["id"], "checkpoint_every": 10}, "sweep trace setup")
            self.ok("env_step", {"env_id": a["id"], "action": action, "ticks": 2}, "sweep trace setup")
            out = self.ok("trace_export", {"env_id": a["id"]}, "sweep trace setup")
            return {"trace": out["trace"] if out else ""}
        victim_env = lambda: self.create("physics_arena_3d", seed=63, label="sweep victim")["id"]  # noqa: E731
        victim_snapshot = lambda: self.ok("snapshot_create", {"env_id": a["id"]}, "sweep victim")["snapshot_id"]  # noqa: E731
        creates = []
        for kind in self.tools["env_create"]["inputSchema"]["properties"]["env_type"]["enum"]:
            creates.append((kind, lambda kind=kind: {"env_type": kind, "seed": 3, "config": self.random_config(kind)}))
        creates.append(("scene", lambda: {"scene": ARENA_SCENE, "seed": 3}))
        table: dict[str, list[tuple[str, object]]] = {
            "engine_info": [("none", lambda: {})],
            "env_list": [("none", lambda: {})],
            "env_create": creates,
            "env_close": [("victim", lambda: {"env_id": victim_env()})],
            "env_reset": [("seeded", lambda: {"env_id": a["id"], "seed": 5, "float_format": "f32"})],
            "env_step": [
                ("action", lambda: {
                    "env_id": a["id"], "action": action, "ticks": 2, "until": until, "float_format": "f32",
                }),
                ("schedule", lambda: {"env_id": a["id"], "schedule": [{"action": action, "ticks": 2}], "until": until}),
            ],
            "env_step_batch": [("two envs", lambda: {"batch": [
                {"env_id": a["id"], "action": action, "ticks": 2, "until": {"any_of": [{"tick": 999999}]}},
                {"env_id": b["id"], "schedule": [{"action": other, "ticks": 2}]},
            ], "float_format": "f32"})],
            "search_rollout": [
                ("env root", lambda: {"env_id": a["id"], **rollout}),
                ("snapshot root", lambda: {"snapshot_id": s1, **rollout}),
            ],
            "world_query": [
                ("all filters", lambda: {
                    "env_id": a["id"], "entity_id": e1, "component": "agent",
                    "center": [0.0, 0.0, 0.0], "radius": 50.0, "limit": 10,
                }),
                ("radius without center", lambda: {"env_id": a["id"], "radius": 50.0}),
                ("projection", lambda: {
                    "env_id": a["id"], "semantic": "structure", "sort_by_distance_from": e1,
                    "fields": ["id", "role", "position", "distance"], "float_format": "f32", "limit": 5,
                }),
                ("sorted from a point", lambda: {
                    "env_id": a["id"], "sort_by_distance_from": [0.0, 0.0, 0.0], "fields": ["id", "body"],
                }),
            ],
            "world_describe": [
                ("all options", lambda: {"env_id": a["id"], "format": "text", "frame": "agent", "agent_index": 0, "k": 3}),
            ],
            "world_raycast": [
                ("all options", lambda: {
                    "env_id": a["id"], "origin": [0.0, 1.0, 0.0], "direction": [1.0, 0.0, 0.0],
                    "max_distance": 20.0, "exclude": e1,
                }),
            ],
            "world_overlap": [
                ("sphere", lambda: {"env_id": a["id"], "center": [0.0, 1.0, 0.0], "radius": 2.0, "exclude": e1, "limit": 10}),
                ("capsule", lambda: {
                    "env_id": a["id"], "center": [0.0, 1.0, 0.0], "radius": 1.0, "half_height": 0.5,
                    "exclude": e1, "limit": 10,
                }),
            ],
            "world_nearest": [
                ("entity", lambda: {"env_id": a["id"], "from": e1, "component": "obstacle", "k": 3}),
                ("point", lambda: {"env_id": a["id"], "from": [0.0, 1.0, 0.0], "component": "wall", "k": 2}),
            ],
            "world_line_of_sight": [
                ("entities", lambda: {"env_id": a["id"], "from": e1, "to": e2}),
                ("points", lambda: {"env_id": a["id"], "from": [0.0, 2.0, 0.0], "to": [1.0, 2.0, 0.0]}),
            ],
            "world_spawn": [("all options", lambda: {
                "env_id": a["id"], "shape": "cuboid", "size": [0.5, 0.5, 0.5], "kind": "dynamic",
                "at": [0.0, 3.0, 0.0], "linvel": [0.0, 0.0, 0.0], "sensor": False, "semantic": 1,
            })],
            # Only obstacles can be despawned (e1 is the floor): each evaluation
            # spawns a fresh obstacle, since a successful despawn consumes it.
            "world_despawn": [("entity", lambda: {"env_id": a["id"], "entity": (self.ok(
                "world_spawn", {"env_id": a["id"], "shape": "ball", "size": [0.3]}, "sweep despawn base",
            ) or {"entity": e1})["entity"]})],
            "world_set": [("all options", lambda: {
                "env_id": a["id"], "entity": e1, "translation": [0.0, 1.0, 0.0],
                "rotation": [0.0, 0.0, 0.0, 1.0], "linvel": [0.0, 0.0, 0.0],
                "angvel": [0.0, 0.0, 0.0], "enabled": True,
            })],
            "world_apply_impulse": [("all options", lambda: {
                "env_id": a["id"], "entity": e1, "impulse": [0.0, 1.0, 0.0],
                "angular_impulse": [0.0, 0.0, 0.0],
            })],
            "world_hash": [("env", lambda: {"env_id": a["id"]})],
            "snapshot_create": [("env", lambda: {"env_id": a["id"]})],
            "snapshot_restore": [("own env", lambda: {"snapshot_id": s2, "env_id": a["id"]})],
            "snapshot_fork": [("snapshot", lambda: {"snapshot_id": s1})],
            "snapshot_list": [("one env", lambda: {"env_id": a["id"]})],
            "snapshot_delete": [("victim", lambda: {"snapshot_id": victim_snapshot()})],
            "snapshot_diff": [("pair", lambda: {"snapshot_a": s1, "snapshot_b": s2})],
            "sensor_capture": [("all options", lambda: {
                "env_id": a["id"], "agent_index": 0, "width": 4, "height": 4,
                "fov_degrees": 70.0, "max_distance": 20.0, "pitch": 0.2,
            })],
            "env_metrics": [("one env", lambda: {"env_id": a["id"]})],
            "events_poll": [("all options", lambda: {"env_id": a["id"], "after_seq": 0, "max": 10})],
            "trace_start": [("all options", lambda: {"env_id": a["id"], "checkpoint_every": 10})],
            "trace_export": [("started", trace_export_args)],
            "trace_verify": [("exported", traced_verify_args)],
            "scene_validate": [("arena scene", lambda: {"scene": ARENA_SCENE})],
            "scene_schema": [("none", lambda: {})],
        }
        return table.get(name, [])

    def phase_sweep(self) -> None:
        """INVARIANTS.md I11, property by property: take a fully populated valid
        call and break it at one place (every wrong type, bound, enum, key and item
        count the schema rules out), at every node, for every tool. The server must
        refuse each schema-invalid call, except those named in SWEEP_LENIENT; the
        set it accepts must equal that table, so a gap that opens or closes fails."""
        report = self.report
        observed: set[tuple[str, str, str]] = set()
        tried = refused = accepted = benign = 0
        covered_tools = 0
        for name, tool in self.tools.items():
            ctx = self.sweep_context()
            if ctx is None:
                report.check(False, f"sweep context for {name}", "could not set up live handles")
                continue
            schema = tool["inputSchema"]
            bases = self.sweep_bases(name, ctx)
            report.check(bool(bases), f"sweep has a valid call for {name}")
            covered_tools += 1 if bases else 0
            for label, factory in bases:
                sample = factory()
                if self.ok(name, sample, f"sweep base {label}") is None:
                    continue
                for path, kind, bad in sweep_variants(sample, schema, schema):
                    instance = factory() if name in CONSUMING else sample
                    arguments = replace_at(instance, path, bad)
                    if self.valid_input(name, arguments):
                        benign += 1
                        continue
                    tried += 1
                    result = self.call(name, arguments).get("result")
                    if not result:
                        report.check(False, f"sweep {name} {path_name(path)} ({kind})", "JSON-RPC error instead of an isError result")
                    elif result.get("isError") is True:
                        refused += 1
                    else:
                        accepted += 1
                        observed.add((name, path_name(path), kind))
            self.sweep_cleanup()
        report.check(covered_tools == len(self.tools), "sweep covers every tool", f"{covered_tools}/{len(self.tools)}")
        expected = {entry for entry in SWEEP_LENIENT if entry[0] in self.tools}
        for tool, path, kind in sorted(observed - expected):
            report.check(False, f"sweep: {tool} accepts {path} ({kind}) although its schema rules it out", "tighten the parser or list it in SWEEP_LENIENT and I11")
        for tool, path, kind in sorted(expected - observed):
            report.check(False, f"sweep: {tool} no longer accepts {path} ({kind})", "drop it from SWEEP_LENIENT and I11")
        report.check(tried >= 200, "sweep tries at least 200 schema-invalid calls", f"{tried}")
        self.sweep = {"tried": tried, "refused": refused, "accepted": accepted, "lenient": len(observed), "benign": benign}


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        sys.stderr.write("usage: check_mcp_conformance.py <engine-server binary>\n")
        return 2
    started = time.monotonic()
    report = Report()
    server = Server(argv[1])
    try:
        run = Conformance(server, report)
        run.load_tools()
        run.phase_schemas()
        run.phase_negotiation()
        run.phase_stateless()
        run.phase_generated()
        run.phase_scripted()
        run.phase_invalid()
        run.phase_drift()
        run.phase_sweep()
        total = len(run.tools)
        report.check(run.covered >= set(run.tools), "scripted calls cover every tool", f"missing {sorted(set(run.tools) - run.covered)}")
        report.check(run.calls >= MIN_CALLS, f"at least {MIN_CALLS} scripted calls", f"{run.calls}")
        report.check(run.structured >= MIN_CALLS, "structuredContent validated on at least 200 calls", f"{run.structured}")
    except Exception as error:  # a crash is a failed check, not a pass
        report.check(False, "conformance run completed", f"{type(error).__name__}: {error}")
        server.close()
        print(f"{report.failures} check(s) failed")
        return 1
    server.close()
    summary = run.summary
    print(f"tools: {summary['tools']}  tools/list bytes: {summary['list_bytes']}  stateless tools/list bytes: {summary['stateless_bytes']} (limit {TOOLS_LIST_LIMIT})")
    print(f"schema-valid tools: input {summary['tools']}/{summary['tools']}, output {summary['tools']}/{summary['tools']} (Draft 2020-12)")
    print(f"described-property tools: {summary['with_params']}/{summary['with_params']}")
    print(f"scripted calls: {run.calls}  structuredContent validated: {run.structured}  generated calls: {run.generated_calls}")
    print(f"generator success: {len(run.generated_ok)}/{total} tools  invalid calls rejected: {run.mutations[0]}/{run.mutations[1]} mutations, {run.errors_seen} isError results")
    print(f"root oneOf/anyOf/allOf in inputSchemas: {summary['combinators']} of {total}")
    drift = "  ".join(f"{kind}: {count}" for kind, count in sorted(run.drift_counts.items()))
    print(f"schema/parser drift table ({drift})")
    sweep = run.sweep
    print(f"syntactic sweep: {sweep['tried']} schema-invalid calls, {sweep['refused']} refused, {sweep['accepted']} accepted = {sweep['lenient']} SWEEP_LENIENT entries, {sweep['benign']} skipped as schema-valid")
    print(f"checks: {len(report.rows)}  failed: {report.failures}  elapsed: {time.monotonic() - started:.1f}s")
    return 0 if report.failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
