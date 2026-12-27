// SPDX-License-Identifier: Apache-2.0
//! Measuring a submission: for each configured suite, serve the pinned base
//! bare (baseline, cached) and with the craft mounted (candidate), run the
//! verifier against each, inside a sandbox with no network, and turn the two
//! reports into a signed `soma.receipt/0.2` with `attestation.level = "hub"`.
//!
//! The server and the verifier run together in one sandboxed job
//! (`soma-hub sandbox-job`), so they reach each other on loopback and nothing
//! else. On Linux the job gets its own network namespace (`unshare -rn`, then
//! loopback is brought up); on macOS it runs under `sandbox-exec` with a
//! profile that denies all network except localhost.

use crate::config::{Role, Suite};
use crate::store::{push_event, Hub};
use crate::{fill, hex_of, obj, read_json, s, set, split_words, str_at, write_json};
use soma_core::bundle::{content_hash, load};
use soma_core::host::{new_id, now, Dir};
use soma_core::value::Value;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

/// Exit codes of a sandbox job that mean "no decision" (infrastructure).
pub const EXIT_SERVER: i32 = 70;
pub const EXIT_TIMEOUT: i32 = 71;

#[derive(Clone, Debug)]
pub struct Sandbox {
    pub kind: String,
    pub network: bool,
    prefix: Vec<String>,
    lo_up: bool,
}

/// Probed on GitHub's macOS 26 runner: loopback works, the internet is
/// refused. (`deny network*` with blanket localhost exceptions let the internet
/// through there, so binding, inbound and outbound are filtered apart.) Unlike
/// a Linux network namespace this does not hide the host's own loopback services.
pub const MACOS_PROFILE: &str = r#"(version 1)
(allow default)
(deny network*)
(allow network-bind (local ip "localhost:*"))
(allow network-inbound (local ip "localhost:*"))
(allow network-outbound (remote ip "localhost:*"))"#;

fn works(argv: &[&str]) -> bool {
    Command::new(argv[0]).args(&argv[1..]).stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
}

/// Picks the sandbox the config asks for, or the best available for `auto`.
pub fn sandbox(kind: &str, allow_unsandboxed: bool) -> Result<Sandbox, String> {
    let unshare = || Sandbox { kind: "netns".into(), network: false, prefix: vec!["unshare".into(), "--user".into(), "--map-root-user".into(), "--net".into()], lo_up: true };
    let seatbelt = || Sandbox { kind: "sandbox-exec".into(), network: false, prefix: vec!["sandbox-exec".into(), "-p".into(), MACOS_PROFILE.into()], lo_up: false };
    let none = || Sandbox { kind: "none".into(), network: true, prefix: vec![], lo_up: false };
    match kind {
        "unshare" => Ok(unshare()),
        "sandbox-exec" => Ok(seatbelt()),
        "none" if allow_unsandboxed => Ok(none()),
        "none" => Err("sandbox = \"none\" needs allow_unsandboxed = true".into()),
        "auto" => {
            if cfg!(target_os = "linux") && works(&["unshare", "--user", "--map-root-user", "--net", "true"]) {
                Ok(unshare())
            } else if cfg!(target_os = "macos") && works(&["/usr/bin/sandbox-exec", "-p", MACOS_PROFILE, "true"]) {
                Ok(seatbelt())
            } else if allow_unsandboxed {
                Ok(none())
            } else {
                Err("no sandbox available (unshare -rn or sandbox-exec); set allow_unsandboxed = true to run without one".into())
            }
        }
        k => Err(format!("unknown sandbox {k:?}")),
    }
}

/// The program that runs sandbox jobs: this executable, or `SOMA_HUB_EXE`.
fn job_exe() -> Result<PathBuf, String> {
    match std::env::var_os("SOMA_HUB_EXE") {
        Some(p) => Ok(PathBuf::from(p)),
        None => std::env::current_exe().map_err(|e| e.to_string()),
    }
}

fn free_port() -> Result<u16, String> {
    let l = std::net::TcpListener::bind("127.0.0.1:0").map_err(|e| e.to_string())?;
    Ok(l.local_addr().map_err(|e| e.to_string())?.port())
}

fn strs(v: &[String]) -> Value {
    Value::Arr(v.iter().map(|x| s(x.clone())).collect())
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Last `max_chars` of a log file, reading only a bounded tail.
fn tail_file(path: &Path, max_chars: usize) -> String {
    let Ok(mut f) = std::fs::File::open(path) else { return String::new() };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let window = (max_chars.saturating_mul(4)).max(1024) as u64;
    let start = len.saturating_sub(window);
    if f.seek(SeekFrom::Start(start)).is_err() {
        return String::new();
    }
    let mut buf = Vec::new();
    if f.take(window).read_to_end(&mut buf).is_err() {
        return String::new();
    }
    let text = String::from_utf8_lossy(&buf);
    let chars: Vec<char> = text.chars().rev().take(max_chars).collect();
    chars.into_iter().rev().collect()
}

fn secs(v: Option<&Value>, default: u64, max: u64) -> u64 {
    match v.and_then(|x| x.num()) {
        Some(x) if x.is_finite() && x >= 0.0 => (x.min(max as f64)) as u64,
        _ => default,
    }
}

#[cfg(unix)]
fn kill_process_group(pid: u32) {
    if pid > 0 {
        // SAFETY: killpg takes a process group id; we only pass children spawned with process_group(0).
        unsafe {
            libc::killpg(pid as i32, libc::SIGKILL);
        }
    }
}

#[cfg(not(unix))]
fn kill_process_group(_pid: u32) {}

fn kill_tree(child: &mut Child) {
    kill_process_group(child.id());
    let _ = child.kill();
    let _ = child.wait();
}

/// Serves `base_path` with `crafts` mounted and runs `suite` against it, in
/// the sandbox. Returns the eval report.
fn measure(hub: &Hub, sb: &Sandbox, base_path: &Path, crafts: &[(String, PathBuf)], suite: &Suite) -> Result<Value, String> {
    let sv = &hub.cfg.serve;
    let port = free_port()?.to_string();
    let base_s = base_path.to_string_lossy().to_string();
    let mut serve = Vec::new();
    for w in split_words(&sv.command)? {
        if w == "{crafts}" {
            for (h, d) in crafts {
                let d = d.to_string_lossy();
                for a in split_words(&sv.craft_arg)? {
                    serve.push(fill(&a, &[("craft_hash", h), ("craft_dir", &d)]));
                }
            }
        } else {
            serve.push(fill(&w, &[("base_path", &base_s), ("port", &port)]));
        }
    }
    let work = hub.root().join("private/work").join(new_id());
    std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
    let _scratch = Scratch(work.clone());
    let out = work.join("report.json");
    let endpoint = format!("http://127.0.0.1:{port}/v1");
    let seed = suite.seed.to_string();
    let out_s = out.to_string_lossy().to_string();
    let verify: Vec<String> = split_words(&suite.command)?.iter().map(|w| fill(w, &[("endpoint", &endpoint), ("model", &sv.model), ("out", &out_s), ("seed", &seed), ("rotation", &suite.rotation)])).collect();
    let cwd = |c: &Option<PathBuf>| s(c.as_ref().map(|p| p.to_string_lossy().to_string()).unwrap_or_default());
    let job = obj(vec![
        ("serve", strs(&serve)),
        ("serve_cwd", cwd(&sv.cwd)),
        ("port", s(port.clone())),
        ("ready_path", s(sv.ready_path.clone())),
        ("startup_timeout_s", Value::Int(sv.startup_timeout_s as i64)),
        ("verify", strs(&verify)),
        ("verify_cwd", cwd(&suite.cwd)),
        ("timeout_s", Value::Int(suite.timeout_s as i64)),
        ("log", s(work.join("job.log").to_string_lossy().to_string())),
    ]);
    let job_path = work.join("job.json");
    write_json(&job_path, &job)?;
    let mut argv = sb.prefix.clone();
    argv.push(job_exe()?.to_string_lossy().into());
    argv.push("sandbox-job".into());
    if sb.lo_up {
        argv.push("--lo-up".into());
    }
    argv.push(job_path.to_string_lossy().into());
    let st = Command::new(&argv[0]).args(&argv[1..]).status().map_err(|e| format!("{}: {e}", argv[0]))?;
    let tail = tail_file(&work.join("job.log"), 1500);
    match st.code() {
        Some(0) => {}
        Some(EXIT_SERVER) => return Err(format!("suite {}: the model server did not come up\n{tail}", suite.id)),
        Some(EXIT_TIMEOUT) => return Err(format!("suite {}: verifier timed out\n{tail}", suite.id)),
        c => return Err(format!("suite {}: verifier failed ({c:?}); no decision\n{tail}", suite.id)),
    }
    let report = load(&Dir::new(&work), "report.json", "eval_report").map_err(|e| format!("suite {}: {e}", suite.id))?;
    for (k, v) in metrics(&report) {
        if !v.is_finite() {
            return Err(format!("suite {}: metric {k} is not finite; no decision", suite.id));
        }
    }
    Ok(report)
}

fn metrics(r: &Value) -> Vec<(String, f64)> {
    r.get("metrics").and_then(|m| m.obj()).unwrap_or(&[]).iter().filter_map(|(k, v)| v.num().map(|n| (k.clone(), n))).collect()
}

fn num_map(m: &[(String, f64)]) -> Value {
    Value::Obj(m.iter().map(|(k, v)| (k.clone(), Value::Float(*v))).collect())
}

/// The v0.1 gate rule, with reasons.
pub fn gate(primary: &str, base: &[(String, f64)], cand: &[(String, f64)], min_delta: f64, max_reg: f64) -> (bool, Vec<String>) {
    let eps = 1e-12;
    let find = |m: &[(String, f64)], k: &str| m.iter().find(|(n, _)| n == k).map(|(_, v)| *v);
    let mut reasons = Vec::new();
    if !min_delta.is_finite() {
        reasons.push("min_delta is not finite".into());
    }
    if !max_reg.is_finite() {
        reasons.push("max_regression is not finite".into());
    }
    match (find(base, primary), find(cand, primary)) {
        (Some(b), Some(c)) if b.is_finite() && c.is_finite() => {
            if c - b + eps < min_delta {
                reasons.push(format!("{primary}: {c:.4} vs baseline {b:.4}, needs +{min_delta}"));
            }
        }
        (Some(_), Some(_)) => reasons.push(format!("{primary}: non-finite metric in a report")),
        _ => reasons.push(format!("{primary}: missing from a report")),
    }
    for (k, b) in base.iter().filter(|(k, _)| k != primary) {
        if !b.is_finite() {
            reasons.push(format!("{k}: non-finite baseline metric"));
            continue;
        }
        match find(cand, k) {
            None => reasons.push(format!("{k}: missing from the candidate")),
            Some(c) if !c.is_finite() => reasons.push(format!("{k}: non-finite candidate metric")),
            Some(c) if b - c > max_reg + eps => reasons.push(format!("{k}: dropped {b:.4} -> {c:.4}, more than {max_reg}")),
            _ => {}
        }
    }
    (reasons.is_empty(), reasons)
}

/// Accepted gap between a claimed and a measured pass rate over `n` tasks.
pub fn tolerance(p: f64, n: f64, k: f64) -> f64 {
    if !p.is_finite() || !n.is_finite() || n <= 0.0 || !k.is_finite() || k < 0.0 {
        return 0.0;
    }
    let p = p.clamp(0.0, 1.0);
    let t = (k * (p * (1.0 - p) / n).sqrt()).max(1.0 / n);
    if t.is_finite() { t } else { 0.0 }
}

struct Claim {
    doc: Value,
    id: String,
    problem: Option<String>,
}

/// The author's own receipts for this craft (claims, not proof).
fn self_receipts(craft_dir: &Path, hash: &str, base_hash: &str, author: &str) -> Vec<Claim> {
    let mut out = Vec::new();
    if let Ok(rs) = std::fs::read_dir(craft_dir.join("receipts")) {
        let mut paths: Vec<PathBuf> = rs.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
        paths.sort();
        for p in paths {
            if p.file_name().is_some_and(|n| n.to_string_lossy().starts_with("hub-")) {
                continue;
            }
            let Ok(r) = read_json(&p) else { continue };
            let schema = str_at(&r, &["schema"]);
            if !matches!(schema, "soma.receipt/0.1" | "soma.receipt/0.2") || str_at(&r, &["subject", "hash"]) != hash {
                continue;
            }
            let id = content_hash(&r).unwrap_or_else(|_| p.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default());
            let mut problem = None;
            if schema == "soma.receipt/0.2" {
                if let Err(e) = soma_core::contract::validate(&r, false) {
                    problem = Some(format!("invalid receipt: {e}"));
                }
            }
            let claim_base = str_at(&r, &["base", "hash"]);
            if claim_base != base_hash && problem.is_none() {
                problem = Some(format!("claim was measured on base {claim_base}, not {base_hash}"));
            }
            if r.get("signature").is_some() {
                match crate::sign::verify(&r) {
                    Ok(k) if !author.is_empty() && k != author => {
                        problem = Some(format!("signed by {k}, not the craft's author {author}"));
                    }
                    Err(e) if problem.is_none() => problem = Some(format!("signature: {e}")),
                    _ => {}
                }
            }
            if problem.is_none() {
                if let Err(e) = content_hash(&r) {
                    problem = Some(format!("claim has non-finite or unhashable values: {e}"));
                }
            }
            out.push(Claim { doc: r, id, problem });
        }
    }
    out
}

/// Checks that the hosted base is the one its hash names: the base hash of
/// `source`, or of `path` when that is a folder. A single file with no `source`
/// cannot be checked; the receipt then says the base was only declared.
pub fn check_base(base: &crate::config::Base) -> Result<&'static str, String> {
    let dir = match &base.source {
        Some(s) => s.clone(),
        None if base.path.is_dir() => base.path.clone(),
        None => return Ok("declared"),
    };
    let dir = std::fs::canonicalize(&dir).map_err(|e| format!("base {}: {}: {e}", base.model_id, dir.display()))?;
    let (parent, name) = (dir.parent().ok_or("base folder has no parent")?, dir.file_name().ok_or("base folder has no name")?.to_string_lossy().to_string());
    let got = soma_core::bundle::base_hash(&Dir::new(parent), &name).map_err(|e| format!("base {}: {e}", base.model_id))?;
    if got != base.hash {
        return Err(format!("base {}: {} hashes to {got}, hub.toml says {}", base.model_id, dir.display(), base.hash));
    }
    Ok("tree-hash")
}

/// One suite's outcome.
#[derive(Debug)]
pub struct SuiteResult {
    pub suite: String,
    pub passed: bool,
    pub reasons: Vec<String>,
    pub receipt: String,
}

#[derive(Debug)]
pub struct Outcome {
    pub hash: String,
    pub verified: bool,
    pub sandbox: String,
    pub suites: Vec<SuiteResult>,
}

fn cache_path(hub: &Hub, base: &str, suite: &Suite, sb: &Sandbox) -> Result<PathBuf, String> {
    let path = |p: &Option<PathBuf>| p.as_ref().map(|x| x.to_string_lossy().into_owned()).unwrap_or_default();
    let role = match suite.role {
        Role::Public => "public",
        Role::Hidden => "hidden",
        Role::Regression => "regression",
    };
    let key = obj(vec![
        ("base", s(base)),
        (
            "suite",
            obj(vec![
                ("id", s(suite.id.clone())),
                ("role", s(role)),
                ("command", s(suite.command.clone())),
                ("cwd", s(path(&suite.cwd))),
                ("primary_metric", s(suite.primary_metric.clone())),
                ("min_delta", Value::Float(suite.min_delta)),
                ("max_regression", Value::Float(suite.max_regression)),
                ("seed", Value::Int(suite.seed)),
                ("rotation", s(suite.rotation.clone())),
                ("timeout_s", Value::Int(suite.timeout_s as i64)),
            ]),
        ),
        (
            "serve",
            obj(vec![
                ("command", s(hub.cfg.serve.command.clone())),
                ("craft_arg", s(hub.cfg.serve.craft_arg.clone())),
                ("cwd", s(path(&hub.cfg.serve.cwd))),
                ("ready_path", s(hub.cfg.serve.ready_path.clone())),
                ("startup_timeout_s", Value::Int(hub.cfg.serve.startup_timeout_s as i64)),
                ("model", s(hub.cfg.serve.model.clone())),
            ]),
        ),
        ("sandbox", obj(vec![("kind", s(sb.kind.clone())), ("network", Value::Bool(sb.network))])),
    ]);
    let digest = content_hash(&key)?;
    let safe_id: String = suite.id.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '_' }).collect();
    Ok(hub.root().join("private/baselines").join(format!("{}-{}-seed{}-{}.json", &hex_of(base)?[..16], safe_id, suite.seed, &hex_of(&digest)?[..16])))
}

fn annotate_report(r: &mut Value, sb: &Sandbox, base_hash: &str, crafts: Vec<Value>) {
    let mut target = r.get("target").cloned().unwrap_or(obj(vec![]));
    set(&mut target, "base_hash", s(base_hash));
    set(&mut target, "crafts", Value::Arr(crafts));
    set(r, "target", target);
    let mut env = r.get("environment").cloned().unwrap_or(obj(vec![]));
    // The verifier may confine the code it runs once more (the eval suite does). Keep
    // what it reported before recording the hub's own sandbox in its place.
    if let Some(inner) = env.get("sandbox").cloned() {
        let mut ext = r.get("ext").cloned().unwrap_or(obj(vec![]));
        let mut eh = ext.get("hub").cloned().unwrap_or(obj(vec![]));
        set(&mut eh, "verifier_sandbox", inner);
        set(&mut ext, "hub", eh);
        set(r, "ext", ext);
    }
    set(&mut env, "sandbox", obj(vec![("kind", s(sb.kind.clone())), ("network", Value::Bool(sb.network))]));
    set(r, "environment", env);
}

/// Runs every configured suite on a submission, signs a hub receipt for each,
/// and publishes the craft to `canary` if every gate passed and every claim
/// reproduced. An infrastructure failure returns `Err` and decides nothing.
pub fn verify(hub: &Hub, hash: &str) -> Result<Outcome, String> {
    let mut st = hub.state(hash)?;
    match str_at(&st, &["status"]) {
        "submitted" | "rejected" => {}
        other => return Err(format!("{hash} is {other}; only submitted crafts are measured")),
    }
    let base_hash = str_at(&st, &["base", "hash"]).to_string();
    let base = hub.cfg.base(&base_hash).ok_or("base no longer hosted")?.clone();
    let base_check = check_base(&base)?;
    let sb = sandbox(&hub.cfg.sandbox, hub.cfg.allow_unsandboxed)?;
    let pdir = hub.private_dir(hash)?;
    let craft_dir = std::fs::canonicalize(pdir.join("craft")).map_err(|e| e.to_string())?;
    // Re-check the stored copy before measuring it.
    soma_core::bundle::verify_craft(&Dir::new(&craft_dir), ".", hash, &base_hash)?;
    let claims = self_receipts(&craft_dir, hash, &base_hash, str_at(&st, &["author_key"]));
    let base_path = std::fs::canonicalize(&base.path).unwrap_or(base.path.clone());
    let reports_dir = hub.root().join("private/reports").join(hex_of(hash)?);
    let pub_reports = pdir.join("public-reports");
    let _ = std::fs::remove_dir_all(&reports_dir);
    let _ = std::fs::remove_dir_all(&pub_reports);
    if let Ok(rs) = std::fs::read_dir(craft_dir.join("receipts")) {
        for e in rs.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with("hub-") && n.ends_with(".json") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    let mut results = Vec::new();
    let mut receipt_names = Vec::new();
    for suite in &hub.cfg.suites {
        let cache = cache_path(hub, &base_hash, suite, &sb)?;
        let mut baseline = read_json(&cache).ok();
        let mut baseline_fresh = baseline.is_none();
        if baseline.is_none() {
            baseline = Some(measure(hub, &sb, &base_path, &[], suite)?);
        }
        let mut cand = measure(hub, &sb, &base_path, &[(hash.to_string(), craft_dir.clone())], suite)?;
        let mut b = baseline.unwrap();
        if str_at(&b, &["suite", "hash"]) != str_at(&cand, &["suite", "hash"]) {
            // Suite changed since the cached baseline: measure the base again.
            b = measure(hub, &sb, &base_path, &[], suite)?;
            baseline_fresh = true;
            if str_at(&b, &["suite", "hash"]) != str_at(&cand, &["suite", "hash"]) {
                return Err(format!("suite {}: baseline and candidate ran different suites", suite.id));
            }
        }
        // The runner knows nothing about crafts: the hub records what it served. A cached
        // baseline keeps the provenance it was measured with; only a fresh one is annotated.
        if baseline_fresh {
            annotate_report(&mut b, &sb, &base_hash, vec![]);
            write_json(&cache, &b)?;
        }
        annotate_report(&mut cand, &sb, &base_hash, vec![s(hash)]);
        let visibility = str_at(&cand, &["suite", "visibility"]).to_string();
        if (suite.role == Role::Hidden) != (visibility == "hidden") {
            return Err(format!("suite {}: role is {:?} but the report says visibility {visibility:?}", suite.id, suite.role));
        }
        let (bm, cm) = (metrics(&b), metrics(&cand));
        let (mut passed, mut reasons) = gate(&suite.primary_metric, &bm, &cm, suite.min_delta, suite.max_regression);
        // Reproduce the author's claims on this suite.
        let measured_opt = cm.iter().find(|(k, _)| *k == suite.primary_metric).map(|(_, v)| *v).filter(|v| v.is_finite());
        let tasks = cand.get("suite").and_then(|x| x.get("tasks")).and_then(|t| t.num()).or_else(|| cand.get("tasks").and_then(|t| t.arr()).map(|a| a.len() as f64));
        let n_opt = tasks.filter(|n| n.is_finite() && *n >= 1.0 && n.fract() == 0.0 && *n <= i64::MAX as f64);
        let k_ok = hub.cfg.reproduce_k.is_finite() && hub.cfg.reproduce_k > 0.0;
        let claim_ctx = match (measured_opt, n_opt) {
            (Some(m), Some(n)) if k_ok && (0.0..=1.0).contains(&m) => Some((m, n, tolerance(m, n, hub.cfg.reproduce_k))),
            _ => None,
        };
        // Compared claims go into the signed attestation (contract v0.2, E); claims the
        // hub could not compare are listed under ext.hub.not_compared.
        let mut repro = Vec::new();
        let mut not_compared = Vec::new();
        for c in claims.iter().filter(|c| str_at(&c.doc, &["suite", "id"]) == suite.id) {
            let ch = c.id.clone();
            if let Some(problem) = &c.problem {
                passed = false;
                reasons.push(format!("author claim {ch}: {problem}"));
                not_compared.push(obj(vec![("claim", s(ch.clone())), ("note", s(format!("invalid author claim: {problem}")))]));
                continue;
            }
            if str_at(&c.doc, &["suite", "hash"]) != str_at(&cand, &["suite", "hash"]) {
                not_compared.push(obj(vec![("claim", s(ch)), ("note", s("claim was measured on another version of the suite"))]));
                continue;
            }
            let claimed_opt = c.doc.get("results").and_then(|r| r.get("candidate")).and_then(|m| m.get(&suite.primary_metric)).and_then(|v| v.num()).filter(|v| v.is_finite());
            let Some(claimed) = claimed_opt else {
                passed = false;
                reasons.push(format!("author claim {ch} has no finite {}", suite.primary_metric));
                not_compared.push(obj(vec![("claim", s(ch)), ("note", s(format!("claim has no finite {}", suite.primary_metric)))]));
                continue;
            };
            let Some((measured, n, tol)) = claim_ctx else {
                passed = false;
                reasons.push(format!("author claim {ch}: cannot reproduce without a finite measured {} and integer tasks >= 1", suite.primary_metric));
                not_compared.push(obj(vec![("claim", s(ch)), ("note", s("cannot reproduce: missing finite metric or tasks"))]));
                continue;
            };
            let ok = (claimed - measured).abs() <= tol + 1e-12;
            if !ok {
                passed = false;
                reasons.push(format!("author claimed {}={claimed}, hub measured {measured:.4} (tolerance {tol:.4})", suite.primary_metric));
            }
            repro.push(obj(vec![("claim", s(ch)), ("metric", s(suite.primary_metric.clone())), ("claimed", Value::Float(claimed)), ("measured", Value::Float(measured)), ("n", Value::Int(n as i64)), ("tolerance", Value::Float(tol)), ("agrees", Value::Bool(ok))]));
        }
        let mut suite_doc = obj(vec![("id", s(str_at(&cand, &["suite", "id"]))), ("version", s(str_at(&cand, &["suite", "version"]))), ("hash", s(str_at(&cand, &["suite", "hash"]))), ("visibility", s(visibility.clone()))]);
        if let Some(t) = cand.get("suite").and_then(|x| x.get("tasks")).cloned() {
            set(&mut suite_doc, "tasks", t);
        }
        if !suite.rotation.is_empty() {
            set(&mut suite_doc, "rotation", s(suite.rotation.clone()));
        }
        let mut base_doc = obj(vec![("model_id", s(base.model_id.clone())), ("hash", s(base_hash.clone()))]);
        if !base.quantization.is_empty() {
            set(&mut base_doc, "quantization", s(base.quantization.clone()));
        }
        let role = match suite.role {
            Role::Public => "public",
            Role::Hidden => "hidden",
            Role::Regression => "regression",
        };
        let mut receipt = obj(vec![
            ("schema", s("soma.receipt/0.2")),
            ("subject", obj(vec![("kind", s("craft")), ("name", s(str_at(&st, &["name"]))), ("version", s(str_at(&st, &["version"]))), ("hash", s(hash))])),
            ("base", base_doc),
            ("suite", suite_doc),
            (
                "attestation",
                obj(vec![
                    ("level", s("hub")),
                    ("verifier_id", s(hub.cfg.id.clone())),
                    ("sandbox", obj(vec![("kind", s(sb.kind.clone())), ("network", Value::Bool(sb.network))])),
                    ("hub", obj(vec![("id", s(hub.cfg.id.clone())), ("role", s(role)), ("k", Value::Float(hub.cfg.reproduce_k)), ("reproduced", Value::Arr(repro))])),
                ]),
            ),
            ("results", obj(vec![("primary_metric", s(suite.primary_metric.clone())), ("baseline", num_map(&bm)), ("candidate", num_map(&cm)), ("baseline_report", s(content_hash(&b)?)), ("candidate_report", s(content_hash(&cand)?))])),
            ("gate", obj(vec![("passed", Value::Bool(passed)), ("policy", obj(vec![("min_delta", Value::Float(suite.min_delta)), ("max_regression", Value::Float(suite.max_regression))])), ("reasons", Value::Arr(reasons.iter().map(|r| s(r.clone())).collect()))])),
            ("issued_at", s(now())),
        ]);
        // How the hub knew the weights it served are the base the craft names.
        let mut ext_hub = obj(vec![("base_check", s(base_check))]);
        if let Some(inner) = cand.at(&["ext", "hub", "verifier_sandbox"]) {
            set(&mut ext_hub, "verifier_sandbox", inner.clone());
        }
        if !not_compared.is_empty() {
            set(&mut ext_hub, "not_compared", Value::Arr(not_compared));
        }
        set(&mut receipt, "ext", obj(vec![("hub", ext_hub)]));
        crate::sign::sign(&mut receipt, &hub.key)?;
        // Never publish a receipt the contract would reject.
        soma_core::contract::validate(&receipt, false).map_err(|e| format!("suite {}: hub receipt: {e}", suite.id))?;
        let name = format!("hub-{}.json", suite.id);
        write_json(&craft_dir.join("receipts").join(&name), &receipt)?;
        receipt_names.push(s(name));
        write_json(&reports_dir.join(format!("{}-baseline.json", suite.id)), &b)?;
        write_json(&reports_dir.join(format!("{}-candidate.json", suite.id)), &cand)?;
        // Published reports: hidden suites lose their task rows.
        for (tag, r) in [("baseline", &b), ("candidate", &cand)] {
            let mut p = r.clone();
            if suite.role == Role::Hidden {
                set(&mut p, "tasks", Value::Arr(vec![]));
            }
            write_json(&pub_reports.join(format!("{}-{tag}.json", suite.id)), &p)?;
        }
        results.push(SuiteResult { suite: suite.id.clone(), passed, reasons, receipt: content_hash(&receipt)? });
    }
    let verified = results.iter().all(|r| r.passed);
    let t = now();
    set(&mut st, "receipts", Value::Arr(receipt_names));
    let all_reasons: Vec<Value> = results.iter().flat_map(|r| r.reasons.iter().map(move |x| s(format!("{}: {x}", r.suite)))).collect();
    set(&mut st, "reasons", Value::Arr(all_reasons));
    if verified {
        set(&mut st, "status", s("verified"));
        set(&mut st, "channel", s("canary"));
        set(&mut st, "channel_since", s(t.clone()));
        push_event(&mut st, &t, "verified", &format!("sandbox {}", sb.kind));
        hub.save_state(&st)?;
        hub.publish(hash)?;
    } else {
        set(&mut st, "status", s("rejected"));
        push_event(&mut st, &t, "rejected", "");
        hub.save_state(&st)?;
    }
    Ok(Outcome { hash: hash.into(), verified, sandbox: sb.kind, suites: results })
}

// ---------------------------------------------------------------- the job

#[cfg(target_os = "linux")]
fn loopback_up() -> Result<(), String> {
    // SAFETY: plain ioctls on a socket we own, with a zeroed ifreq naming "lo".
    unsafe {
        let fd = libc::socket(libc::AF_INET, libc::SOCK_DGRAM, 0);
        if fd < 0 {
            return Err("socket() failed".into());
        }
        let mut ifr: libc::ifreq = std::mem::zeroed();
        for (i, b) in b"lo".iter().enumerate() {
            ifr.ifr_name[i] = *b as libc::c_char;
        }
        let r = if libc::ioctl(fd, libc::SIOCGIFFLAGS as _, &mut ifr) < 0 {
            Err("SIOCGIFFLAGS failed")
        } else {
            ifr.ifr_ifru.ifru_flags |= (libc::IFF_UP | libc::IFF_RUNNING) as libc::c_short;
            if libc::ioctl(fd, libc::SIOCSIFFLAGS as _, &ifr) < 0 { Err("SIOCSIFFLAGS failed (loopback stays down)") } else { Ok(()) }
        };
        libc::close(fd);
        r.map_err(String::from)
    }
}

#[cfg(not(target_os = "linux"))]
fn loopback_up() -> Result<(), String> {
    Ok(())
}

fn ready(port: &str, path: &str) -> Result<(), String> {
    use std::io::{Read, Write};
    let addr = format!("127.0.0.1:{port}").parse().map_err(|e| format!("{e}"))?;
    let mut c = std::net::TcpStream::connect_timeout(&addr, Duration::from_secs(2)).map_err(|e| format!("connect: {e}"))?;
    let _ = c.set_read_timeout(Some(Duration::from_secs(5)));
    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
    c.write_all(format!("GET {path} HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n").as_bytes()).map_err(|e| format!("write: {e}"))?;
    let mut head = Vec::new();
    let mut buf = [0u8; 128];
    while !head.contains(&b'\n') {
        match c.read(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                head.extend_from_slice(&buf[..n]);
                if head.len() > 1024 {
                    break;
                }
            }
        }
    }
    let text = String::from_utf8_lossy(&head);
    let status = text.lines().next().unwrap_or("").split_whitespace().nth(1);
    if status == Some("200") { Ok(()) } else { Err(format!("answered {text:?}")) }
}

fn cmd(argv: &[String], cwd: &str, log: &std::fs::File) -> Result<Command, String> {
    let first = argv.first().ok_or("empty command")?;
    let mut c = Command::new(first);
    c.args(&argv[1..]).stdin(Stdio::null());
    c.stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log.try_clone().map_err(|e| e.to_string())?);
    if !cwd.is_empty() {
        c.current_dir(cwd);
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        c.process_group(0);
    }
    Ok(c)
}

const MAX_JOB_SECS: u64 = 7 * 24 * 3600;

/// Inside the sandbox: start the server, wait for it, run the verifier, stop
/// the server. Returns the process exit code.
pub fn sandbox_job(job_path: &Path, lo_up: bool) -> i32 {
    let run = || -> Result<i32, String> {
        let job = read_json(job_path)?;
        let log = std::fs::OpenOptions::new().create(true).append(true).open(str_at(&job, &["log"])).map_err(|e| e.to_string())?;
        if lo_up {
            loopback_up()?;
        }
        let list = |k: &str| -> Vec<String> { job.get(k).and_then(|v| v.arr()).unwrap_or(&[]).iter().filter_map(|x| x.str()).map(String::from).collect() };
        let port = str_at(&job, &["port"]).to_string();
        let mut server = cmd(&list("serve"), str_at(&job, &["serve_cwd"]), &log)?.spawn().map_err(|e| format!("serve: {e}"))?;
        let startup = secs(job.get("startup_timeout_s"), 600, MAX_JOB_SECS);
        let start_by = Instant::now() + Duration::from_secs(startup);
        let path = str_at(&job, &["ready_path"]).to_string();
        let mut up = false;
        let mut last = String::from("not tried");
        while Instant::now() < start_by {
            if let Ok(Some(st)) = server.try_wait() {
                last = format!("server exited: {st}");
                break;
            }
            match ready(&port, &path) {
                Ok(()) => {
                    up = true;
                    break;
                }
                Err(e) => last = e,
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        if !up {
            use std::io::Write;
            let _ = writeln!(&log, "soma-hub sandbox-job: server on port {port} not ready: {last}");
            kill_tree(&mut server);
            return Ok(EXIT_SERVER);
        }
        let mut v = match cmd(&list("verify"), str_at(&job, &["verify_cwd"]), &log) {
            Ok(mut c) => match c.spawn() {
                Ok(v) => v,
                Err(e) => {
                    kill_tree(&mut server);
                    return Err(format!("verify: {e}"));
                }
            },
            Err(e) => {
                kill_tree(&mut server);
                return Err(e);
            }
        };
        let timeout = secs(job.get("timeout_s"), 21600, MAX_JOB_SECS);
        let deadline = Instant::now() + Duration::from_secs(timeout);
        let code = loop {
            match v.try_wait() {
                Ok(Some(st)) => {
                    kill_process_group(v.id());
                    break st.code().unwrap_or(1);
                }
                Ok(None) => {}
                Err(e) => {
                    kill_tree(&mut v);
                    kill_tree(&mut server);
                    return Err(e.to_string());
                }
            }
            if Instant::now() > deadline {
                kill_tree(&mut v);
                break EXIT_TIMEOUT;
            }
            std::thread::sleep(Duration::from_millis(200));
        };
        kill_tree(&mut server);
        Ok(code)
    };
    match run() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("sandbox-job: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_base_excludes_side_documents() {
        let root = std::env::temp_dir().join(format!("soma-hub-base-test-{}", soma_core::host::new_id()));
        let base = root.join("base");
        std::fs::create_dir_all(&base).unwrap();
        std::fs::write(base.join("model.safetensors"), b"weights").unwrap();
        std::fs::write(base.join("base.toml"), b"base = 1").unwrap();
        std::fs::write(base.join("weights.toml"), b"weights = 1").unwrap();
        let hash = soma_core::bundle::base_hash(&soma_core::host::Dir::new(&root), "base").unwrap();
        assert_ne!(soma_core::bundle::tree_hash(&soma_core::host::Dir::new(&root), "base").unwrap(), hash);
        let cfg = crate::config::Base { model_id: "m".into(), hash, quantization: String::new(), path: base.clone(), source: Some(base.clone()) };
        assert_eq!(check_base(&cfg).unwrap(), "tree-hash");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn tolerance_is_zero_for_invalid_inputs() {
        assert_eq!(tolerance(0.5, 0.0, 2.0), 0.0);
        assert_eq!(tolerance(f64::NAN, 40.0, 2.0), 0.0);
        assert_eq!(tolerance(0.5, f64::INFINITY, 2.0), 0.0);
        assert!(tolerance(0.5, 40.0, 2.0) > 0.0);
    }

    #[test]
    fn seatbelt_profile_denies_unix_sockets_and_wildcard_binds() {
        assert!(!MACOS_PROFILE.contains("\"*:*\""));
        assert!(!MACOS_PROFILE.contains("unix-socket"));
        assert!(MACOS_PROFILE.contains("localhost:*"));
    }
}
