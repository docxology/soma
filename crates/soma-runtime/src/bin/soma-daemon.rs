// SPDX-License-Identifier: Apache-2.0
//! Zero-Python native Rust daemon for the Soma online awake runtime.

use std::env;
use std::process;

const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8088";
const DEFAULT_BUNDLE_PATH: &str = ".";
const DEFAULT_DIM: usize = 64;

#[derive(Debug, Clone)]
struct CliConfig {
    bundle: String,
    bind: String,
    dim: usize,
    help: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            bundle: DEFAULT_BUNDLE_PATH.to_string(),
            bind: DEFAULT_BIND_ADDR.to_string(),
            dim: DEFAULT_DIM,
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "soma-daemon — native Rust online runtime server\n\n\
         USAGE:\n\
         \tsoma-daemon [OPTIONS]\n\n\
         OPTIONS:\n\
         \t--bundle <path>       Path to Soma bundle root (default: .)\n\
         \t--bind <host:port>    HTTP/SSE bind address (default: {DEFAULT_BIND_ADDR})\n\
         \t--dim <usize>         Residual stream hidden dimension (default: {DEFAULT_DIM})\n\
         \t-h, --help            Print this help message and exit"
    );
}

fn parse_args() -> Result<CliConfig, String> {
    let mut cfg = CliConfig::default();
    let mut args = env::args().skip(1);

    while let Some(arg) = args.next() {
        if arg == "-h" || arg == "--help" {
            cfg.help = true;
            return Ok(cfg);
        } else if let Some(val) = arg.strip_prefix("--bundle=") {
            cfg.bundle = val.to_string();
        } else if arg == "--bundle" {
            cfg.bundle = args
                .next()
                .ok_or_else(|| "--bundle requires a <path> value".to_string())?;
        } else if let Some(val) = arg.strip_prefix("--bind=") {
            cfg.bind = val.to_string();
        } else if arg == "--bind" {
            cfg.bind = args
                .next()
                .ok_or_else(|| "--bind requires a <host:port> value".to_string())?;
        } else if let Some(val) = arg.strip_prefix("--dim=") {
            cfg.dim = parse_dim(val)?;
        } else if arg == "--dim" {
            let raw = args
                .next()
                .ok_or_else(|| "--dim requires a <usize> value".to_string())?;
            cfg.dim = parse_dim(&raw)?;
        } else {
            return Err(format!("unknown argument: {arg}"));
        }
    }

    Ok(cfg)
}

fn parse_dim(raw: &str) -> Result<usize, String> {
    let dim = raw
        .parse::<usize>()
        .map_err(|e| format!("invalid --dim value '{raw}': {e}"))?;
    if dim == 0 {
        return Err("--dim must be greater than 0".to_string());
    }
    Ok(dim)
}

/// Load `.handbook` rule files from `<bundle>/handbooks/` (or top-level
/// `*.handbook` files) and build a fail-closed [`HandbookClamper`]. Supports
/// TOML/JSON fields `forbidden_token_ids`/`forbidden` and
/// `boosted_token_ids`/`boosts` while hashing the raw handbook bytes so
/// `/v1/soma/state` reports the active rule digest.
#[cfg(feature = "http")]
fn load_handbook_clamper(bundle_root: &std::path::Path) -> anyhow::Result<soma_runtime::clamp::HandbookClamper> {
    use std::fs;
    use std::path::PathBuf;

    let mut handbook_paths: Vec<PathBuf> = Vec::new();
    for dir in [
        bundle_root.join("handbooks"),
        bundle_root.join("handbook"),
        bundle_root.to_path_buf(),
    ] {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let is_handbook = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|ext| {
                    matches!(ext.to_ascii_lowercase().as_str(), "handbook" | "toml" | "json")
                });
            if !is_handbook {
                continue;
            }
            if dir.as_path() == bundle_root
                && path.extension().and_then(|e| e.to_str()) != Some("handbook")
            {
                continue;
            }
            if !handbook_paths.contains(&path) {
                handbook_paths.push(path);
            }
            if handbook_paths.len() >= 64 {
                break;
            }
        }
    }
    handbook_paths.sort();

    let mut forbidden: Vec<u32> = Vec::new();
    let mut boosts: Vec<(u32, f32)> = Vec::new();
    let mut raw_bytes = Vec::new();

    for path in handbook_paths {
        let bytes = fs::read(&path)
            .map_err(|e| anyhow::anyhow!("failed to read handbook {}: {e}", path.display()))?;
        if bytes.len() > 4 * 1024 * 1024 {
            anyhow::bail!("handbook {} exceeds 4 MiB", path.display());
        }
        raw_bytes.extend_from_slice(&bytes);
        let Ok(text) = std::str::from_utf8(&bytes) else {
            continue;
        };
        if let Ok(doc) = toml::from_str::<toml::Value>(text) {
            for key in ["forbidden_token_ids", "forbidden"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_integer().and_then(|n| u32::try_from(n).ok()) {
                            forbidden.push(n);
                        }
                    }
                }
            }
            for key in ["boosted_token_ids", "boosts", "boosted"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_integer().and_then(|n| u32::try_from(n).ok()) {
                            boosts.push((n, 1.0));
                        } else if let Some(tbl) = v.as_table() {
                            let tok = tbl
                                .get("token_id")
                                .or_else(|| tbl.get("token"))
                                .or_else(|| tbl.get("id"))
                                .and_then(|x| x.as_integer())
                                .and_then(|n| u32::try_from(n).ok());
                            let boost = tbl
                                .get("boost")
                                .or_else(|| tbl.get("weight"))
                                .and_then(|x| x.as_float())
                                .unwrap_or(1.0) as f32;
                            if let Some(tok) = tok {
                                if boost.is_finite() {
                                    boosts.push((tok, boost));
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Ok(doc) = serde_json::from_str::<serde_json::Value>(text) {
            for key in ["forbidden_token_ids", "forbidden"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) {
                            forbidden.push(n);
                        }
                    }
                }
            }
            for key in ["boosted_token_ids", "boosts", "boosted"] {
                if let Some(arr) = doc.get(key).and_then(|v| v.as_array()) {
                    for v in arr {
                        if let Some(n) = v.as_u64().and_then(|n| u32::try_from(n).ok()) {
                            boosts.push((n, 1.0));
                        } else if let Some(obj) = v.as_object() {
                            let tok = obj
                                .get("token_id")
                                .or_else(|| obj.get("token"))
                                .or_else(|| obj.get("id"))
                                .and_then(|x| x.as_u64())
                                .and_then(|n| u32::try_from(n).ok());
                            let boost = obj
                                .get("boost")
                                .or_else(|| obj.get("weight"))
                                .and_then(|x| x.as_f64())
                                .unwrap_or(1.0) as f32;
                            if let Some(tok) = tok {
                                if boost.is_finite() {
                                    boosts.push((tok, boost));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if raw_bytes.is_empty() {
        raw_bytes.extend_from_slice(b"soma-daemon");
    }
    Ok(soma_runtime::clamp::HandbookClamper::from_rules(
        forbidden, boosts, &raw_bytes,
    ))
}

#[cfg(feature = "http")]
fn run_daemon(cfg: CliConfig) -> anyhow::Result<()> {
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Mutex};
    use std::thread;
    use std::time::Duration;

    use soma_runtime::critic::{BestOfAutoRouter, LiveResidualTap};
    use soma_runtime::pager::CraftPager;
    use soma_runtime::plasticity::RelationalGraph;
    use soma_runtime::server::{GenerateFn, SomaRuntimeServer};

    let pager = Arc::new(CraftPager::open(&cfg.bundle, 8)?);
    let epoch = pager.active_epoch();

    let clamper = Arc::new(Mutex::new(load_handbook_clamper(std::path::Path::new(
        &cfg.bundle,
    ))?));
    let tap = Arc::new(Mutex::new(LiveResidualTap::with_dim(0, cfg.dim)));
    let graph = Arc::new(Mutex::new(RelationalGraph::new()));
    let router = BestOfAutoRouter::new();
    let generate_fn: GenerateFn =
        Arc::new(|prompt, idx| format!("soma-daemon candidate-{idx}: {prompt}"));

    let mut server_builder = SomaRuntimeServer::new(
        Arc::clone(&pager),
        clamper,
        tap,
        graph,
        router,
        generate_fn,
    );
    if let Ok(token) = std::env::var("SOMA_RUNTIME_AUTH_TOKEN") {
        if !token.trim().is_empty() {
            server_builder = server_builder.with_auth_token(token);
        }
    }
    if let Ok(origin) = std::env::var("SOMA_RUNTIME_CORS_ORIGIN") {
        server_builder = server_builder.with_cors_allow_origin(origin);
    }
    let server = Arc::new(server_builder);
    let handle = Arc::clone(&server).start(&cfg.bind)?;

    println!(
        "soma-daemon listening on {} | epoch_id={} | manifest_hash={} | dim={}",
        handle.addr, epoch.epoch_id, epoch.manifest_hash, cfg.dim
    );

    while !server.shutdown.load(Ordering::Acquire) {
        thread::sleep(Duration::from_millis(250));
    }

    handle.stop();
    Ok(())
}

#[cfg(not(feature = "http"))]
fn run_daemon(_cfg: CliConfig) -> anyhow::Result<()> {
    anyhow::bail!(
        "soma-daemon was compiled without the `http` feature; rebuild with `--features http`"
    );
}

fn main() {
    let cfg = match parse_args() {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("error: {err}");
            eprintln!("run with --help for usage");
            process::exit(2);
        }
    };

    if cfg.help {
        print_usage();
        return;
    }

    if let Err(err) = run_daemon(cfg) {
        eprintln!("soma-daemon failed: {err:#}");
        process::exit(1);
    }
}
