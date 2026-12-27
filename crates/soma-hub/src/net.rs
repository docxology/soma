// SPDX-License-Identifier: Apache-2.0
//! Read-only HTTP for a hub's `public/` folder, and the matching client.
//!
//! The server only hands out files under `public/`; everything there is
//! either content-addressed (craft files) or signed (index, revocations,
//! receipts), so clients check it rather than trust the transport. Routes:
//!
//! - `GET /v0/<path under public/>` (hub.json, index.json, revoked.json, crafts/<hex>/…)
//! - `GET /v0/search?q=&base=&channel=` filters the index server-side (unsigned convenience)
//!
//! Plain HTTP/1.1, one thread per connection, no TLS: for localhost and a LAN.
//! Put a TLS proxy in front of it, or mirror `public/` to any static host.

use crate::store::matches;
use crate::{read_json, str_at};
use soma_core::value::Value;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

const MAX_REQUEST_LINE: usize = 8 * 1024;
const MAX_HEADER_LINE: usize = 8 * 1024;
const MAX_HEADERS_BYTES: usize = 32 * 1024;
const MAX_HEADER_LINES: usize = 128;
const MAX_CONCURRENCY: usize = 64;
const IO_TIMEOUT: Duration = Duration::from_secs(10);
const MAX_RESPONSE_HEAD: usize = 64 * 1024;
const MAX_RESPONSE_BODY: usize = 256 * 1024 * 1024;

fn pct_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'%' if i + 2 < b.len() => {
                if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                    out.push(v);
                    i += 3;
                    continue;
                }
                out.push(b'%');
            }
            b'+' => out.push(b' '),
            c => out.push(c),
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into()
}

fn pct_encode(s: &str) -> String {
    s.bytes().map(|c| if c.is_ascii_alphanumeric() || b"-_.~:".contains(&c) { (c as char).to_string() } else { format!("%{c:02X}") }).collect()
}

/// A path under public/ that cannot climb out of it.
fn safe_rel(p: &str) -> bool {
    !p.is_empty()
        && !p.starts_with('/')
        && p.split('/').all(|seg| !seg.is_empty() && seg != "." && seg != ".." && !seg.starts_with('.'))
        && !p.contains('\\')
        && !p.bytes().any(|b| b == 0 || b < 0x20 || b == 0x7f)
}

fn respond(mut c: &TcpStream, code: u16, ctype: &str, body: &[u8]) {
    let reason = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        503 => "Service Unavailable",
        _ => "Error",
    };
    let _ = write!(c, "HTTP/1.1 {code} {reason}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    let _ = c.write_all(body);
}

/// Read one CRLF/LF-terminated line, refusing lines longer than `max`.
fn read_line_limited<R: BufRead>(r: &mut R, out: &mut Vec<u8>, max: usize) -> std::io::Result<usize> {
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Ok(out.len());
        }
        let (n, done) = match buf.iter().position(|b| *b == b'\n') {
            Some(i) => (i + 1, true),
            None => (buf.len(), false),
        };
        if out.len() + n > max {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "line too long"));
        }
        out.extend_from_slice(&buf[..n]);
        r.consume(n);
        if done {
            return Ok(out.len());
        }
    }
}

fn handle(public: &Path, c: TcpStream) {
    let _ = c.set_read_timeout(Some(IO_TIMEOUT));
    let _ = c.set_write_timeout(Some(IO_TIMEOUT));
    let Ok(reader_stream) = c.try_clone() else { return };
    let mut r = BufReader::new(reader_stream);
    let mut raw = Vec::new();
    if read_line_limited(&mut r, &mut raw, MAX_REQUEST_LINE).is_err() {
        return respond(&c, 400, "text/plain", b"bad request\n");
    }
    let line = String::from_utf8_lossy(&raw).into_owned();
    // Drain headers with a bounded count and size.
    let (mut header_bytes, mut header_lines) = (0usize, 0usize);
    loop {
        let mut h = Vec::new();
        match read_line_limited(&mut r, &mut h, MAX_HEADER_LINE) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => return respond(&c, 400, "text/plain", b"bad headers\n"),
        }
        if h == b"\r\n" || h == b"\n" {
            break;
        }
        header_bytes += h.len();
        header_lines += 1;
        if header_bytes > MAX_HEADERS_BYTES || header_lines > MAX_HEADER_LINES {
            return respond(&c, 400, "text/plain", b"headers too large\n");
        }
    }
    let mut parts = line.split_whitespace();
    let (method, target) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if method != "GET" {
        return respond(&c, 405, "text/plain", b"read-only hub\n");
    }
    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    let Some(rel) = path.strip_prefix("/v0/") else { return respond(&c, 404, "text/plain", b"try /v0/index.json\n") };
    if rel == "search" {
        let mut q = (String::new(), String::new(), String::new());
        for kv in query.split('&') {
            let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
            match k {
                "q" => q.0 = pct_decode(v),
                "base" => q.1 = pct_decode(v),
                "channel" => q.2 = pct_decode(v),
                _ => {}
            }
        }
        return match read_json(&public.join("index.json")) {
            Ok(idx) => {
                let hits: Vec<Value> = idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]).iter().filter(|e| matches(e, &q.0, &q.1, &q.2, false)).cloned().collect();
                let body = Value::Arr(hits).canonical().unwrap_or_default();
                respond(&c, 200, "application/json", body.as_bytes())
            }
            Err(e) => respond(&c, 500, "text/plain", e.as_bytes()),
        };
    }
    let rel = pct_decode(rel);
    if !safe_rel(&rel) {
        return respond(&c, 400, "text/plain", b"bad path\n");
    }
    let file = public.join(&rel);
    match std::fs::symlink_metadata(&file) {
        Ok(m) if m.is_file() => match std::fs::read(&file) {
            Ok(b) => respond(&c, 200, if rel.ends_with(".json") { "application/json" } else { "application/octet-stream" }, &b),
            Err(_) => respond(&c, 500, "text/plain", b"read error\n"),
        },
        _ => respond(&c, 404, "text/plain", b"not found\n"),
    }
}

/// Serves `root/public` on `addr` until the process ends.
pub fn serve(root: &Path, addr: &str) -> Result<(), String> {
    let public = root.join("public");
    let l = TcpListener::bind(addr).map_err(|e| format!("{addr}: {e}"))?;
    eprintln!("soma-hub: serving {} on http://{}/v0/", public.display(), l.local_addr().map_err(|e| e.to_string())?);
    let active = Arc::new(AtomicUsize::new(0));
    for c in l.incoming().flatten() {
        if active.load(Ordering::Relaxed) >= MAX_CONCURRENCY {
            let _ = c.set_write_timeout(Some(IO_TIMEOUT));
            respond(&c, 503, "text/plain", b"busy\n");
            continue;
        }
        active.fetch_add(1, Ordering::Relaxed);
        let p = public.clone();
        let a = active.clone();
        if std::thread::Builder::new()
            .spawn(move || {
                handle(&p, c);
                a.fetch_sub(1, Ordering::Relaxed);
            })
            .is_err()
        {
            active.fetch_sub(1, Ordering::Relaxed);
        }
    }
    Ok(())
}

/// Where a client reads a hub from: a hub folder, its `public/` folder, or
/// an `http://host:port` URL.
#[derive(Clone, Debug)]
pub enum Source {
    Dir(PathBuf),
    Http { host: String, port: u16, prefix: String },
}

fn parse_authority(a: &str) -> Result<(String, u16), String> {
    if a.is_empty() || a.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err("missing or invalid host".into());
    }
    let (host, port_str) = if let Some(rest) = a.strip_prefix('[') {
        let (h, tail) = rest.split_once(']').ok_or("unclosed IPv6 bracket")?;
        if h.is_empty() || !h.chars().all(|c| c.is_ascii_hexdigit() || matches!(c, ':' | '.' | '%' | '-' | '_') || c.is_ascii_alphanumeric()) {
            return Err("invalid IPv6 host".into());
        }
        let p = if tail.is_empty() {
            None
        } else {
            Some(tail.strip_prefix(':').ok_or("unexpected text after IPv6 host")?)
        };
        (h, p)
    } else {
        if a.contains('[') || a.contains(']') {
            return Err("bad bracket in host".into());
        }
        match a.rsplit_once(':') {
            Some((h, p)) => {
                if h.contains(':') {
                    return Err("IPv6 hosts must be bracketed".into());
                }
                (h, Some(p))
            }
            None => (a, None),
        }
    };
    if host.is_empty() || host.chars().any(|c| c.is_control() || c.is_whitespace() || matches!(c, '/' | '?' | '#' | '@' | '[' | ']' | '\\')) {
        return Err("invalid host".into());
    }
    let port = match port_str {
        Some(p) => {
            if p.is_empty() || !p.bytes().all(|c| c.is_ascii_digit()) {
                return Err("bad port".into());
            }
            p.parse::<u16>().map_err(|_| "bad port".to_string())?
        }
        None => 80,
    };
    Ok((host.to_string(), port))
}

impl Source {
    pub fn parse(s: &str) -> Result<Source, String> {
        if let Some(rest) = s.strip_prefix("http://") {
            if rest.chars().any(|c| c.is_control() || c.is_whitespace()) {
                return Err(format!("{s}: bad URL"));
            }
            let (hostport, path) = rest.split_once('/').unwrap_or((rest, ""));
            let (host, port) = parse_authority(hostport).map_err(|e| format!("{s}: {e}"))?;
            let path = path.trim_end_matches('/');
            if path.chars().any(|c| c.is_control() || c.is_whitespace() || c == '?') {
                return Err(format!("{s}: bad path in URL"));
            }
            let prefix = if path.is_empty() { "/v0".to_string() } else { format!("/{path}") };
            Ok(Source::Http { host, port, prefix })
        } else if s.starts_with("https://") {
            Err("https is not built in yet: mirror public/ locally or use a local TLS proxy".into())
        } else {
            let p = PathBuf::from(s);
            let p = if p.join("public/hub.json").exists() { p.join("public") } else { p };
            if !p.join("hub.json").exists() {
                return Err(format!("{s}: no hub.json (not a hub folder or its public/)"));
            }
            Ok(Source::Dir(p))
        }
    }

    /// The bytes of a path under the hub's public/.
    pub fn get(&self, rel: &str) -> Result<Vec<u8>, String> {
        if !safe_rel(rel) {
            return Err(format!("{rel}: bad path"));
        }
        match self {
            Source::Dir(d) => std::fs::read(d.join(rel)).map_err(|e| format!("{rel}: {e}")),
            Source::Http { host, port, prefix } => {
                let enc: Vec<String> = rel.split('/').map(pct_encode).collect();
                http_get(host, *port, &format!("{prefix}/{}", enc.join("/")))
            }
        }
    }

    pub fn get_json(&self, rel: &str) -> Result<Value, String> {
        let b = self.get(rel)?;
        soma_core::value::parse_json(std::str::from_utf8(&b).map_err(|_| format!("{rel}: not UTF-8"))?).map_err(|e| format!("{rel}: {e}"))
    }
}

fn http_get(host: &str, port: u16, path: &str) -> Result<Vec<u8>, String> {
    if host.is_empty() || host.bytes().any(|b| b == b'\r' || b == b'\n' || b.is_ascii_whitespace() || matches!(b, b'/' | b'@')) {
        return Err(format!("{host}: invalid host"));
    }
    if path.bytes().any(|b| b == b'\r' || b == b'\n' || b == b' ') {
        return Err(format!("{path}: invalid request target"));
    }
    let addrs = (host, port).to_socket_addrs().map_err(|e| format!("{host}:{port}: {e}"))?;
    let mut c = None;
    let mut last = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, Duration::from_secs(10)) {
            Ok(s) => {
                c = Some(s);
                break;
            }
            Err(e) => last = Some(e),
        }
    }
    let mut c = c.ok_or_else(|| format!("{host}:{port}: {}", last.map(|e| e.to_string()).unwrap_or_else(|| "no addresses".into())))?;
    let _ = c.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = c.set_write_timeout(Some(IO_TIMEOUT));
    let host_header = if host.contains(':') { format!("[{host}]") } else { host.to_string() };
    write!(c, "GET {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n\r\n").map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let split = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_RESPONSE_HEAD {
            return Err(format!("GET {path}: response headers too large"));
        }
        let n = c.read(&mut chunk).map_err(|e| e.to_string())?;
        if n == 0 {
            return Err(format!("GET {path}: bad HTTP response"));
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let status = head.lines().next().unwrap_or("");
    if status.split_whitespace().nth(1) != Some("200") {
        return Err(format!("GET {path}: {status}"));
    }
    let (mut content_length, mut chunked) = (None, false);
    for line in head.lines().skip(1) {
        let Some((k, v)) = line.split_once(':') else { continue };
        match k.trim().to_ascii_lowercase().as_str() {
            "content-length" => {
                let n = v.trim().parse::<usize>().map_err(|_| format!("GET {path}: bad Content-Length"))?;
                if n > MAX_RESPONSE_BODY {
                    return Err(format!("GET {path}: response body too large ({n} bytes)"));
                }
                if content_length.is_some_and(|old| old != n) {
                    return Err(format!("GET {path}: conflicting Content-Length headers"));
                }
                content_length = Some(n);
            }
            "transfer-encoding" if v.to_ascii_lowercase().contains("chunked") => chunked = true,
            _ => {}
        }
    }
    if chunked {
        return Err(format!("GET {path}: chunked transfer encoding is not supported"));
    }
    let mut body = buf[split + 4..].to_vec();
    if let Some(n) = content_length {
        while body.len() < n {
            let want = (n - body.len()).min(chunk.len());
            let got = c.read(&mut chunk[..want]).map_err(|e| e.to_string())?;
            if got == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..got]);
        }
        if body.len() != n {
            return Err(format!("GET {path}: truncated ({} of {n} bytes)", body.len()));
        }
    } else {
        loop {
            if body.len() > MAX_RESPONSE_BODY {
                return Err(format!("GET {path}: response body too large"));
            }
            let room = MAX_RESPONSE_BODY.saturating_add(1).saturating_sub(body.len()).min(chunk.len());
            let got = c.read(&mut chunk[..room]).map_err(|e| e.to_string())?;
            if got == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..got]);
        }
        if body.len() > MAX_RESPONSE_BODY {
            return Err(format!("GET {path}: response body too large"));
        }
    }
    Ok(body)
}

/// Index entries matching a query, read from any source (the signature is
/// checked by the caller if it cares).
pub fn search(idx: &Value, q: &str, base: &str, channel: &str) -> Vec<Value> {
    idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]).iter().filter(|e| matches(e, q, base, channel, false)).cloned().collect()
}

pub fn summary(e: &Value) -> String {
    format!("{}@{}  {}  [{}]  {}", str_at(e, &["name"]), str_at(e, &["version"]), str_at(e, &["hash"]), str_at(e, &["channel"]), str_at(e, &["description"]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ipv6_and_rejects_header_injection() {
        match Source::parse("http://[::1]:7878/prefix/").unwrap() {
            Source::Http { host, port, prefix } => {
                assert_eq!(host, "::1");
                assert_eq!(port, 7878);
                assert_eq!(prefix, "/prefix");
            }
            _ => panic!("expected HTTP source"),
        }
        match Source::parse("http://[::1]").unwrap() {
            Source::Http { host, port, prefix } => {
                assert_eq!((host.as_str(), port, prefix.as_str()), ("::1", 80, "/v0"));
            }
            _ => panic!("expected HTTP source"),
        }
        assert!(Source::parse("http://127.0.0.1\r\nX-Evil: 1").is_err());
        assert!(Source::parse("http://host:99999").is_err());
        assert!(Source::parse("http://::1:7878").is_err());
        assert!(safe_rel("../private/hub.key") == false);
        assert!(safe_rel("crafts/a\0b") == false);
    }
}
