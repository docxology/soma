// SPDX-License-Identifier: Apache-2.0
//! Zero-dependency HTTP/1.1 client for any OpenAI-compatible `/chat/completions` server.
//!
//! Works against Zebra, `llama.cpp`, vLLM, Ollama, `mlx_lm.server`, or any other
//! HTTP OpenAI-compatible endpoint with zero external crates (`std::net::TcpStream`).

use std::fmt;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value as JsonValue};

/// Hard upper bound on upstream HTTP response body size (8 MiB).
pub const MAX_UPSTREAM_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Hard upper bound on a single HTTP status/header/chunk-size line (16 KiB).
pub const MAX_HTTP_LINE_BYTES: usize = 16 * 1024;
/// Hard upper bound on number of HTTP response headers accepted.
const MAX_HTTP_HEADERS: usize = 256;
/// Maximum consecutive `1xx` informational responses skipped before failing.
const MAX_INFO_RESPONSES: usize = 8;

/// How routed `.craft` hashes are forwarded to the upstream server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CraftForwardMode {
    /// Standard OpenAI-compatible payload (never sends unknown `crafts` field).
    OpenAi,
    /// Zebra extension: sends `"crafts": [{"id": "<hash>", "scale": 1.0}]`.
    Zebra,
}

impl CraftForwardMode {
    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "openai" | "none" => Ok(Self::OpenAi),
            "zebra" => Ok(Self::Zebra),
            other => bail!("invalid --craft-mode '{other}' (expected 'openai' or 'zebra')"),
        }
    }
}

/// Request options forwarded to an OpenAI-compatible upstream `/chat/completions` endpoint.
#[derive(Debug, Clone)]
pub struct UpstreamChatRequest<'a> {
    pub messages: &'a [JsonValue],
    pub craft_hashes: &'a [String],
    pub candidate_idx: usize,
    pub temperature: Option<f64>,
    pub max_tokens: Option<u32>,
}

/// Parsed `http://` endpoint URL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedHttpUrl {
    pub host: String,
    pub port: u16,
    pub base_path: String,
}

impl ParsedHttpUrl {
    /// Parse an `http://host[:port][/base_path]` URL strictly.
    /// Rejects control chars, whitespace, userinfo, query strings, fragments, and non-`http://` schemes.
    pub fn parse(raw: &str) -> Result<Self> {
        let trimmed = raw.trim().trim_end_matches('/');
        if trimmed.starts_with("https://") {
            bail!(
                "HTTPS upstream URLs are not supported directly in zero-dependency mode ('{trimmed}'); \
                 point --upstream at a local HTTP reverse proxy (e.g. caddy/nginx/stunnel)"
            );
        }
        let rest = trimmed
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("upstream URL must start with http:// (got '{trimmed}')"))?;
        if rest.is_empty() {
            bail!("upstream URL is missing host ('{trimmed}')");
        }

        let (authority, path_part) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        if authority.contains('@') || authority.contains('?') || authority.contains('#') {
            bail!("upstream URL must not contain userinfo, query, or fragment ('{trimmed}')");
        }
        if path_part.contains('?') || path_part.contains('#') {
            bail!("upstream URL base path must not contain query or fragment ('{trimmed}')");
        }
        if path_part
            .chars()
            .any(|c| c.is_control() || c.is_whitespace())
        {
            bail!("upstream URL base path must not contain whitespace or control characters");
        }

        let (host, port) = if let Some(after_bracket) = authority.strip_prefix('[') {
            let close = after_bracket
                .find(']')
                .ok_or_else(|| anyhow!("unclosed IPv6 bracket in upstream URL ('{trimmed}')"))?;
            let h = after_bracket[..close].to_string();
            let tail = &after_bracket[close + 1..];
            let p = if tail.is_empty() {
                80u16
            } else if let Some(port_str) = tail.strip_prefix(':') {
                port_str
                    .parse::<u16>()
                    .map_err(|e| anyhow!("invalid port '{port_str}' in upstream URL: {e}"))?
            } else {
                bail!("unexpected characters after IPv6 host in upstream URL ('{trimmed}')");
            };
            (h, p)
        } else if let Some((h, port_str)) = authority.rsplit_once(':') {
            if h.contains(':') {
                bail!("IPv6 literal must be enclosed in brackets ('{trimmed}')");
            }
            let p = port_str
                .parse::<u16>()
                .map_err(|e| anyhow!("invalid port '{port_str}' in upstream URL: {e}"))?;
            (h.to_string(), p)
        } else {
            (authority.to_string(), 80u16)
        };

        if host.is_empty()
            || host
                .chars()
                .any(|c| c.is_whitespace() || c.is_control())
        {
            bail!("invalid host in upstream URL ('{trimmed}')");
        }
        if port == 0 {
            bail!("port 0 is invalid in upstream URL ('{trimmed}')");
        }

        let base_path = path_part.trim_end_matches('/').to_string();
        Ok(Self {
            host,
            port,
            base_path,
        })
    }

    pub fn host_header(&self) -> String {
        let host_fmt = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == 80 {
            host_fmt
        } else {
            format!("{host_fmt}:{}", self.port)
        }
    }

    pub fn chat_completions_path(&self) -> String {
        if self.base_path.is_empty() {
            "/chat/completions".to_string()
        } else if self.base_path.ends_with("/chat/completions") {
            self.base_path.clone()
        } else {
            format!("{}/chat/completions", self.base_path)
        }
    }
}

/// Configuration for [`OpenAiUpstreamClient`].
/// Implements a redacted [`fmt::Debug`] so `api_key` is never printed in logs or panics.
#[derive(Clone)]
pub struct UpstreamConfig {
    pub url: ParsedHttpUrl,
    pub model: String,
    api_key: Option<String>,
    pub timeout: Duration,
    pub craft_mode: CraftForwardMode,
    pub max_tokens: u32,
}

impl fmt::Debug for UpstreamConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("UpstreamConfig")
            .field("url", &self.url)
            .field("model", &self.model)
            .field("api_key", &self.api_key.as_ref().map(|_| "<redacted>"))
            .field("timeout", &self.timeout)
            .field("craft_mode", &self.craft_mode)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

impl UpstreamConfig {
    pub fn new(
        url_str: &str,
        model: impl Into<String>,
        api_key_env: Option<&str>,
        timeout: Duration,
        craft_mode: CraftForwardMode,
    ) -> Result<Self> {
        let url = ParsedHttpUrl::parse(url_str)?;
        let api_key = match api_key_env {
            Some(var) if !var.trim().is_empty() => {
                let val = std::env::var(var.trim()).with_context(|| {
                    format!("environment variable '{var}' specified by --api-key-env is not set")
                })?;
                if val.is_empty() {
                    bail!("environment variable '{var}' specified by --api-key-env is empty");
                }
                if val.chars().any(|c| c.is_control()) {
                    bail!("environment variable '{var}' must not contain control characters");
                }
                Some(val)
            }
            _ => None,
        };
        let model = model.into();
        if model.trim().is_empty() {
            bail!("upstream --model must not be empty");
        }
        Ok(Self {
            url,
            model,
            api_key,
            timeout,
            craft_mode,
            max_tokens: 512,
        })
    }
}

/// Stateless, thread-safe client for an OpenAI-compatible HTTP endpoint.
#[derive(Debug, Clone)]
pub struct OpenAiUpstreamClient {
    cfg: UpstreamConfig,
}

impl OpenAiUpstreamClient {
    pub fn new(cfg: UpstreamConfig) -> Self {
        Self { cfg }
    }

    pub fn endpoint_display(&self) -> String {
        format!(
            "http://{}{}",
            self.cfg.url.host_header(),
            self.cfg.url.chat_completions_path()
        )
    }

    pub fn model(&self) -> &str {
        &self.cfg.model
    }

    /// Call `POST <base>/chat/completions` forwarding full conversation messages,
    /// caller temperature/max_tokens, and optional Zebra craft hashes.
    pub fn complete_request(&self, req: &UpstreamChatRequest<'_>) -> Result<String> {
        let temperature = req
            .temperature
            .unwrap_or(if req.candidate_idx == 0 { 0.0 } else { 0.7 });
        let max_tokens = req.max_tokens.unwrap_or(self.cfg.max_tokens);
        let mut payload = json!({
            "model": self.cfg.model,
            "messages": req.messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": false,
        });

        if self.cfg.craft_mode == CraftForwardMode::Zebra && !req.craft_hashes.is_empty() {
            let crafts_json: Vec<JsonValue> = req
                .craft_hashes
                .iter()
                .map(|h| json!({"id": h, "scale": 1.0}))
                .collect();
            if let Some(obj) = payload.as_object_mut() {
                obj.insert("crafts".to_string(), JsonValue::Array(crafts_json));
            }
        }

        let body = serde_json::to_vec(&payload).context("serialize upstream chat request")?;
        let (status, resp_body) = self.post_json(&self.cfg.url.chat_completions_path(), &body)?;
        if !(200..300).contains(&status) {
            let snippet = utf8_prefix_lossy(&resp_body, 512);
            bail!("upstream HTTP {status}: {snippet}");
        }

        extract_assistant_content(&resp_body)
    }

    /// Convenience single-turn wrapper around [`Self::complete_request`].
    pub fn complete(
        &self,
        prompt: &str,
        candidate_idx: usize,
        craft_hashes: &[String],
    ) -> Result<String> {
        let msgs = [json!({"role": "user", "content": prompt})];
        self.complete_request(&UpstreamChatRequest {
            messages: &msgs,
            craft_hashes,
            candidate_idx,
            temperature: None,
            max_tokens: None,
        })
    }

    fn connect(&self) -> Result<TcpStream> {
        // Use (host, port) tuple so IPv6 literals like "::1" resolve cleanly without bracket errors.
        let addrs: Vec<_> = (self.cfg.url.host.as_str(), self.cfg.url.port)
            .to_socket_addrs()
            .with_context(|| {
                format!(
                    "resolve upstream host '{}:{}'",
                    self.cfg.url.host, self.cfg.url.port
                )
            })?
            .collect();
        if addrs.is_empty() {
            bail!(
                "no socket address found for '{}:{}'",
                self.cfg.url.host,
                self.cfg.url.port
            );
        }

        let mut last_err = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, self.cfg.timeout) {
                Ok(stream) => return Ok(stream),
                Err(err) => last_err = Some((addr, err)),
            }
        }
        let (addr, err) = last_err.expect("addrs non-empty");
        Err(err).with_context(|| format!("connect to upstream '{addr}'"))
    }

    fn post_json(&self, path: &str, body: &[u8]) -> Result<(u16, Vec<u8>)> {
        let mut stream = self.connect()?;
        stream
            .set_read_timeout(Some(self.cfg.timeout))
            .context("set upstream read timeout")?;
        stream
            .set_write_timeout(Some(self.cfg.timeout))
            .context("set upstream write timeout")?;

        let mut req = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {}\r\n\
             Accept-Encoding: identity\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n",
            self.cfg.url.host_header(),
            body.len()
        );
        if let Some(key) = &self.cfg.api_key {
            req.push_str(&format!("Authorization: Bearer {key}\r\n"));
        }
        req.push_str("\r\n");

        stream
            .write_all(req.as_bytes())
            .context("write upstream HTTP headers")?;
        stream.write_all(body).context("write upstream HTTP body")?;
        stream.flush().context("flush upstream request")?;

        read_http_response(BufReader::new(stream), MAX_UPSTREAM_BODY_BYTES)
    }
}

fn utf8_prefix_lossy(bytes: &[u8], max_bytes: usize) -> String {
    let end = bytes.len().min(max_bytes);
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Read at most `max_len` bytes until `\n` (inclusive), returning `Err` if exceeded.
/// Avoids unbounded allocation and UTF-8 panic/errors on raw header lines.
fn read_bounded_line<R: BufRead>(reader: &mut R, max_len: usize) -> Result<Vec<u8>> {
    let mut line = Vec::new();
    loop {
        let available = reader.fill_buf().context("read upstream line buffer")?;
        if available.is_empty() {
            return Ok(line);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if line.len().saturating_add(take) > max_len {
                bail!("upstream HTTP line exceeds cap of {max_len} bytes");
            }
            line.extend_from_slice(&available[..take]);
            reader.consume(take);
            return Ok(line);
        }
        let len = available.len();
        if line.len().saturating_add(len) > max_len {
            bail!("upstream HTTP line exceeds cap of {max_len} bytes");
        }
        line.extend_from_slice(available);
        reader.consume(len);
    }
}

/// Extract `choices[0].message.content` (string) from an OpenAI chat completion JSON payload.
pub fn extract_assistant_content(body: &[u8]) -> Result<String> {
    let val: JsonValue = serde_json::from_slice(body).context("parse upstream JSON response")?;
    let content = val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|arr| arr.first())
        .and_then(|first| first.get("message"))
        .and_then(|msg| msg.get("content"))
        .and_then(|c| c.as_str())
        .ok_or_else(|| anyhow!("upstream response missing choices[0].message.content string"))?;
    Ok(content.to_string())
}

/// Read an HTTP/1.1 response strictly:
/// - Skips `1xx` informational headers (e.g. `100 Continue`).
/// - Bounds every status/header/chunk-size line to [`MAX_HTTP_LINE_BYTES`].
/// - Rejects duplicate `Content-Length` headers and `Content-Length` + `Transfer-Encoding` combos.
/// - Supports `Transfer-Encoding: chunked` (exact token match), `Content-Length`, and close-delimited bodies.
pub fn read_http_response<R: BufRead>(mut reader: R, max_bytes: usize) -> Result<(u16, Vec<u8>)> {
    let mut info_seen = 0usize;
    let (status, content_length, chunked) = loop {
        let status_bytes = read_bounded_line(&mut reader, MAX_HTTP_LINE_BYTES)?;
        if status_bytes.is_empty() {
            bail!("upstream closed connection before sending HTTP status line");
        }
        let status_line = String::from_utf8_lossy(&status_bytes);
        let status: u16 = status_line
            .split_whitespace()
            .nth(1)
            .ok_or_else(|| anyhow!("malformed HTTP status line: '{}'", status_line.trim()))?
            .parse()
            .map_err(|e| anyhow!("invalid HTTP status code in '{}': {e}", status_line.trim()))?;

        let mut content_length: Option<usize> = None;
        let mut chunked = false;
        let mut header_count = 0usize;
        loop {
            let line_bytes = read_bounded_line(&mut reader, MAX_HTTP_LINE_BYTES)?;
            if line_bytes.is_empty() || line_bytes == b"\r\n" || line_bytes == b"\n" {
                break;
            }
            header_count += 1;
            if header_count > MAX_HTTP_HEADERS {
                bail!("upstream sent more than {MAX_HTTP_HEADERS} HTTP headers");
            }
            let line = String::from_utf8_lossy(&line_bytes);
            if let Some((name, val)) = line.split_once(':') {
                let name_lc = name.trim().to_ascii_lowercase();
                let val_trim = val.trim();
                if name_lc == "content-length" {
                    if content_length.is_some() {
                        bail!("upstream sent duplicate Content-Length headers");
                    }
                    let len = val_trim
                        .parse::<usize>()
                        .map_err(|e| anyhow!("invalid Content-Length '{val_trim}': {e}"))?;
                    if len > max_bytes {
                        bail!("upstream Content-Length {len} exceeds cap of {max_bytes} bytes");
                    }
                    content_length = Some(len);
                } else if name_lc == "transfer-encoding" {
                    for tok in val_trim.split(',') {
                        let t = tok.trim();
                        if t.eq_ignore_ascii_case("chunked") {
                            chunked = true;
                        } else if !t.is_empty() && !t.eq_ignore_ascii_case("identity") {
                            bail!("unsupported Transfer-Encoding token '{t}'");
                        }
                    }
                }
            }
        }

        if (100..200).contains(&status) && status != 101 {
            info_seen += 1;
            if info_seen > MAX_INFO_RESPONSES {
                bail!("upstream sent too many 1xx informational responses");
            }
            continue;
        }
        break (status, content_length, chunked);
    };

    if chunked && content_length.is_some() {
        bail!("upstream sent both Transfer-Encoding: chunked and Content-Length");
    }

    let body = if chunked {
        read_chunked_body(&mut reader, max_bytes)?
    } else if let Some(len) = content_length {
        let mut buf = vec![0u8; len];
        reader
            .read_exact(&mut buf)
            .context("read upstream Content-Length body")?;
        buf
    } else {
        let mut buf = Vec::new();
        let mut limited = (&mut reader).take((max_bytes as u64).saturating_add(1));
        limited
            .read_to_end(&mut buf)
            .context("read upstream close-delimited body")?;
        if buf.len() > max_bytes {
            bail!("upstream response body exceeds cap of {max_bytes} bytes");
        }
        buf
    };

    Ok((status, body))
}

fn read_chunked_body<R: BufRead>(reader: &mut R, max_bytes: usize) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    loop {
        let size_bytes = read_bounded_line(reader, MAX_HTTP_LINE_BYTES)?;
        if size_bytes.is_empty() {
            bail!("unexpected EOF while reading chunked response size");
        }
        let size_line = String::from_utf8_lossy(&size_bytes);
        let hex_part = size_line
            .trim()
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(hex_part, 16)
            .map_err(|e| anyhow!("invalid chunk size '{hex_part}': {e}"))?;
        if chunk_len == 0 {
            let mut trailer_count = 0usize;
            loop {
                let trailer = read_bounded_line(reader, MAX_HTTP_LINE_BYTES)?;
                if trailer.is_empty() || trailer == b"\r\n" || trailer == b"\n" {
                    break;
                }
                trailer_count += 1;
                if trailer_count > MAX_HTTP_HEADERS {
                    bail!("chunked upstream response exceeded trailer header cap");
                }
            }
            break;
        }
        if out.len().saturating_add(chunk_len) > max_bytes {
            bail!("chunked upstream body exceeds cap of {max_bytes} bytes");
        }
        let start = out.len();
        out.resize(start + chunk_len, 0);
        reader
            .read_exact(&mut out[start..start + chunk_len])
            .context("read chunk payload")?;

        let mut crlf = [0u8; 2];
        reader
            .read_exact(&mut crlf)
            .context("read chunk CRLF terminator")?;
        if &crlf != b"\r\n" {
            bail!("malformed chunk terminator: expected CRLF, got {crlf:?}");
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_http_urls_and_rejects_invalid_and_crlf() {
        let u1 = ParsedHttpUrl::parse("http://127.0.0.1:8080/v1/").unwrap();
        assert_eq!(u1.host, "127.0.0.1");
        assert_eq!(u1.port, 8080);
        assert_eq!(u1.chat_completions_path(), "/v1/chat/completions");
        assert_eq!(u1.host_header(), "127.0.0.1:8080");

        let u2 = ParsedHttpUrl::parse("http://[::1]:11434/v1").unwrap();
        assert_eq!(u2.host, "::1");
        assert_eq!(u2.port, 11434);
        assert_eq!(u2.host_header(), "[::1]:11434");

        let u3 = ParsedHttpUrl::parse("http://localhost").unwrap();
        assert_eq!(u3.port, 80);
        assert_eq!(u3.host_header(), "localhost");
        assert_eq!(u3.chat_completions_path(), "/chat/completions");

        assert!(ParsedHttpUrl::parse("https://example.com/v1").is_err());
        assert!(ParsedHttpUrl::parse("ftp://127.0.0.1:8080").is_err());
        assert!(ParsedHttpUrl::parse("http://127.0.0.1:0/v1").is_err());
        assert!(ParsedHttpUrl::parse("http://user:pass@127.0.0.1:8080/v1").is_err());
        assert!(ParsedHttpUrl::parse("http://127.0.0.1:8080/v1\r\nX-Evil: 1").is_err());
        assert!(ParsedHttpUrl::parse("http://127.0.0.1:8080/bad path").is_err());
    }

    #[test]
    fn debug_redacts_api_key() {
        let env_name = "SOMA_TEST_DEBUG_REDACT_KEY";
        std::env::set_var(env_name, "super-secret-value-xyz");
        let cfg = UpstreamConfig::new(
            "http://127.0.0.1:8080/v1",
            "test-model",
            Some(env_name),
            Duration::from_secs(2),
            CraftForwardMode::OpenAi,
        )
        .unwrap();
        std::env::remove_var(env_name);

        let formatted = format!("{cfg:?}");
        assert!(formatted.contains("<redacted>"));
        assert!(!formatted.contains("super-secret-value-xyz"));
    }

    #[test]
    fn handles_content_length_chunked_100_continue_and_rejects_smuggling() {
        let raw_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 13\r\n\r\n{\"ok\":\"true\"}";
        let (status, body) = read_http_response(Cursor::new(raw_cl), 1024).unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, br#"{"ok":"true"}"#);

        let raw_100 = b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\n\
            Transfer-Encoding: chunked\r\n\r\n6;ext=1\r\n{\"ok\":\r\n7\r\n\"true\"}\r\n0\r\n\r\n";
        let (status, body) = read_http_response(Cursor::new(raw_100), 1024).unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, br#"{"ok":"true"}"#);

        let dup_cl = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\n123456";
        assert!(read_http_response(Cursor::new(dup_cl), 1024).is_err());

        let cl_te = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n";
        assert!(read_http_response(Cursor::new(cl_te), 1024).is_err());

        let bad_crlf = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhi\n0\r\n\r\n";
        assert!(read_http_response(Cursor::new(bad_crlf), 1024).is_err());

        let oversized = b"HTTP/1.1 200 OK\r\nContent-Length: 2048\r\n\r\n";
        assert!(read_http_response(Cursor::new(oversized), 1024).is_err());
    }

    #[test]
    fn extracts_openai_assistant_content_and_errors_on_missing() {
        let ok = br#"{"choices":[{"message":{"role":"assistant","content":"hello"}}]}"#;
        assert_eq!(extract_assistant_content(ok).unwrap(), "hello");
        assert!(extract_assistant_content(br#"{"choices":[]}"#).is_err());
    }

    #[test]
    fn parses_craft_forward_modes() {
        assert_eq!(
            CraftForwardMode::parse("openai").unwrap(),
            CraftForwardMode::OpenAi
        );
        assert_eq!(
            CraftForwardMode::parse("zebra").unwrap(),
            CraftForwardMode::Zebra
        );
        assert!(CraftForwardMode::parse("unknown").is_err());
    }
}
