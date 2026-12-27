// SPDX-License-Identifier: Apache-2.0
//! The client: take a craft from a hub into a bundle's `staging/`, where the
//! node's own gate (`soma promote`) still decides. Hub approval lowers risk;
//! it never bypasses the local gate (CONTRACT.md rule 6 and hub step 8).
//!
//! Nothing from the hub is trusted for being there. The client checks:
//! the hub key is one it pinned; the index and revocation list are signed by
//! it; the craft is not revoked; its files hash to the craft hash it asked
//! for; it was built for the bundle's live base; and every hub receipt is
//! signed by a pinned key, is about this craft on this base, and passes on its
//! own numbers.

use crate::net::Source;
use crate::store::channel_rank;
use crate::{norm_hash, read_json, sign, str_at};
use soma_core::bundle::{content_hash, verify_craft};
use soma_core::host::{new_id, Dir};
use soma_core::value::Value;
use std::path::{Path, PathBuf};

pub struct Pull {
    /// Hub keys this node accepts (`ed25519:<hex>`).
    pub trusted: Vec<String>,
    /// Lowest channel accepted (`canary`, `beta`, `stable`).
    pub channel: String,
    /// Stage into this bundle (checks its live base). Otherwise `into`.
    pub bundle: Option<PathBuf>,
    pub into: PathBuf,
}

struct Pinned {
    public_key: String,
    hub: String,
}

fn pinned(src: &Source, trusted: &[String]) -> Result<Pinned, String> {
    let hub = src.get_json("hub.json")?;
    let pk = str_at(&hub, &["public_key"]).to_string();
    let id = str_at(&hub, &["hub"]).to_string();
    if id.is_empty() {
        return Err("hub.json has no hub id".into());
    }
    sign::parse_public_key(&pk).map_err(|e| format!("hub.json public_key: {e}"))?;
    if trusted.is_empty() {
        return Err(format!("no hub key pinned: pass --trust {pk} if you trust hub {id:?}"));
    }
    if !trusted.iter().any(|t| t == &pk) {
        return Err(format!("hub key {pk} is not one you trust"));
    }
    Ok(Pinned { public_key: pk, hub: id })
}

fn signed_doc(src: &Source, rel: &str, pin: &Pinned, schema: &str) -> Result<Value, String> {
    let doc = src.get_json(rel)?;
    if str_at(&doc, &["schema"]) != schema {
        return Err(format!("{rel}: schema is not {schema}"));
    }
    sign::verify_by(&doc, std::slice::from_ref(&pin.public_key)).map_err(|e| format!("{rel}: {e}"))?;
    let hub = str_at(&doc, &["hub"]);
    if hub != pin.hub {
        return Err(format!("{rel}: hub id {hub:?} does not match hub.json {:?}", pin.hub));
    }
    Ok(doc)
}

fn index_doc(src: &Source, pin: &Pinned) -> Result<Value, String> {
    signed_doc(src, "index.json", pin, crate::store::INDEX_SCHEMA)
}

fn revoked_doc(src: &Source, pin: &Pinned, idx: &Value) -> Result<Vec<(String, String)>, String> {
    let d = signed_doc(src, "revoked.json", pin, crate::store::REVOKED_SCHEMA)?;
    let index_at = crate::parse_time(str_at(idx, &["issued_at"])).ok_or("index.json: bad issued_at")?;
    let revoked_at = crate::parse_time(str_at(&d, &["issued_at"])).ok_or("revoked.json: bad issued_at")?;
    if revoked_at < index_at {
        return Err(format!("revoked.json is stale: issued {} before index {}", str_at(&d, &["issued_at"]), str_at(idx, &["issued_at"])));
    }
    let list: Vec<(String, String)> = d.get("revoked").and_then(|r| r.arr()).unwrap_or(&[]).iter().map(|e| (str_at(e, &["hash"]).to_string(), str_at(e, &["reason"]).to_string())).collect();
    for e in idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]) {
        if str_at(e, &["status"]) == "revoked" {
            let h = str_at(e, &["hash"]);
            if !list.iter().any(|(rh, _)| rh == h) {
                return Err(format!("revoked.json is stale: index marks {h} revoked but the list omits it"));
            }
        }
    }
    Ok(list)
}

/// The hub's signed index, checked against pinned keys.
pub fn index(src: &Source, trusted: &[String]) -> Result<Value, String> {
    let pin = pinned(src, trusted)?;
    index_doc(src, &pin)
}

/// The hub's signed revocation list as (hash, reason).
pub fn revoked(src: &Source, trusted: &[String]) -> Result<Vec<(String, String)>, String> {
    let pin = pinned(src, trusted)?;
    let idx = index_doc(src, &pin)?;
    revoked_doc(src, &pin, &idx)
}

fn check_receipt_impl(r: &Value, hash: &str, base: &str, trusted: &[String], expected_hub: Option<&str>) -> Result<(), String> {
    sign::verify_by(r, trusted)?;
    let schema = str_at(r, &["schema"]);
    match schema {
        "soma.receipt/0.1" => {}
        "soma.receipt/0.2" => soma_core::contract::validate(r, false).map(|_| ())?,
        other => return Err(format!("not a soma receipt this client reads: {other:?}")),
    }
    if str_at(r, &["attestation", "level"]) != "hub" {
        return Err("not a hub receipt".into());
    }
    if let Some(id) = expected_hub {
        if schema == "soma.receipt/0.2" && str_at(r, &["attestation", "hub", "id"]) != id {
            return Err(format!("receipt is from hub {:?}, not {id:?}", str_at(r, &["attestation", "hub", "id"])));
        }
    }
    if str_at(r, &["subject", "hash"]) != hash {
        return Err("about another craft".into());
    }
    if str_at(r, &["base", "hash"]) != base {
        return Err("measured on another base".into());
    }
    if r.get("gate").and_then(|g| g.get("passed")).and_then(|p| p.bool()) != Some(true) {
        return Err("gate did not pass".into());
    }
    let res = r.get("results").ok_or("no results")?;
    let pol = r.get("gate").and_then(|g| g.get("policy")).ok_or("no policy")?;
    let nums = |k: &str| -> Vec<(String, f64)> { res.get(k).and_then(|m| m.obj()).unwrap_or(&[]).iter().filter_map(|(k, v)| v.num().map(|n| (k.clone(), n))).collect() };
    let (ok, why) = crate::run::gate(str_at(res, &["primary_metric"]), &nums("baseline"), &nums("candidate"), pol.get("min_delta").and_then(|v| v.num()).unwrap_or(f64::INFINITY), pol.get("max_regression").and_then(|v| v.num()).unwrap_or(0.0));
    if !ok {
        return Err(format!("says passed, but its numbers do not: {}", why.join("; ")));
    }
    Ok(())
}

/// Checks a hub receipt for `hash` on `base`, signed by a trusted key.
pub fn check_receipt(r: &Value, hash: &str, base: &str, trusted: &[String]) -> Result<(), String> {
    check_receipt_impl(r, hash, base, trusted, None)
}

/// Finds a craft by hash, or by `name` / `name@version` (newest version wins
/// on name alone, by publication order in the index).
pub fn resolve(idx: &Value, want: &str) -> Result<Value, String> {
    let crafts = idx.get("crafts").and_then(|c| c.arr()).unwrap_or(&[]);
    if let Ok(h) = norm_hash(want) {
        return crafts.iter().find(|e| str_at(e, &["hash"]) == h).cloned().ok_or_else(|| format!("{h}: not on this hub"));
    }
    let (name, ver) = want.split_once('@').unwrap_or((want, ""));
    let mut hits: Vec<&Value> = crafts.iter().filter(|e| str_at(e, &["name"]) == name && (ver.is_empty() || str_at(e, &["version"]) == ver) && str_at(e, &["status"]) == "verified").collect();
    hits.sort_by(|a, b| str_at(a, &["channel_since"]).cmp(str_at(b, &["channel_since"])));
    hits.last().map(|e| (*e).clone()).ok_or_else(|| format!("{want}: no verified craft by that name"))
}

/// Downloads, checks and stages a craft. Returns where it now is.
pub fn pull(src: &Source, want: &str, opt: &Pull) -> Result<PathBuf, String> {
    let pin = pinned(src, &opt.trusted)?;
    let idx = index_doc(src, &pin)?;
    let entry = resolve(&idx, want)?;
    let hash = str_at(&entry, &["hash"]).to_string();
    if let Some((_, why)) = revoked_doc(src, &pin, &idx)?.into_iter().find(|(h, _)| *h == hash) {
        return Err(format!("{hash} is revoked: {why}"));
    }
    if str_at(&entry, &["status"]) != "verified" {
        return Err(format!("{hash} is {} on the hub", str_at(&entry, &["status"])));
    }
    let want_rank = channel_rank(&opt.channel).ok_or_else(|| format!("{}: not a channel", opt.channel))?;
    match channel_rank(str_at(&entry, &["channel"])) {
        Some(r) if r >= want_rank => {}
        _ => return Err(format!("{hash} is in {:?}; you asked for {} or better (use --channel canary to take it now)", str_at(&entry, &["channel"]), opt.channel)),
    }
    let hex = crate::hex_of(&hash)?.to_string();
    let base = dir_prefix(&hex);
    let toml_bytes = src.get(&format!("{base}/craft.toml"))?;
    let doc = soma_core::toml::parse(std::str::from_utf8(&toml_bytes).map_err(|_| "craft.toml: not UTF-8")?)?;
    if content_hash(&doc)? != hash {
        return Err("craft.toml from the hub does not hash to the craft you asked for".into());
    }
    let base_hash = str_at(&doc, &["base", "hash"]).to_string();
    let folder = format!("{}@{}.craft", str_at(&doc, &["name"]), str_at(&doc, &["version"]));
    if !folder.bytes().all(|c| c.is_ascii_alphanumeric() || b"._-@".contains(&c)) || folder.starts_with('.') {
        return Err(format!("{folder}: unsafe craft name"));
    }
    let dest_parent = match &opt.bundle {
        Some(b) => {
            let live = soma_core::bundle::open(&Dir::new(b))?;
            if live.spine.hash != base_hash {
                return Err(format!("craft is built for base {base_hash}; this bundle runs {}", live.spine.hash));
            }
            b.join("staging/pulled")
        }
        None => opt.into.clone(),
    };
    std::fs::create_dir_all(&dest_parent).map_err(|e| format!("{}: {e}", dest_parent.display()))?;
    let tmp = dest_parent.join(format!(".{folder}.partial"));
    let _ = std::fs::remove_dir_all(&tmp);
    let res = (|| -> Result<(), String> {
        crate::write_atomic(&tmp.join("craft.toml"), &toml_bytes)?;
        for f in doc.get("files").and_then(|f| f.arr()).ok_or("craft.toml: no files")? {
            let p = str_at(f, &["path"]);
            // verify_craft rejects unsafe paths too; refuse before writing anything.
            if p.is_empty() || p.starts_with('/') || p.split('/').any(|s| s == ".." || s.is_empty()) {
                return Err(format!("{p}: unsafe path"));
            }
            crate::write_atomic(&tmp.join(p), &src.get(&format!("{base}/{p}"))?)?;
        }
        verify_craft(&Dir::new(&tmp), ".", &hash, &base_hash)?;
        let names: Vec<String> = entry.get("receipts").and_then(|r| r.arr()).unwrap_or(&[]).iter().filter_map(|x| x.str()).map(String::from).collect();
        if names.is_empty() {
            return Err("the hub lists no receipts for this craft".into());
        }
        for n in &names {
            if n.contains('/') || !n.ends_with(".json") {
                return Err(format!("{n}: bad receipt name"));
            }
            let r = src.get_json(&format!("{base}/receipts/{n}"))?;
            check_receipt_impl(&r, &hash, &base_hash, std::slice::from_ref(&pin.public_key), Some(&pin.hub)).map_err(|e| format!("receipt {n}: {e}"))?;
            crate::write_json(&tmp.join("receipts").join(n), &r)?;
        }
        Ok(())
    })();
    if let Err(e) = res {
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(e);
    }
    let dest = dest_parent.join(&folder);
    let backup = dest_parent.join(format!(".{folder}.old-{}", new_id()));
    let had_dest = dest.exists();
    if had_dest {
        std::fs::rename(&dest, &backup).map_err(|e| format!("{}: keeping old copy: {e}", dest.display()))?;
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        if had_dest {
            let _ = std::fs::rename(&backup, &dest);
        }
        let _ = std::fs::remove_dir_all(&tmp);
        return Err(format!("{}: {e}", dest.display()));
    }
    if had_dest {
        let _ = std::fs::remove_dir_all(&backup);
    }
    Ok(dest)
}

fn dir_prefix(hex: &str) -> String {
    format!("crafts/{hex}/craft")
}

/// Crafts the bundle's live epoch mounts that the hub has since revoked.
pub fn revoked_in_bundle(bundle: &Path, src: &Source, trusted: &[String]) -> Result<Vec<(String, String, String)>, String> {
    let pin = pinned(src, trusted)?;
    let idx = index_doc(src, &pin)?;
    let list = revoked_doc(src, &pin, &idx)?;
    let live = soma_core::bundle::open(&Dir::new(bundle))?;
    Ok(live.crafts.iter().filter_map(|c| list.iter().find(|(h, _)| *h == c.hash).map(|(h, why)| (c.name.clone(), h.clone(), why.clone()))).collect())
}

/// A receipt file's verdict for display.
pub fn describe_receipt(path: &Path, trusted: &[String]) -> String {
    match read_json(path) {
        Ok(r) => {
            let who = sign::verify(&r).unwrap_or_else(|e| format!("unsigned/invalid ({e})"));
            let trust = if trusted.contains(&who) { "trusted" } else { "untrusted" };
            format!("{} {} level={} passed={:?} by {who} ({trust})", path.display(), str_at(&r, &["suite", "id"]), str_at(&r, &["attestation", "level"]), r.get("gate").and_then(|g| g.get("passed")).and_then(|p| p.bool()))
        }
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{obj, s, write_json};
    use ed25519_dalek::SigningKey;

    #[test]
    fn index_and_revocation_are_pinned_to_hub_json_key_and_id() {
        let root = std::env::temp_dir().join(format!("soma-hub-pull-{}", soma_core::host::new_id()));
        let key = SigningKey::from_bytes(&[3u8; 32]);
        let other = SigningKey::from_bytes(&[4u8; 32]);
        let pk = sign::public_key_string(&key);
        let other_pk = sign::public_key_string(&other);
        write_json(&root.join("hub.json"), &obj(vec![("hub", s("h")), ("public_key", s(pk.clone()))])).unwrap();
        let src = Source::Dir(root.clone());
        let trusted = vec![pk.clone(), other_pk.clone()];
        let docs = |signer: &SigningKey, schema: &str, hub: &str, issued: &str| {
            let mut d = if schema == crate::store::INDEX_SCHEMA {
                obj(vec![
                    ("schema", s(schema)),
                    ("hub", s(hub)),
                    ("issued_at", s(issued)),
                    ("crafts", Value::Arr(vec![])),
                ])
            } else {
                obj(vec![
                    ("schema", s(schema)),
                    ("hub", s(hub)),
                    ("issued_at", s(issued)),
                    ("revoked", Value::Arr(vec![])),
                ])
            };
            sign::sign(&mut d, signer).unwrap();
            d
        };

        // Trusted but not the key hub.json pins.
        write_json(&root.join("index.json"), &docs(&other, crate::store::INDEX_SCHEMA, "h", "2026-12-05T00:00:10Z")).unwrap();
        assert!(index(&src, &trusted).unwrap_err().contains("not a trusted key"));
        // Signed by the pinned key but for another hub id.
        write_json(&root.join("index.json"), &docs(&key, crate::store::INDEX_SCHEMA, "evil", "2026-12-05T00:00:10Z")).unwrap();
        assert!(index(&src, &trusted).unwrap_err().contains("hub id"));
        write_json(&root.join("index.json"), &docs(&key, crate::store::INDEX_SCHEMA, "h", "2026-12-05T00:00:10Z")).unwrap();
        // Old revocation list next to a newer index is stale.
        write_json(&root.join("revoked.json"), &docs(&key, crate::store::REVOKED_SCHEMA, "h", "2026-12-05T00:00:00Z")).unwrap();
        assert!(revoked(&src, &trusted).unwrap_err().contains("stale"));
        write_json(&root.join("revoked.json"), &docs(&key, crate::store::REVOKED_SCHEMA, "h", "2026-12-05T00:00:10Z")).unwrap();
        assert!(revoked(&src, &trusted).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }
}
