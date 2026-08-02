//! Reasonix session parser
//!
//! Reasonix stores per-workspace session transcripts under the reasonix home:
//! `$REASONIX_HOME/projects/<workspace>/sessions/<session>.jsonl` (default home:
//! `%APPDATA%/reasonix` on Windows, `~/.reasonix` elsewhere). Each line is a
//! JSON message (`{"role":"assistant","content":"…","usage":{…},…}`). Since
//! Reasonix started persisting provider usage on assistant messages, the
//! `usage` object carries real token numbers:
//! `{"promptTokens":N,"completionTokens":N,"totalTokens":N,"cacheHitTokens":N,"cacheMissTokens":N,"reasoningTokens":N,"finishReason":"…"}`.
//!
//! The primary `<session>.jsonl` checkpoint holds the full transcript, so the
//! `.events.jsonl` (append/replace event log) and `.conflicts.jsonl` sidecars
//! are deliberately skipped to avoid double counting.

use super::utils::file_modified_timestamp_ms;
use super::UnifiedMessage;
use crate::{provider_identity, TokenBreakdown};
use chrono::{NaiveDateTime, TimeZone, Utc};
use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn parse_reasonix_file(path: &Path) -> Vec<UnifiedMessage> {
    if !is_primary_transcript(path) {
        return Vec::new();
    }
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => return Vec::new(),
    };

    let session_id = session_id_from_path(path);
    let default_timestamp =
        session_timestamp_from_path(path).unwrap_or_else(|| file_modified_timestamp_ms(path));
    let model = model_from_meta(path).or_else(|| model_from_path(path));

    let mut messages = Vec::new();
    for line in BufReader::new(file).lines() {
        let Ok(line) = line else {
            continue;
        };
        // Cheap pre-filter before paying for JSON parsing.
        if !line.contains("\"usage\"") {
            continue;
        }
        let Ok(value) = serde_json::from_str::<Value>(&line) else {
            continue;
        };
        if value.get("role").and_then(Value::as_str) != Some("assistant") {
            continue;
        }
        let Some(usage) = value.get("usage") else {
            continue;
        };
        let tokens = tokens_from_usage(usage);
        if tokens.total() == 0 {
            continue;
        }
        let Some(model_id) = model.as_deref() else {
            continue;
        };
        let provider_id = provider_identity::inferred_provider_from_model(model_id)
            .map(str::to_string)
            .unwrap_or_else(|| "reasonix".to_string());
        let mut message = UnifiedMessage::new(
            "reasonix",
            model_id,
            provider_id,
            &session_id,
            default_timestamp,
            tokens.clone(),
            0.0,
        );
        // Crash-recovery forks (`-recovery-<hash>.jsonl`) copy the parent
        // transcript before appending their new turns, so the same usage row
        // appears in both files. Content-derived dedup keys collapse the
        // overlap across files via `should_keep_deduped_message`. The key uses
        // the *base* session id (recovery suffix stripped) so the fork and its
        // parent share keys for the rows they have in common.
        message.dedup_key = Some(format!(
            "reasonix:{}:{default_timestamp}:{model_id}:{}:{}:{}:{}:{}",
            base_session_id(&session_id),
            tokens.input, tokens.output, tokens.cache_read, tokens.cache_write, tokens.reasoning
        ));
        messages.push(message);
    }

    if messages.is_empty() {
        // Pre-usage builds did not inline usage on messages, but every session
        // still carries an aggregate in `<session>.jsonl.telemetry.json`'s
        // `usage` field. Read it as a session-level fallback so historical
        // sessions are not silently zeroed. Recovery forks overlap the parent
        // transcript, so only primary (non-recovery) transcripts feed this
        // fallback.
        if let Some(aggregate) = telemetry_usage(path, &session_id, default_timestamp, model.as_deref()) {
            messages.push(aggregate);
        }
    }

    messages
}

/// Reads the per-session aggregate usage from `<session>.jsonl.telemetry.json`
/// (field `usage`, written by every Reasonix build since the telemetry file
/// existed). Returns one aggregated `UnifiedMessage` per session; `None` when
/// the file is missing, malformed, carries no usage, or no model is known.
fn telemetry_usage(
    path: &Path,
    session_id: &str,
    timestamp: i64,
    model: Option<&str>,
) -> Option<UnifiedMessage> {
    let name = path.file_name().and_then(|name| name.to_str())?;
    if name.contains("-recovery-") {
        return None;
    }
    let Some(model_id) = model else {
        return None;
    };
    let telemetry_path = format!("{}.telemetry.json", path.display());
    let content = std::fs::read_to_string(&telemetry_path).ok()?;
    let value: Value = serde_json::from_str(&content).ok()?;
    let usage = value.get("usage")?;
    let tokens = tokens_from_usage(usage);
    if tokens.total() == 0 {
        return None;
    }
    let provider_id = provider_identity::inferred_provider_from_model(model_id)
        .map(str::to_string)
        .unwrap_or_else(|| "reasonix".to_string());
    let mut message = UnifiedMessage::new(
        "reasonix",
        model_id,
        provider_id,
        session_id,
        timestamp,
        tokens,
        0.0,
    );
    if let Some(count) = number_opt_field(usage, "requestCount").filter(|count| *count > 1) {
        message.message_count = count as i32;
    }
    Some(message)
}

/// A primary transcript is `<session>.jsonl` — not the `.events.jsonl` event
/// log or a `.conflicts.jsonl` sidecar, both of which would double count the
/// same session's tokens.
fn is_primary_transcript(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    name.ends_with(".jsonl") && !name.ends_with(".events.jsonl") && !name.ends_with(".conflicts.jsonl")
}

/// Session id is the transcript stem (e.g. `20260801-131600.704546800-deepseek-v4-flash-…`),
/// matching what Reasonix shows in its own sessions list.
fn session_id_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("unknown")
        .to_string()
}

/// The base session id strips a trailing `-recovery-<hex>` fork suffix so a
/// recovery transcript and its parent share one identity for dedup purposes.
fn base_session_id(session_id: &str) -> &str {
    if let Some(idx) = session_id.rfind("-recovery-") {
        let tail = &session_id[idx + "-recovery-".len()..];
        if is_hex_tail(tail) {
            return &session_id[..idx];
        }
    }
    session_id
}

/// Reasonix names transcripts `<YYYYMMDD>-<HHMMSS>.<nanos>-<model>-<session-id>[…].jsonl`
/// with the timestamp in UTC. Parse the leading timestamp as the session anchor.
fn session_timestamp_from_path(path: &Path) -> Option<i64> {
    let stem = session_id_from_path(path);
    let (date, rest) = stem.split_once('-')?;
    if date.len() != 8 || !date.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let (time, _rest) = rest.split_once('.')?;
    if time.len() != 6 || !time.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let naive = NaiveDateTime::parse_from_str(&format!("{date}{time}"), "%Y%m%d%H%M%S").ok()?;
    Some(Utc.from_utc_datetime(&naive).timestamp_millis())
}

/// The per-session `<session>.jsonl.meta` sidecar records the resolved model
/// (e.g. `"model":"deepseek-flash/deepseek-v4-flash"`). Prefer it over the
/// filename because recovery forks and model switches are not reflected in the
/// name. Returns the last path segment (`deepseek-v4-flash`) so pricing lookup
/// sees a plain model id.
fn model_from_meta(path: &Path) -> Option<String> {
    let meta_path = format!("{}.meta", path.display());
    let content = std::fs::read_to_string(&meta_path).ok()?;
    let value: Value = serde_json::from_str(&content).ok()?;
    let model = value.get("model")?.as_str()?;
    if model.is_empty() {
        return None;
    }
    Some(
        model
            .rsplit('/')
            .next()
            .unwrap_or(model)
            .to_string(),
    )
}

/// Fallback model extraction from the transcript name. Reasonix names
/// transcripts `<YYYYMMDD>-<HHMMSS>.<nanos>-<model>-<session-id>[-<session-id>][-recovery-<hash>].jsonl`.
/// Strip the timestamp prefix, an optional `-recovery-<hex>` tail, and any
/// trailing `-<hex>` session-id segments, leaving the model segment
/// (`deepseek-v4-flash`). A hex-only tail rule keeps model names that contain
/// digits (`deepseek-v4-flash`) intact because they also contain non-hex
/// letters.
fn model_from_path(path: &Path) -> Option<String> {
    let stem = session_id_from_path(path);
    let date_len = 8usize;
    let time_len = 6usize;
    let prefix = stem.get(..date_len)?;
    if !prefix.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let time = stem.get(date_len + 1..date_len + 1 + time_len)?;
    if !time.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let after = stem.get(date_len + 1 + time_len + 1..)?;
    let nanos_len = after.find('-')?;
    let after = after.get(nanos_len + 1..)?;

    let mut cleaned = after;
    if let Some(idx) = cleaned.rfind("-recovery-") {
        let tail = &cleaned[idx + "-recovery-".len()..];
        if is_hex_tail(tail) {
            cleaned = &cleaned[..idx];
        }
    }
    let mut end = cleaned.len();
    while let Some(tail_start) = cleaned[..end].rfind('-') {
        let tail = &cleaned[tail_start + 1..end];
        if is_hex_tail(tail) {
            end = tail_start;
        } else {
            break;
        }
    }
    let model = cleaned[..end].trim_end_matches('-');
    if model.is_empty() {
        None
    } else {
        Some(model.to_string())
    }
}

fn is_hex_tail(s: &str) -> bool {
    !s.is_empty() && s.len() <= 40 && s.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// Map Reasonix usage to the shared breakdown. `promptTokens` is the full
/// prompt count including cached parts (OpenAI semantics), so `input` holds
/// the total while `cache_read`/`cache_write` break it down — the same
/// convention as the Claude Code parser.
fn tokens_from_usage(usage: &Value) -> TokenBreakdown {
    TokenBreakdown {
        input: number_field(usage, "promptTokens"),
        output: number_field(usage, "completionTokens"),
        cache_read: number_field(usage, "cacheHitTokens"),
        cache_write: number_field(usage, "cacheMissTokens"),
        reasoning: number_field(usage, "reasoningTokens"),
    }
}

fn number_field(value: &Value, field: &str) -> i64 {
    number_opt_field(value, field).unwrap_or(0)
}

fn number_opt_field(value: &Value, field: &str) -> Option<i64> {
    value
        .get(field)
        .and_then(|value| {
            value
                .as_i64()
                .or_else(|| value.as_u64().map(|v| v.min(i64::MAX as u64) as i64))
        })
        .map(|value| value.max(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    const SAMPLE_MODEL: &str = "deepseek-flash/deepseek-v4-flash";

    fn write_session(dir: &TempDir, name: &str, lines: &[&str], meta: Option<&str>) -> std::path::PathBuf {
        let path = dir.path().join(name);
        let mut file = std::fs::File::create(&path).unwrap();
        for line in lines {
            writeln!(file, "{line}").unwrap();
        }
        if let Some(meta) = meta {
            std::fs::write(format!("{}.meta", path.display()), meta).unwrap();
        }
        path
    }

    fn assistant_with_usage(prompt: i64, completion: i64, hit: i64, miss: i64, reasoning: i64) -> String {
        format!(
            "{{\"role\":\"assistant\",\"content\":\"ok\",\"usage\":{{\"promptTokens\":{prompt},\"completionTokens\":{completion},\"totalTokens\":{},\"cacheHitTokens\":{hit},\"cacheMissTokens\":{miss},\"reasoningTokens\":{reasoning},\"finishReason\":\"tool_calls\"}}}}",
            prompt + completion
        )
    }

    #[test]
    fn parses_assistant_usage_into_unified_messages() {
        let dir = TempDir::new().unwrap();
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[
                r#"{"role":"user","content":"hi"}"#,
                &assistant_with_usage(1000, 200, 700, 300, 50),
                &assistant_with_usage(1200, 300, 800, 400, 0),
            ],
            Some(&format!(r#"{{"id":"s1","model":"{SAMPLE_MODEL}","mode":"yolo"}}"#)),
        );

        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 2);

        assert_eq!(messages[0].client, "reasonix");
        assert_eq!(messages[0].model_id, "deepseek-v4-flash");
        assert_eq!(messages[0].provider_id, "deepseek");
        assert_eq!(messages[0].session_id, "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab");
        assert_eq!(messages[0].tokens.input, 1000);
        assert_eq!(messages[0].tokens.output, 200);
        assert_eq!(messages[0].tokens.cache_read, 700);
        assert_eq!(messages[0].tokens.cache_write, 300);
        assert_eq!(messages[0].tokens.reasoning, 50);
        // Second usage row: reasoning falls back to 0 when omitted.
        assert_eq!(messages[1].tokens.input, 1200);
        assert_eq!(messages[1].tokens.output, 300);
        assert_eq!(messages[1].tokens.reasoning, 0);
    }

    #[test]
    fn skips_sidecars_and_messages_without_usage() {
        let dir = TempDir::new().unwrap();
        let primary = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[
                &assistant_with_usage(10, 10, 0, 10, 0),
                r#"{"role":"assistant","content":"no usage row"}"#,
            ],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        // Event-log and conflict sidecars must not be parsed as sessions.
        let events = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.events.jsonl",
            &[&assistant_with_usage(999, 999, 0, 999, 0)],
            None,
        );
        let conflicts = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.conflicts.jsonl",
            &[&assistant_with_usage(777, 777, 0, 777, 0)],
            None,
        );

        assert_eq!(parse_reasonix_file(&events).len(), 0);
        assert_eq!(parse_reasonix_file(&conflicts).len(), 0);
        assert_eq!(parse_reasonix_file(&primary).len(), 1);
    }

    #[test]
    fn falls_back_to_filename_model_when_meta_missing() {
        let dir = TempDir::new().unwrap();
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-pro-89832b5c93ab-recovery-e487c86298af9ff7.jsonl",
            &[&assistant_with_usage(5, 5, 0, 5, 0)],
            None,
        );
        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].model_id, "deepseek-v4-pro");
        assert_eq!(messages[0].provider_id, "deepseek");
    }

    #[test]
    fn reads_session_aggregate_usage_from_telemetry_when_no_inline_usage() {
        let dir = TempDir::new().unwrap();
        // Legacy pre-usage transcript: no inline `usage` on messages, but the
        // session aggregate lives in the telemetry sidecar.
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[
                r#"{"role":"user","content":"hi"}"#,
                r#"{"role":"assistant","content":"ok","tool_calls":[]}"#,
            ],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        std::fs::write(
            format!("{}.telemetry.json", path.display()),
            r#"{"version":2,"usage":{"promptTokens":100000,"completionTokens":2000,"totalTokens":102000,"reasoningTokens":500,"cacheHitTokens":90000,"cacheMissTokens":10000,"requestCount":42,"elapsedMs":1234}}"#,
        )
        .unwrap();

        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 1, "telemetry fallback should emit one aggregate");
        assert_eq!(messages[0].model_id, "deepseek-v4-flash");
        assert_eq!(messages[0].tokens.input, 100000);
        assert_eq!(messages[0].tokens.output, 2000);
        assert_eq!(messages[0].tokens.cache_read, 90000);
        assert_eq!(messages[0].tokens.cache_write, 10000);
        assert_eq!(messages[0].tokens.reasoning, 500);
        assert_eq!(messages[0].message_count, 42);
    }

    #[test]
    fn inline_usage_wins_over_telemetry_aggregate() {
        let dir = TempDir::new().unwrap();
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[&assistant_with_usage(10, 10, 0, 10, 0)],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        // Even with a telemetry sidecar present, inline usage is authoritative
        // and the aggregate must not be added on top.
        std::fs::write(
            format!("{}.telemetry.json", path.display()),
            r#"{"version":2,"usage":{"promptTokens":999,"completionTokens":999,"totalTokens":1998,"requestCount":3}}"#,
        )
        .unwrap();

        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].tokens.input, 10);
        assert_eq!(messages[0].tokens.output, 10);
    }

    #[test]
    fn recovery_fork_does_not_emit_telemetry_aggregate() {
        let dir = TempDir::new().unwrap();
        // Recovery forks overlap the parent transcript; their aggregate must
        // not double-count, so telemetry fallback is skipped for them.
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab-recovery-e487c86298af9ff7.jsonl",
            &[r#"{"role":"assistant","content":"ok"}"#],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        std::fs::write(
            format!("{}.telemetry.json", path.display()),
            r#"{"version":2,"usage":{"promptTokens":999,"completionTokens":999,"totalTokens":1998,"requestCount":3}}"#,
        )
        .unwrap();

        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 0, "recovery fork must not count its aggregate");
    }

    #[test]
    fn inline_usage_rows_carry_content_derived_dedup_keys() {
        let dir = TempDir::new().unwrap();
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[
                &assistant_with_usage(1000, 200, 700, 300, 50),
                &assistant_with_usage(1200, 300, 800, 400, 0),
            ],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 2);
        let keys: Vec<&str> = messages
            .iter()
            .map(|m| m.dedup_key.as_deref().unwrap_or(""))
            .collect();
        assert_ne!(keys[0], keys[1], "distinct usage rows need distinct dedup keys");
        assert!(keys[0].starts_with("reasonix:"), "key: {}", keys[0]);
    }

    #[test]
    fn timestamp_parses_utc_from_name() {
        let dir = TempDir::new().unwrap();
        let path = write_session(
            &dir,
            "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl",
            &[&assistant_with_usage(1, 1, 0, 1, 0)],
            Some(&format!(r#"{{"model":"{SAMPLE_MODEL}"}}"#)),
        );
        let messages = parse_reasonix_file(&path);
        assert_eq!(messages.len(), 1);
        // 2026-08-01 13:16:00 UTC
        assert_eq!(messages[0].timestamp, 1785_590_160_000);
    }
}
