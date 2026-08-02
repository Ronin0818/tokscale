use std::fs;
use std::path::{Path, PathBuf};

use tokscale_core::scanner::ScannerSettings;
use tokscale_core::{parse_local_clients, ClientId, LocalParseOptions};

fn write_reasonix_session(home: &Path, session_name: &str, lines: &[&str], meta: Option<&str>) -> PathBuf {
    let session_dir = home
        .join(".reasonix")
        .join("projects")
        .join("ws-encoded");
    fs::create_dir_all(&session_dir).unwrap();
    let path = session_dir.join(format!("{session_name}.jsonl"));
    fs::write(&path, lines.join("\n") + "\n").unwrap();
    if let Some(meta) = meta {
        fs::write(format!("{}.meta", path.display()), meta).unwrap();
    }
    path
}

fn reasonix_options(home: &Path) -> LocalParseOptions {
    LocalParseOptions {
        home_dir: Some(home.to_str().unwrap().to_string()),
        use_env_roots: false,
        clients: Some(vec!["reasonix".to_string()]),
        since: None,
        until: None,
        year: None,
        scanner_settings: ScannerSettings::default(),
    }
}

#[test]
fn test_reasonix_parse_local_clients_reads_persisted_usage() {
    let home_dir = tempfile::TempDir::new().unwrap();
    let home = home_dir.path();
    write_reasonix_session(
        home,
        "20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab",
        &[
            r#"{"role":"user","content":"hi"}"#,
            r#"{"role":"assistant","content":"ok","usage":{"promptTokens":1000,"completionTokens":200,"totalTokens":1200,"cacheHitTokens":700,"cacheMissTokens":300,"reasoningTokens":50,"finishReason":"tool_calls"}}"#,
        ],
        Some(r#"{"id":"s1","model":"deepseek-flash/deepseek-v4-flash","mode":"yolo"}"#),
    );

    let parsed = parse_local_clients(reasonix_options(home)).unwrap();
    assert_eq!(
        parsed.counts.get(ClientId::Reasonix),
        1,
        "reasonix should attribute exactly the assistant usage row"
    );
    assert_eq!(parsed.messages.len(), 1);
    assert_eq!(parsed.messages[0].client, "reasonix");
    assert_eq!(parsed.messages[0].model_id, "deepseek-v4-flash");
    assert_eq!(parsed.messages[0].provider_id, "deepseek");
	assert_eq!(parsed.messages[0].input, 1000);
	assert_eq!(parsed.messages[0].output, 200);
	assert_eq!(parsed.messages[0].cache_read, 700);
	assert_eq!(parsed.messages[0].cache_write, 300);
	assert_eq!(parsed.messages[0].reasoning, 50);
}

#[test]
fn test_reasonix_sidecars_are_not_parsed_twice() {
    let home_dir = tempfile::TempDir::new().unwrap();
    let home = home_dir.path();
    let session_dir = home
        .join(".reasonix")
        .join("projects")
        .join("ws-encoded");
    fs::create_dir_all(&session_dir).unwrap();
    let usage = r#"{"role":"assistant","content":"ok","usage":{"promptTokens":10,"completionTokens":10,"totalTokens":20,"cacheHitTokens":0,"cacheMissTokens":10}}"#;
    // Primary transcript plus the event-log and conflict sidecars that live
    // next to it. Only the primary may count.
    fs::write(
        session_dir.join("20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.jsonl"),
        format!("{usage}\n"),
    )
    .unwrap();
    fs::write(
        session_dir.join("20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.events.jsonl"),
        format!("{usage}\n"),
    )
    .unwrap();
    fs::write(
        session_dir.join("20260801-131600.704546800-deepseek-v4-flash-89832b5c93ab.conflicts.jsonl"),
        format!("{usage}\n"),
    )
    .unwrap();

    let parsed = parse_local_clients(reasonix_options(home)).unwrap();
    assert_eq!(parsed.counts.get(ClientId::Reasonix), 1);
    assert_eq!(parsed.messages.len(), 1);
}
