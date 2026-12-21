/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Command-line entrypoint for interactive `flare code` TUI and headless `flare code exec`.

use std::{
    ffi::OsString,
    fs,
    io::{self, Write},
    net::IpAddr,
    path::{Path, PathBuf},
    process::ExitCode,
};

use clap::{Args, Parser, Subcommand};
use serde::Deserialize;
use tokio::sync::watch;

use crate::{
    AgentSession, AnswerFormat, AutoAllowApproval, AutoDenyApproval, HarnessConfig,
    client::{
        AI_GATEWAY_SERVICE_TYPE, DEFAULT_LOOPBACK_URL, DEFAULT_MDNS_DISCOVERY_TIMEOUT,
        StartupServerSelection, discover_servers, select_startup_server,
    },
    theme::TuiPreferences,
    tui,
};

#[derive(Debug, Parser)]
#[command(
    name = "flare code",
    version,
    about = "Native Rust coding agent for Flare ContinuationService servers"
)]
struct Cli {
    /// Optional path to a Flare configuration file (reads `[server]` connection defaults if present).
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    /// Explicit Flare server URL (skips loopback probe and mDNS discovery).
    #[arg(long, global = true)]
    url: Option<String>,

    /// Bearer API key for authenticated Flare servers.
    #[arg(long, global = true)]
    api_key: Option<String>,

    /// Allow flagged shell commands and out-of-repo file operations without prompting.
    #[arg(long, global = true)]
    allow_unsafe: bool,

    /// Skip the repository's `AGENTS.md` guidance when composing the system prompt.
    #[arg(long, global = true)]
    no_agents_md: bool,

    /// Repository root directory (defaults to the current working directory).
    #[arg(long, global = true)]
    repo: Option<PathBuf>,

    /// Resume a saved session ID for this repository.
    #[arg(long)]
    resume: Option<String>,

    /// Optional initial prompt submitted immediately on interactive launch.
    prompt: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single non-interactive agent turn and exit.
    Exec(ExecArgs),
}

#[derive(Debug, Args)]
struct ExecArgs {
    /// Emit structured newline-delimited JSON `AgentEvent` records to stdout.
    #[arg(long)]
    json: bool,

    /// Path to a JSON Schema file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_lark")]
    output_schema: Option<PathBuf>,

    /// Path to a Lark grammar file constraining the final assistant answer.
    #[arg(long, conflicts_with = "output_schema")]
    output_lark: Option<PathBuf>,

    /// Resume a saved session ID before running this prompt.
    #[arg(long)]
    resume: Option<String>,

    /// Task prompt to execute.
    prompt: String,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct FlareConfigSubset {
    server: ServerConfigSubset,
}

#[derive(Default, Deserialize)]
#[serde(default)]
struct ServerConfigSubset {
    host: Option<IpAddr>,
    port: Option<u16>,
    api_key: Option<String>,
    api_key_file: Option<String>,
}

fn read_config_defaults(path: &Path) -> (Option<String>, Option<String>) {
    let Ok(raw) = fs::read_to_string(path) else {
        return (None, None);
    };
    let Ok(parsed) = toml::from_str::<FlareConfigSubset>(&raw) else {
        return (None, None);
    };
    let url = parsed.server.port.map(|port| {
        let host = match parsed.server.host {
            Some(IpAddr::V4(v4)) if !v4.is_unspecified() => v4.to_string(),
            Some(IpAddr::V6(v6)) if !v6.is_unspecified() => format!("[{v6}]"),
            _ => "127.0.0.1".to_owned(),
        };
        format!("http://{host}:{port}")
    });
    let api_key = parsed
        .server
        .api_key
        .filter(|k| !k.trim().is_empty())
        .or_else(|| {
            parsed
                .server
                .api_key_file
                .as_deref()
                .and_then(|file| fs::read_to_string(file).ok())
                .map(|s| s.trim().to_owned())
                .filter(|k| !k.is_empty())
        });
    (url, api_key)
}

fn build_harness_config(
    cli: &Cli,
    resume_override: Option<String>,
) -> Result<HarnessConfig, String> {
    let repo_root = match &cli.repo {
        Some(path) => path.clone(),
        None => std::env::current_dir().map_err(|err| format!("failed to read cwd: {err}"))?,
    };
    let (cfg_url, cfg_api_key) = cli
        .config
        .as_deref()
        .map(read_config_defaults)
        .unwrap_or((None, None));

    let mut config = HarnessConfig::new(repo_root);
    config.server_url = cli.url.clone().or(cfg_url);
    config.api_key = cli.api_key.clone().or(cfg_api_key);
    config.resume_session_id = resume_override.or_else(|| cli.resume.clone());
    config.allow_unsafe = cli.allow_unsafe;
    config.load_agents_md = !cli.no_agents_md;
    Ok(config)
}

async fn run_exec(cli: &Cli, args: &ExecArgs) -> ExitCode {
    let answer_format = if let Some(schema_path) = &args.output_schema {
        match fs::read_to_string(schema_path) {
            Ok(text) => AnswerFormat::JsonSchema(text),
            Err(err) => {
                eprintln!(
                    "flare code: failed to read --output-schema {}: {err}",
                    schema_path.display()
                );
                return ExitCode::from(2);
            }
        }
    } else if let Some(lark_path) = &args.output_lark {
        match fs::read_to_string(lark_path) {
            Ok(text) => AnswerFormat::Lark(text),
            Err(err) => {
                eprintln!(
                    "flare code: failed to read --output-lark {}: {err}",
                    lark_path.display()
                );
                return ExitCode::from(2);
            }
        }
    } else {
        AnswerFormat::None
    };

    let config = match build_harness_config(cli, args.resume.clone()) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    let mut session = match AgentSession::connect(config).await {
        Ok(session) => session,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    let (cancel_tx, cancel_rx) = watch::channel(false);
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = cancel_tx.send(true);
        }
    });

    let emit_json = args.json;
    let approval: &dyn crate::ApprovalHandler = if cli.allow_unsafe {
        &AutoAllowApproval
    } else {
        &AutoDenyApproval
    };

    let outcome = session
        .run_turn(
            &args.prompt,
            answer_format,
            cancel_rx,
            move |event| {
                if emit_json
                    && let Ok(line) = serde_json::to_string(&event)
                {
                    let mut stdout = io::stdout().lock();
                    let _ = writeln!(stdout, "{line}");
                    let _ = stdout.flush();
                }
            },
            approval,
        )
        .await;

    match outcome {
        Ok(result) => {
            if !emit_json && !result.text.is_empty() {
                let mut stdout = io::stdout().lock();
                let _ = writeln!(stdout, "{}", result.text);
                let _ = stdout.flush();
            }
            if result.cancelled {
                eprintln!("flare code: turn cancelled");
                ExitCode::from(130)
            } else if result.denied_unsafe_action {
                eprintln!(
                    "flare code: unsafe action denied (pass --allow-unsafe to allow automatically)"
                );
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(err) => {
            eprintln!("flare code: {err}");
            ExitCode::from(1)
        }
    }
}

async fn run_interactive(cli: &Cli) -> ExitCode {
    let mut config = match build_harness_config(cli, None) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };
    // Saved interactive TUI preferences fill defaults while explicit CLI flags win.
    let mut prefs = TuiPreferences::load_default();
    if !cli.allow_unsafe && prefs.auto_approve_all {
        config.allow_unsafe = true;
    }
    if !cli.no_agents_md && !prefs.load_agents_md {
        config.load_agents_md = false;
    }
    config.compaction_threshold = prefs.clamped_compaction_threshold();

    let explicit_server = config
        .server_url
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    let mut discovered_name: Option<String> = None;

    if !explicit_server {
        let discovered =
            discover_servers(config.api_key.as_deref(), DEFAULT_MDNS_DISCOVERY_TIMEOUT).await;
        match select_startup_server(
            &discovered,
            prefs.last_server_url.as_deref(),
            prefs.last_server_name.as_deref(),
            prefs.last_server_model.as_deref(),
        ) {
            StartupServerSelection::Selected(srv) => {
                config.server_url = Some(srv.url);
                discovered_name = Some(srv.name);
            }
            StartupServerSelection::Multiple(servers) => {
                match tui::run_startup_server_picker(
                    servers,
                    prefs.palette(),
                    config.api_key.clone(),
                )
                .await
                {
                    Ok(Some(chosen)) => {
                        config.server_url = Some(chosen.url);
                        discovered_name = Some(chosen.name);
                    }
                    Ok(None) => return ExitCode::SUCCESS,
                    Err(err) => {
                        eprintln!("flare code: {err}");
                        return ExitCode::from(1);
                    }
                }
            }
            StartupServerSelection::NoneFound => {
                eprintln!(
                    "flare code: {DEFAULT_LOOPBACK_URL}/health was unreachable and no {AI_GATEWAY_SERVICE_TYPE} services were found; pass --url <URL>"
                );
                return ExitCode::from(1);
            }
        }
    }

    let session = match AgentSession::connect(config).await {
        Ok(session) => session,
        Err(err) => {
            eprintln!("flare code: {err}");
            return ExitCode::from(1);
        }
    };

    // Remember the connected `(server, model)` when selected via discovery so future runs
    // reconnect straight to it as long as that server is still advertising the same model.
    if !explicit_server {
        prefs.last_server_url = Some(session.client().base_url().to_owned());
        prefs.last_server_name = discovered_name;
        prefs.last_server_model = Some(session.capabilities().model_id.clone());
        let _ = prefs.save_default();
    }

    match tui::run_tui(session, cli.prompt.clone()).await {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("flare code: {err}");
            ExitCode::from(1)
        }
    }
}

/// Builds the full `argv` passed to `flare code`, prepending `"flare code"` and forwarding any
/// top-level `flare --config <PATH>` option.
pub fn build_subcommand_argv(config: Option<&Path>, args: &[OsString]) -> Vec<OsString> {
    let mut argv = Vec::with_capacity(args.len() + 3);
    argv.push(OsString::from("flare code"));
    if let Some(path) = config {
        argv.push(OsString::from("--config"));
        argv.push(path.as_os_str().to_owned());
    }
    argv.extend(args.iter().cloned());
    argv
}

/// Executes `flare code` in-process from an explicit `flare` top-level `--config` path and
/// trailing subcommand arguments.
pub fn run_for_flare_cli(config: Option<&Path>, args: &[OsString]) -> ExitCode {
    let argv = build_subcommand_argv(config, args);
    run_from_args(argv)
}

/// Parses CLI arguments and runs the interactive TUI or `exec` subcommand on a Tokio runtime.
pub fn run_from_args<I, T>(args: I) -> ExitCode
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let cli = Cli::parse_from(args);
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(err) => {
            eprintln!("flare code: failed to start async runtime: {err}");
            return ExitCode::from(1);
        }
    };
    runtime.block_on(async move {
        match &cli.command {
            Some(Commands::Exec(args)) => run_exec(&cli, args).await,
            None => run_interactive(&cli).await,
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clap_accepts_global_config_flag_and_exec_subcommand() {
        let tui_cli = Cli::try_parse_from([
            "flare code",
            "--config",
            "/tmp/flare.toml",
            "--url",
            "http://127.0.0.1:8000",
            "--resume",
            "s-123",
            "Inspect lib.rs",
        ])
        .expect("parse TUI args");
        assert_eq!(tui_cli.config.as_deref(), Some(Path::new("/tmp/flare.toml")));
        assert_eq!(tui_cli.resume.as_deref(), Some("s-123"));
        assert_eq!(tui_cli.prompt.as_deref(), Some("Inspect lib.rs"));

        let exec_cli = Cli::try_parse_from([
            "flare code",
            "--config",
            "/tmp/flare.toml",
            "exec",
            "--json",
            "--output-schema",
            "schema.json",
            "--allow-unsafe",
            "Fix tests",
        ])
        .expect("parse exec args");
        assert_eq!(exec_cli.config.as_deref(), Some(Path::new("/tmp/flare.toml")));
        assert!(exec_cli.allow_unsafe);
        match exec_cli.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.output_schema.as_deref(), Some(Path::new("schema.json")));
                assert_eq!(args.prompt, "Fix tests");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn build_subcommand_argv_prepends_config_and_preserves_trailing_args() {
        let argv = build_subcommand_argv(
            Some(Path::new("/tmp/flare.toml")),
            &[OsString::from("exec"), OsString::from("--json"), OsString::from("hello")],
        );
        let parsed = Cli::try_parse_from(&argv).expect("parse forwarded flare code argv");
        assert_eq!(parsed.config.as_deref(), Some(Path::new("/tmp/flare.toml")));
        match parsed.command {
            Some(Commands::Exec(args)) => {
                assert!(args.json);
                assert_eq!(args.prompt, "hello");
            }
            other => panic!("expected Exec subcommand, got {other:?}"),
        }
    }

    #[test]
    fn config_defaults_parse_optional_server_section_without_failing_on_unknown_fields() {
        let dir = tempfile::TempDir::new().unwrap();
        let cfg = dir.path().join("config.toml");
        fs::write(
            &cfg,
            r#"
[server]
host = "127.0.0.1"
port = 8123
api_key = "secret-key"
unknown_future_field = true

[memory]
limit = "24 GiB"
"#,
        )
        .unwrap();
        let (url, key) = read_config_defaults(&cfg);
        assert_eq!(url.as_deref(), Some("http://127.0.0.1:8123"));
        assert_eq!(key.as_deref(), Some("secret-key"));
    }

    #[test]
    fn no_agents_md_flag_disables_repository_guidance_loading() {
        let default_cli =
            Cli::try_parse_from(["flare code", "--repo", "/tmp/repo", "Inspect lib.rs"])
                .expect("parse default args");
        let default_cfg = build_harness_config(&default_cli, None).unwrap();
        assert!(default_cfg.load_agents_md);

        let opt_out_cli = Cli::try_parse_from([
            "flare code",
            "--repo",
            "/tmp/repo",
            "--no-agents-md",
            "Inspect lib.rs",
        ])
        .expect("parse opt-out args");
        let opt_out_cfg = build_harness_config(&opt_out_cli, None).unwrap();
        assert!(!opt_out_cfg.load_agents_md);
    }
}
