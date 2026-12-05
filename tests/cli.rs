use assert_cmd::Command;
use predicates::str::contains;
use std::io::Write;

fn flux() -> Command {
    Command::cargo_bin("flux").expect("flux binary not found")
}

#[test]
fn help_shows_subcommands() {
    flux()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("run"))
        .stdout(predicates::str::contains("validate"))
        .stdout(predicates::str::contains("explain"))
        .stdout(predicates::str::contains("list-models"));
}

#[test]
fn list_models_shows_all_models() {
    flux()
        .arg("list-models")
        .assert()
        .success()
        .stdout(predicates::str::contains("claude-haiku-4-5-20251001"))
        .stdout(predicates::str::contains("claude-sonnet-4-6"))
        .stdout(predicates::str::contains("claude-opus-4-7"));
}

#[test]
fn run_rejects_missing_required_input() {
    // Must fail before any API client is built: this environment has no API key.
    flux()
        .env_remove("ANTHROPIC_API_KEY")
        .args(["run", "examples/paper-compare.toml"])
        .assert()
        .failure()
        .stderr(contains("missing required input"))
        .stderr(contains("topic"));
}

#[test]
fn run_rejects_missing_input_file() {
    flux()
        .args([
            "run",
            "examples/paper-compare.toml",
            "--input-file",
            "notes=no-such-file.md",
        ])
        .assert()
        .failure()
        .stderr(contains("no-such-file.md"));
}

#[test]
fn validate_accepts_valid_workflow() {
    flux()
        .args(["validate", "examples/paper-compare.toml"])
        .assert()
        .success()
        .stdout(contains("is valid"));
}

#[test]
fn validate_rejects_missing_file() {
    flux()
        .args(["validate", "no-such-file.toml"])
        .assert()
        .failure();
}

#[test]
fn explain_shows_workflow_structure() {
    flux()
        .args(["explain", "examples/paper-compare.toml"])
        .assert()
        .success()
        .stdout(contains("paper-compare"))
        .stdout(contains("find"))
        .stdout(contains("compare"));
}

#[test]
fn explain_shows_cost_estimate() {
    flux()
        .args(["explain", "examples/company-research.toml"])
        .assert()
        .success()
        .stdout(contains("Est cost:"))
        .stdout(contains("Estimated total:"));
}

#[test]
fn validate_accepts_agent_workflow() {
    flux()
        .args(["validate", "examples/company-research.toml"])
        .assert()
        .success()
        .stdout(contains("is valid"));
}

#[test]
fn validate_accepts_api_fan_out_workflow() {
    flux()
        .args(["validate", "examples/resort-scout.toml"])
        .assert()
        .success()
        .stdout(contains("is valid"));
}

// The offline example loads this file at run time, and CI compiles the example but never runs it.
#[test]
fn validate_accepts_typed_fan_out_workflow() {
    flux()
        .args(["validate", "examples/typed-fan-out.toml"])
        .assert()
        .success()
        .stdout(contains("is valid"));
}

#[test]
fn explain_shows_fan_out_for_agent_step() {
    flux()
        .args(["explain", "examples/company-research.toml"])
        .assert()
        .success()
        .stdout(contains("Provider: claude-code"))
        .stdout(contains("Fan-out"))
        .stdout(contains("planner"));
}

#[test]
fn validate_rejects_unknown_provider() {
    let mut wf = tempfile::NamedTempFile::new().unwrap();
    write!(
        wf,
        r#"
[workflow]
name = "test"
[budget]
max_usd = 1.0
[[steps]]
id = "a"
provider = "gpt-4"
prompt = "hello"
[output]
step = "a"
"#
    )
    .unwrap();

    flux()
        .args(["validate", wf.path().to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("unknown provider"));
}

#[test]
fn validate_rejects_parallel_over_without_depends_on() {
    let mut wf = tempfile::NamedTempFile::new().unwrap();
    write!(
        wf,
        r#"
[workflow]
name = "test"
[budget]
max_usd = 1.0
[[steps]]
id = "planner"
prompt = "list things"
[[steps]]
id = "researcher"
provider = "claude-code"
parallel_over = "planner"
prompt = "research {{ item }}"
[output]
step = "researcher"
"#
    )
    .unwrap();

    flux()
        .args(["validate", wf.path().to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("not listed in depends_on"));
}

fn write_mcp_workflow(dir: &std::path::Path) -> std::path::PathBuf {
    let workflow = dir.join("mcp.toml");
    let fixture =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mock_mcp_server.py");
    std::fs::write(
        &workflow,
        format!(
            r#"
[workflow]
name = "mcp-test"
output_dir = "{}"
[budget]
max_usd = 1.0
[mcp.servers.test]
command = "python3"
args = ["{}"]
[[steps]]
id = "echo"
kind = "mcp"
server = "test"
tool = "echo"
arguments = {{ message = "hello" }}
[output]
step = "echo"
"#,
            dir.join("outputs").display(),
            fixture.display()
        ),
    )
    .unwrap();
    workflow
}

#[test]
fn validate_and_explain_support_mcp_workflows() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_mcp_workflow(temp.path());

    flux()
        .args(["validate", workflow.to_str().unwrap()])
        .assert()
        .success()
        .stdout(contains("is valid"));

    flux()
        .args(["explain", workflow.to_str().unwrap()])
        .assert()
        .success()
        .stdout(contains("Kind:     MCP"))
        .stdout(contains("Server:   test"))
        .stdout(contains("Tool:     echo"))
        .stdout(contains("Est cost: ~$0.00"));
}

#[test]
fn mcp_only_workflow_runs_without_anthropic_api_key() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_mcp_workflow(temp.path());

    flux()
        .current_dir(temp.path())
        .env_remove("ANTHROPIC_API_KEY")
        .args(["run", workflow.to_str().unwrap()])
        .assert()
        .success()
        .stderr(contains("spent $0.0000"));
}

// The whole `flux run` path with a stub `claude` first on PATH, standing in for the model.
#[cfg(unix)]
#[test]
fn run_reports_fan_out_items_that_were_lost() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    // Answers `serde` with the JSON the prompt asks for and every other prompt with prose.
    let stub = temp.path().join("claude");
    std::fs::write(
        &stub,
        r#"#!/bin/sh
prompt=$(cat)
case "$prompt" in
  *"Crate: serde"*) echo '{"crate": "serde", "purpose": "Serializes Rust data."}' ;;
  *) echo 'no structured data here' ;;
esac
"#,
    )
    .unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();

    let workflow =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/typed-fan-out.toml");
    let path = format!(
        "{}:{}",
        temp.path().display(),
        std::env::var("PATH").unwrap_or_default()
    );
    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["run", workflow.to_str().unwrap()])
        .assert()
        .success()
        .stderr(contains(
            "warning: step 'profile' fanned out over 4 items: 3 unparsed",
        ));

    let run_dir = std::fs::read_dir(temp.path().join(".flux-runs"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let summary = std::fs::read_to_string(run_dir.join("summary.md")).unwrap();
    assert!(
        summary.contains("| profile | 4 | 0 | 3 | 1 | 0 |"),
        "{summary}"
    );
    let profile = std::fs::read_to_string(run_dir.join("steps/profile.md")).unwrap();
    assert!(
        profile.contains("## Branches\n\n- `serde`: 1 row kept\n- `tokio`: unparsed: "),
        "{profile}"
    );
    // This workflow has a step named `summary`: its file and the run summary must both survive.
    assert!(summary.starts_with("# Run Summary"), "{summary}");
    let summary_step = std::fs::read_to_string(run_dir.join("steps/summary.md")).unwrap();
    assert!(summary_step.starts_with("# summary\n"), "{summary_step}");
}
