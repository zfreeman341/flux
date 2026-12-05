use assert_cmd::Command;
use predicates::prelude::PredicateBooleanExt;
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
        .stdout(predicates::str::contains("eval"))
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

// Both offline examples load this file at run time, so a bad edit to it is caught here first.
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

/// Writes a stub agent CLI into `dir` and returns a PATH for flux to run under.
///
/// The PATH is the stub's directory and the system tools a stub script needs, never the
/// developer's own: a regression that looks up another agent CLI must not find a real one.
/// A stub for `claude` must read its stdin, or flux's write of the prompt can hit a closed pipe.
#[cfg(unix)]
fn stub_cli(dir: &std::path::Path, name: &str, script: &str) -> String {
    use std::os::unix::fs::PermissionsExt;

    let stub = dir.join(name);
    std::fs::write(&stub, script).unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    format!("{}:/usr/bin:/bin", dir.display())
}

// The one directory an eval left under `.flux-runs`.
#[cfg(unix)]
fn only_eval_dir(cwd: &std::path::Path) -> std::path::PathBuf {
    let mut dirs: Vec<_> = std::fs::read_dir(cwd.join(".flux-runs"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect();
    assert_eq!(dirs.len(), 1, "{dirs:?}");
    dirs.remove(0)
}

// The whole `flux run` path with a stub `claude` first on PATH, standing in for the model.
#[cfg(unix)]
#[test]
fn run_reports_fan_out_items_that_were_lost() {
    let temp = tempfile::tempdir().unwrap();
    // Answers `serde` with the JSON the prompt asks for and every other prompt with prose.
    let path = stub_cli(
        temp.path(),
        "claude",
        r#"#!/bin/sh
prompt=$(cat)
case "$prompt" in
  *"Crate: serde"*) echo '{"crate": "serde", "purpose": "Serializes Rust data."}' ;;
  *) echo 'no structured data here' ;;
esac
"#,
    );

    let workflow =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/typed-fan-out.toml");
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

// Written into the temp directory, not read from examples/, so these tests do not move when that file does.
fn write_eval_workflow(dir: &std::path::Path) -> std::path::PathBuf {
    let workflow = dir.join("eval.toml");
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "eval-test"
[budget]
max_usd = 1.0
[[steps]]
id = "profile"
provider = "claude-code"
parallel_items = ["serde", "tokio"]
output_type = "record"
prompt = "Crate: {{ item }}"
[[steps]]
id = "summary"
provider = "claude-code"
depends_on = ["profile"]
prompt = "Summarize: {{ profile.output }}"
[output]
step = "summary"

[[checks]]
step = "profile"
min_rows = 2
max_unparsed = 0

[[checks]]
contains = ["serde"]
"#,
    )
    .unwrap();
    workflow
}

#[cfg(unix)]
#[test]
fn eval_passes_when_every_check_holds_on_every_run() {
    let temp = tempfile::tempdir().unwrap();
    // Each call first copies down what eval.md says at that moment, if it exists yet.
    let path = stub_cli(
        temp.path(),
        "claude",
        r#"#!/bin/sh
grep -h "runs finished" .flux-runs/*/eval.md >> "$0.seen" 2>/dev/null
prompt=$(cat)
case "$prompt" in
  *"Crate: serde"*) echo '{"crate": "serde"}' ;;
  *"Crate: tokio"*) echo '{"crate": "tokio"}' ;;
  *) echo 'serde and tokio are both profiled.' ;;
esac
"#,
    );
    let workflow = write_eval_workflow(temp.path());

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap(), "--runs", "2"])
        .assert()
        .success()
        // Said before the first call, so the size of the bill is known up front.
        .stderr(contains(
            "Evaluating 'eval-test': 2 runs, each with its own $1.00 budget ($2.00 in all)",
        ))
        .stderr(contains("run 2/2: 3/3 checks held"))
        .stdout(contains("profile: at least 2 rows"))
        .stdout(contains("PASS: 3/3 checks met their pass rate"));

    // Run 2's calls saw run 1 already written up: an eval killed midway keeps what it measured.
    let seen = std::fs::read_to_string(temp.path().join("claude.seen")).unwrap();
    assert!(seen.contains("1 of 2 runs finished"), "{seen}");
    assert!(!seen.contains("2 of 2 runs finished"), "{seen}");
}

// A check below its pass rate is the command's result: exit 1, the table, and no error trace.
#[cfg(unix)]
#[test]
fn eval_exits_one_with_the_table_when_a_check_falls_short() {
    let temp = tempfile::tempdir().unwrap();
    // `tokio` comes back as prose, so every run is one row short and has one unparsed reply.
    let path = stub_cli(
        temp.path(),
        "claude",
        r#"#!/bin/sh
prompt=$(cat)
case "$prompt" in
  *"Crate: serde"*) echo '{"crate": "serde"}' ;;
  *"Crate: tokio"*) echo 'tokio is an async runtime' ;;
  *) echo 'serde and tokio are both profiled.' ;;
esac
"#,
    );
    let workflow = write_eval_workflow(temp.path());

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap(), "--runs", "2"])
        .assert()
        .code(1)
        .stdout(contains(
            "profile: at least 2 rows              0/2    2/2  FAIL",
        ))
        .stdout(contains("    run 1: expected at least 2 rows, got 1"))
        .stdout(contains("FAIL: 1/3 checks met their pass rate"))
        .stderr(contains("Error:").not());

    let eval_dir = only_eval_dir(temp.path());
    assert!(
        eval_dir.to_string_lossy().ends_with("-eval"),
        "{eval_dir:?}"
    );
    let report = std::fs::read_to_string(eval_dir.join("eval.md")).unwrap();
    assert!(report.contains("2 of 2 runs finished"), "{report}");
    assert!(
        report.contains("FAIL: 1/3 checks met their pass rate"),
        "{report}"
    );
    // Each run keeps its own artifacts, and an eval delivers nothing to outputs/.
    assert!(eval_dir.join("run-1/summary.md").exists());
    assert!(eval_dir.join("run-2/steps/profile.md").exists());
    assert!(!temp.path().join("outputs").exists());
}

// A run that ends in an error satisfies nothing, and the runs after it still count.
#[cfg(unix)]
#[test]
fn eval_counts_a_run_that_failed_outright_against_every_check() {
    let temp = tempfile::tempdir().unwrap();
    // The first summary call fails; the marker file it leaves lets every later one succeed.
    let path = stub_cli(
        temp.path(),
        "claude",
        r#"#!/bin/sh
prompt=$(cat)
case "$prompt" in
  *"Crate: serde"*) echo '{"crate": "serde"}' ;;
  *"Crate: tokio"*) echo '{"crate": "tokio"}' ;;
  *)
    if [ ! -f "$0.failed-once" ]; then
      touch "$0.failed-once"
      echo 'model overloaded' >&2
      exit 1
    fi
    echo 'serde and tokio are both profiled.' ;;
esac
"#,
    );
    let workflow = write_eval_workflow(temp.path());

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap(), "--runs", "2"])
        .assert()
        .code(1)
        .stderr(contains("run 1/2: failed: agent error"))
        .stderr(contains("run 2/2: 3/3 checks held"))
        // One pass in two runs, not one in one.
        .stdout(contains(
            "profile: at least 2 rows              1/2    2/2  FAIL",
        ))
        .stdout(contains(
            "Runs that failed outright (each counts against every check):\n  run 1: agent error: 'claude' exited with",
        ))
        .stdout(contains("model overloaded"))
        .stdout(contains("FAIL: 0/3 checks met their pass rate"));

    let eval_dir = only_eval_dir(temp.path());
    // The failed run keeps the step that finished before it died, in its own directory.
    assert!(eval_dir.join("run-1/steps/profile.md").exists());
    assert!(!eval_dir.join("run-1/summary.md").exists());
    assert!(eval_dir.join("run-2/summary.md").exists());
    // Each run checkpoints into its own directory: run 2's summary step is not in run 1's.
    assert!(!eval_dir.join("run-1/steps/summary.md").exists());
    assert!(eval_dir.join("run-2/steps/summary.md").exists());
    let error = std::fs::read_to_string(eval_dir.join("run-1/error.txt")).unwrap();
    assert!(error.contains("model overloaded"), "{error}");
    assert!(!eval_dir.join("run-2/error.txt").exists());
}

// The report cuts an error to one line; the run's own directory keeps all of it.
#[cfg(unix)]
#[test]
fn eval_keeps_the_whole_error_of_a_run_that_failed_before_any_step_finished() {
    let temp = tempfile::tempdir().unwrap();
    // Forty lines of noise, then the line that matters, far past the report's 200 characters.
    let path = stub_cli(
        temp.path(),
        "claude",
        r#"#!/bin/sh
cat > /dev/null
i=0
while [ $i -lt 40 ]; do echo "stack frame $i: at some/module/path.js" >&2; i=$((i + 1)); done
echo 'ROOT CAUSE: quota exhausted' >&2
exit 1
"#,
    );
    let workflow = temp.path().join("single.toml");
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "single"
[budget]
max_usd = 1.0
[[steps]]
id = "only"
provider = "claude-code"
prompt = "say ok"
[output]
step = "only"

[[checks]]
contains = ["ok"]
"#,
    )
    .unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap(), "--runs", "1"])
        .assert()
        .code(1)
        .stdout(contains("  run 1: agent error: 'claude' exited with"))
        .stdout(contains("ROOT CAUSE").not());

    // No step finished, and the run still has a directory holding the error in full.
    let error =
        std::fs::read_to_string(only_eval_dir(temp.path()).join("run-1/error.txt")).unwrap();
    assert!(error.contains("stack frame 39"), "{error}");
    assert!(error.ends_with("ROOT CAUSE: quota exhausted"), "{error}");
}

// A failed call is not spend: only the call that succeeded before it is counted.
#[cfg(unix)]
#[test]
fn eval_counts_what_a_failed_run_spent_and_not_the_call_that_failed() {
    let temp = tempfile::tempdir().unwrap();
    // `hermes` gets its task as an argument. The second step's prompt is the one that fails.
    let path = stub_cli(
        temp.path(),
        "hermes",
        r#"#!/bin/sh
case "$*" in
  *"write the report"*) echo 'upstream unavailable' >&2; exit 1 ;;
  *) echo 'ok' ;;
esac
"#,
    );
    let workflow = temp.path().join("metered.toml");
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "metered"
[budget]
max_usd = 1.0
[[steps]]
id = "gather"
provider = "hermes"
cost_per_call_usd = 0.10
prompt = "gather the facts"
[[steps]]
id = "report"
provider = "hermes"
cost_per_call_usd = 0.25
depends_on = ["gather"]
prompt = "write the report from {{ gather.output }}"
[output]
step = "report"

[[checks]]
contains = ["ok"]
"#,
    )
    .unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .code(1)
        .stdout(contains("  run 3: agent error: 'hermes' exited with"))
        // Three runs at $0.10 for the call that worked; nothing for the $0.25 call that did not.
        .stdout(contains(", cost $0.3000\n"));
}

// `--input` is shared with `flux run`; this is the one test that sees a value reach a prompt.
#[cfg(unix)]
#[test]
fn eval_passes_its_inputs_to_every_run() {
    let temp = tempfile::tempdir().unwrap();
    // The stub answers with the prompt it was given, so the check reads what the run was sent.
    let path = stub_cli(temp.path(), "claude", "#!/bin/sh\ncat\n");
    let workflow = temp.path().join("echo.toml");
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "echo"
[budget]
max_usd = 1.0
[inputs]
topic = { description = "what to write about" }
[[steps]]
id = "only"
provider = "claude-code"
prompt = "Topic: {{ topic }}"
[output]
step = "only"

[[checks]]
contains = ["Topic: rust-lang"]
"#,
    )
    .unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args([
            "eval",
            workflow.to_str().unwrap(),
            "--runs",
            "2",
            "--input",
            "topic=rust-lang",
        ])
        .assert()
        .success()
        .stdout(contains(
            "only: contains \"Topic: rust-lang\"     2/2    2/2",
        ));
}

// Editing prompts while an eval runs is ordinary; the record must be of what was measured.
#[cfg(unix)]
#[test]
fn eval_records_the_workflow_it_ran_not_the_file_as_it_is_now() {
    let temp = tempfile::tempdir().unwrap();
    // The stub appends to the workflow file while the run that called it is still going.
    let path = stub_cli(
        temp.path(),
        "claude",
        "#!/bin/sh\ncat > /dev/null\necho '# edited mid-run' >> single.toml\necho ok\n",
    );
    let workflow = temp.path().join("single.toml");
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "single"
[budget]
max_usd = 1.0
[[steps]]
id = "only"
provider = "claude-code"
prompt = "say ok"
[output]
step = "only"

[[checks]]
contains = ["ok"]
"#,
    )
    .unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap(), "--runs", "1"])
        .assert()
        .success();

    let on_disk = std::fs::read_to_string(&workflow).unwrap();
    assert!(on_disk.contains("# edited mid-run"), "{on_disk}");
    let recorded =
        std::fs::read_to_string(only_eval_dir(temp.path()).join("run-1/workflow.toml")).unwrap();
    assert!(!recorded.contains("# edited mid-run"), "{recorded}");
    assert!(recorded.contains("prompt = \"say ok\""), "{recorded}");
}

// An eval that cannot record what it measures stops before the first call is made.
#[cfg(unix)]
#[test]
fn eval_does_not_start_when_it_cannot_create_its_directory() {
    let temp = tempfile::tempdir().unwrap();
    let path = stub_cli(
        temp.path(),
        "claude",
        "#!/bin/sh\ntouch \"$0.called\"\necho ok\n",
    );
    let workflow = write_eval_workflow(temp.path());
    // A file where the directory should go.
    std::fs::write(temp.path().join(".flux-runs"), "in the way").unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("cannot create .flux-runs"));
    assert!(!temp.path().join("claude.called").exists());
}

// `hermes` bills as metered spend, so this is the one stub whose runs draw on the budget.
#[cfg(unix)]
#[test]
fn eval_gives_every_run_the_whole_budget() {
    let temp = tempfile::tempdir().unwrap();
    let path = stub_cli(temp.path(), "hermes", "#!/bin/sh\necho 'ok'\n");
    let workflow = temp.path().join("metered.toml");
    // One $0.40 call fits a $0.50 budget; a second on the same tracker would not.
    std::fs::write(
        &workflow,
        r#"
[workflow]
name = "metered"
[budget]
max_usd = 0.50
[[steps]]
id = "only"
provider = "hermes"
cost_per_call_usd = 0.40
prompt = "say ok"
[output]
step = "only"

[[checks]]
contains = ["ok"]
max_cost_usd = 0.45
"#,
    )
    .unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", path)
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .success()
        .stderr(contains("each with its own $0.50 budget ($1.50 in all)"))
        .stdout(contains("3 runs in "))
        .stdout(contains(", cost $1.2000\n"))
        .stdout(contains("PASS: 2/2 checks met their pass rate"));
}

// With no agent CLI on PATH, a check that regressed here could not reach a model.
#[test]
fn eval_requires_declared_inputs_as_run_does() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_eval_workflow(temp.path());
    let src = std::fs::read_to_string(&workflow).unwrap()
        + "\n[inputs]\ntopic = { description = \"what to profile\" }\n";
    std::fs::write(&workflow, src).unwrap();

    flux()
        .current_dir(temp.path())
        .env("PATH", temp.path())
        .env_remove("ANTHROPIC_API_KEY")
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("missing required input"))
        .stderr(contains("topic"));
    assert!(!temp.path().join(".flux-runs").exists());
}

// The MCP fixture is free, so a refusal that regressed could not spend anything here.
#[test]
fn eval_refuses_a_workflow_with_no_checks() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_mcp_workflow(temp.path());

    flux()
        .current_dir(temp.path())
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("declares no [[checks]]"));
    assert!(!temp.path().join(".flux-runs").exists());
}

#[test]
fn eval_refuses_a_workflow_that_appends_to_a_state_file() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_mcp_workflow(temp.path());
    let notes = temp.path().join("notes.md");
    // `appends_to` belongs to the step table, so it is spliced in ahead of `[output]`.
    let src = std::fs::read_to_string(&workflow).unwrap().replace(
        "[output]",
        &format!("appends_to = \"{}\"\n[output]", notes.display()),
    ) + "\n[[checks]]\nstep = \"echo\"\ncontains = [\"hello\"]\n";
    std::fs::write(&workflow, src).unwrap();

    flux()
        .current_dir(temp.path())
        .args(["eval", workflow.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains("step 'echo' appends to a state file"));
    // Refused before the first run: nothing appended, nothing recorded.
    assert!(!notes.exists());
    assert!(!temp.path().join(".flux-runs").exists());
}

#[test]
fn eval_rejects_zero_runs() {
    flux()
        .args(["eval", "no-such-workflow.toml", "--runs", "0"])
        .assert()
        .failure()
        .stderr(contains("--runs"));
}

#[test]
fn validate_rejects_a_check_that_does_not_fit_its_step() {
    let temp = tempfile::tempdir().unwrap();
    let workflow = write_eval_workflow(temp.path());
    let src = std::fs::read_to_string(&workflow).unwrap()
        + "\n[[checks]]\nstep = \"summary\"\nmax_failed = 0\n";
    std::fs::write(&workflow, src).unwrap();

    flux()
        .args(["validate", workflow.to_str().unwrap()])
        .assert()
        .failure()
        .stderr(contains(
            "check 3: step 'summary' is not an agent or API fan-out",
        ));
}
