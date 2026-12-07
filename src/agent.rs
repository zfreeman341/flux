use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use tokio::io::AsyncWriteExt;
use tracing::{debug, instrument};

use crate::{
    FluxError,
    provider::{AgentProvider, AgentRequest, AgentResponse, Billing},
};

/// Turns a step's declared tools into CLI flags.
type ToolArgs = fn(&[String]) -> Vec<String>;

/// Shells out to any agent CLI as `binary [args...] "<task>"`, capturing stdout.
pub struct CliAgentProvider {
    binary: String,
    // Inserted between the binary and the task: ["-p"] for claude, ["-z"] for hermes.
    args: Vec<String>,
    scrub_api_key: bool,
    task_via_stdin: bool,
    // Turns a step's declared tools into CLI flags; None for CLIs that cannot restrict tools.
    tool_args: Option<ToolArgs>,
}

impl CliAgentProvider {
    pub fn new(binary: impl Into<String>, args: Vec<String>) -> Self {
        Self {
            binary: binary.into(),
            args,
            scrub_api_key: false,
            task_via_stdin: false,
            tool_args: None,
        }
    }

    /// Hides ANTHROPIC_API_KEY so the CLI uses its own login instead of metered credits.
    pub fn without_api_key(mut self) -> Self {
        self.scrub_api_key = true;
        self
    }

    /// Pipes the task to the CLI's stdin instead of passing it as an argument.
    ///
    /// cursor-agent silently exits 0 with empty output when an argv prompt nears
    /// 500KB, so any CLI that reads stdin in print mode should use this.
    pub fn task_via_stdin(mut self) -> Self {
        self.task_via_stdin = true;
        self
    }

    /// The `claude` CLI in print mode, stripped to what a workflow step needs.
    ///
    /// By default every call carries Claude Code's own system prompt, ~20 tool
    /// definitions, the user's MCP servers and the working directory's CLAUDE.md:
    /// about 15k tokens before the task. The flags below drop all of that, and
    /// each call is granted only the tools its step declares.
    pub fn claude_code() -> Self {
        let mut provider = Self::new(
            "claude",
            vec![
                "-p".to_string(),
                // Pinned: otherwise the CLI inherits whatever model the calling
                // session or its last interactive use selected, which may not be
                // one a print-mode call can use. FLUX_CLAUDE_MODEL overrides it.
                format!(
                    "--model={}",
                    std::env::var("FLUX_CLAUDE_MODEL").unwrap_or_else(|_| "sonnet".to_string())
                ),
                // Default thinking spent ~1,200 tokens a call and cost 4x on a scoring
                // step, for the same judgments. FLUX_CLAUDE_EFFORT overrides it.
                format!(
                    "--effort={}",
                    std::env::var("FLUX_CLAUDE_EFFORT").unwrap_or_else(|_| "low".to_string())
                ),
                // Wraps the reply in an envelope carrying total_cost_usd.
                "--output-format=json".to_string(),
                format!("--system-prompt={CLAUDE_SYSTEM_PROMPT}"),
                "--strict-mcp-config".to_string(),
                // Empty: no user or project settings, which also keeps CLAUDE.md out.
                "--setting-sources=".to_string(),
                "--no-session-persistence".to_string(),
            ],
        )
        .without_api_key()
        .task_via_stdin();
        provider.tool_args = Some(claude_tool_args);
        provider
    }

    pub fn hermes() -> Self {
        Self::new("hermes", vec!["-z".to_string()])
    }

    // Bills the Cursor login (notional); the key scrub keeps ANTHROPIC_API_KEY out entirely.
    pub fn cursor() -> Self {
        Self::new(
            "cursor-agent",
            vec![
                "-p".to_string(),
                // Pinned: the CLI's sticky default silently follows the last interactive model.
                "--model=composer-2.5".to_string(),
                "--output-format=text".to_string(),
                // Print mode refuses to start in an untrusted working directory.
                "--trust".to_string(),
                // Print mode denies tool calls needing approval; this allows web lookups.
                "--force".to_string(),
            ],
        )
        .without_api_key()
        .task_via_stdin()
    }
}

#[async_trait]
impl AgentProvider for CliAgentProvider {
    // Without the key the CLI uses its own login, so reported cost is not money spent.
    fn billing(&self) -> Billing {
        if self.scrub_api_key {
            Billing::Notional
        } else {
            Billing::Metered
        }
    }

    #[instrument(skip(self, request), fields(binary = %self.binary))]
    async fn run(&self, request: AgentRequest) -> crate::Result<AgentResponse> {
        let start = Instant::now();

        // No time values on purpose: naming a deadline makes agents pad to fill it.
        let task = format!(
            "[Be efficient: if a page is slow or unreachable, skip it and move on. \
             Prioritise producing complete output over exhaustive coverage.]\n\n{}",
            request.task,
        );

        let mut command = tokio::process::Command::new(&self.binary);
        // A timeout drops the future that owns the child; left alive, the CLI keeps working and billing.
        command.kill_on_drop(true);
        if self.scrub_api_key {
            command.env_remove("ANTHROPIC_API_KEY");
        }
        command.args(&self.args);
        if let Some(tool_args) = self.tool_args {
            command.args(tool_args(&request.tools));
        }
        if self.task_via_stdin {
            command.stdin(Stdio::piped());
        } else {
            command.arg(&task).stdin(Stdio::null());
        }
        command.stdout(Stdio::piped()).stderr(Stdio::piped());

        let via_stdin = self.task_via_stdin;
        let run_child = async {
            let mut child = command.spawn()?;
            if via_stdin {
                // Taking stdin moves it out of the child; dropping it closes the
                // pipe so the CLI sees EOF and knows the prompt is complete.
                let mut stdin = child.stdin.take().expect("stdin was configured as piped");
                stdin.write_all(task.as_bytes()).await?;
            }
            child.wait_with_output().await
        };

        let result =
            tokio::time::timeout(Duration::from_secs(request.timeout_secs), run_child).await;

        // Nested Results: the outer is the timeout, the inner is the spawn.
        let output = match result {
            Err(_elapsed) => {
                return Err(FluxError::Agent(format!(
                    "{} timed out after {}s",
                    self.binary, request.timeout_secs,
                )));
            }
            Ok(Err(e)) => {
                let msg = if e.kind() == std::io::ErrorKind::NotFound {
                    format!(
                        "'{}' not found — is it installed and on your PATH?",
                        self.binary
                    )
                } else {
                    format!("failed to spawn '{}': {e}", self.binary)
                };
                return Err(FluxError::Agent(msg));
            }
            Ok(Ok(o)) => o,
        };

        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.trim().is_empty() {
            debug!(stderr = %stderr.trim(), "agent stderr");
        }

        let stdout = String::from_utf8_lossy(&output.stdout);
        if !output.status.success() {
            // The claude CLI writes why it failed ("Credit balance is too low") to stdout.
            let reason = match stderr.trim() {
                "" => parse_agent_output(&stdout).0,
                s => s.to_string(),
            };
            return Err(FluxError::Agent(format!(
                "'{}' exited with {}: {}",
                self.binary,
                output.status,
                reason.trim()
            )));
        }

        let (text, cost_usd, is_error) = parse_agent_output(&stdout);

        // The claude CLI can exit 0 with `is_error: true` (a bad model, an auth
        // problem). Its "result" is then an error message, not an answer.
        if is_error {
            return Err(FluxError::Agent(format!(
                "'{}' reported an error: {}",
                self.binary,
                text.trim()
            )));
        }

        // A zero-length answer is never a real answer; cursor-agent produces one
        // (exit 0, silent) when it chokes on input, and accepting it poisons
        // every step downstream.
        if text.trim().is_empty() {
            return Err(FluxError::Agent(format!(
                "'{}' exited 0 but produced no output ({} byte task)",
                self.binary,
                task.len(),
            )));
        }

        Ok(AgentResponse {
            output: text,
            duration: start.elapsed(),
            cost_usd,
        })
    }
}

const CLAUDE_SYSTEM_PROMPT: &str = "You are a careful assistant running one step of an automated \
     workflow. Follow the task's output format exactly. Use a tool only when the task needs \
     information you do not have.";

/// Maps workflow tool names to the `claude` CLI's built-in tools.
///
/// Only the managed web tools have a counterpart; any other name is dropped, so a
/// workflow can never hand an agent the CLI's shell or file-editing tools. Both flags are `--flag=value`: the CLI declares them variadic, so the space
/// form would swallow the task string. An empty `--tools=` disables every tool.
fn claude_tool_args(tools: &[String]) -> Vec<String> {
    let names: Vec<&str> = tools
        .iter()
        .filter_map(|t| match t.as_str() {
            "web_search" => Some("WebSearch"),
            "web_fetch" => Some("WebFetch"),
            _ => None,
        })
        .collect();
    let list = names.join(",");
    if list.is_empty() {
        return vec!["--tools=".to_string()];
    }
    vec![format!("--tools={list}"), format!("--allowedTools={list}")]
}

/// Reads text and cost from a claude-code JSON envelope, falling back to plain stdout.
///
/// Untyped on purpose: only two fields matter, and an envelope change should not break
/// a workflow.
fn parse_agent_output(stdout: &str) -> (String, Option<f64>, bool) {
    let trimmed = stdout.trim();
    let Ok(parsed) = serde_json::from_str::<serde_json::Value>(trimmed) else {
        return (trimmed.to_string(), None, false);
    };

    let cost = parsed.get("total_cost_usd").and_then(|v| v.as_f64());
    let is_error = parsed.get("is_error").and_then(|v| v.as_bool()) == Some(true);
    match parsed.get("result").and_then(|v| v.as_str()) {
        Some(text) => (text.to_string(), cost, is_error),
        // Keep the raw envelope rather than losing the output silently.
        None => (trimmed.to_string(), cost, is_error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_step_without_tools_gets_none() {
        assert_eq!(claude_tool_args(&[]), vec!["--tools="]);
    }

    #[test]
    fn workflow_tool_names_map_to_cli_tools() {
        let tools = vec![
            "web_search".to_string(),
            "Bash".to_string(),
            "web_fetch".to_string(),
        ];
        assert_eq!(
            claude_tool_args(&tools),
            vec![
                "--tools=WebSearch,WebFetch",
                "--allowedTools=WebSearch,WebFetch"
            ]
        );
    }

    // A timed-out call used to leave its process running, past the run and past flux's own exit.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_call_that_times_out_is_killed() {
        let marker = std::env::temp_dir().join(format!("flux-agent-kill-{}", std::process::id()));
        std::fs::remove_file(&marker).ok();
        // Run as `sh -c <script> <task>`: the task becomes `$0` and is ignored.
        let script = format!("sleep 0.3; touch '{}'", marker.display());
        let agent = CliAgentProvider::new("sh", vec!["-c".to_string(), script]);

        let result = agent
            .run(AgentRequest {
                task: "ignored".into(),
                timeout_secs: 0,
                tools: vec![],
            })
            .await;
        assert!(
            matches!(&result, Err(FluxError::Agent(message)) if message.contains("timed out")),
            "expected a timeout, got {:?}",
            result.map(|r| r.output)
        );

        // Long enough for the script to have written its marker, had it been left running.
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(!marker.exists(), "the timed-out process was left running");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_failed_call_reports_the_reason_the_cli_printed() {
        let script = r#"echo '{"is_error":true,"result":"Credit balance is too low"}'; exit 1"#;
        let agent = CliAgentProvider::new("sh", vec!["-c".to_string(), script.to_string()]);
        let result = agent
            .run(AgentRequest {
                task: "ignored".into(),
                timeout_secs: 5,
                tools: vec![],
            })
            .await;
        assert!(
            matches!(&result, Err(FluxError::Agent(m)) if m.contains("Credit balance is too low")),
            "got {:?}",
            result.map(|r| r.output)
        );
    }

    #[test]
    fn parses_claude_json_envelope() {
        let stdout = r#"{"type":"result","subtype":"success","result":"the answer","total_cost_usd":0.123,"num_turns":3}"#;
        let (text, cost, _) = parse_agent_output(stdout);
        assert_eq!(text, "the answer");
        assert_eq!(cost, Some(0.123));
    }

    #[test]
    fn json_without_result_field_keeps_envelope_and_cost() {
        let stdout = r#"{"total_cost_usd":0.5,"weird":"shape"}"#;
        let (text, cost, _) = parse_agent_output(stdout);
        assert!(text.contains("weird"));
        assert_eq!(cost, Some(0.5));
    }

    #[test]
    fn plain_text_falls_back_with_no_cost() {
        let (text, cost, _) = parse_agent_output("  just some text output\n");
        assert_eq!(text, "just some text output");
        assert_eq!(cost, None);
    }

    #[test]
    fn error_envelope_is_flagged_even_though_the_cli_exited_zero() {
        let stdout = r#"{"type":"result","is_error":true,"result":"There's an issue with the selected model","total_cost_usd":0}"#;
        let (text, _, is_error) = parse_agent_output(stdout);
        assert!(is_error);
        assert!(text.contains("selected model"));
    }
}
