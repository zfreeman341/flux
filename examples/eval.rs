//! Evaluates `examples/typed-fan-out.toml` five times against a scripted agent.
//!
//! `cargo run --example eval` needs no API key and no network, and spends nothing.
//! `flux eval examples/typed-fan-out.toml` runs the same checks against the real model.
//!
//! The scripted agent is right most of the time and slips twice. One run cannot
//! tell a workflow that always works from one that usually does; counting
//! several runs can.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use flux::FluxError;
use flux::cost::BudgetTracker;
use flux::engine::Engine;
use flux::eval::Report;
use flux::provider::{AgentProvider, AgentRequest, AgentResponse, Billing};
use flux::registry::Registry;
use flux::runner;

const RUNS: usize = 5;

/// What the report must say, up to the line that carries the run time.
const EXPECTED: &str = r#"Check                               Passed  Needs
profile: at least 3 rows               5/5    5/5
profile: at most 1 failed item         5/5    5/5
profile: at most 0 unparsed items      4/5    4/5
summary: contains "serde", "tokio"     4/5    5/5  FAIL

First failure of each check:
  profile: at most 0 unparsed items
    run 2: expected at most 0 unparsed items, got 1
  summary: contains "serde", "tokio"
    run 4: expected the text to contain "tokio", but it does not

5 runs in "#;

/// Stands in for the model: profiles every crate correctly, except where a run is scripted to slip.
struct ScriptedAgent {
    /// Runs finished so far. Atomic because `run` only gets `&self`, shared across concurrent calls.
    finished: AtomicUsize,
}

#[async_trait]
impl AgentProvider for ScriptedAgent {
    async fn run(&self, request: AgentRequest) -> flux::Result<AgentResponse> {
        // The fan-out prompt names its item on a `Crate:` line; the summary prompt has none.
        let item = request
            .task
            .lines()
            .find_map(|line| line.strip_prefix("Crate: "));
        let run = self.finished.load(Ordering::SeqCst) + 1;

        let output = match (run, item) {
            // Run 2: one reply ignores the format it was asked for and comes back as a sentence.
            (2, Some("clap")) => "clap is a command-line argument parser.".to_string(),
            // Run 4: one call fails, so its crate never reaches the summary.
            (4, Some("tokio")) => {
                return Err(FluxError::Agent("scripted failure for tokio".into()));
            }
            (_, Some(name)) => {
                format!(r#"{{"crate": "{name}", "purpose": "Scripted purpose of {name}."}}"#)
            }
            // The summary is a run's last call, so it is what counts the run as finished.
            (_, None) => {
                self.finished.fetch_add(1, Ordering::SeqCst);
                let profiled: Vec<&str> = request.task.lines().filter_map(crate_name).collect();
                format!("Scripted summary of: {}.", profiled.join(", "))
            }
        };
        Ok(AgentResponse {
            output,
            duration: Duration::ZERO,
            cost_usd: None,
        })
    }

    // The real claude-code provider is notional too, so both skip the pre-charge.
    fn billing(&self) -> Billing {
        Billing::Notional
    }
}

/// The name on a `"crate": "…",` line, which is how the summary prompt shows each row.
fn crate_name(line: &str) -> Option<&str> {
    line.trim()
        .strip_prefix("\"crate\": \"")?
        .strip_suffix("\",")
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Resolved at compile time, so the example runs from any directory.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/typed-fan-out.toml");
    let workflow = runner::load(&path, &Registry::builtin())?;

    // One agent serves every run, which is what lets it count them.
    let engine = Engine::agents_only(Arc::new(ScriptedAgent {
        finished: AtomicUsize::new(0),
    }))?;
    let mut report = Report::new(&workflow)?;
    let checks = report.passes().len();

    for number in 1..=RUNS {
        // A fresh tracker each time: every run gets the workflow's whole budget.
        let mut budget = BudgetTracker::new(workflow.budget.max_usd);
        // The workflow declares no [inputs], so there is nothing to pass in.
        match engine.run(&workflow, &HashMap::new(), &mut budget).await {
            Ok(run) => {
                let held = report.record(&run);
                println!("run {number}: {held} of {checks} checks held");
            }
            Err(e) => {
                println!("run {number}: failed: {e}");
                report.record_failed(&e, &budget, Duration::ZERO);
            }
        }
    }

    let rendered = report.to_string();
    println!("\n{rendered}");

    // Compared as text, so a change to a pass rate or a FAIL mark counts as drift, not only a count.
    anyhow::ensure!(
        rendered.starts_with(EXPECTED)
            && rendered.ends_with("FAIL: 3/4 checks met their pass rate"),
        "examples/typed-fan-out.toml no longer matches the scripted replies"
    );
    println!("\nThe FAIL is scripted: the last check must hold on every run, and run 4 missed it.");
    Ok(())
}
