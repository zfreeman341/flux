//! Runs `examples/typed-fan-out.toml` with a scripted agent standing in for the model.
//!
//! `cargo run --example typed_fan_out` needs no API key and no network, and spends
//! nothing. `flux run examples/typed-fan-out.toml` runs the same file for real.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use flux::FluxError;
use flux::cost::BudgetTracker;
use flux::engine::Engine;
use flux::provider::{AgentProvider, AgentRequest, AgentResponse, Billing};
use flux::registry::Registry;
use flux::runner;

/// A bare JSON object, exactly what the prompt asks for.
const SERDE_REPLY: &str = r#"{"crate": "serde", "purpose": "Serializes Rust data."}"#;

/// Prose around a fenced array whose second element is not an object.
const TOKIO_REPLY: &str = r#"Here is the profile for tokio.

```json
[
  {"crate": "tokio", "purpose": "Runs async tasks."},
  "tokio is the usual choice of async runtime"
]
```"#;

/// A sentence with no JSON in it.
const CLAP_REPLY: &str = "clap is a command-line argument parser.";

/// Stands in for the model: reads each prompt and returns a canned reply.
struct ScriptedAgent;

#[async_trait]
impl AgentProvider for ScriptedAgent {
    async fn run(&self, request: AgentRequest) -> flux::Result<AgentResponse> {
        // The fan-out prompt names its item on a `Crate:` line; the summary prompt has none.
        let item = request
            .task
            .lines()
            .find_map(|line| line.strip_prefix("Crate: "));
        let output = match item {
            Some("serde") => SERDE_REPLY.to_string(),
            Some("tokio") => TOKIO_REPLY.to_string(),
            Some("clap") => CLAP_REPLY.to_string(),
            // Every other crate fails, so `rayon` shows what a failed call looks like.
            Some(other) => {
                return Err(FluxError::Agent(format!("scripted failure for {other}")));
            }
            None => {
                // Counted from the prompt, to show how many rows reached this step.
                let profiles = request.task.matches("\"crate\":").count();
                format!("Scripted summary of {profiles} crate profile(s).")
            }
        };
        Ok(AgentResponse {
            output,
            duration: Duration::ZERO,
            cost_usd: None,
        })
    }

    // The real claude-code provider is notional too, so both runs skip the pre-charge.
    fn billing(&self) -> Billing {
        Billing::Notional
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // Resolved at compile time, so the example runs from any directory.
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/typed-fan-out.toml");
    let workflow = runner::load(&path, &Registry::builtin())?;

    let engine = Engine::agents_only(Arc::new(ScriptedAgent))?;
    let mut budget = BudgetTracker::new(workflow.budget.max_usd);
    // The workflow declares no [inputs], so there is nothing to pass in.
    let result = engine.run(&workflow, &HashMap::new(), &mut budget).await?;

    for step in &result.step_results {
        // Only a fan-out step records branches; the summary step has none.
        if step.branches.is_empty() {
            continue;
        }
        println!("{}: one call per item", step.id);
        for branch in &step.branches {
            println!("  {:<8}{}", branch.item, branch.outcome);
        }
        let rows = step.output.rows();
        println!("\n{} rows went downstream:", rows.len());
        for row in rows {
            println!("  {row}");
        }
    }

    // The replies are scripted against the workflow file, so say so if the two drift apart.
    let profile = result.step_results.iter().find(|s| s.id == "profile");
    anyhow::ensure!(
        profile.is_some_and(|s| s.branches.len() == 4 && s.output.rows().len() == 2),
        "examples/typed-fan-out.toml no longer matches the scripted replies"
    );

    println!("\nFinal output:\n  {}", result.output);
    println!("\nSpent ${:.4}: no model was called.", result.spent_usd);
    Ok(())
}
