//! Checks: what a good run of a workflow looks like, written down as data.
//!
//! A workflow whose steps call a model does not behave the same way twice, so
//! one good run proves little. A workflow file can carry `[[checks]]` tables
//! saying what every run should satisfy. `flux eval` runs the workflow several
//! times, and a [`Report`] counts how often each check held.
//!
//! Every check here is counted or matched from a [`RunResult`]. That makes it
//! free, fast, and the same answer every time it judges the same run.
//!
//! The TOML table ([`Check`]) is permissive wire format. This module resolves it
//! into typed assertions, the way [`Step::resolve`] turns a step into a
//! [`StepKind`](crate::workflow::StepKind), and refuses a check that could never
//! pass or could never fail: a check that cannot fail measures nothing.

mod report;

pub use report::Report;

use std::fmt;

use crate::FluxError;
use crate::artifact::Artifact;
use crate::engine::{BranchTally, RunResult, StepResult, one_line, plural};
use crate::workflow::{Check, Step, StepKindTag, WorkflowFile};

/// Slack when comparing dollars: a sum of `f64` costs lands a hair off the decimal written in TOML.
const USD_EPSILON: f64 = 1e-9;

/// One line of a [`Report`]: something a single run either satisfies or does not.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Assertion {
    expectation: Expectation,
    /// Share of runs that must satisfy it: above 0 and at most 1.
    min_pass_rate: f64,
}

/// What an [`Assertion`] expects of a run.
///
/// Only the run's total cost is read without a step, so it is a variant of its
/// own and every other expectation carries the id of the step it reads. That
/// leaves no `Option<String>` to unwrap when a run is judged.
#[derive(Debug, Clone, PartialEq)]
enum Expectation {
    Step {
        id: String,
        expect: StepExpectation,
    },
    /// The whole run cost at most this much, metered and notional spend together.
    RunCost(f64),
}

/// What is expected of one step's result.
#[derive(Debug, Clone, PartialEq)]
enum StepExpectation {
    /// Its output holds at least this many rows.
    MinRows(usize),
    /// At most this many of its fan-out items failed.
    MaxFailed(usize),
    /// At most this many of its fan-out replies held no JSON.
    MaxUnparsed(usize),
    /// At most this many rows its fan-out parsed failed the schema.
    MaxDroppedRows(usize),
    /// Every string occurs in its text, ignoring case.
    Contains(Vec<String>),
    /// It cost at most this much.
    MaxCostUsd(f64),
}

impl Assertion {
    /// Judges one run. `Err` says, in a sentence, what was found instead.
    pub(crate) fn check(&self, run: &RunResult) -> Result<(), String> {
        match &self.expectation {
            Expectation::RunCost(max) => {
                // A run that skipped a step cost less by doing less, which is not what a bound is for.
                if let Some(step) = run.step_results.iter().find(|s| s.skipped) {
                    return Err(skipped(step));
                }
                cost_at_most(*max, run.spent_usd + run.notional_usd)
            }
            Expectation::Step { id, expect } => {
                let Some(step) = run.step_results.iter().find(|s| s.id == *id) else {
                    return Err(format!("step '{id}' produced no result"));
                };
                // A skipped step spent and lost nothing, so every "at most" would hold on it.
                if step.skipped {
                    return Err(skipped(step));
                }
                expect.check(step)
            }
        }
    }
}

fn skipped(step: &StepResult) -> String {
    format!("step '{}' was skipped: {}", step.id, one_line(&step.text()))
}

impl StepExpectation {
    fn check(&self, step: &StepResult) -> Result<(), String> {
        let tally = BranchTally::of(&step.branches);
        // Exhaustive: a new expectation will not compile until it is judged here.
        match self {
            Self::MinRows(min) => {
                let rows = step.output.rows().len();
                self.counted(rows >= *min, rows)
            }
            Self::MaxFailed(max) => self.counted(tally.failed <= *max, tally.failed),
            Self::MaxUnparsed(max) => self.counted(tally.unparsed <= *max, tally.unparsed),
            Self::MaxDroppedRows(max) => {
                self.counted(tally.rows_dropped <= *max, tally.rows_dropped)
            }
            Self::Contains(wanted) => {
                // A typed fan-out that parsed nothing falls back to text the engine wrote: item headers.
                if !step.branches.is_empty() && matches!(step.output, Artifact::Text { .. }) {
                    return Err(format!(
                        "expected the text to contain {}, but the step parsed no rows, so there \
                         is nothing to search",
                        quoted(wanted)
                    ));
                }
                let text = fold(&step.text());
                let missing: Vec<&String> =
                    wanted.iter().filter(|s| !text.contains(&fold(s))).collect();
                if missing.is_empty() {
                    return Ok(());
                }
                Err(format!(
                    "expected the text to contain {}, but it does not",
                    quoted(&missing)
                ))
            }
            Self::MaxCostUsd(max) => cost_at_most(*max, step.cost_usd),
        }
    }

    // Worded from this expectation's own label, so a failure cannot drift from its line.
    fn counted(&self, held: bool, got: usize) -> Result<(), String> {
        if held {
            return Ok(());
        }
        Err(format!("expected {self}, got {got}"))
    }
}

fn cost_at_most(max_usd: f64, got_usd: f64) -> Result<(), String> {
    if got_usd <= max_usd + USD_EPSILON {
        return Ok(());
    }
    // Four decimals, or as many as it takes for the two figures to differ on the page.
    let places = [4, 6, 9]
        .into_iter()
        .find(|&places| format!("{max_usd:.places$}") != format!("{got_usd:.places$}"))
        .unwrap_or(9);
    Err(format!(
        "expected a cost of at most ${max_usd:.places$}, got ${got_usd:.places$}"
    ))
}

// A bound too small for four decimals is shown as the file wrote it, not as `0.0000`.
fn usd(amount: f64) -> String {
    let rounded = format!("{amount:.4}");
    if rounded.parse() == Ok(amount) {
        rounded
    } else {
        amount.to_string()
    }
}

// A character at a time, with both lowercase sigmas made one: `str::to_lowercase` picks by position.
fn fold(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .map(|c| if c == 'ς' { 'σ' } else { c })
        .collect()
}

// `{:?}` on a string adds the quotes and escapes a newline, so each one stays on its line.
fn quoted<S: AsRef<str>>(strings: &[S]) -> String {
    strings
        .iter()
        .map(|s| format!("{:?}", s.as_ref()))
        .collect::<Vec<_>>()
        .join(", ")
}

// The label a report prints for this assertion.
impl fmt::Display for Assertion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.expectation {
            Expectation::Step { id, expect } => write!(f, "{id}: {expect}"),
            Expectation::RunCost(max) => write!(f, "run costs at most ${}", usd(*max)),
        }
    }
}

impl fmt::Display for StepExpectation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MinRows(min) => write!(f, "at least {}", plural(*min, "row")),
            Self::MaxFailed(max) => write!(f, "at most {}", plural(*max, "failed item")),
            Self::MaxUnparsed(max) => write!(f, "at most {}", plural(*max, "unparsed item")),
            Self::MaxDroppedRows(max) => write!(f, "at most {}", plural(*max, "dropped row")),
            Self::Contains(wanted) => write!(f, "contains {}", quoted(wanted)),
            Self::MaxCostUsd(max) => write!(f, "costs at most ${}", usd(*max)),
        }
    }
}

/// Resolves every `[[checks]]` table into its assertions, in file order.
///
/// A table has no id, so an error names it by position: `check 2: …`.
pub(crate) fn assertions(workflow: &WorkflowFile) -> crate::Result<Vec<Assertion>> {
    let mut all = Vec::new();
    for (index, check) in workflow.checks.iter().enumerate() {
        let resolved = resolve(check, workflow)
            .map_err(|reason| FluxError::Config(format!("check {}: {reason}", index + 1)))?;
        all.extend(resolved);
    }
    Ok(all)
}

// One assertion per key the table sets, always in this order whatever order the file used.
fn resolve(check: &Check, workflow: &WorkflowFile) -> Result<Vec<Assertion>, String> {
    let min_pass_rate = check.min_pass_rate.unwrap_or(1.0);
    // NaN fails both comparisons, so it is refused along with everything out of range.
    let in_range = min_pass_rate > 0.0 && min_pass_rate <= 1.0;
    if !in_range {
        return Err(format!(
            "min_pass_rate must be above 0 and at most 1, got {min_pass_rate}"
        ));
    }

    // `transpose` flips Option<Result<_>> into Result<Option<_>> so `?` applies.
    let step: Option<&Step> = check
        .step
        .as_deref()
        .map(|id| {
            workflow
                .steps
                .iter()
                .find(|s| s.id == id)
                .ok_or_else(|| format!("step '{id}' does not match any step id"))
        })
        .transpose()?;

    let mut found: Vec<Expectation> = Vec::new();

    if let Some(min) = check.min_rows {
        let step = named(step, "min_rows")?;
        if min == 0 {
            return Err("min_rows = 0 could never fail".into());
        }
        // Only an agent step can lack a schema; every other kind always produces records.
        if step.kind == StepKindTag::Agent && step.output_type.is_none() {
            return Err(format!(
                "step '{}' has no `output_type`, so it never produces rows and `min_rows` could never pass",
                step.id
            ));
        }
        if let Some(rows) = fixed_rows(step) {
            let never = if min <= rows { "fail" } else { "pass" };
            return Err(format!(
                "step '{}' always produces {}, one per call whether or not the call worked, so \
                 `min_rows = {min}` could never {never}",
                step.id,
                plural(rows, "row")
            ));
        }
        found.push(on(step, StepExpectation::MinRows(min)));
    }
    if let Some(max) = check.max_failed {
        let step = fan_out(step, "max_failed")?;
        below_item_count(step, max, "max_failed")?;
        found.push(on(step, StepExpectation::MaxFailed(max)));
    }
    if let Some(max) = check.max_unparsed {
        let step = typed_fan_out(step, "max_unparsed")?;
        below_item_count(step, max, "max_unparsed")?;
        found.push(on(step, StepExpectation::MaxUnparsed(max)));
    }
    if let Some(max) = check.max_dropped_rows {
        let step = typed_fan_out(step, "max_dropped_rows")?;
        found.push(on(step, StepExpectation::MaxDroppedRows(max)));
    }
    if !check.contains.is_empty() {
        if check.contains.iter().any(String::is_empty) {
            return Err("`contains` holds an empty string, which every text contains".into());
        }
        // With no step named it reads the final output, which is the output step's text.
        let target = match step {
            Some(step) => step,
            None => {
                let output = &workflow.output.step;
                workflow
                    .steps
                    .iter()
                    .find(|s| s.id == *output)
                    .ok_or_else(|| format!("output step '{output}' does not match any step id"))?
            }
        };
        // Its text is every reply under an `--- item ---` header the engine wrote, not replies alone.
        if target.kind == StepKindTag::Agent && target.fans_out() && target.output_type.is_none() {
            return Err(format!(
                "step '{}' is a fan-out without `output_type`, so its text carries every item's \
                 label and `contains` could hold on a label alone; read a step that uses its \
                 output, or give it an `output_type`",
                target.id
            ));
        }
        found.push(on(
            target,
            StepExpectation::Contains(check.contains.clone()),
        ));
    }
    if let Some(max) = check.max_cost_usd {
        // Infinity is refused with NaN: nothing could ever cost more than it. So is `-0.0`.
        if !max.is_finite() || max.is_sign_negative() {
            return Err(format!(
                "max_cost_usd must be a number, zero or more, got {max}"
            ));
        }
        // A free step, or a run made only of them, always costs zero.
        let expectation = match step {
            Some(step) if step.is_free() => {
                return Err(format!(
                    "step '{}' is free, so `max_cost_usd` could never fail",
                    step.id
                ));
            }
            Some(step) => on(step, StepExpectation::MaxCostUsd(max)),
            None if workflow.steps.iter().all(Step::is_free) => {
                return Err("every step is free, so `max_cost_usd` could never fail".into());
            }
            None => Expectation::RunCost(max),
        };
        found.push(expectation);
    }

    if found.is_empty() {
        return Err(
            "has no expectation; set one of min_rows, max_failed, max_unparsed, \
             max_dropped_rows, contains, max_cost_usd"
                .into(),
        );
    }
    Ok(found
        .into_iter()
        .map(|expectation| Assertion {
            expectation,
            min_pass_rate,
        })
        .collect())
}

// `'a` says the step handed back is the one passed in, not something borrowed from `key`.
fn named<'a>(step: Option<&'a Step>, key: &str) -> Result<&'a Step, String> {
    step.ok_or_else(|| format!("`{key}` needs a `step` to read"))
}

// Only agent and API fan-outs record branch outcomes; anywhere else the count is always zero.
fn fan_out<'a>(step: Option<&'a Step>, key: &str) -> Result<&'a Step, String> {
    let step = named(step, key)?;
    if step.kind == StepKindTag::Agent && step.fans_out() {
        return Ok(step);
    }
    Err(format!(
        "step '{}' is not an agent or API fan-out, so `{key}` could never fail",
        step.id
    ))
}

// Without `output_type` every reply is kept as text, so none can be unparsed or dropped.
fn typed_fan_out<'a>(step: Option<&'a Step>, key: &str) -> Result<&'a Step, String> {
    let step = fan_out(step, key)?;
    if step.output_type.is_some() {
        return Ok(step);
    }
    Err(format!(
        "step '{}' has no `output_type`, so `{key}` could never fail",
        step.id
    ))
}

// The size of a fan-out over a list written in the file, after `max_items` has cut it.
fn static_items(step: &Step) -> Option<usize> {
    if step.parallel_items.is_empty() {
        return None;
    }
    let listed = step.parallel_items.len();
    Some(step.max_items.map_or(listed, |cap| listed.min(cap)))
}

// A plain request or tool call yields one row per call, failed or not, so the file fixes the count.
fn fixed_rows(step: &Step) -> Option<usize> {
    // Exhaustive: a new step kind will not compile until it says whether its row count can vary.
    let one_row_per_call = match step.kind {
        // A probe decides its own rows, and a declared schema can drop some.
        StepKindTag::Http => step.probe.is_none() && step.output_type.is_none(),
        StepKindTag::Mcp => true,
        StepKindTag::Agent | StepKindTag::Transform => false,
    };
    // Over `parallel_over` the count is the upstream's, which only a run can tell.
    (one_row_per_call && step.parallel_over.is_none()).then(|| static_items(step).unwrap_or(1))
}

// A bound at or above the number of items holds even when every item is lost.
fn below_item_count(step: &Step, max: usize, key: &str) -> Result<(), String> {
    match static_items(step) {
        Some(items) if max >= items => Err(format!(
            "step '{}' fans out over {}, so `{key} = {max}` could never fail",
            step.id,
            plural(items, "item")
        )),
        _ => Ok(()),
    }
}

fn on(step: &Step, expect: StepExpectation) -> Expectation {
    Expectation::Step {
        id: step.id.clone(),
        expect,
    }
}

/// Hand-built workflows and runs, shared by this module's tests and the report's.
#[cfg(test)]
pub(crate) mod fixtures {
    use std::time::Duration;

    use serde_json::json;

    use crate::artifact::{Artifact, Schema};
    use crate::engine::{Branch, BranchOutcome, RunResult, StepResult};
    use crate::workflow::WorkflowFile;

    // One step of each shape the rules tell apart, so every rule has a step it accepts and one it refuses.
    const BASE: &str = r#"
[workflow]
name = "t"
[budget]
max_usd = 1.0
[mcp.servers.local]
command = "mock-server"
[[steps]]
id = "fan"
provider = "claude-code"
prompt = "profile {{ item }}"
parallel_items = ["a", "b", "c", "d", "e"]
output_type = "record"
[[steps]]
id = "loose"
provider = "claude-code"
prompt = "describe {{ item }}"
parallel_items = ["a", "b"]
[[steps]]
id = "api"
prompt = "profile {{ item.n }}"
parallel_over = "fan"
depends_on = ["fan"]
output_type = "record"
[[steps]]
id = "pages"
kind = "http"
url = "https://example.com/{{ item }}"
parallel_items = ["a", "b"]
[[steps]]
id = "feed"
kind = "http"
url = "https://example.com/{{ item.n }}"
parallel_over = "fan"
depends_on = ["fan"]
[[steps]]
id = "sifted"
kind = "http"
url = "https://example.com/{{ item }}"
parallel_items = ["a", "b"]
output_type = "record"
[[steps]]
id = "tool"
kind = "mcp"
server = "local"
tool = "echo"
[[steps]]
id = "tidy"
kind = "transform"
transform = "dedupe"
output_type = "record"
depends_on = ["fan"]
[[steps]]
id = "synth"
provider = "claude-code"
prompt = "combine {{ tidy.output }} and {{ loose.output }}"
depends_on = ["tidy", "loose"]
[output]
step = "synth"
"#;

    /// The base workflow with `checks` (TOML) appended.
    pub(crate) fn workflow(checks: &str) -> WorkflowFile {
        toml::from_str(&format!("{BASE}\n{checks}")).expect("test workflow TOML should parse")
    }

    pub(crate) fn step_result(id: &str, output: Artifact) -> StepResult {
        StepResult {
            id: id.to_string(),
            model: "m".to_string(),
            prompt: String::new(),
            output,
            input_tokens: 0,
            output_tokens: 0,
            cost_usd: 0.0,
            duration: Duration::ZERO,
            branches: Vec::new(),
            skipped: false,
        }
    }

    pub(crate) fn text(id: &str, body: &str) -> StepResult {
        step_result(id, Artifact::text(body))
    }

    /// A step whose output is `rows` records.
    pub(crate) fn records(id: &str, rows: usize) -> StepResult {
        let rows = (0..rows).map(|n| json!({ "n": n })).collect();
        step_result(id, Artifact::records(Schema::record(), rows))
    }

    pub(crate) fn branch(item: &str, outcome: BranchOutcome) -> Branch {
        Branch {
            item: item.to_string(),
            outcome,
        }
    }

    /// A finished run holding `steps`, one second long and free.
    pub(crate) fn run_of(steps: Vec<StepResult>) -> RunResult {
        RunResult {
            output: steps.last().map(StepResult::text).unwrap_or_default(),
            step_results: steps,
            spent_usd: 0.0,
            notional_usd: 0.0,
            duration: Duration::from_secs(1),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::{branch, records, run_of, text, workflow};
    use super::*;
    use crate::engine::BranchOutcome;

    // Panics on more than one line, so each test judges exactly the key its table names.
    fn only(table: &str) -> Assertion {
        let mut all = assertions(&workflow(&format!("[[checks]]\n{table}"))).unwrap();
        assert_eq!(all.len(), 1, "{all:?}");
        all.remove(0)
    }

    fn fails(found: &str) -> Result<(), String> {
        Err(found.to_string())
    }

    #[test]
    fn min_rows_counts_the_rows_that_went_downstream() {
        let check = only("step = \"fan\"\nmin_rows = 2");
        assert_eq!(check.to_string(), "fan: at least 2 rows");
        assert_eq!(check.check(&run_of(vec![records("fan", 2)])), Ok(()));
        // Past the bound as well as on it: `==` in place of `>=` must not pass.
        assert_eq!(check.check(&run_of(vec![records("fan", 3)])), Ok(()));
        assert_eq!(
            check.check(&run_of(vec![records("fan", 1)])),
            fails("expected at least 2 rows, got 1")
        );
        // A typed step whose replies held no JSON falls back to text, which has no rows.
        assert_eq!(
            check.check(&run_of(vec![text("fan", "prose only")])),
            fails("expected at least 2 rows, got 0")
        );
    }

    #[test]
    fn fan_out_keys_count_branch_outcomes() {
        let mut fan = records("fan", 2);
        // Every count differs, so no key can pass by reading another's number.
        fan.branches = vec![
            branch(
                "a",
                BranchOutcome::Rows {
                    kept: 2,
                    dropped: 3,
                },
            ),
            branch("b", BranchOutcome::Unparsed("?".into())),
            branch("c", BranchOutcome::Failed("x".into())),
            branch("d", BranchOutcome::Failed("y".into())),
        ];
        let run = run_of(vec![fan]);

        let cases = [
            ("max_failed", 2, "expected at most 1 failed item, got 2"),
            (
                "max_unparsed",
                1,
                "expected at most 0 unparsed items, got 1",
            ),
            (
                "max_dropped_rows",
                3,
                "expected at most 2 dropped rows, got 3",
            ),
        ];
        for (key, lost, found) in cases {
            let at_the_bound = only(&format!("step = \"fan\"\n{key} = {lost}"));
            assert_eq!(at_the_bound.check(&run), Ok(()), "{key}");
            // Room to spare as well: `==` in place of `<=` must not pass.
            let one_over = only(&format!("step = \"fan\"\n{key} = {}", lost + 1));
            assert_eq!(one_over.check(&run), Ok(()), "{key}");
            let one_under = only(&format!("step = \"fan\"\n{key} = {}", lost - 1));
            assert_eq!(one_under.check(&run), fails(found), "{key}");
        }
    }

    #[test]
    fn contains_ignores_case_and_names_only_what_is_missing() {
        let check = only("step = \"synth\"\ncontains = [\"Serde\", \"tokio\", \"clap\"]");
        assert_eq!(
            check.to_string(),
            r#"synth: contains "Serde", "tokio", "clap""#
        );
        assert_eq!(
            check.check(&run_of(vec![text("synth", "SERDE, Tokio and clap")])),
            Ok(())
        );
        assert_eq!(
            check.check(&run_of(vec![text("synth", "only serde here")])),
            fails(r#"expected the text to contain "tokio", "clap", but it does not"#)
        );
    }

    // "ΟΔΟΣ" lowercases to "οδος" on its own but to "οδοσ…" inside a longer word.
    #[test]
    fn contains_finds_a_verbatim_string_whatever_follows_it() {
        let check = only("step = \"synth\"\ncontains = [\"ΟΔΟΣ\"]");
        assert_eq!(check.check(&run_of(vec![text("synth", "ΟΔΟΣΑ")])), Ok(()));
        assert_eq!(check.check(&run_of(vec![text("synth", "οδοσα")])), Ok(()));
        // And the word on its own, lowercased the way Greek writes it, with a final sigma.
        assert_eq!(check.check(&run_of(vec![text("synth", "η οδος")])), Ok(()));
    }

    // The fallback text is headed by item labels, so the label must not satisfy the check.
    #[test]
    fn contains_fails_on_a_typed_fan_out_that_parsed_no_rows() {
        let check = only("step = \"fan\"\ncontains = [\"serde\"]");
        let mut fan = text("fan", "--- serde ---\nI cannot help with that.");
        fan.branches = vec![branch(
            "serde",
            BranchOutcome::Unparsed("I cannot help with that.".into()),
        )];
        assert_eq!(
            check.check(&run_of(vec![fan])),
            fails(
                "expected the text to contain \"serde\", but the step parsed no rows, so there \
                 is nothing to search"
            )
        );
    }

    #[test]
    fn contains_reads_records_as_the_json_a_prompt_would_see() {
        let check = only("step = \"fan\"\ncontains = [\"\\\"n\\\": 1\"]");
        assert_eq!(check.check(&run_of(vec![records("fan", 2)])), Ok(()));
        assert!(check.check(&run_of(vec![records("fan", 1)])).is_err());
    }

    #[test]
    fn contains_without_a_step_reads_the_output_step() {
        let check = only("contains = [\"done\"]");
        assert_eq!(check.to_string(), "synth: contains \"done\"");
        assert_eq!(check.check(&run_of(vec![text("synth", "Done.")])), Ok(()));
    }

    #[test]
    fn step_cost_allows_for_float_error_and_no_more() {
        let check = only("step = \"fan\"\nmax_cost_usd = 0.3");
        assert_eq!(check.to_string(), "fan: costs at most $0.3000");

        let mut fan = records("fan", 1);
        // In f64 this sum is 0.30000000000000004: over the bound by rounding alone.
        fan.cost_usd = 0.1 + 0.2;
        assert_eq!(check.check(&run_of(vec![fan])), Ok(()));

        let mut fan = records("fan", 1);
        fan.cost_usd = 0.31;
        assert_eq!(
            check.check(&run_of(vec![fan])),
            fails("expected a cost of at most $0.3000, got $0.3100")
        );
    }

    #[test]
    fn a_cost_failure_shows_enough_decimals_to_tell_the_figures_apart() {
        let check = only("step = \"fan\"\nmax_cost_usd = 0.05");
        let mut fan = records("fan", 1);
        fan.cost_usd = 0.05003;
        assert_eq!(
            check.check(&run_of(vec![fan])),
            fails("expected a cost of at most $0.050000, got $0.050030")
        );
        // A bound below four decimals is labelled as written, not as $0.0000.
        let tiny = only("step = \"fan\"\nmax_cost_usd = 0.00002");
        assert_eq!(tiny.to_string(), "fan: costs at most $0.00002");
    }

    // The run cost less because it did less: that is not the bound being met.
    #[test]
    fn run_cost_fails_on_a_run_that_skipped_a_step() {
        let check = only("max_cost_usd = 0.5");
        let mut fan = text("fan", "[SKIPPED — budget limit reached.]");
        fan.skipped = true;
        assert_eq!(
            check.check(&run_of(vec![fan, text("synth", "x")])),
            fails("step 'fan' was skipped: [SKIPPED — budget limit reached.]")
        );
    }

    #[test]
    fn run_cost_adds_metered_and_notional_spend() {
        let check = only("max_cost_usd = 0.5");
        assert_eq!(check.to_string(), "run costs at most $0.5000");

        let mut run = run_of(vec![text("synth", "x")]);
        run.spent_usd = 0.2;
        run.notional_usd = 0.3;
        assert_eq!(check.check(&run), Ok(()));
        run.notional_usd = 0.4;
        assert_eq!(
            check.check(&run),
            fails("expected a cost of at most $0.5000, got $0.6000")
        );
    }

    #[test]
    fn a_check_on_a_skipped_step_fails_even_when_its_count_would_hold() {
        let check = only("step = \"fan\"\nmax_failed = 0");
        let note = "[SKIPPED — budget limit of $1.0000 reached\nbefore this step could run.]";

        // No branches and no cost: unmarked, a skipped step reads as a clean fan-out.
        assert_eq!(check.check(&run_of(vec![text("fan", note)])), Ok(()));

        let mut fan = text("fan", note);
        fan.skipped = true;
        assert_eq!(
            check.check(&run_of(vec![fan])),
            fails(
                "step 'fan' was skipped: [SKIPPED — budget limit of $1.0000 reached before this \
                 step could run.]"
            )
        );
    }

    #[test]
    fn a_check_on_a_step_with_no_result_fails() {
        let check = only("step = \"fan\"\nmin_rows = 1");
        assert_eq!(
            check.check(&run_of(vec![text("synth", "x")])),
            fails("step 'fan' produced no result")
        );
    }

    #[test]
    fn a_table_becomes_one_assertion_per_key_in_a_fixed_order() {
        let all = assertions(&workflow(
            r#"
[[checks]]
step = "fan"
max_cost_usd = 0.25
contains = ["x"]
max_dropped_rows = 0
max_unparsed = 1
max_failed = 2
min_rows = 3
min_pass_rate = 0.5

[[checks]]
max_cost_usd = 1
"#,
        ))
        .unwrap();

        let labels: Vec<String> = all.iter().map(ToString::to_string).collect();
        assert_eq!(
            labels,
            [
                "fan: at least 3 rows",
                "fan: at most 2 failed items",
                "fan: at most 1 unparsed item",
                "fan: at most 0 dropped rows",
                "fan: contains \"x\"",
                "fan: costs at most $0.2500",
                "run costs at most $1.0000",
            ]
        );
        // A table's rate covers every key in it; a table without one must hold on every run.
        let rates: Vec<f64> = all.iter().map(|a| a.min_pass_rate).collect();
        assert_eq!(rates, [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn each_key_is_accepted_where_it_can_be_judged() {
        let tables = [
            // A transform always produces records, with or without a fan-out.
            "step = \"tidy\"\nmin_rows = 1",
            // An untyped fan-out still records which items failed.
            "step = \"loose\"\nmax_failed = 0",
            // One short of the item count can still fail.
            "step = \"fan\"\nmax_failed = 4\nmax_unparsed = 4",
            // A fan-out with no `provider` runs on the API and records branches like any other.
            "step = \"api\"\nmax_failed = 0\nmax_unparsed = 0\nmax_dropped_rows = 0",
            // Over `parallel_over` the number of requests is the upstream's, so the count can vary.
            "step = \"feed\"\nmin_rows = 1",
            // A declared schema can drop rows, so the file no longer fixes how many come out.
            "step = \"sifted\"\nmin_rows = 1",
            "step = \"synth\"\nmax_cost_usd = 0.1",
            // A typed fan-out's text is its rows, which carry no item headers.
            "step = \"fan\"\ncontains = [\"x\"]",
            "step = \"pages\"\ncontains = [\"x\"]",
        ];
        for table in tables {
            let wf = workflow(&format!("[[checks]]\n{table}"));
            assert!(assertions(&wf).is_ok(), "{table}");
        }
        // A workflow that declares no checks is still a valid workflow.
        assert!(assertions(&workflow("")).unwrap().is_empty());
        assert!(crate::validator::validate_workflow(&workflow("")).is_ok());
    }

    // Asserts on the message, so a refactor cannot silently swap which rule fired.
    fn assert_rejects(checks: &str, expected: &str) {
        let err = assertions(&workflow(checks)).unwrap_err().to_string();
        assert!(
            err.contains(expected),
            "expected an error containing '{expected}', got: {err}"
        );
    }

    #[test]
    fn rejects_a_check_that_could_never_pass_or_never_fail() {
        let cases = [
            (
                "step = \"ghost\"\nmin_rows = 1",
                "check 1: step 'ghost' does not match any step id",
            ),
            ("step = \"fan\"", "check 1: has no expectation"),
            ("step = \"fan\"\ncontains = []", "has no expectation"),
            (
                "step = \"fan\"\nmin_rows = 1\nmin_pass_rate = 0.0",
                "min_pass_rate must be above 0 and at most 1, got 0",
            ),
            (
                "step = \"fan\"\nmin_rows = 1\nmin_pass_rate = 1.5",
                "at most 1, got 1.5",
            ),
            (
                "step = \"fan\"\nmin_rows = 1\nmin_pass_rate = nan",
                "at most 1, got NaN",
            ),
            ("min_rows = 1", "`min_rows` needs a `step` to read"),
            ("max_failed = 0", "`max_failed` needs a `step` to read"),
            ("max_unparsed = 0", "`max_unparsed` needs a `step` to read"),
            (
                "max_dropped_rows = 0",
                "`max_dropped_rows` needs a `step` to read",
            ),
            (
                "step = \"fan\"\nmin_rows = 0",
                "min_rows = 0 could never fail",
            ),
            (
                "step = \"loose\"\nmin_rows = 1",
                "step 'loose' has no `output_type`, so it never produces rows",
            ),
            (
                "step = \"synth\"\nmax_failed = 0",
                "step 'synth' is not an agent or API fan-out, so `max_failed` could never fail",
            ),
            (
                "step = \"tidy\"\nmax_unparsed = 0",
                "step 'tidy' is not an agent or API fan-out, so `max_unparsed` could never fail",
            ),
            // An HTTP fan-out fans out, but keeps each item's status in its row, not in a branch.
            (
                "step = \"pages\"\nmax_failed = 0",
                "step 'pages' is not an agent or API fan-out, so `max_failed` could never fail",
            ),
            (
                "step = \"fan\"\nmax_failed = 5",
                "step 'fan' fans out over 5 items, so `max_failed = 5` could never fail",
            ),
            (
                "step = \"fan\"\nmax_unparsed = 9",
                "step 'fan' fans out over 5 items, so `max_unparsed = 9` could never fail",
            ),
            (
                "step = \"pages\"\nmin_rows = 2",
                "step 'pages' always produces 2 rows, one per call whether or not the call worked, \
                 so `min_rows = 2` could never fail",
            ),
            (
                "step = \"pages\"\nmin_rows = 3",
                "so `min_rows = 3` could never pass",
            ),
            (
                "step = \"tool\"\nmin_rows = 1",
                "step 'tool' always produces 1 row, one per call",
            ),
            (
                "step = \"loose\"\ncontains = [\"x\"]",
                "step 'loose' is a fan-out without `output_type`, so its text carries every item's label",
            ),
            (
                "step = \"loose\"\nmax_unparsed = 0",
                "step 'loose' has no `output_type`, so `max_unparsed` could never fail",
            ),
            (
                "step = \"loose\"\nmax_dropped_rows = 0",
                "step 'loose' has no `output_type`, so `max_dropped_rows` could never fail",
            ),
            (
                "contains = [\"ok\", \"\"]",
                "`contains` holds an empty string",
            ),
            (
                "max_cost_usd = -0.5",
                "max_cost_usd must be a number, zero or more, got -0.5",
            ),
            ("max_cost_usd = inf", "zero or more, got inf"),
            ("max_cost_usd = -0.0", "zero or more, got -0"),
            ("max_cost_usd = nan", "zero or more, got NaN"),
            (
                "step = \"tidy\"\nmax_cost_usd = 0.1",
                "step 'tidy' is free, so `max_cost_usd` could never fail",
            ),
        ];
        for (table, expected) in cases {
            assert_rejects(&format!("[[checks]]\n{table}"), expected);
        }
    }

    #[test]
    fn an_error_names_the_table_by_its_position() {
        assert_rejects(
            "[[checks]]\nstep = \"fan\"\nmin_rows = 1\n[[checks]]\nstep = \"fan\"",
            "check 2: has no expectation",
        );
    }

    #[test]
    fn run_cost_is_refused_when_no_step_can_cost_anything() {
        let wf: WorkflowFile = toml::from_str(
            r#"
[workflow]
name = "free"
[budget]
max_usd = 1.0
[[steps]]
id = "fetch"
kind = "http"
url = "https://example.com"
[output]
step = "fetch"
[[checks]]
max_cost_usd = 0.1
"#,
        )
        .unwrap();
        let err = assertions(&wf).unwrap_err().to_string();
        assert!(
            err.contains("every step is free, so `max_cost_usd` could never fail"),
            "{err}"
        );
    }

    // A misspelled key must not parse into a table that checks nothing.
    #[test]
    fn an_unknown_key_is_a_parse_error() {
        let src = format!(
            "{}\n[[checks]]\nstep = \"a\"\nmin_row = 1",
            "[workflow]\nname = \"t\"\n[budget]\nmax_usd = 1.0\n[[steps]]\nid = \"a\"\nprompt = \"p\"\n[output]\nstep = \"a\""
        );
        let err = toml::from_str::<WorkflowFile>(&src)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unknown field `min_row`"), "{err}");
    }

    // `[[check]]` used to parse as a workflow with one check fewer, and the eval then said PASS.
    #[test]
    fn a_misspelled_table_name_is_a_parse_error() {
        let src = "[workflow]\nname = \"t\"\n[budget]\nmax_usd = 1.0\n[[steps]]\nid = \"a\"\n\
                   prompt = \"p\"\n[output]\nstep = \"a\"\n[[check]]\ncontains = [\"x\"]";
        let err = toml::from_str::<WorkflowFile>(src).unwrap_err().to_string();
        assert!(err.contains("unknown field `check`"), "{err}");
    }

    // The same check is refused when no step is named and the output step is the untyped fan-out.
    #[test]
    fn contains_without_a_step_is_refused_when_the_output_is_an_untyped_fan_out() {
        let wf: WorkflowFile = toml::from_str(
            r#"
[workflow]
name = "t"
[budget]
max_usd = 1.0
[[steps]]
id = "research"
provider = "claude-code"
prompt = "look into {{ item }}"
parallel_items = ["serde", "tokio"]
[output]
step = "research"
[[checks]]
contains = ["serde"]
"#,
        )
        .unwrap();
        let err = assertions(&wf).unwrap_err().to_string();
        assert!(
            err.contains("check 1: step 'research' is a fan-out without `output_type`"),
            "{err}"
        );
    }

    #[test]
    fn the_validator_refuses_a_workflow_with_a_bad_check() {
        let wf = workflow("[[checks]]\nstep = \"synth\"\nmax_failed = 0");
        let err = crate::validator::validate_workflow(&wf)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid workflow: check 1: step 'synth' is not an agent or API fan-out"),
            "{err}"
        );
    }
}
