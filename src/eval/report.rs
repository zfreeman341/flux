//! Counting checks across runs, and rendering what was counted.

use std::fmt;
use std::time::Duration;

use super::Assertion;
use crate::FluxError;
use crate::cost::{BudgetTracker, notional_note};
use crate::engine::{RunResult, one_line, plural};
use crate::workflow::WorkflowFile;

/// The widest check label the table prints whole; a longer one is cut to fit.
const LABEL_CAP: usize = 60;

/// How often each of a workflow's checks held, over the runs recorded so far.
///
/// Build one with [`Report::new`], give it every run through [`Report::record`]
/// or [`Report::record_failed`], then print it or ask [`Report::passed`].
#[derive(Debug)]
pub struct Report {
    lines: Vec<Line>,
    runs: usize,
    /// Runs that ended in an error instead of a result: the run's number and the error.
    failed_runs: Vec<(usize, String)>,
    spent_usd: f64,
    notional_usd: f64,
    duration: Duration,
}

#[derive(Debug)]
struct Line {
    assertion: Assertion,
    passed: usize,
    /// The first run that did not satisfy it, and what was found instead.
    first_failure: Option<(usize, String)>,
}

impl Line {
    fn needs(&self, runs: usize) -> usize {
        required_passes(runs, self.assertion.min_pass_rate)
    }

    // Nothing measured is not a pass, so a report with no runs meets no check.
    fn met(&self, runs: usize) -> bool {
        runs > 0 && self.passed >= self.needs(runs)
    }
}

/// The fewest of `runs` that reach `min_pass_rate`.
///
/// Counted up rather than computed with `ceil`: `0.28 * 25.0` is
/// `7.000000000000001` in `f64`, which `ceil` would turn into 8 runs when 7 of
/// 25 already reaches the rate.
fn required_passes(runs: usize, min_pass_rate: f64) -> usize {
    (0..=runs)
        .find(|&passed| passed as f64 / runs as f64 >= min_pass_rate)
        // Reached only with no runs, where 0/0 is NaN and compares false.
        .unwrap_or(runs)
}

impl Report {
    /// Resolves `workflow`'s `[[checks]]` into the lines of a report.
    ///
    /// A workflow that declares none is an error: an eval with nothing to check
    /// would pass by saying nothing.
    pub fn new(workflow: &WorkflowFile) -> crate::Result<Self> {
        let assertions = super::assertions(workflow)?;
        if assertions.is_empty() {
            return Err(FluxError::Config(
                "the workflow declares no [[checks]], so there is nothing to evaluate".into(),
            ));
        }
        let lines = assertions
            .into_iter()
            .map(|assertion| Line {
                assertion,
                passed: 0,
                first_failure: None,
            })
            .collect();
        Ok(Self {
            lines,
            runs: 0,
            failed_runs: Vec::new(),
            spent_usd: 0.0,
            notional_usd: 0.0,
            duration: Duration::ZERO,
        })
    }

    /// Judges one finished run against every check. Returns how many it satisfied.
    pub fn record(&mut self, run: &RunResult) -> usize {
        self.runs += 1;
        self.spent_usd += run.spent_usd;
        self.notional_usd += run.notional_usd;
        self.duration += run.duration;

        let number = self.runs;
        let mut satisfied = 0;
        for line in &mut self.lines {
            match line.assertion.check(run) {
                Ok(()) => {
                    line.passed += 1;
                    satisfied += 1;
                }
                // Only the first is kept: later failures of the same check are counted, not shown.
                Err(found) => {
                    line.first_failure.get_or_insert((number, found));
                }
            }
        }
        satisfied
    }

    /// Counts a run that ended in an error. It satisfied nothing, so it counts
    /// against every check.
    ///
    /// `budget` is the tracker that run drew on: what it spent before failing is still spent.
    pub fn record_failed(&mut self, error: &FluxError, budget: &BudgetTracker, duration: Duration) {
        self.runs += 1;
        self.spent_usd += budget.spent_usd;
        self.notional_usd += budget.notional_usd;
        self.duration += duration;
        self.failed_runs.push((self.runs, error.to_string()));
    }

    /// True when at least one run was recorded and every check met its pass rate.
    pub fn passed(&self) -> bool {
        self.lines.iter().all(|line| line.met(self.runs))
    }

    /// How many runs satisfied each check, in the order the report lists them.
    pub fn passes(&self) -> Vec<usize> {
        self.lines.iter().map(|line| line.passed).collect()
    }
}

impl fmt::Display for Report {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let runs = self.runs;
        let labels: Vec<String> = self
            .lines
            .iter()
            .map(|line| line.assertion.to_string())
            .collect();
        let width = labels
            .iter()
            .map(|label| label.chars().count())
            .max()
            .unwrap_or(0)
            .clamp("Check".len(), LABEL_CAP);
        // Wide enough for the header word or for "runs/runs", whichever is longer.
        let count = format!("{runs}/{runs}").len();
        let (passed_w, needs_w) = (count.max("Passed".len()), count.max("Needs".len()));

        writeln!(
            f,
            "{:<width$}  {:>passed_w$}  {:>needs_w$}",
            "Check", "Passed", "Needs"
        )?;
        for (line, label) in self.lines.iter().zip(&labels) {
            let passed = format!("{}/{runs}", line.passed);
            let needs = format!("{}/{runs}", line.needs(runs));
            let verdict = if line.met(runs) { "" } else { "  FAIL" };
            writeln!(
                f,
                "{:<width$}  {passed:>passed_w$}  {needs:>needs_w$}{verdict}",
                fit(label, width)
            )?;
        }

        let failures =
            self.lines.iter().zip(&labels).filter_map(|(line, label)| {
                line.first_failure.as_ref().map(|first| (label, first))
            });
        // `peekable` lets the heading be skipped when there is nothing to list under it.
        let mut failures = failures.peekable();
        if failures.peek().is_some() {
            writeln!(f, "\nFirst failure of each check:")?;
            for (label, (run, found)) in failures {
                writeln!(f, "  {label}\n    run {run}: {found}")?;
            }
        }

        if !self.failed_runs.is_empty() {
            writeln!(
                f,
                "\nRuns that failed outright (each counts against every check):"
            )?;
            for (run, error) in &self.failed_runs {
                writeln!(f, "  run {run}: {}", one_line(error))?;
            }
        }

        writeln!(
            f,
            "\n{} in {:.1}s, cost ${:.4}{}",
            plural(runs, "run"),
            self.duration.as_secs_f64(),
            self.spent_usd,
            notional_note(self.notional_usd)
        )?;
        let met = self.lines.iter().filter(|line| line.met(runs)).count();
        let verdict = if self.passed() { "PASS" } else { "FAIL" };
        write!(
            f,
            "{verdict}: {met}/{} checks met their pass rate",
            self.lines.len()
        )
    }
}

// Cut by characters, not bytes: a byte index can land inside a character and panic.
fn fit(label: &str, width: usize) -> String {
    if label.chars().count() <= width {
        return label.to_string();
    }
    // One short of the width, leaving room for the mark that says it was cut.
    let kept: String = label.chars().take(width.saturating_sub(1)).collect();
    format!("{kept}…")
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;

    use super::super::fixtures::{branch, records, run_of, text, workflow};
    use super::*;
    use crate::engine::{BranchOutcome, Engine};
    use crate::provider::{AgentProvider, AgentRequest, AgentResponse, Billing};

    const CHECKS: &str = r#"
[[checks]]
step = "fan"
min_rows = 2
max_failed = 0

[[checks]]
contains = ["done"]
min_pass_rate = 0.5
"#;

    // Satisfies every check in `CHECKS`.
    fn good_run() -> RunResult {
        let mut run = run_of(vec![records("fan", 2), text("synth", "All done.")]);
        run.spent_usd = 0.05;
        run.notional_usd = 0.01;
        run
    }

    // Satisfies none of them: one row, one failed item, and no "done" in the output.
    fn bad_run() -> RunResult {
        let mut fan = records("fan", 1);
        fan.branches = vec![branch("b", BranchOutcome::Failed("x".into()))];
        let mut run = run_of(vec![fan, text("synth", "nothing to report")]);
        run.spent_usd = 0.05;
        run.notional_usd = 0.01;
        run
    }

    #[test]
    fn required_passes_is_the_fewest_runs_that_reach_the_rate() {
        assert_eq!(required_passes(5, 1.0), 5);
        assert_eq!(required_passes(5, 0.8), 4);
        // 2 of 3 is 0.666…, which is short of 0.67.
        assert_eq!(required_passes(3, 0.67), 3);
        assert_eq!(required_passes(3, 0.66), 2);
        assert_eq!(required_passes(10, 0.7), 7);
        // The case `ceil` gets wrong: 0.28 * 25.0 is a hair over 7, and so is 0.07 * 100.0.
        assert_eq!(required_passes(25, 0.28), 7);
        assert_eq!(required_passes(100, 0.07), 7);
        // Any rate above zero needs at least one pass.
        assert_eq!(required_passes(4, 0.001), 1);
        assert_eq!(required_passes(1, 0.5), 1);
        assert_eq!(required_passes(0, 1.0), 0);
    }

    #[test]
    fn a_report_counts_passes_and_keeps_the_first_failure() {
        let mut report = Report::new(&workflow(CHECKS)).unwrap();
        assert_eq!(report.record(&good_run()), 3);
        assert_eq!(report.record(&bad_run()), 0);
        assert_eq!(report.record(&bad_run()), 0);
        assert_eq!(report.record(&good_run()), 3);

        assert_eq!(report.passes(), [2, 2, 2]);
        // 2 of 4 meets the last check's 0.5, but the first two must hold on every run.
        assert!(!report.passed());
        let first_failures: Vec<usize> = report
            .lines
            .iter()
            .map(|line| line.first_failure.as_ref().unwrap().0)
            .collect();
        assert_eq!(first_failures, [2, 2, 2]);
    }

    #[test]
    fn a_report_passes_when_every_check_meets_its_rate() {
        let wf = workflow(
            "[[checks]]\nstep = \"fan\"\nmin_rows = 2\nmax_failed = 0\nmin_pass_rate = 0.5",
        );
        let mut report = Report::new(&wf).unwrap();
        report.record(&good_run());
        report.record(&bad_run());
        assert!(report.passed());
        let rendered = report.to_string();
        assert!(
            rendered.ends_with("PASS: 2/2 checks met their pass rate"),
            "{rendered}"
        );
        assert!(!rendered.contains("FAIL"), "{rendered}");
    }

    #[test]
    fn a_run_that_failed_outright_counts_against_every_check() {
        let mut report = Report::new(&workflow(CHECKS)).unwrap();
        report.record(&good_run());
        let budget = BudgetTracker::new(1.0);
        report.record_failed(
            &FluxError::Agent("boom".into()),
            &budget,
            Duration::from_secs(1),
        );

        // One pass out of two runs, not one out of one.
        assert_eq!(report.passes(), [1, 1, 1]);
        assert!(!report.passed());
        // Nothing was judged in that run, so no check lists it as its failure.
        assert!(report.lines.iter().all(|line| line.first_failure.is_none()));
    }

    #[test]
    fn a_report_with_no_runs_has_not_passed() {
        let report = Report::new(&workflow(CHECKS)).unwrap();
        assert!(!report.passed());
        assert!(
            report
                .to_string()
                .ends_with("FAIL: 0/3 checks met their pass rate")
        );
    }

    #[test]
    fn a_workflow_without_checks_is_refused() {
        let err = Report::new(&workflow("")).unwrap_err().to_string();
        assert!(err.contains("declares no [[checks]]"), "{err}");
    }

    #[test]
    fn the_rendered_report_reads_as_a_table_then_the_failures_then_the_verdict() {
        let mut report = Report::new(&workflow(CHECKS)).unwrap();
        report.record(&good_run());
        report.record(&bad_run());
        let mut budget = BudgetTracker::new(1.0);
        budget.add(0.05).unwrap();
        budget.add_notional(0.01);
        // An agent error can carry a whole stderr; the report keeps it to one line.
        report.record_failed(
            &FluxError::Agent("boom\n  second line".into()),
            &budget,
            Duration::from_millis(500),
        );
        report.record(&good_run());

        let expected = concat!(
            "Check                        Passed  Needs\n",
            "fan: at least 2 rows            2/4    4/4  FAIL\n",
            "fan: at most 0 failed items     2/4    4/4  FAIL\n",
            "synth: contains \"done\"          2/4    2/4\n",
            "\n",
            "First failure of each check:\n",
            "  fan: at least 2 rows\n",
            "    run 2: expected at least 2 rows, got 1\n",
            "  fan: at most 0 failed items\n",
            "    run 2: expected at most 0 failed items, got 1\n",
            "  synth: contains \"done\"\n",
            "    run 2: expected the text to contain \"done\", but it does not\n",
            "\n",
            "Runs that failed outright (each counts against every check):\n",
            "  run 3: agent error: boom second line\n",
            "\n",
            "4 runs in 3.5s, cost $0.2000 (+ $0.0400 notional, billed to the agent CLI's own plan)\n",
            "FAIL: 1/3 checks met their pass rate",
        );
        assert_eq!(report.to_string(), expected);
    }

    #[test]
    fn a_label_too_long_for_the_table_is_cut_by_characters() {
        assert_eq!(fit("short", 60), "short");
        // "é" is two bytes: cutting at byte 59 would split one and panic.
        assert_eq!(fit(&"é".repeat(70), 60), format!("{}…", "é".repeat(59)));

        let long = "x".repeat(80);
        let wf = workflow(&format!("[[checks]]\ncontains = [\"{long}\"]"));
        let mut report = Report::new(&wf).unwrap();
        report.record(&good_run());
        let rendered = report.to_string();
        let row = rendered.lines().nth(1).unwrap();
        assert!(row.starts_with("synth: contains \"xxx"), "{row}");
        assert!(row.contains("…     0/1    1/1  FAIL"), "{row}");
        // The failure section still shows the label whole.
        assert!(rendered.contains(&format!("  synth: contains \"{long}\"\n")));
    }

    // Counts its calls, which is what lets one workflow come out differently from run to run.
    struct Unsteady {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl AgentProvider for Unsteady {
        async fn run(&self, _request: AgentRequest) -> crate::Result<AgentResponse> {
            // `fetch_add` returns the count before adding, so the first call sees 0.
            let output = match self.calls.fetch_add(1, Ordering::SeqCst) {
                1 => r#"[{"n": 1}]"#,
                2 => return Err(FluxError::Agent("rate limited".into())),
                _ => r#"[{"n": 1}, {"n": 2}]"#,
            };
            Ok(AgentResponse {
                output: output.to_string(),
                duration: Duration::ZERO,
                cost_usd: None,
            })
        }

        fn billing(&self) -> Billing {
            Billing::Notional
        }
    }

    // The loop `flux eval` runs, against an agent that is right on some runs and not others.
    #[tokio::test]
    async fn the_same_workflow_can_hold_a_check_on_some_runs_and_not_others() {
        let wf: WorkflowFile = toml::from_str(
            r#"
[workflow]
name = "t"
[budget]
max_usd = 1.0
[[steps]]
id = "only"
provider = "claude-code"
prompt = "list them"
output_type = "record"
[output]
step = "only"
[[checks]]
step = "only"
min_rows = 2
min_pass_rate = 0.5
"#,
        )
        .unwrap();
        let engine = Engine::agents_only(Arc::new(Unsteady {
            calls: AtomicUsize::new(0),
        }))
        .unwrap();
        let mut report = Report::new(&wf).unwrap();

        for _ in 0..4 {
            // A fresh tracker each time: every run gets the whole budget.
            let mut budget = BudgetTracker::new(wf.budget.max_usd);
            match engine.run(&wf, &HashMap::new(), &mut budget).await {
                Ok(run) => {
                    report.record(&run);
                }
                Err(e) => report.record_failed(&e, &budget, Duration::ZERO),
            }
        }

        assert_eq!(report.passes(), [2]);
        // Two of four reaches 0.5, so the check is met even with a short run and a failed one.
        assert!(report.passed());
        let rendered = report.to_string();
        assert!(
            rendered.contains("    run 2: expected at least 2 rows, got 1\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("  run 3: agent error: rate limited\n"),
            "{rendered}"
        );
    }
}
