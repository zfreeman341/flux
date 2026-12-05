use clap::{Args, Parser, Subcommand};
use std::num::NonZeroUsize;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(name = "flux", about = "Multi-agent LLM workflow runner", version)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Execute a workflow
    Run(RunArgs),
    /// Run a workflow several times and count how often each of its checks held
    Eval(EvalArgs),
    /// Validate a workflow file without running it
    Validate(ValidateArgs),
    /// Show what a workflow would do and estimate its cost
    Explain(ExplainArgs),
    /// List supported models
    ListModels,
}

// Not a doc comment: clap would print one as the description of a command that flattens this in.
#[derive(Debug, Args)]
pub struct InputArgs {
    /// Input key=value pair; may be repeated for multiple inputs.
    /// A bare value (no '=') maps to key "input".
    /// Example: --input sector="battery storage" --input region="EU"
    #[arg(long = "input")]
    pub inputs: Vec<String>,

    /// Read an input from a file as key=path; may be repeated.
    /// A bare path (no '=') maps to key "input".
    /// Example: --input-file notes=~/research/notes.md
    #[arg(long = "input-file")]
    pub input_files: Vec<String>,
}

#[derive(Debug, Args)]
pub struct RunArgs {
    /// Path to the workflow TOML file
    pub workflow: PathBuf,

    #[command(flatten)]
    pub input: InputArgs,

    /// Write output to a file instead of the default outputs/ directory
    #[arg(long)]
    pub output: Option<PathBuf>,

    /// Increase logging verbosity
    #[arg(short, long)]
    pub verbose: bool,
}

#[derive(Debug, Args)]
pub struct EvalArgs {
    /// Path to the workflow TOML file; it must declare at least one check
    pub workflow: PathBuf,

    #[command(flatten)]
    pub input: InputArgs,

    /// How many times to run the workflow. Each run gets the workflow's whole budget.
    #[arg(long, default_value = "3")]
    pub runs: NonZeroUsize,

    /// Increase logging verbosity
    #[arg(short, long)]
    pub verbose: bool,
}

#[derive(Debug, Args)]
pub struct ValidateArgs {
    /// Path to the workflow TOML file
    pub workflow: PathBuf,
}

#[derive(Debug, Args)]
pub struct ExplainArgs {
    /// Path to the workflow TOML file
    pub workflow: PathBuf,
}
