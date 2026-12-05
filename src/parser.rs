use std::path::Path;

use crate::workflow::WorkflowFile;

pub fn parse_workflow(path: &Path) -> crate::Result<WorkflowFile> {
    parse_workflow_str(&std::fs::read_to_string(path)?)
}

/// Parses a workflow from text already in hand, for a caller that also keeps the text.
pub fn parse_workflow_str(source: &str) -> crate::Result<WorkflowFile> {
    Ok(toml::from_str(source)?)
}
