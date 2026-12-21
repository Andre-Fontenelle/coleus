//! Optional `DiagnosticRecorder` populated exclusively under `SolveMode::Diagnostic`
//! so `SolveMode::Production` retains zero intermediate matrix snapshots.

use crate::SolveMode;

/// Snapshot of selected pipeline metadata / small-model inspection diagnostics.
#[derive(Clone, Debug, Default)]
pub struct DiagnosticRecorder {
    pub enabled: bool,
    pub step_notes: Vec<(u8, String)>,
}

impl DiagnosticRecorder {
    pub fn for_mode(mode: SolveMode) -> Self {
        Self {
            enabled: matches!(mode, SolveMode::Diagnostic),
            step_notes: Vec::new(),
        }
    }

    #[inline]
    pub fn record_note(&mut self, step: u8, note: impl Into<String>) {
        if self.enabled {
            self.step_notes.push((step, note.into()));
        }
    }
}
