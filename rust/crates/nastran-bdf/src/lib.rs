//! Memory-mapped NASTRAN BDF parser (IFP) producing [`nastran_core::Model`].
//!
//! Full small-field, large-field, free-field, continuation, and `INCLUDE` parsing
//! lands in Phase 2.

use std::path::Path;

use nastran_core::{Model, NastranError};

/// Parse a NASTRAN `.bdf` / `.dat` input deck into a [`Model`].
pub fn parse_bdf_file(_path: &Path) -> Result<Model, NastranError> {
    Err(NastranError::NotImplemented(
        "nastran-bdf parser is scheduled for Phase 2",
    ))
}
