//! Step 12 (`OFP`): Buffered `.f06` output formatter matching `sol103_beam.py`.

use std::fmt::Write;

use nastran_core::{DOF_LABELS, Model};

use crate::Sol103Result;

/// Format a NASTRAN SOL 103 `.f06`-style report into a `String`.
pub fn format_f06_output(model: &Model, res: &Sol103Result, print_all_modes: bool) -> String {
    let mut out = String::with_capacity(4096);
    let bar = "=".repeat(98);
    let _ = writeln!(out, "{bar}");
    let _ = writeln!(out, "  NASTRAN SOL 103 (NORMAL MODES) — {}", model.title);
    let _ = writeln!(out, "{bar}");

    let _ = writeln!(
        out,
        "  DOF Set Sizes:  g={}  ->  (m={}) n={}  ->  (s={}) f={}  ->  (o={}) a={}  ->  (r={}) l={}",
        res.n_g_dofs,
        res.n_m_dofs,
        res.n_n_dofs,
        res.n_s_dofs,
        res.n_f_dofs,
        res.n_o_dofs,
        res.n_a_dofs,
        res.rbmg.r_in_a.len(),
        res.rbmg.l_in_a.len(),
    );
    let max_res = res
        .residuals
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    let _ = writeln!(out, "  Step 8 Solver:  {}", res.solver_used);
    let high_str = match (res.sturm_high_shift, res.sturm_high_count) {
        (Some(sh), Some(hc)) => format!("nu({sh:.3e})={hc}"),
        _ => "nu(high)=N/A".to_string(),
    };
    let _ = writeln!(
        out,
        "  Shift & Sturm:  sigma = {:.4e}   |   nu(sigma)={}, {}   |   {}",
        res.shift_used, res.sturm_low_count, high_str, res.sturm_detail
    );
    let _ = writeln!(
        out,
        "  Quality Checks: Max M-Ortho Err: {:.2e}   |   Max Residual: {:.2e}",
        res.max_m_ortho_err, max_res
    );

    if !res.autospc_dofs.is_empty() {
        let _ = writeln!(
            out,
            "\n                       G R I D   P O I N T   S I N G U L A R I T Y   T A B L E   ( G P S T )"
        );
        let _ = writeln!(
            out,
            "    POINT ID.   TYPE   FAILED DOF   STIFFNESS RATIO   ACTION"
        );
        let _ = writeln!(out, "    {}", "-".repeat(68));
        let action_str = if model.params.autospc {
            "AUTOSPC -> s-set"
        } else {
            "REPORTED ONLY (AUTOSPC=NO)"
        };
        for &(id, comp, ratio) in &res.autospc_dofs {
            let lbl = DOF_LABELS.get((comp.saturating_sub(1)) as usize).copied().unwrap_or("S1");
            let _ = writeln!(
                out,
                "    {id:8}     G       {lbl:<6}     {ratio:13.4E}   {action_str}"
            );
        }
    }

    if model.params.grdpnt != -1 {
        let _ = writeln!(
            out,
            "\n                   O U T P U T   F R O M   G R I D   P O I N T   W E I G H T   G E N E R A T O R"
        );
        let r = res.gpwg_ref_point;
        let c = res.gpwg_cg;
        let pi = res.gpwg_principal_inertias;
        let _ = writeln!(
            out,
            "  Reference Point (GRDPNT={}): ({:.6}, {:.6}, {:.6})   (input units; PARAM,WTMASS={})",
            model.params.grdpnt, r[0], r[1], r[2], model.params.wtmass
        );
        let _ = writeln!(
            out,
            "  Total Weight/Mass: {:.6E}   |   Center of Gravity (CG): ({:.6E}, {:.6E}, {:.6E})",
            res.total_mass_input_units, c[0], c[1], c[2]
        );
        let _ = writeln!(
            out,
            "  Principal Inertias about CG: ({:.6E}, {:.6E}, {:.6E})",
            pi[0], pi[1], pi[2]
        );
    }

    if res.rbmg.active || !res.rbmg.r_in_a.is_empty() {
        let _ = writeln!(
            out,
            "\n  [Step 7: RBMG1-RBMG4 SUPORT Check]  {}",
            res.rbmg.status_msg
        );
    }

    let _ = writeln!(
        out,
        "\n                                         R E A L   E I G E N V A L U E S"
    );
    let _ = writeln!(
        out,
        "  MODE   EXTRACTION      EIGENVALUE            RADIANS             CYCLES          GENERALIZED         GENERALIZED"
    );
    let _ = writeln!(
        out,
        "   NO.      ORDER        (rad/s)^2             (rad/s)              (Hz)               MASS             STIFFNESS"
    );
    let _ = writeln!(out, "  {}", "-".repeat(112));
    for i in 0..res.n_modes {
        let tag = if res.is_negative_eig[i] {
            "  [NEG EIG]"
        } else if res.is_rigid_body[i] {
            "  [RB]"
        } else {
            ""
        };
        let _ = writeln!(
            out,
            "  {:4}      {:4}     {:16.6E}    {:16.6E}    {:16.6E}    {:16.6E}    {:16.6E}{tag}",
            i + 1,
            res.extraction_order[i],
            res.eigenvalues[i],
            res.radians[i],
            res.frequencies_hz[i],
            res.gen_mass[i],
            res.gen_stiff[i],
        );
    }

    if print_all_modes && res.n_modes > 0 {
        let _ = writeln!(
            out,
            "\n                                   R E A L   E I G E N V E C T O R S   (OUGV1)"
        );
        for i in 0..res.n_modes {
            let _ = writeln!(
                out,
                "\n  MODE NO. {:2}   (CYCLES = {:12.6} Hz,  EIGENVALUE = {:14.6E})",
                i + 1,
                res.frequencies_hz[i],
                res.eigenvalues[i]
            );
            let _ = writeln!(
                out,
                "    POINT ID.  TYPE          T1            T2            T3            R1            R2            R3"
            );
            let col = &res.phi_g_col_major[i * res.n_g_dofs..(i + 1) * res.n_g_dofs];
            let mut g = 0usize;
            while g < col.len() {
                let (id, _, is_spoint) = res.g_dof_map[g];
                let (kind, width) = if is_spoint { ('S', 1) } else { ('G', 6) };
                let _ = write!(out, "    {id:8}    {kind}  ");
                for &v in &col[g..g + width] {
                    let v = if v.abs() < 1e-12 { 0.0 } else { v };
                    let _ = write!(out, "{v:14.6E}");
                }
                let _ = writeln!(out);
                g += width;
            }
        }
    }

    let mut meff_sum = [0.0f64; 6];
    for m in 0..res.n_modes {
        for d in 0..6 {
            meff_sum[d] += res.effective_mass_row_major[m * 6 + d];
        }
    }
    let _ = write!(
        out,
        "\n  [Step 11: MEFFMASS Total Captured (WTMASS-scaled mass units)] "
    );
    for d in 0..6 {
        let _ = write!(out, "  {}={:.4e}", DOF_LABELS[d], meff_sum[d]);
    }
    let _ = writeln!(out);

    for req in &model.output_requests {
        let place = match req.as_str() {
            "DISP" => continue,
            "SPCFORCES" => "The values are in the q_g array of the binary results and in the op2 file.",
            "ELFORCE" => "The values are in the oef_* arrays of the binary results.",
            "STRESS" => "The values are in the oes_* arrays of the binary results.",
            "MEFFMASS" => "Only the total is printed above; the values per mode are in the effective_mass array of the binary results.",
            _ => "This solver does not compute it.",
        };
        let _ = writeln!(out, "  *** NOTICE: {req} was requested, but its table is not written to the f06. {place}");
    }

    out
}
