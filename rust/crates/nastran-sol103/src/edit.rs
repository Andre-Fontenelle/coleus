//! Reading and changing the numbers on property and material cards, for solving a model again.
//!
//! References to materials cannot be changed, so the elements and what is drawn stay the same.

use nastran_core::{Mat1, Mat8, Model, PBar, PBeam, PBush, PComp, PElas, PRod, PShell, PSolid};

/// A card, copied out of the model.
enum AnyCard {
    Mat1(Mat1),
    Mat8(Mat8),
    PBar(PBar),
    PBeam(PBeam),
    PRod(PRod),
    PElas(PElas),
    PBush(PBush),
    PShell(PShell),
    PComp(PComp),
    PSolid(PSolid),
}

#[derive(Copy, Clone)]
enum Rule {
    Any,
    Positive,
    NotNegative,
    /// Poisson's ratio of an isotropic material.
    Nu,
}

impl Rule {
    fn check(self, v: f64) -> Result<(), &'static str> {
        let (ok, what) = match self {
            Self::Any => (true, "a number"),
            Self::Positive => (v > 0.0, "above 0"),
            Self::NotNegative => (v >= 0.0, "0 or above"),
            Self::Nu => (v > -1.0 && v <= 0.5, "above -1 and at most 0.5"),
        };
        if ok && v.is_finite() { Ok(()) } else { Err(what) }
    }
}

enum Slot<'a> {
    Real(&'a mut f64),
    /// Can be blank, for which the solver uses the second value, if there is one.
    Blank(&'a mut Option<f64>, Option<f64>),
}

struct Field<'a> {
    name: String,
    slot: Slot<'a>,
    rule: Rule,
}

/// One number on a card.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldValue {
    pub name: String,
    /// `None` if it is blank.
    pub value: Option<f64>,
    /// What the solver uses for a blank, if that is a number.
    pub implied: Option<f64>,
    pub can_be_blank: bool,
}

/// New values for a card. `None` makes a field blank.
#[derive(Clone, Debug)]
pub struct CardEdit {
    pub card: String,
    pub id: u32,
    pub values: Vec<(String, Option<f64>)>,
}

impl AnyCard {
    fn get(model: &Model, card: &str, id: u32) -> Option<Self> {
        Some(match card {
            "MAT1" => Self::Mat1(*model.materials.get(&id)?),
            "MAT8" => Self::Mat8(*model.mat8s.get(&id)?),
            "PBAR" => Self::PBar(*model.pbars.get(&id)?),
            "PBEAM" => Self::PBeam(*model.pbeams.get(&id)?),
            "PROD" => Self::PRod(*model.prods.get(&id)?),
            "PELAS" => Self::PElas(*model.pelas.get(&id)?),
            "PBUSH" => Self::PBush(*model.pbushes.get(&id)?),
            "PSHELL" => Self::PShell(*model.pshells.get(&id)?),
            "PCOMP" => Self::PComp(model.pcomps.get(&id)?.clone()),
            "PSOLID" => Self::PSolid(*model.psolids.get(&id)?),
            _ => return None,
        })
    }

    fn put(self, model: &mut Model) {
        match self {
            Self::Mat1(c) => drop(model.materials.insert(c.mid, c)),
            Self::Mat8(c) => drop(model.mat8s.insert(c.mid, c)),
            Self::PBar(c) => drop(model.pbars.insert(c.pid, c)),
            Self::PBeam(c) => drop(model.pbeams.insert(c.pid, c)),
            Self::PRod(c) => drop(model.prods.insert(c.pid, c)),
            Self::PElas(c) => drop(model.pelas.insert(c.pid, c)),
            Self::PBush(c) => drop(model.pbushes.insert(c.pid, c)),
            Self::PShell(c) => drop(model.pshells.insert(c.pid, c)),
            Self::PComp(c) => drop(model.pcomps.insert(c.pid, c)),
            Self::PSolid(c) => drop(model.psolids.insert(c.pid, c)),
        }
    }

    /// Materials the card refers to, each once.
    fn materials(&self) -> Vec<u32> {
        let mut mids = match self {
            Self::PBar(c) => vec![c.mid],
            Self::PBeam(c) => vec![c.mid],
            Self::PRod(c) => vec![c.mid],
            Self::PSolid(c) => vec![c.mid],
            Self::PShell(c) => [c.mid1, c.mid2, c.mid3, c.mid4].into_iter().flatten().collect(),
            Self::PComp(c) => c.plies.iter().map(|p| p.mid).collect(),
            Self::Mat1(_) | Self::Mat8(_) | Self::PElas(_) | Self::PBush(_) => Vec::new(),
        };
        mids.sort_unstable();
        mids.dedup();
        mids
    }

    /// The numbers on the card, named and ordered as in the viewer's list of values.
    fn fields(&mut self) -> Vec<Field<'_>> {
        use Rule::{Any, NotNegative, Nu, Positive};
        fn real<'a>(name: impl Into<String>, v: &'a mut f64, rule: Rule) -> Field<'a> {
            Field { name: name.into(), slot: Slot::Real(v), rule }
        }
        fn blank<'a>(name: &str, v: &'a mut Option<f64>, implied: Option<f64>, rule: Rule) -> Field<'a> {
            Field { name: name.into(), slot: Slot::Blank(v, implied), rule }
        }
        match self {
            Self::Mat1(c) => {
                let g = Mat1 { g: None, ..*c }.shear_modulus().ok();
                vec![
                    real("E", &mut c.e, Positive),
                    blank("G", &mut c.g, g, Positive),
                    real("NU", &mut c.nu, Nu),
                    real("RHO", &mut c.rho, NotNegative),
                ]
            }
            Self::Mat8(c) => vec![
                real("E1", &mut c.e1, Positive),
                real("E2", &mut c.e2, Positive),
                real("NU12", &mut c.nu12, Any),
                real("G12", &mut c.g12, NotNegative),
                blank("G1Z", &mut c.g1z, None, NotNegative),
                blank("G2Z", &mut c.g2z, None, NotNegative),
                real("RHO", &mut c.rho, NotNegative),
            ],
            Self::PBar(c) => vec![
                real("A", &mut c.area, NotNegative),
                real("I1", &mut c.iz, NotNegative),
                real("I2", &mut c.iy, NotNegative),
                real("I12", &mut c.i12, Any),
                real("J", &mut c.j, NotNegative),
                blank("K1", &mut c.k1, None, NotNegative),
                blank("K2", &mut c.k2, None, NotNegative),
                real("NSM", &mut c.nsm, Any),
            ],
            Self::PBeam(c) => vec![
                real("A", &mut c.area, NotNegative),
                real("I1", &mut c.i1, NotNegative),
                real("I2", &mut c.i2, NotNegative),
                real("I12", &mut c.i12, Any),
                real("J", &mut c.j, NotNegative),
                real("K1", &mut c.k1, NotNegative),
                real("K2", &mut c.k2, NotNegative),
                real("NSM", &mut c.nsm, Any),
                real("NSI", &mut c.nsi, Any),
                real("CW", &mut c.cw, NotNegative),
                real("M1", &mut c.m1, Any),
                real("M2", &mut c.m2, Any),
                real("N1", &mut c.n1, Any),
                real("N2", &mut c.n2, Any),
            ],
            Self::PRod(c) => vec![
                real("A", &mut c.area, NotNegative),
                real("J", &mut c.j, NotNegative),
                real("NSM", &mut c.nsm, Any),
            ],
            Self::PElas(c) => vec![real("K", &mut c.k, Any), real("GE", &mut c.ge, Any)],
            Self::PBush(c) => {
                let mut out: Vec<_> =
                    c.k.iter_mut().enumerate().map(|(i, k)| real(format!("K{}", i + 1), k, Any)).collect();
                out.push(real("M", &mut c.m, NotNegative));
                out
            }
            Self::PShell(c) => vec![
                real("T", &mut c.t, Positive),
                real("12I/T^3", &mut c.bend_ratio, NotNegative),
                real("TS/T", &mut c.ts_t, NotNegative),
                real("NSM", &mut c.nsm, Any),
                blank("Z1", &mut c.z1, None, Any),
                blank("Z2", &mut c.z2, None, Any),
            ],
            Self::PComp(c) => {
                let t: f64 = c.plies.iter().map(|p| p.t).sum();
                let mut out = vec![blank("Z0", &mut c.z0, Some(-0.5 * t), Any), real("NSM", &mut c.nsm, Any)];
                for (i, ply) in c.plies.iter_mut().enumerate() {
                    out.push(real(format!("Ply {} T", i + 1), &mut ply.t, Positive));
                    out.push(real(format!("Ply {} THETA", i + 1), &mut ply.theta_deg, Any));
                }
                out
            }
            Self::PSolid(_) => Vec::new(),
        }
    }
}

/// The numbers on a card, or `None` if there is no such card.
pub fn card_values(model: &Model, card: &str, id: u32) -> Option<Vec<FieldValue>> {
    let mut c = AnyCard::get(model, card, id)?;
    let fields = c.fields().into_iter().map(|f| {
        let (value, implied, can_be_blank) = match f.slot {
            Slot::Real(v) => (Some(*v), None, false),
            Slot::Blank(v, implied) => (*v, implied, true),
        };
        FieldValue { name: f.name, value, implied, can_be_blank }
    });
    Some(fields.collect())
}

/// The material cards that a property refers to, or `None` if there is no such property.
pub fn materials_of(model: &Model, card: &str, id: u32) -> Option<Vec<(&'static str, u32)>> {
    let mids = AnyCard::get(model, card, id)?.materials();
    let name = |mid| if model.materials.contains_key(&mid) { Some("MAT1") } else { model.mat8s.get(&mid).map(|_| "MAT8") };
    Some(mids.into_iter().filter_map(|mid| Some((name(mid)?, mid))).collect())
}

/// The properties that refer to material `mid`, and the number of elements that do so themselves.
pub fn users_of(model: &Model, mid: u32) -> (Vec<(&'static str, u32)>, usize) {
    let mut out: Vec<(&'static str, u32)> = Vec::new();
    out.extend(model.pbars.values().filter(|p| p.mid == mid).map(|p| ("PBAR", p.pid)));
    out.extend(model.pbeams.values().filter(|p| p.mid == mid).map(|p| ("PBEAM", p.pid)));
    out.extend(model.prods.values().filter(|p| p.mid == mid).map(|p| ("PROD", p.pid)));
    out.extend(model.psolids.values().filter(|p| p.mid == mid).map(|p| ("PSOLID", p.pid)));
    let on_shell = |p: &&PShell| [p.mid1, p.mid2, p.mid3, p.mid4].contains(&Some(mid));
    out.extend(model.pshells.values().filter(on_shell).map(|p| ("PSHELL", p.pid)));
    out.extend(model.pcomps.values().filter(|p| p.plies.iter().any(|l| l.mid == mid)).map(|p| ("PCOMP", p.pid)));
    out.sort_unstable();
    (out, model.crods.iter().filter(|e| e.inline.is_some_and(|s| s.mid == mid)).count())
}

/// A copy of `model` with other values on its cards.
pub fn edited(model: &Model, edits: &[CardEdit]) -> Result<Model, String> {
    let mut out = model.clone();
    for CardEdit { card, id, values } in edits {
        let mut c = AnyCard::get(&out, card, *id).ok_or_else(|| format!("There is no {card} {id}."))?;
        for (name, value) in values {
            let mut fields = c.fields();
            let field = fields.iter_mut().find(|f| f.name == *name);
            let field = field.ok_or_else(|| format!("{card} {id} has no value {name} to change."))?;
            if let Some(v) = value {
                field.rule.check(*v).map_err(|what| format!("{name} must be {what}."))?;
            }
            match (&mut field.slot, value) {
                (Slot::Real(slot), Some(v)) => **slot = *v,
                (Slot::Real(_), None) => return Err(format!("{name} cannot be blank.")),
                (Slot::Blank(slot, _), v) => **slot = *v,
            }
        }
        c.put(&mut out);
    }
    Ok(out)
}
