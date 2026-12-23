//! Reading and changing the values on element, property and material cards, for solving a model
//! again. Grids, properties and coordinate systems of elements cannot be changed, so what is drawn
//! stays the same.

use nastran_core::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CTria3, Conm2, CornerThickness, Mat1, Mat8, Model, Orient, PBar, PBeam,
    PBush, PComp, PElas, PRod, PShell, PSolid, Rbe2, Rbe3, ShellOrient,
};

/// A card, copied out of the model. Elements come with their position in the model.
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
    CBar(usize, CBar),
    CBeam(usize, CBeam),
    CRod(usize, CRod),
    CElas(usize, CElas),
    CBush(usize, CBush),
    CQuad4(usize, CQuad4),
    CTria3(usize, CTria3),
    Conm2(usize, Conm2),
    Rbe2(usize, Rbe2),
    Rbe3(usize, Rbe3),
    /// A solid element, which has no values of its own.
    CSolid,
}

#[derive(Copy, Clone)]
enum Rule {
    Any,
    Positive,
    NotNegative,
    /// Poisson's ratio of an isotropic material.
    Nu,
    /// ID of a `MAT1`.
    Mat1,
    /// ID of a `MAT1` or `MAT8`.
    ShellMat,
    /// Components as digits, such as 123.
    Digits,
}

impl Rule {
    fn check(self, v: f64, model: &Model) -> Result<(), &'static str> {
        let id = v as u32;
        let mat1 = f64::from(id) == v && model.materials.contains_key(&id);
        let (ok, what) = match self {
            Self::Any => (true, "a number"),
            Self::Positive => (v > 0.0, "above 0"),
            Self::NotNegative => (v >= 0.0, "0 or above"),
            Self::Nu => (v > -1.0 && v <= 0.5, "above -1 and at most 0.5"),
            Self::Mat1 => (mat1, "the ID of a MAT1"),
            Self::ShellMat => {
                (mat1 || (f64::from(id) == v && model.mat8s.contains_key(&id)), "the ID of a MAT1 or MAT8")
            }
            Self::Digits => (digits(v).is_some(), "different digits from 1 to 6, such as 123"),
        };
        if ok && v.is_finite() { Ok(()) } else { Err(what) }
    }

    fn kind(self) -> &'static str {
        match self {
            Self::Mat1 => "MAT1",
            Self::ShellMat => "MAT1 or MAT8",
            Self::Digits => "digits",
            _ => "number",
        }
    }
}

/// 135 as `[1, 3, 5]`, or `None` if it is not made of different digits from 1 to 6.
fn digits(v: f64) -> Option<Vec<u8>> {
    if !(1.0..=654_321.0).contains(&v) || v.fract() != 0.0 {
        return None;
    }
    let mut out: Vec<u8> = (v as u32).to_string().bytes().map(|b| b - b'0').collect();
    out.sort_unstable();
    let n = out.len();
    out.dedup();
    (out.len() == n && out.iter().all(|c| (1..=6).contains(c))).then_some(out)
}

fn from_digits(comps: impl IntoIterator<Item = u8>) -> Option<f64> {
    let v = comps.into_iter().fold(0.0, |v, c| 10.0 * v + f64::from(c));
    (v > 0.0).then_some(v)
}

enum Slot<'a> {
    Real(&'a mut f64),
    /// Can be blank, for which the solver uses the second value, if there is one.
    Blank(&'a mut Option<f64>, Option<f64>),
    Id(&'a mut u32),
    BlankId(&'a mut Option<u32>),
    Comps(&'a mut Vec<u8>),
    /// Pin flags, with bit `c - 1` for component `c`. Can be blank.
    Pins(&'a mut u8),
}

impl Slot<'_> {
    fn get(&self) -> Option<f64> {
        match self {
            Self::Real(v) => Some(**v),
            Self::Blank(v, _) => **v,
            Self::Id(v) => Some(f64::from(**v)),
            Self::BlankId(v) => v.map(f64::from),
            Self::Comps(v) => from_digits(v.iter().copied()),
            Self::Pins(v) => from_digits((1..=6u8).filter(|c| **v & (1 << (c - 1)) != 0)),
        }
    }

    fn can_be_blank(&self) -> bool {
        matches!(self, Self::Blank(..) | Self::BlankId(_) | Self::Pins(_))
    }

    /// Stores a value that passed its rule, and `None` only if it can be blank.
    fn set(&mut self, v: Option<f64>) {
        let comps = || v.and_then(digits).unwrap_or_default();
        match (self, v) {
            (Self::Real(slot), Some(v)) => **slot = v,
            (Self::Id(slot), Some(v)) => **slot = v as u32,
            (Self::Blank(slot, _), v) => **slot = v,
            (Self::BlankId(slot), v) => **slot = v.map(|v| v as u32),
            (Self::Comps(slot), Some(_)) => **slot = comps(),
            (Self::Pins(slot), _) => **slot = comps().iter().fold(0, |m, c| m | (1 << (c - 1))),
            (Self::Real(_) | Self::Id(_) | Self::Comps(_), None) => {}
        }
    }
}

struct Field<'a> {
    name: String,
    slot: Slot<'a>,
    rule: Rule,
}

/// One value on a card. IDs and components are numbers too.
#[derive(Clone, Debug, PartialEq)]
pub struct FieldValue {
    pub name: String,
    /// `None` if it is blank.
    pub value: Option<f64>,
    /// What the solver uses for a blank, if that is a number.
    pub implied: Option<f64>,
    pub can_be_blank: bool,
    /// `"number"`, `"digits"` for components, or the materials that it can refer to.
    pub kind: &'static str,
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
        fn find<T: Clone>(all: &[T], ok: impl Fn(&T) -> bool) -> Option<(usize, T)> {
            all.iter().position(ok).map(|i| (i, all[i].clone()))
        }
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
            "CBAR" => find(&model.cbars, |e| e.eid == id).map(|(i, e)| Self::CBar(i, e))?,
            "CBEAM" => find(&model.cbeams, |e| e.eid == id).map(|(i, e)| Self::CBeam(i, e))?,
            "CROD" => find(&model.crods, |e| e.eid == id && e.pid.is_some()).map(|(i, e)| Self::CRod(i, e))?,
            "CONROD" => find(&model.crods, |e| e.eid == id && e.pid.is_none()).map(|(i, e)| Self::CRod(i, e))?,
            "CELAS1" => find(&model.celas, |e| e.eid == id && e.pid.is_some()).map(|(i, e)| Self::CElas(i, e))?,
            "CELAS2" => find(&model.celas, |e| e.eid == id && e.pid.is_none()).map(|(i, e)| Self::CElas(i, e))?,
            "CBUSH" => find(&model.cbushes, |e| e.eid == id).map(|(i, e)| Self::CBush(i, e))?,
            "CQUAD4" => find(&model.cquad4s, |e| e.eid == id).map(|(i, e)| Self::CQuad4(i, e))?,
            "CTRIA3" => find(&model.ctria3s, |e| e.eid == id).map(|(i, e)| Self::CTria3(i, e))?,
            "CONM2" => find(&model.conm2s, |e| e.eid == id).map(|(i, e)| Self::Conm2(i, e))?,
            "RBE2" => find(&model.rbe2s, |e| e.eid == id).map(|(i, e)| Self::Rbe2(i, e))?,
            "RBE3" => find(&model.rbe3s, |e| e.eid == id).map(|(i, e)| Self::Rbe3(i, e))?,
            _ => {
                let mut solids = model.csolids.iter();
                solids.find(|e| e.eid == id && e.kind.card_name() == card).map(|_| Self::CSolid)?
            }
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
            Self::CBar(i, e) => model.cbars[i] = e,
            Self::CBeam(i, e) => model.cbeams[i] = e,
            Self::CRod(i, e) => model.crods[i] = e,
            Self::CElas(i, e) => model.celas[i] = e,
            Self::CBush(i, e) => model.cbushes[i] = e,
            Self::CQuad4(i, e) => model.cquad4s[i] = e,
            Self::CTria3(i, e) => model.ctria3s[i] = e,
            Self::Conm2(i, e) => model.conm2s[i] = e,
            Self::Rbe2(i, e) => model.rbe2s[i] = e,
            Self::Rbe3(i, e) => model.rbe3s[i] = e,
            Self::CSolid => {}
        }
    }

    /// Materials the card refers to, each once.
    fn materials(&mut self) -> Vec<u32> {
        let ids = self.fields().into_iter().filter_map(|f| match f.slot {
            Slot::Id(v) => Some(*v),
            Slot::BlankId(v) => *v,
            _ => None,
        });
        let mut mids: Vec<u32> = ids.collect();
        mids.sort_unstable();
        mids.dedup();
        mids
    }

    /// Whether the values make sense together.
    fn check(&self) -> Result<(), String> {
        match self {
            Self::PShell(c) if c.mid1.is_none() && c.mid2.is_none() => {
                Err("MID1 and MID2 cannot both be blank.".into())
            }
            _ => Ok(()),
        }
    }

    /// The values on the card, named and ordered as in the viewer's list of values.
    fn fields(&mut self) -> Vec<Field<'_>> {
        use Rule::{Any, Digits, NotNegative, Nu, Positive};
        fn real<'a>(name: impl Into<String>, v: &'a mut f64, rule: Rule) -> Field<'a> {
            Field { name: name.into(), slot: Slot::Real(v), rule }
        }
        fn blank<'a>(name: &str, v: &'a mut Option<f64>, implied: Option<f64>, rule: Rule) -> Field<'a> {
            Field { name: name.into(), slot: Slot::Blank(v, implied), rule }
        }
        fn mid(v: &mut u32) -> Field<'_> {
            Field { name: "MID".into(), slot: Slot::Id(v), rule: Rule::Mat1 }
        }
        fn shell_mid<'a>(name: &str, v: &'a mut Option<u32>) -> Field<'a> {
            Field { name: name.into(), slot: Slot::BlankId(v), rule: Rule::ShellMat }
        }
        fn comps(name: impl Into<String>, v: &mut Vec<u8>) -> Field<'_> {
            Field { name: name.into(), slot: Slot::Comps(v), rule: Digits }
        }
        fn pins<'a>(name: &str, v: &'a mut u8) -> Field<'a> {
            Field { name: name.into(), slot: Slot::Pins(v), rule: Digits }
        }
        fn vector<'a>(names: [&'static str; 3], v: &'a mut [f64; 3]) -> impl Iterator<Item = Field<'a>> {
            names.into_iter().zip(v).map(|(name, v)| real(name, v, Any))
        }
        const X: [&str; 3] = ["X1", "X2", "X3"];
        const WA: [&str; 3] = ["W1A", "W2A", "W3A"];
        const WB: [&str; 3] = ["W1B", "W2B", "W3B"];
        fn shell<'a>(
            orient: &'a mut ShellOrient,
            zoffs: &'a mut f64,
            t: &'a mut CornerThickness,
            corners: usize,
        ) -> Vec<Field<'a>> {
            let mut out = Vec::new();
            if let ShellOrient::Theta(theta) = orient {
                out.push(real("THETA", theta, Any));
            }
            out.push(real("ZOFFS", zoffs, Any));
            let unit = if t.relative { " (relative)" } else { "" };
            let t = t.t.iter_mut().take(corners).enumerate();
            out.extend(t.map(|(k, t)| blank(&format!("T{}{unit}", k + 1), t, None, Positive)));
            out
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
                mid(&mut c.mid),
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
                mid(&mut c.mid),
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
                mid(&mut c.mid),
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
                shell_mid("MID1", &mut c.mid1),
                shell_mid("MID2", &mut c.mid2),
                shell_mid("MID3", &mut c.mid3),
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
                    let (slot, rule) = (Slot::Id(&mut ply.mid), Rule::ShellMat);
                    out.push(Field { name: format!("Ply {} MID", i + 1), slot, rule });
                    out.push(real(format!("Ply {} T", i + 1), &mut ply.t, Positive));
                    out.push(real(format!("Ply {} THETA", i + 1), &mut ply.theta_deg, Any));
                }
                out
            }
            Self::PSolid(c) => vec![mid(&mut c.mid)],
            Self::CBar(_, CBar { v, pa, pb, wa, wb, .. }) | Self::CBeam(_, CBeam { v, pa, pb, wa, wb, .. }) => {
                let pins = [pins("PA", pa), pins("PB", pb)];
                vector(X, v).chain(pins).chain(vector(WA, wa)).chain(vector(WB, wb)).collect()
            }
            Self::CRod(_, e) => e.inline.as_mut().filter(|_| e.pid.is_none()).map_or_else(Vec::new, |c| {
                vec![
                    mid(&mut c.mid),
                    real("A", &mut c.area, NotNegative),
                    real("J", &mut c.j, NotNegative),
                    real("NSM", &mut c.nsm, Any),
                ]
            }),
            Self::CElas(_, e) if e.pid.is_none() => vec![real("K", &mut e.k, Any)],
            Self::CBush(_, e) => {
                let mut out = Vec::new();
                if let Orient::Vector(v) = &mut e.orient {
                    out.extend(vector(X, v));
                }
                match &mut e.offset {
                    Some((_, s)) => out.extend(vector(["S1", "S2", "S3"], s)),
                    None => out.push(real("S", &mut e.s, Any)),
                }
                out
            }
            Self::CQuad4(_, e) => shell(&mut e.orient, &mut e.zoffs, &mut e.corner_t, 4),
            Self::CTria3(_, e) => shell(&mut e.orient, &mut e.zoffs, &mut e.corner_t, 3),
            Self::Conm2(_, e) => {
                let mut out = vec![real("M", &mut e.m, Any)];
                out.extend(vector(X, &mut e.offset));
                out.extend([
                    real("I11", &mut e.ixx, Any),
                    real("I21", &mut e.iyx, Any),
                    real("I22", &mut e.iyy, Any),
                    real("I31", &mut e.izx, Any),
                    real("I32", &mut e.izy, Any),
                    real("I33", &mut e.izz, Any),
                ]);
                out
            }
            Self::Rbe2(_, e) => vec![comps("CM", &mut e.cm)],
            Self::Rbe3(_, e) => {
                let mut out = vec![comps("REFC", &mut e.refc)];
                for (i, g) in e.groups.iter_mut().enumerate() {
                    out.push(real(format!("WT{}", i + 1), &mut g.weight, Any));
                    out.push(comps(format!("C{}", i + 1), &mut g.comps));
                }
                out
            }
            Self::CElas(..) | Self::CSolid => Vec::new(),
        }
    }
}

/// The values on a card, or `None` if there is no such card.
pub fn card_values(model: &Model, card: &str, id: u32) -> Option<Vec<FieldValue>> {
    let mut c = AnyCard::get(model, card, id)?;
    let fields = c.fields().into_iter().map(|f| {
        let implied = if let Slot::Blank(_, implied) = f.slot { implied } else { None };
        let (value, can_be_blank) = (f.slot.get(), f.slot.can_be_blank());
        FieldValue { name: f.name, value, implied, can_be_blank, kind: f.rule.kind() }
    });
    Some(fields.collect())
}

/// The material cards that a property or element refers to, or `None` if there is no such card.
pub fn materials_of(model: &Model, card: &str, id: u32) -> Option<Vec<(&'static str, u32)>> {
    let mids = AnyCard::get(model, card, id)?.materials();
    let name = |mid| if model.materials.contains_key(&mid) { Some("MAT1") } else { model.mat8s.get(&mid).map(|_| "MAT8") };
    Some(mids.into_iter().filter_map(|mid| Some((name(mid)?, mid))).collect())
}

/// The properties and `CONROD`s that refer to material `mid`.
pub fn users_of(model: &Model, mid: u32) -> Vec<(&'static str, u32)> {
    let mut out: Vec<(&'static str, u32)> = Vec::new();
    out.extend(model.pbars.values().filter(|p| p.mid == mid).map(|p| ("PBAR", p.pid)));
    out.extend(model.pbeams.values().filter(|p| p.mid == mid).map(|p| ("PBEAM", p.pid)));
    out.extend(model.prods.values().filter(|p| p.mid == mid).map(|p| ("PROD", p.pid)));
    out.extend(model.psolids.values().filter(|p| p.mid == mid).map(|p| ("PSOLID", p.pid)));
    let on_shell = |p: &&PShell| [p.mid1, p.mid2, p.mid3, p.mid4].contains(&Some(mid));
    out.extend(model.pshells.values().filter(on_shell).map(|p| ("PSHELL", p.pid)));
    out.extend(model.pcomps.values().filter(|p| p.plies.iter().any(|l| l.mid == mid)).map(|p| ("PCOMP", p.pid)));
    let conrods = model.crods.iter().filter(|e| e.inline.is_some_and(|s| s.mid == mid));
    out.extend(conrods.map(|e| ("CONROD", e.eid)));
    out.sort_unstable();
    out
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
                field.rule.check(*v, model).map_err(|what| format!("{name} must be {what}."))?;
            }
            if value.is_none() && !field.slot.can_be_blank() {
                return Err(format!("{name} cannot be blank."));
            }
            field.slot.set(*value);
        }
        c.check()?;
        c.put(&mut out);
    }
    Ok(out)
}
