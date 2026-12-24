//! Reading and changing the values on element, property and material cards, for solving a model
//! again, and adding property and material cards. Grids and coordinate systems of elements cannot be
//! changed, so the shape of the model stays the same.

use std::collections::HashMap;

use nastran_core::{
    CBar, CBeam, CBush, CElas, CQuad4, CRod, CSolid, CTria3, Conm2, CornerThickness, Derived, Mat1, Mat2, Mat8, Mat9, Model, Orient, PBar, PBeam,
    PBush, PComp, PElas, PRod, PShell, PSolid, Ply, Rbar, Rbe2, Rbe3, ShellOrient,
};

/// A `MAT1` with the constants as they are on the card, where one can be blank although `G` is given.
struct Mat1Card {
    mat: Mat1,
    g: Option<f64>,
    /// New value for the `E` or `NU` that was blank.
    set: Option<f64>,
}

impl Mat1Card {
    fn new(mat: Mat1) -> Self {
        let g = match mat.derived {
            Some(Derived::E { g } | Derived::Nu { g }) => Some(g),
            None => mat.g,
        };
        Self { mat, g, set: None }
    }

    /// Works out what is blank from the new values, as reading the card from a file does.
    fn settle(&mut self, model: &Model) -> Result<(), String> {
        let m = &mut self.mat;
        match (m.derived.take(), self.g, self.set) {
            (Some(Derived::E { .. }), Some(g), None) => {
                m.e = 2.0 * g * (1.0 + m.nu);
                m.derived = Some(Derived::E { g });
            }
            (Some(Derived::Nu { .. }), Some(g), None) => {
                let nu = m.e / (2.0 * g) - 1.0;
                if nu != m.nu {
                    Rule::Nu.check(nu, model).map_err(|e| format!("NU is blank, and E/2G - 1 = {nu:.4} {e}."))?;
                }
                m.nu = nu;
                m.derived = Some(Derived::Nu { g });
            }
            // All are given now or, without G, that follows from the other two as they are.
            (derived, g, set) => {
                m.g = g;
                match derived {
                    Some(Derived::E { .. }) => m.e = set.unwrap_or(m.e),
                    Some(Derived::Nu { .. }) => m.nu = set.unwrap_or(m.nu),
                    None => {}
                }
            }
        }
        Ok(())
    }
}

/// A card, copied out of the model. Elements come with their position in the model.
enum AnyCard {
    Mat1(Mat1Card),
    Mat8(Mat8),
    Mat2(Mat2),
    Mat9(Mat9),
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
    Rbar(usize, Rbar),
    Rbe3(usize, Rbe3),
    CSolid(usize, CSolid),
}

#[derive(Copy, Clone)]
enum Rule {
    Any,
    Positive,
    NotNegative,
    /// Poisson's ratio of an isotropic material.
    Nu,
    /// ID of one of these cards.
    Card(&'static str),
    /// Components as digits, such as 123.
    Digits,
}

impl Rule {
    fn check(self, v: f64, model: &Model) -> Result<(), String> {
        let (ok, what) = match self {
            Self::Any => (true, "a number"),
            Self::Positive => (v > 0.0, "above 0"),
            Self::NotNegative => (v >= 0.0, "0 or above"),
            Self::Nu => (v > -1.0 && v <= 0.5, "above -1 and at most 0.5"),
            Self::Digits => (digits(v).is_some(), "different digits from 1 to 6, such as 123"),
            Self::Card(cards) => {
                let id = v as u32;
                let mut found = cards.split(" or ").filter(|_| f64::from(id) == v);
                let found = found.find_map(|card| Some((card, AnyCard::get(model, card, id)?)));
                let (card, mut found) = found.ok_or_else(|| format!("must be the ID of a {cards} of the model"))?;
                let missing = found.missing();
                if missing.is_empty() {
                    return Ok(());
                }
                return Err(format!("cannot be {id}: {card} {id} has no {} yet", missing.join(", ")));
            }
        };
        if ok && v.is_finite() { Ok(()) } else { Err(format!("must be {what}")) }
    }

    fn kind(self) -> &'static str {
        match self {
            Self::Card(cards) => cards,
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
    /// `NaN` while it is not set on a new card, and 0 for an ID.
    Real(&'a mut f64),
    /// Can be blank, for which the solver uses the second value, if there is one.
    Blank(&'a mut Option<f64>, Option<f64>),
    Id(&'a mut u32),
    BlankId(&'a mut Option<u32>),
    Comps(&'a mut Vec<u8>),
    /// Pin flags or components, with bit `c - 1` for component `c`. Can be blank.
    Pins(&'a mut u8),
}

impl Slot<'_> {
    fn get(&self) -> Option<f64> {
        match self {
            Self::Real(v) => Some(**v).filter(|v| !v.is_nan()),
            Self::Blank(v, _) => **v,
            Self::Id(v) => Some(f64::from(**v)).filter(|v| *v > 0.0),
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
    /// `None` if it is blank, or not set yet.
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

/// A new property or material card.
#[derive(Clone, Debug)]
pub struct NewCard {
    pub card: String,
    pub id: u32,
    /// Number of plies of a `PCOMP`.
    pub plies: usize,
    /// The card of the unchanged model that it starts as, with all that is on it, instead of a blank one.
    pub copy_of: Option<u32>,
}

/// What to change in a model.
#[derive(Clone, Debug, Default)]
pub struct Changes {
    pub added: Vec<NewCard>,
    pub cards: Vec<CardEdit>,
}

impl Changes {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.cards.is_empty()
    }
}

/// Where to look for an element first.
struct Find(Option<usize>);

impl Find {
    fn element<T: Clone>(&self, all: &[T], ok: impl Fn(&T) -> bool) -> Option<(usize, T)> {
        let i = self.0.filter(|&i| all.get(i).is_some_and(&ok)).or_else(|| all.iter().position(&ok))?;
        Some((i, all[i].clone()))
    }
}

/// Position of each element among those of its type, for finding many of them.
fn positions(model: &Model) -> HashMap<u32, usize> {
    let mut out = HashMap::new();
    out.extend(model.cbars.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.cbeams.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.crods.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.celas.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.cbushes.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.cquad4s.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.ctria3s.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out.extend(model.csolids.iter().enumerate().map(|(i, e)| (e.eid, i)));
    out
}

/// Materials come first, then properties, then elements, as each can refer to those before it.
fn order(card: &str) -> usize {
    ["MAT", "P"].iter().position(|start| card.starts_with(start)).unwrap_or(2)
}

const PROPERTIES: [&str; 8] = ["PBAR", "PBEAM", "PROD", "PELAS", "PBUSH", "PSHELL", "PCOMP", "PSOLID"];
const MATERIALS: [&str; 4] = ["MAT1", "MAT2", "MAT8", "MAT9"];
/// Materials of shells.
const SHELL_MATERIALS: &str = "MAT1 or MAT2 or MAT8";

const NEW_PLY: Ply = Ply { mid: 0, t: f64::NAN, theta_deg: 0.0 };

/// Whether a term of a stiffness matrix, such as `G11`, is on the diagonal.
fn is_diagonal(name: &str) -> bool {
    let digits = name.trim_start_matches('G').as_bytes();
    digits[0] == digits[1]
}

impl AnyCard {
    /// A card with the defaults of NASTRAN, on which the fields without a default are not set.
    fn new(NewCard { card, id, plies, .. }: &NewCard) -> Option<Self> {
        const NO: f64 = f64::NAN;
        let id = *id;
        Some(match card.as_str() {
            "MAT1" => Self::Mat1(Mat1Card::new(Mat1 { mid: id, e: NO, nu: NO, ..Mat1::default() })),
            "MAT8" => {
                Self::Mat8(Mat8 { mid: id, e1: NO, e2: NO, nu12: NO, g12: NO, g1z: None, g2z: None, rho: 0.0 })
            }
            // Of the matrix, only the diagonal must be given.
            "MAT2" => {
                let g = Mat2::NAMES.map(|name| if is_diagonal(name) { NO } else { 0.0 });
                Self::Mat2(Mat2 { mid: id, g, rho: 0.0 })
            }
            "MAT9" => {
                let g = Mat9::NAMES.map(|name| if is_diagonal(name) { NO } else { 0.0 });
                Self::Mat9(Mat9 { mid: id, g, rho: 0.0 })
            }
            "PBAR" => Self::PBar(PBar {
                pid: id,
                mid: 0,
                area: NO,
                iz: NO,
                iy: NO,
                j: NO,
                k1: None,
                k2: None,
                nsm: 0.0,
                i12: 0.0,
            }),
            "PBEAM" => Self::PBeam(PBeam { k1: 1.0, k2: 1.0, ..PBeam::simple(id, 0, NO, NO, NO, NO) }),
            "PROD" => Self::PRod(PRod { pid: id, mid: 0, area: NO, j: 0.0, nsm: 0.0 }),
            "PELAS" => Self::PElas(PElas { pid: id, k: NO, ge: 0.0 }),
            "PBUSH" => Self::PBush(PBush { pid: id, k: [0.0; 6], m: 0.0 }),
            "PSHELL" => Self::PShell(PShell { mid1: None, mid2: None, mid3: None, ..PShell::isotropic(id, 0, NO) }),
            "PCOMP" => {
                Self::PComp(PComp { pid: id, z0: None, nsm: 0.0, plies: vec![NEW_PLY; *plies] })
            }
            "PSOLID" => Self::PSolid(PSolid { pid: id, mid: 0, cordm: None }),
            _ => return None,
        })
    }

    /// This property or material with another ID and, for a `PCOMP`, number of plies.
    fn renamed(mut self, id: u32, plies: usize) -> Option<Self> {
        *(match &mut self {
            Self::Mat1(c) => &mut c.mat.mid,
            Self::Mat8(c) => &mut c.mid,
            Self::Mat2(c) => &mut c.mid,
            Self::Mat9(c) => &mut c.mid,
            Self::PBar(c) => &mut c.pid,
            Self::PBeam(c) => &mut c.pid,
            Self::PRod(c) => &mut c.pid,
            Self::PElas(c) => &mut c.pid,
            Self::PBush(c) => &mut c.pid,
            Self::PShell(c) => &mut c.pid,
            Self::PComp(c) => {
                c.plies.resize(plies, NEW_PLY);
                &mut c.pid
            }
            Self::PSolid(c) => &mut c.pid,
            _ => return None,
        }) = id;
        Some(self)
    }

    /// Names of the fields that must be set but are not.
    fn missing(&mut self) -> Vec<String> {
        let no_material = matches!(self, Self::PShell(c) if c.mid1.is_none() && c.mid2.is_none());
        let fields = self.fields().into_iter().filter(|f| f.slot.get().is_none() && !f.slot.can_be_blank());
        no_material.then(|| "MID1 or MID2".to_string()).into_iter().chain(fields.map(|f| f.name)).collect()
    }

    fn get(model: &Model, card: &str, id: u32) -> Option<Self> {
        Self::get_at(model, card, id, None)
    }

    /// `at` is where an element probably is, which saves a search.
    fn get_at(model: &Model, card: &str, id: u32, at: Option<usize>) -> Option<Self> {
        let find = Find(at);
        Some(match card {
            "MAT1" => Self::Mat1(Mat1Card::new(*model.materials.get(&id)?)),
            "MAT8" => Self::Mat8(*model.mat8s.get(&id)?),
            "MAT2" => Self::Mat2(*model.mat2s.get(&id)?),
            "MAT9" => Self::Mat9(*model.mat9s.get(&id)?),
            "PBAR" => Self::PBar(*model.pbars.get(&id)?),
            "PBEAM" => Self::PBeam(*model.pbeams.get(&id)?),
            "PROD" => Self::PRod(*model.prods.get(&id)?),
            "PELAS" => Self::PElas(*model.pelas.get(&id)?),
            "PBUSH" => Self::PBush(*model.pbushes.get(&id)?),
            "PSHELL" => Self::PShell(*model.pshells.get(&id)?),
            "PCOMP" => Self::PComp(model.pcomps.get(&id)?.clone()),
            "PSOLID" => Self::PSolid(*model.psolids.get(&id)?),
            "CBAR" => find.element(&model.cbars, |e| e.eid == id).map(|(i, e)| Self::CBar(i, e))?,
            "CBEAM" => find.element(&model.cbeams, |e| e.eid == id).map(|(i, e)| Self::CBeam(i, e))?,
            "CROD" => find.element(&model.crods, |e| e.eid == id && e.pid.is_some()).map(|(i, e)| Self::CRod(i, e))?,
            "CONROD" => find.element(&model.crods, |e| e.eid == id && e.pid.is_none()).map(|(i, e)| Self::CRod(i, e))?,
            "CELAS1" => find.element(&model.celas, |e| e.eid == id && e.pid.is_some()).map(|(i, e)| Self::CElas(i, e))?,
            "CELAS2" => find.element(&model.celas, |e| e.eid == id && e.pid.is_none()).map(|(i, e)| Self::CElas(i, e))?,
            "CBUSH" => find.element(&model.cbushes, |e| e.eid == id).map(|(i, e)| Self::CBush(i, e))?,
            "CQUAD4" => find.element(&model.cquad4s, |e| e.eid == id).map(|(i, e)| Self::CQuad4(i, e))?,
            "CTRIA3" => find.element(&model.ctria3s, |e| e.eid == id).map(|(i, e)| Self::CTria3(i, e))?,
            "CONM2" => find.element(&model.conm2s, |e| e.eid == id).map(|(i, e)| Self::Conm2(i, e))?,
            "RBE2" => find.element(&model.rbe2s, |e| e.eid == id).map(|(i, e)| Self::Rbe2(i, e))?,
            "RBAR" => find.element(&model.rbars, |e| e.eid == id).map(|(i, e)| Self::Rbar(i, e))?,
            "RBE3" => find.element(&model.rbe3s, |e| e.eid == id).map(|(i, e)| Self::Rbe3(i, e))?,
            _ => find.element(&model.csolids, |e| e.eid == id && e.kind.card_name() == card)
                .map(|(i, e)| Self::CSolid(i, e))?,
        })
    }

    fn put(self, model: &mut Model) {
        match self {
            Self::Mat1(c) => drop(model.materials.insert(c.mat.mid, c.mat)),
            Self::Mat8(c) => drop(model.mat8s.insert(c.mid, c)),
            Self::Mat2(c) => drop(model.mat2s.insert(c.mid, c)),
            Self::Mat9(c) => drop(model.mat9s.insert(c.mid, c)),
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
            Self::Rbar(i, e) => model.rbars[i] = e,
            Self::Rbe3(i, e) => model.rbe3s[i] = e,
            Self::CSolid(i, e) => model.csolids[i] = e,
        }
    }

    /// Materials the card refers to, each once.
    fn materials(&mut self) -> Vec<u32> {
        let ids = self.fields().into_iter().filter(|f| f.rule.kind().starts_with("MAT")).filter_map(|f| f.slot.get());
        let mut mids: Vec<u32> = ids.map(|v| v as u32).collect();
        mids.sort_unstable();
        mids.dedup();
        mids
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
            Field { name: "MID".into(), slot: Slot::Id(v), rule: Rule::Card("MAT1") }
        }
        fn pid<'a>(v: &'a mut u32, cards: &'static str) -> Field<'a> {
            Field { name: "PID".into(), slot: Slot::Id(v), rule: Rule::Card(cards) }
        }
        fn shell_mid<'a>(name: &str, v: &'a mut Option<u32>) -> Field<'a> {
            Field { name: name.into(), slot: Slot::BlankId(v), rule: Rule::Card(SHELL_MATERIALS) }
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
            id: &'a mut u32,
            orient: &'a mut ShellOrient,
            zoffs: &'a mut f64,
            t: &'a mut CornerThickness,
            corners: usize,
        ) -> Vec<Field<'a>> {
            let mut out = vec![pid(id, "PSHELL or PCOMP")];
            if let ShellOrient::Theta(theta) = orient {
                out.push(real("THETA", theta, Any));
            }
            out.push(real("ZOFFS", zoffs, Any));
            let unit = if t.relative { " (relative)" } else { "" };
            let t = t.t.iter_mut().take(corners).enumerate();
            out.extend(t.map(|(k, t)| blank(&format!("T{}{unit}", k + 1), t, None, Positive)));
            out
        }
        let is_bar = matches!(self, Self::CBar(..));
        match self {
            Self::Mat1(Mat1Card { mat: c, g, set }) => {
                let follows = Mat1 { g: None, ..*c }.shear_modulus().ok();
                let (now_e, now_nu) = (c.e, c.nu);
                let (e, nu) = match c.derived {
                    Some(Derived::E { .. }) => (blank("E", set, Some(now_e), Positive), real("NU", &mut c.nu, Nu)),
                    Some(Derived::Nu { .. }) => (real("E", &mut c.e, Positive), blank("NU", set, Some(now_nu), Nu)),
                    None => (real("E", &mut c.e, Positive), real("NU", &mut c.nu, Nu)),
                };
                vec![e, blank("G", g, follows, Positive), nu, real("RHO", &mut c.rho, NotNegative)]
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
            Self::Mat2(Mat2 { g, rho, .. }) => {
                let rule = |name| if is_diagonal(name) { NotNegative } else { Any };
                let g = Mat2::NAMES.into_iter().zip(g).map(|(name, v)| real(name, v, rule(name)));
                g.chain([real("RHO", rho, NotNegative)]).collect()
            }
            Self::Mat9(Mat9 { g, rho, .. }) => {
                let rule = |name| if is_diagonal(name) { Positive } else { Any };
                let g = Mat9::NAMES.into_iter().zip(g).map(|(name, v)| real(name, v, rule(name)));
                g.chain([real("RHO", rho, NotNegative)]).collect()
            }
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
                shell_mid("MID4", &mut c.mid4),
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
                    let (slot, rule) = (Slot::Id(&mut ply.mid), Rule::Card(SHELL_MATERIALS));
                    out.push(Field { name: format!("Ply {} MID", i + 1), slot, rule });
                    out.push(real(format!("Ply {} T", i + 1), &mut ply.t, Positive));
                    out.push(real(format!("Ply {} THETA", i + 1), &mut ply.theta_deg, Any));
                }
                out
            }
            Self::PSolid(c) => vec![Field { rule: Rule::Card("MAT1 or MAT9"), ..mid(&mut c.mid) }],
            Self::CBar(_, CBar { pid: id, v, pa, pb, wa, wb, .. })
            | Self::CBeam(_, CBeam { pid: id, v, pa, pb, wa, wb, .. }) => {
                let pid = pid(id, if is_bar { "PBAR" } else { "PBEAM" });
                let pins = [pins("PA", pa), pins("PB", pb)];
                std::iter::once(pid).chain(vector(X, v)).chain(pins).chain(vector(WA, wa)).chain(vector(WB, wb)).collect()
            }
            Self::CRod(_, e) => match (&mut e.pid, &mut e.inline) {
                (Some(id), _) => vec![pid(id, "PROD")],
                (None, Some(c)) => vec![
                    mid(&mut c.mid),
                    real("A", &mut c.area, NotNegative),
                    real("J", &mut c.j, NotNegative),
                    real("NSM", &mut c.nsm, Any),
                ],
                (None, None) => Vec::new(),
            },
            Self::CElas(_, e) => match &mut e.pid {
                Some(id) => vec![pid(id, "PELAS")],
                None => vec![real("K", &mut e.k, Any)],
            },
            Self::CBush(_, e) => {
                let mut out = vec![pid(&mut e.pid, "PBUSH")];
                if let Orient::Vector(v) = &mut e.orient {
                    out.extend(vector(X, v));
                }
                match &mut e.offset {
                    Some((_, s)) => out.extend(vector(["S1", "S2", "S3"], s)),
                    None => out.push(real("S", &mut e.s, Any)),
                }
                out
            }
            Self::CQuad4(_, e) => shell(&mut e.pid, &mut e.orient, &mut e.zoffs, &mut e.corner_t, 4),
            Self::CTria3(_, e) => shell(&mut e.pid, &mut e.orient, &mut e.zoffs, &mut e.corner_t, 3),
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
            Self::Rbar(_, e) => vec![
                pins("CNA", &mut e.cna),
                pins("CNB", &mut e.cnb),
                pins("CMA", &mut e.cma),
                pins("CMB", &mut e.cmb),
            ],
            Self::Rbe3(_, e) => {
                let mut out = vec![comps("REFC", &mut e.refc)];
                for (i, g) in e.groups.iter_mut().enumerate() {
                    out.push(real(format!("WT{}", i + 1), &mut g.weight, Any));
                    out.push(comps(format!("C{}", i + 1), &mut g.comps));
                }
                out
            }
            Self::CSolid(_, e) => vec![pid(&mut e.pid, "PSOLID")],
        }
    }
}

/// The values on a card, or `None` if there is no such card.
pub fn card_values(model: &Model, card: &str, id: u32) -> Option<Vec<FieldValue>> {
    Some(values(AnyCard::get(model, card, id)?))
}

/// `card_values` of many cards.
pub fn values_of_cards(model: &Model, cards: &[(&str, u32)]) -> Vec<Option<Vec<FieldValue>>> {
    let at = positions(model);
    cards.iter().map(|(card, id)| AnyCard::get_at(model, card, *id, at.get(id).copied()).map(values)).collect()
}

fn values(mut c: AnyCard) -> Vec<FieldValue> {
    let fields = c.fields().into_iter().map(|f| {
        let implied = if let Slot::Blank(_, implied) = f.slot { implied.filter(|v| v.is_finite()) } else { None };
        let (value, can_be_blank) = (f.slot.get(), f.slot.can_be_blank());
        FieldValue { name: f.name, value, implied, can_be_blank, kind: f.rule.kind() }
    });
    fields.collect()
}

/// The material cards that a property or element refers to, or `None` if there is no such card.
pub fn materials_of(model: &Model, card: &str, id: u32) -> Option<Vec<(&'static str, u32)>> {
    let mids = AnyCard::get(model, card, id)?.materials();
    let name = |mid| MATERIALS.into_iter().find(|card| AnyCard::get(model, card, mid).is_some());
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

/// Titles of all properties, or of all materials, by ID.
pub fn all_cards(model: &Model, materials: bool) -> Vec<(&'static str, u32)> {
    let mut out: Vec<(&'static str, u32)> = Vec::new();
    if materials {
        out.extend(model.materials.keys().map(|&id| ("MAT1", id)));
        out.extend(model.mat2s.keys().map(|&id| ("MAT2", id)));
        out.extend(model.mat8s.keys().map(|&id| ("MAT8", id)));
        out.extend(model.mat9s.keys().map(|&id| ("MAT9", id)));
    } else {
        out.extend(model.pbars.keys().map(|&id| ("PBAR", id)));
        out.extend(model.pbeams.keys().map(|&id| ("PBEAM", id)));
        out.extend(model.prods.keys().map(|&id| ("PROD", id)));
        out.extend(model.pelas.keys().map(|&id| ("PELAS", id)));
        out.extend(model.pbushes.keys().map(|&id| ("PBUSH", id)));
        out.extend(model.pshells.keys().map(|&id| ("PSHELL", id)));
        out.extend(model.pcomps.keys().map(|&id| ("PCOMP", id)));
        out.extend(model.psolids.keys().map(|&id| ("PSOLID", id)));
    }
    out.sort_unstable_by_key(|&(card, id)| (id, card));
    out
}

/// A copy of `model` with more cards, and with other values on its cards.
pub fn edited(model: &Model, changes: &Changes) -> Result<Model, String> {
    let mut out = model.clone();
    for new in &changes.added {
        let NewCard { card, id, plies, copy_of } = new;
        let same_ids: &[&str] = if card.starts_with("MAT") { &MATERIALS } else { &PROPERTIES };
        if !(1..=99_999_999).contains(id) {
            return Err("The ID must be from 1 to 99999999.".into());
        }
        if let Some(other) = same_ids.iter().find(|other| AnyCard::get(&out, other, *id).is_some()) {
            return Err(format!("The ID {id} is taken by {other} {id}."));
        }
        if card == "PCOMP" && !(1..=1000).contains(plies) {
            return Err("The number of plies must be from 1 to 1000.".into());
        }
        let start = match copy_of {
            None => AnyCard::new(new),
            Some(source) => AnyCard::get(model, card, *source)
                .ok_or_else(|| format!("There is no {card} {source} in the file to copy."))?
                .renamed(*id, *plies),
        };
        start.ok_or_else(|| format!("Cannot add a {card}."))?.put(&mut out);
    }
    let mut cards: Vec<&CardEdit> = changes.cards.iter().collect();
    cards.sort_by_key(|c| order(&c.card));
    let at = if cards.len() > 8 { positions(&out) } else { HashMap::new() };
    for CardEdit { card, id, values } in cards {
        let c = AnyCard::get_at(&out, card, *id, at.get(id).copied());
        let mut c = c.ok_or_else(|| format!("There is no {card} {id}."))?;
        let new = changes.added.iter().find(|n| n.card == *card && n.id == *id);
        let is_copy = new.is_some_and(|n| n.copy_of.is_some());
        for (name, value) in values {
            let mut fields = c.fields();
            let field = fields.iter_mut().find(|f| f.name == *name);
            let field = field.ok_or_else(|| format!("{card} {id} has no value {name} to change."))?;
            // What a blank stands for anyway can be stated, also if it would not be accepted as a new value.
            // The same goes for what a copy has from its source.
            let same = matches!(field.slot, Slot::Blank(_, Some(implied)) if *value == Some(implied))
                || is_copy && field.slot.get() == *value;
            if let Some(v) = value.filter(|_| !same) {
                let of = if matches!(field.rule, Rule::Card(_)) { format!(" of {card} {id}") } else { String::new() };
                field.rule.check(v, &out).map_err(|e| format!("{name}{of} {e}."))?;
            }
            if value.is_none() && !field.slot.can_be_blank() {
                return Err(format!("{name} cannot be blank."));
            }
            field.slot.set(*value);
        }
        if let AnyCard::Mat1(c) = &mut c {
            c.settle(&out)?;
        }
        if matches!(&c, AnyCard::PShell(p) if p.mid1.is_none() && p.mid2.is_none()) && new.is_none() {
            return Err("MID1 and MID2 cannot both be blank.".into());
        }
        c.put(&mut out);
    }
    Ok(out)
}

/// The new cards that are not complete, and what each lacks.
pub fn incomplete(model: &Model, added: &[NewCard]) -> Vec<(String, Vec<String>)> {
    let missing = |new: &NewCard| {
        let missing = AnyCard::get(model, &new.card, new.id)?.missing();
        (!missing.is_empty()).then(|| (format!("{} {}", new.card, new.id), missing))
    };
    added.iter().filter_map(missing).collect()
}
