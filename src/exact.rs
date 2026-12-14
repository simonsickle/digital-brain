//! Closed arithmetic language for verifiable predictions. No process, file, or network primitives.
//! Every intermediate is affine in one optional unknown, with exact rational coefficients.
use anyhow::{Context as _, Result, bail, ensure};
use num_bigint::BigInt;
use num_rational::BigRational as Rat;
use num_traits::{One, Signed, ToPrimitive, Zero};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Calculation {
    pub result: String,
    pub operations: u32,
    pub substitutions: u32,
    pub equation: bool,
}
#[derive(Clone, Debug)]
struct Affine {
    m: Rat,
    b: Rat,
}
impl Affine {
    fn number(b: Rat) -> Self {
        Self { m: Rat::zero(), b }
    }
    fn constant(&self) -> Result<&Rat> {
        ensure!(self.m.is_zero(), "nonlinear expression");
        Ok(&self.b)
    }
    fn bounded(self) -> Result<Self> {
        for n in [&self.b, &self.m] {
            ensure!(
                n.numer().bits() <= 512 && n.denom().bits() <= 512,
                "intermediate too large"
            );
        }
        Ok(self)
    }
    fn scaled(self, n: Rat) -> Self {
        Self {
            m: self.m * &n,
            b: self.b * n,
        }
    }
    fn minus(self, rhs: Self) -> Self {
        Self {
            m: self.m - rhs.m,
            b: self.b - rhs.b,
        }
    }
    fn op(self, op: u8, rhs: Self) -> Result<Self> {
        let result = match op {
            b'+' => Self {
                m: self.m + rhs.m,
                b: self.b + rhs.b,
            },
            b'-' => self.minus(rhs),
            b'*' if self.m.is_zero() => rhs.scaled(self.b),
            b'*' => self.scaled(rhs.constant()?.clone()),
            b'/' => {
                let den = rhs.constant()?;
                ensure!(!den.is_zero(), "division by zero");
                self.scaled(den.recip())
            }
            b'^' => {
                let exp = rhs.constant()?;
                ensure!(exp.is_integer(), "noninteger exponent");
                let n = exp.to_integer().to_i32().context("invalid exponent")?;
                ensure!((-16..=16).contains(&n), "exponent limit");
                let v = self.constant()?;
                ensure!(!v.is_zero() || n > 0, "undefined power");
                Self::number(v.pow(n))
            }
            _ => bail!("invalid operator"),
        };
        result.bounded()
    }
}
fn display(v: &Rat) -> String {
    if v.is_integer() {
        return v.to_integer().to_string();
    }
    // Prefer a terminating decimal when it fits comfortably. Never silently round.
    for digits in 1..=12 {
        let scale = BigInt::from(10).pow(digits);
        let n = v * &scale;
        if n.is_integer() {
            let whole = n.to_integer().abs();
            return format!(
                "{}{}.{:0width$}",
                if v.is_negative() { "-" } else { "" },
                &whole / &scale,
                &whole % &scale,
                width = digits as usize
            );
        }
    }
    v.to_string()
}
#[derive(Default)]
struct Env {
    vars: BTreeMap<String, Affine>,
    operations: u32,
    refs: u32,
    unknown: bool,
}
struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    env: &'a mut Env,
}
impl Parser<'_> {
    fn peek(&mut self) -> Option<u8> {
        while self.s.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
        self.s.get(self.i).copied()
    }
    fn consume(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn literal(&mut self) -> Result<Affine> {
        let start = self.i;
        let mut scale = 0;
        let mut point = false;
        while let Some(&c) = self.s.get(self.i) {
            if c == b'.' && !point {
                point = true;
            } else if c.is_ascii_digit() {
                scale += u32::from(point);
            } else {
                break;
            }
            self.i += 1;
        }
        let text = std::str::from_utf8(&self.s[start..self.i])?;
        ensure!(text.len() <= 64, "literal too large");
        let n = text.replace('.', "").parse::<BigInt>()?;
        Ok(Affine::number(Rat::new(n, BigInt::from(10).pow(scale))))
    }
    fn symbol(&mut self, depth: u8) -> Result<Affine> {
        let start = self.i;
        while self
            .s
            .get(self.i)
            .is_some_and(|v| v.is_ascii_alphanumeric() || *v == b'_')
        {
            self.i += 1;
        }
        let name = std::str::from_utf8(&self.s[start..self.i])?;
        if self.consume(b'(') {
            let v = self.expr(0, depth + 1)?;
            let n = v.constant()?;
            let res = match name {
                "ceil" => n.ceil(),
                "floor" => n.floor(),
                "round" => n.round(),
                "abs" => n.abs(),
                "min" | "max" | "mod" => {
                    ensure!(self.consume(b','), "missing second argument");
                    let other = self.expr(0, depth + 1)?;
                    let m = other.constant()?;
                    match name {
                        "min" => n.min(m).clone(),
                        "max" => n.max(m).clone(),
                        _ => {
                            ensure!(
                                m.is_positive() && m.is_integer() && n.is_integer(),
                                "invalid modulus"
                            );
                            n - (n / m).floor() * m
                        }
                    }
                }
                _ => bail!("unknown function"),
            };
            ensure!(self.consume(b')'), "missing closing parenthesis");
            self.env.operations += 1;
            return Ok(Affine::number(res));
        }
        if name == "x" && self.env.unknown {
            return Ok(Affine {
                m: Rat::one(),
                b: Rat::zero(),
            });
        }
        self.env.refs += 1;
        self.env
            .vars
            .get(name)
            .cloned()
            .context("undefined variable")
    }
    fn expr(&mut self, min: u8, depth: u8) -> Result<Affine> {
        ensure!(depth <= 32, "nesting limit");
        let mut v = match self.peek().context("missing operand")? {
            b'-' => {
                self.i += 1;
                self.expr(3, depth + 1)?.scaled(-Rat::one())
            }
            b'+' => {
                self.i += 1;
                self.expr(3, depth + 1)?
            }
            b'(' => {
                self.i += 1;
                let n = self.expr(0, depth + 1)?;
                ensure!(self.consume(b')'), "unmatched parenthesis");
                n
            }
            b'0'..=b'9' | b'.' => self.literal()?,
            b'a'..=b'z' => self.symbol(depth)?,
            _ => bail!("invalid operand"),
        };
        if self.consume(b'%') {
            self.env.operations += 1;
            v = v.scaled(Rat::new(1.into(), 100.into()));
        }
        while let Some(op) = self.peek() {
            let implicit = op == b'x' && self.env.unknown;
            let prec = match op {
                b'+' | b'-' => 1,
                b'*' | b'/' => 2,
                b'^' => 3,
                _ if implicit => 2,
                _ => break,
            };
            if prec < min {
                break;
            }
            if !implicit {
                self.i += 1;
            }
            self.env.operations += 1;
            ensure!(self.env.operations <= 128, "operation limit");
            let rhs = self.expr(prec + u8::from(op != b'^'), depth + 1)?;
            v = v.op(if implicit { b'*' } else { op }, rhs)?;
        }
        v.bounded()
    }
}
fn parse(s: &str, env: &mut Env) -> Result<Affine> {
    let mut p = Parser {
        s: s.as_bytes(),
        i: 0,
        env,
    };
    let v = p.expr(0, 0)?;
    ensure!(p.peek().is_none(), "trailing input");
    Ok(v)
}
fn normalize(text: &str) -> String {
    text.to_ascii_lowercase()
        .replace('×', "*")
        .replace('÷', "/")
        .replace('−', "-")
        .replace("**", "^")
        .replace("% of ", "% * ")
}
/// Up to 16 single-assignment lines, ending in an expression or an equation in x.
/// Accepted functions are abs, floor, ceil, round, min, max and mod.
pub fn evaluate(program: &str) -> Result<Calculation> {
    ensure!(program.len() <= 1536, "input length limit");
    let text = normalize(program);
    let mut lines = text
        .split([';', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>();
    ensure!(lines.len() <= 16, "statement limit");
    let last = lines.pop().context("empty program")?;
    let mut env = Env::default();
    for line in lines {
        let (name, source) = line.split_once('=').context("expected assignment")?;
        let name = name.trim();
        ensure!(
            name.len() <= 24
                && name.starts_with(|c: char| c.is_ascii_lowercase())
                && name.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
                && !env.vars.contains_key(name),
            "invalid or duplicate variable"
        );
        let value = parse(source, &mut env)?;
        env.vars.insert(name.into(), value);
    }
    let equation = last.contains('=');
    let result = if let Some((lhs, rhs)) = last.split_once('=') {
        ensure!(!env.vars.contains_key("x"), "x already bound");
        env.unknown = true;
        let a = parse(lhs, &mut env)?;
        let b = parse(rhs, &mut env)?;
        let diff = a.clone().minus(b.clone());
        ensure!(
            !diff.m.is_zero(),
            if diff.b.is_zero() {
                "underdetermined equation"
            } else {
                "inconsistent equation"
            }
        );
        let x = -diff.b / diff.m;
        ensure!(&a.m * &x + a.b == &b.m * &x + b.b, "substitution failed");
        x
    } else {
        parse(last, &mut env)?.constant()?.clone()
    };
    ensure!(
        result.numer().bits() <= 512 && result.denom().bits() <= 512,
        "result too large"
    );
    Ok(Calculation {
        result: display(&result),
        operations: env.operations,
        substitutions: env.refs,
        equation,
    })
}
pub(crate) fn direct(input: &str) -> Option<Calculation> {
    let text = input.trim().trim_end_matches('?').to_ascii_lowercase();
    let expression = [
        "what is ",
        "calculate ",
        "compute ",
        "solve for x:",
        "solve ",
        "evaluate ",
    ]
    .iter()
    .find_map(|p| text.strip_prefix(p))
    .unwrap_or(&text);
    if !expression.contains(['+', '-', '*', '/', '^', '%', '×', '÷', '−', '='])
        && !expression.contains('(')
    {
        return None;
    }
    if expression.contains(';')
        || expression.contains('\n')
        || expression.trim_start().starts_with("//")
    {
        return None;
    }
    if text.starts_with("solve for x:") && !expression.contains('x') {
        return None;
    }
    // A trailing blank equals sign is also a request to finish arithmetic.
    // Unknowns and equalities still have to parse as complete equations.
    let expression = expression
        .trim_end()
        .strip_suffix('=')
        .filter(|v| !v.contains(['=', 'x', 'X']))
        .unwrap_or(expression);
    let result = evaluate(expression).ok()?;
    (result.operations > 0 || result.equation).then_some(result)
}
