//! Opt-in native cells for a trusted operator. This runs arbitrary host
//! code. Only explicit REPL input enters the compiler. All simulation data,
//! including generated text, travels through a separate JSON stream.
use crate::Brain;
use anyhow::{Context, Result, ensure};
use std::{
    env,
    error::Error,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};

/// Entry point linked into a compiled cell. The input and output use the
/// same library as the cell so it doesn't need to locate a second rlib.
#[doc(hidden)]
pub fn native_cell(
    cell: impl FnOnce(&mut Brain) -> Result<(), Box<dyn Error>>,
) -> Result<(), Box<dyn Error>> {
    let (state, plastic): (serde_json::Value, bool) = serde_json::from_reader(io::stdin().lock())?;
    // Refuse a stale rlib that would silently drop fields from a newer binary.
    let mut brain: Brain = serde_json::from_value(state.clone())?;
    if serde_json::to_value(&brain)? != state {
        return Err(
            "cell and CLI state schemas differ · rebuild the library and binary together".into(),
        );
    }
    brain.agency.plastic = plastic;
    cell(&mut brain)?;
    let output = env::args_os().nth(1).ok_or("missing cell output path")?;
    serde_json::to_writer(File::create_new(output)?, &brain)?;
    Ok(())
}

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Result<Self> {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
        let path = env::temp_dir().join(format!("brain-cell-{}-{stamp}", std::process::id()));
        let mut directory = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            directory.mode(0o700);
        }
        directory.create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn library() -> Result<(PathBuf, Vec<PathBuf>)> {
    let binary = env::current_exe()?;
    let profile = binary.parent().context("missing Cargo profile directory")?;
    // Cargo can use one deps/ folder or one output folder per build unit.
    let mut deps = Vec::new();
    if profile.join("deps").is_dir() {
        deps.push(profile.join("deps"));
    }
    if profile.join("build/brain").is_dir() {
        for package in fs::read_dir(profile.join("build"))? {
            let package = package?;
            if !package.file_type()?.is_dir() {
                continue;
            }
            for unit in fs::read_dir(package.path())? {
                let dir = unit?.path().join("out");
                if dir.is_dir() {
                    deps.push(dir);
                }
            }
        }
    }
    // Cargo build emits libbrain.rlib. Cargo run/test may emit only the
    // hashed copy. Prefer the latest artifact if several builds coexist.
    let mut candidates = vec![profile.join("libbrain.rlib")];
    for dir in &deps {
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            if path
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("libbrain-") && n.ends_with(".rlib"))
            {
                candidates.push(path);
            }
        }
    }
    let rlib = candidates
        .into_iter()
        .filter(|p| p.is_file())
        .max_by_key(|p| p.metadata().and_then(|m| m.modified()).ok())
        .context("no matching libbrain.rlib")?;
    Ok((rlib, deps))
}

pub(super) fn evaluate(
    code: &str,
    brain: &Brain,
    load: fn(&Path) -> Result<Brain>,
) -> Result<Brain> {
    let (rlib, deps) = library()
        .context("native Rust needs a source build with cargo build --locked --lib --bin brain")?;
    let work = Scratch::new()?;
    let source = work.0.join("cell.rs");
    let binary = work.0.join(format!("cell{}", env::consts::EXE_SUFFIX));
    let input = work.0.join("input.json");
    let output = work.0.join("output.json");
    let wrapper = r#"#[allow(unused_imports)]
use brain::{*, cortex::Reflex, repl::{Link, Signal}};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    brain::repl::native_cell(|brain| {
        let _ = &brain;
        println!("{:?}", {
__CODE__
        });
        Ok(())
    })
}
"#;
    fs::write(&source, wrapper.replace("__CODE__", code))?;
    let mut external = std::ffi::OsString::from("brain=");
    external.push(rlib);
    let mut compiler = Command::new("rustc");
    compiler.args(["--edition=2024", "--extern"]).arg(external);
    for dir in deps {
        let mut search = std::ffi::OsString::from("dependency=");
        search.push(dir);
        compiler.arg("-L").arg(search);
    }
    let status = compiler
        .arg(source)
        .arg("-o")
        .arg(&binary)
        .stdin(std::process::Stdio::null())
        .status()
        .context("native cells require rustc on PATH")?;
    ensure!(status.success(), "Rust compilation failed ({status})");
    serde_json::to_writer(File::create_new(&input)?, &(brain, brain.agency.plastic))?;
    let status = Command::new(binary)
        .arg(&output)
        .stdin(File::open(input)?)
        .status()?;
    ensure!(status.success(), "Rust cell failed ({status})");
    let mut next = load(&output).context("invalid Rust cell state")?;
    // Adapter activation belongs to this launch, even in a trusted cell.
    next.agency.plastic = brain.agency.plastic;
    next.listener = brain.listener.clone();
    next.sight.encoder = brain.sight.encoder.clone();
    next.notebook
        .attach_library(brain.notebook.library().cloned());
    Ok(next)
}
