//! Operator console, bounded plastic circuit and opt-in native Rust cells.
//! Commands come only from the selected operator input. Model output is
//! displayed as data and never parsed as commands or source.
mod circuit;
mod display;
mod native;
mod pathways;
mod session;

pub use circuit::*;
pub use native::native_cell;
pub use pathways::{Drive, Growth, Plasticity};

use crate::{Brain, Command, cortex::Cortex};
use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;
use session::{Experiment, Journal};
use std::{
    fs::File,
    io::{self, BufRead, BufReader, IsTerminal, Read, Write},
    path::{Path, PathBuf},
};

const HELP: &str = r#"Enter a message, a slash command, or a JSON command on one line.
  /think  /time MIN  /sense JSON  /reward N  /report  /status
  /self [feelings|choice|confidence|calibration|learning|intent|curiosity|gaps]
  /know QUESTION            estimate accuracy before answering
  /tone TEXT                inspect expressed tone with --tone-model
  :run N [MIN]              autonomous steps, one minute each by default
  :why [now]                last scores or current autonomous ranking
  :show [FIELD]             inspect e.g. body.energy or /agency/adapter
  :signals  :links          available inputs, your links and grown ones
  :link FROM TO W [plastic] set a signed weight in [-1,1]
  :unlink FROM TO           remove a link, yours or grown
  :learn on|off  :update    grow pathways from outcomes, last measured change
  :set PATH JSON            edit wiring, e.g. :set limbic.habit_gain 0.4
  :replay                   repeat last trial with current links on a copy
  :begin  :diff  :commit  :abort    stage a group of changes
  :checkpoint NAME  :diff NAME  :restore NAME  :drop NAME
  :checkpoints  :undo  :redo         session history
  :rust CODE                native code only with --trust-rust
  :help  :quit              help or leave the console"#;

#[derive(clap::Args, Debug, Default)]
pub struct Options {
    /// Read console commands from a file or - for stdin. Stop on the first error
    #[arg(long)]
    pub script: Option<PathBuf>,
    /// Allow :rust to compile and run operator input as your account
    #[arg(long)]
    pub trust_rust: bool,
}

type Parse = fn(&str) -> Result<Command>;
type Load = fn(&Path) -> Result<Brain>;

/// Enter the same console with the caller's cortex, slash commands, state
/// loader and atomic save policy. Piped input uses fail-fast script semantics.
pub fn run(
    options: Options,
    brain: Brain,
    cortex: &dyn Cortex,
    parse: Parse,
    load: Load,
    mut save: impl FnMut(&Brain) -> Result<()>,
) -> Result<()> {
    let terminal = options.script.is_none() && io::stdin().is_terminal();
    let mut input: Box<dyn BufRead> = match options.script.as_deref() {
        Some(path) if path != Path::new("-") => Box::new(BufReader::new(
            File::open(path).with_context(|| format!("opening {}", path.display()))?,
        )),
        _ => Box::new(io::stdin().lock()),
    };
    if options.trust_rust {
        eprintln!("Trusted Rust enabled. Cells can run arbitrary code as your user.");
    }
    if terminal {
        println!(
            "Brain · {} · :help for commands\n{}",
            cortex.name(),
            display::status(&brain)
        );
    }
    let mut journal = Journal::new(brain, &mut save);
    let mut number = 0;
    loop {
        let prompt = if journal.pending() {
            "draft> "
        } else {
            "brain> "
        };
        let Some(line) = read(&mut input, terminal, prompt, &mut number)? else {
            break;
        };
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if matches!(line, ":quit" | "/quit") {
            break;
        }
        let (verb, arg) = split(line);
        let result = if verb == ":rust" {
            if options.trust_rust {
                let cell = if arg.is_empty() {
                    block(&mut input, terminal, &mut number)?
                } else {
                    arg.to_owned()
                };
                native::evaluate(&cell, &journal.view().brain, load).and_then(|updated| {
                    if serde_json::to_vec(&updated)? == serde_json::to_vec(&journal.view().brain)? {
                        Ok(display::status(&updated))
                    } else {
                        journal.edit(|next| {
                            next.brain = updated;
                            Ok(display::status(&next.brain))
                        })
                    }
                })
            } else {
                Err(anyhow::anyhow!(
                    "native Rust is disabled · use --trust-rust only for trusted operator input"
                ))
            }
        } else {
            execute(line, &mut journal, cortex, parse)
        };
        match result {
            Ok(output) => println!("{output}"),
            Err(e) => {
                let discarded = journal.abort();
                if !terminal {
                    return Err(e).with_context(|| format!("line {number}"));
                }
                eprintln!("{e:#}");
                if discarded {
                    eprintln!("Transaction discarded");
                }
            }
        }
    }
    ensure!(!journal.pending(), "uncommitted transaction discarded");
    Ok(())
}

const MAX_BYTES: usize = 65536;

fn read(
    input: &mut dyn BufRead,
    terminal: bool,
    prompt: &str,
    number: &mut usize,
) -> Result<Option<String>> {
    if terminal {
        print!("{prompt}");
        io::stdout().flush()?;
    }
    let mut line = String::new();
    let count = input.take((MAX_BYTES + 1) as u64).read_line(&mut line)?;
    if count == 0 {
        return Ok(None);
    }
    *number += 1;
    ensure!(
        count <= MAX_BYTES,
        "line {number} exceeds {MAX_BYTES} bytes"
    );
    Ok(Some(line))
}

fn block(input: &mut dyn BufRead, terminal: bool, number: &mut usize) -> Result<String> {
    if terminal {
        println!("Enter Rust and finish with :end on its own line");
    }
    let mut cell = String::new();
    loop {
        let line = read(input, terminal, "rust> ", number)?.context("missing :end")?;
        if line.trim() == ":end" {
            return Ok(cell);
        }
        ensure!(
            cell.len() + line.len() <= MAX_BYTES,
            "cell exceeds {MAX_BYTES} bytes"
        );
        cell.push_str(&line);
    }
}

fn split(line: &str) -> (&str, &str) {
    line.split_once(char::is_whitespace)
        .map_or((line, ""), |(v, a)| (v, a.trim()))
}

fn key<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    Ok(serde_json::from_value(Value::String(text.into()))?)
}

fn edit_wiring(brain: &mut Brain, input: &str) -> Result<String> {
    let (path, value) = split(input);
    let (prefix, field) = path.rsplit_once('.').context("use :set PATH JSON")?;
    let mut wiring = serde_json::to_value(&brain.wiring)?;
    let section = wiring
        .pointer_mut(&format!("/{}", prefix.replace('.', "/")))
        .and_then(Value::as_object_mut)
        .context("unknown wiring section")?;
    ensure!(
        section.contains_key(field) || prefix == "limbic.bias",
        "unknown wiring field"
    );
    let value: Value = serde_json::from_str(value)?;
    section.insert(field.into(), value.clone());
    brain.wiring = serde_json::from_value(wiring)?;
    Ok(format!("wiring.{path} = {value}"))
}

fn execute(
    line: &str,
    journal: &mut Journal<'_>,
    cortex: &dyn Cortex,
    parse: Parse,
) -> Result<String> {
    let (verb, arg) = split(line);
    let view = journal.view();
    let brain = &view.brain;
    match verb {
        ":help" if arg.is_empty() => Ok(HELP.into()),
        ":show" | "/inspect" => display::inspect(brain, arg),
        ":signals" if arg.is_empty() => display::signals(brain),
        ":links" if arg.is_empty() => display::links(&brain.circuit),
        ":update" if arg.is_empty() => {
            let mut text = String::new();
            display::update(&mut text, &brain.circuit)?;
            Ok(text.trim_end().into())
        }
        ":why" if arg == "now" => display::why(&brain.wiring.limbic.autonomous(brain)),
        ":why" if arg.is_empty() => view
            .trial
            .as_ref()
            .context("no recorded decision · try :why now")?
            .why(),
        ":replay" if arg.is_empty() => view
            .trial
            .as_ref()
            .context("no input or thought to replay")?
            .replay(brain, cortex),
        ":begin" if arg.is_empty() => journal.begin(),
        ":commit" if arg.is_empty() => journal.commit(),
        ":abort" if arg.is_empty() => {
            ensure!(journal.abort(), "no transaction");
            Ok("Transaction discarded".into())
        }
        ":undo" if arg.is_empty() => journal.undo(),
        ":redo" if arg.is_empty() => journal.redo(),
        ":checkpoint" => journal.checkpoint(arg),
        ":checkpoints" if arg.is_empty() => {
            let names = journal
                .points
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(" · ");
            Ok(if names.is_empty() {
                "No checkpoints".into()
            } else {
                names
            })
        }
        ":drop" => journal.drop_point(arg),
        ":restore" => journal.restore(arg),
        ":diff" => journal.diff(arg),
        ":set" => journal.edit(|next| edit_wiring(&mut next.brain, arg)),
        ":learn" | ":link" | ":unlink" => journal.edit(|next| {
            let c = &mut next.brain.circuit;
            let args: Vec<_> = arg.split_whitespace().collect();
            match (verb, args.as_slice()) {
                (":learn", [mode @ ("on" | "off")]) => c.set_learning(*mode == "on"),
                (":unlink", [from, to]) => c.unlink(key(from)?, key(to)?)?,
                (":link", [from, to, weight] | [from, to, weight, "plastic"]) => c.link(Link {
                    from: key(from)?,
                    to: key(to)?,
                    weight: weight.parse()?,
                    plastic: args.len() == 4,
                })?,
                _ => bail!("use :learn on|off, :link FROM TO W [plastic], or :unlink FROM TO"),
            }
            display::links(c)
        }),
        ":run" => {
            let (count, minutes) = split(arg);
            let input = Experiment {
                command: Command::Think,
                count: count.parse().context("use :run N [MIN]")?,
                minutes: if minutes.is_empty() {
                    1
                } else {
                    minutes.parse()?
                },
            };
            journal.edit(|next| next.step(input, cortex))
        }
        _ if verb.starts_with(':') => {
            bail!("unknown console command or unexpected argument · :help")
        }
        _ => {
            let cmd = if line.starts_with('{') {
                serde_json::from_str(line)?
            } else {
                parse(line)?
            };
            if cmd.read_only() {
                // Keep the machine-readable command available for inspecting all
                // fields, without printing an entire snapshot for a chat question.
                let out = brain.clone().execute(cmd, cortex)?;
                if !line.starts_with('{')
                    && let Some(report) = &out.self_report
                {
                    return Ok(report.description.replace(char::is_control, " "));
                }
                let mut text = String::new();
                display::outcome(&mut text, brain, brain.body.minute, &out, false)?;
                text.push_str(&display::status(brain));
                Ok(text)
            } else {
                journal.edit(|next| next.step(Experiment::step(cmd), cortex))
            }
        }
    }
}
