//! Run with cargo run --locked --example repl. No model or compiler at runtime.
use brain::{
    Action, Brain, Command,
    cortex::Reflex,
    repl::{Link, Signal},
};

fn main() -> anyhow::Result<()> {
    let start = Brain::default();
    let mut baseline = start.clone();
    let mut branch = start;
    branch.circuit.link(Link {
        from: Signal::Internal,
        to: Action::Reflect,
        weight: 0.9,
        plastic: false,
    })?;
    for (label, b) in [("base", &mut baseline), ("edited", &mut branch)] {
        if let Some(turn) = b.execute(Command::Think, &Reflex)?.turn {
            println!("{label} · {:?} · {}", turn.action, b.agency.last_outcome);
        }
    }
    // The environment supplies independent outcomes for each subsequent action.
    baseline.circuit.set_learning(true);
    for _ in 0..6 {
        baseline.execute(Command::Think, &Reflex)?;
    }
    println!("Learned links · {:#?}", baseline.circuit.links());
    Ok(())
}
