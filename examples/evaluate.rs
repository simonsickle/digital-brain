//! Paired zero-history model probes. No routing, arithmetic engine, or custom answers.
use brain::{
    Brain, Stimulus,
    cortex::{Chat, Context, Cortex, Proposal},
};
use std::time::Instant;
struct Probe {
    model: Chat,
    single: bool,
}
impl Cortex for Probe {
    fn name(&self) -> &str {
        self.model.name()
    }
    fn propose(&self, c: &Context) -> anyhow::Result<Proposal> {
        let mut input = c.clone();
        if self.single {
            input.effort.passes = 1;
        }
        self.model.propose(&input)
    }
}
fn main() -> anyhow::Result<()> {
    let items = [
        (
            "A box holds 6 red, 5 blue and 4 green balls. How many must you draw without looking to guarantee at least one of each color?",
            "12",
        ),
        (
            "The day before yesterday was Monday. What day is three days after tomorrow?",
            "Sunday",
        ),
        (
            "A bat and ball cost $1.10 in total. The bat costs $1 more than the ball. How many cents does the ball cost?",
            "5",
        ),
        (
            "All glims are wugs. No wug is a dax. Can a glim be a dax? Answer yes or no.",
            "no",
        ),
        (
            "Start with 11. Double it, subtract 4, divide by 3, then square the result. What number do you get?",
            "36",
        ),
        (
            "Five machines make five widgets in five minutes. How many minutes would 100 machines need to make 100 widgets at the same rate?",
            "5",
        ),
        (
            "In a race, you overtake the runner who is second. What position are you in now? Use a number.",
            "2",
        ),
        (
            "A red key opens room A. Room A contains a blue key that opens room B. The green key is in room B. Which key must you pick up immediately before opening room B?",
            "blue",
        ),
    ];
    let single = std::env::args().any(|a| a == "--single");
    let transfer = std::env::args().any(|a| a == "--transfer");
    let items = if transfer {
        [
            (
                "An orchard planted 43 saplings. Seven died. Of those that survived, one third bore fruit. How many surviving trees did not bear fruit?",
                "24",
            ),
            (
                "Pia arrived before Jae but after Lev. Nia arrived before Lev. Who arrived second?",
                "Lev",
            ),
            (
                "A clock gains 4 minutes every actual hour. It reads 09:00 when set correctly. What minute of the hour does it display 7 real hours later?",
                "28",
            ),
            (
                "Two fair six-sided dice are rolled. How many ordered pairs produce a sum of 8?",
                "5",
            ),
            (
                "If all peks are tars and some tars are dums, does it necessarily follow that some peks are dums? Answer yes or no.",
                "no",
            ),
            (
                "A train leaves every 18 minutes starting at 09:00. Arriving at 10:08, how many minutes must I wait for the next departure?",
                "4",
            ),
            (
                "A jar contains 15 blue and 9 gold beads. Five blue beads are removed. How many gold beads must be added for the colors to be equally numerous?",
                "1",
            ),
            (
                "A cube is painted on every face, then divided into 64 equal small cubes in a four by four by four grid. How many small cubes have exactly two painted faces?",
                "24",
            ),
        ]
    } else {
        items
    };
    for (name, port) in [("qwen", 8099), ("deep", 8101)] {
        let mut model = Chat::new(
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            name.into(),
            true,
        )?;
        model.detailed = name == "deep";
        let model = Probe { model, single };
        let mut score = 0;
        for (i, (question, expected)) in items.iter().enumerate() {
            let start = Instant::now();
            let t = Brain::default().perceive(
                Stimulus::parse(&format!(
                    "{question} Reply with only the answer, one word or number."
                )),
                &model,
            )?;
            anyhow::ensure!(t.warning.is_none(), "{:?}", t.warning);
            let answer = t.reply.trim_matches(|c: char| !c.is_alphanumeric());
            let ok = answer.eq_ignore_ascii_case(expected);
            score += usize::from(ok);
            println!(
                "{name} {} {:.2}s expected={expected} actual={:?} exact={ok}",
                i + 1,
                start.elapsed().as_secs_f64(),
                t.reply
            );
        }
        println!("{name} exact matches {score}/{}", items.len());
    }
    Ok(())
}
