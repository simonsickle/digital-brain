use super::{Deduction, prefix, result, suffix};

pub(super) const ROUTES: &[&str] = &[
    "if you follow these instructions, do you return to the starting point?",
    "do i return to the starting point?",
    "do i return to the start?",
    "return to start:",
];

pub(super) fn solve(text: &str) -> Option<Deduction> {
    let raw = prefix(text, ROUTES)?;
    let raw = suffix(raw, &["options:\n- yes\n- no", "options:\n- no\n- yes"]).unwrap_or(raw);
    let raw = raw.trim_end_matches('.').to_ascii_lowercase();
    let (mut x, mut y) = (0_i64, 0_i64);
    let mut heading = 0usize;
    let mut turns = 0;
    let mut legs = 0;
    let mut fixed = false;
    for (i, clause) in raw.split('.').enumerate() {
        if i >= 128 {
            return None;
        }
        let words = clause.split_whitespace().collect::<Vec<_>>();
        match &words[..] {
            ["always", "face", "forward"] if i == 0 => fixed = true,
            ["turn", direction] if !fixed => {
                let delta = match *direction {
                    "right" => 1,
                    "around" => 2,
                    "left" => 3,
                    _ => return None,
                };
                heading = (heading + delta) % 4;
                turns += 1;
            }
            ["take" | "walk" | "move", n, "step" | "steps", rest @ ..] => {
                let distance = if *n == "one" {
                    1
                } else {
                    n.parse::<u32>().ok()? as i64
                };
                let delta = match rest {
                    [] | ["forward"] | ["forwards"] => 0,
                    ["right"] => 1,
                    ["backward"] | ["backwards"] | ["back"] => 2,
                    ["left"] => 3,
                    _ => return None,
                };
                match (heading + delta) % 4 {
                    0 => y += distance,
                    1 => x += distance,
                    2 => y -= distance,
                    _ => x -= distance,
                }
                legs += 1;
            }
            _ => return None,
        }
    }
    if legs == 0 {
        return None;
    }
    result(
        "walk",
        if x == 0 && y == 0 { "Yes" } else { "No" },
        format!(
            "{legs} movements and {turns} turns. Final displacement ({x}, {y}) with the initial heading along +y. Final heading clockwise from start is {heading} quarter turns."
        ),
    )
}
