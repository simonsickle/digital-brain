//! A narrowly scoped reading check for a statement assigning a role.
//! The grammar checks the reader's selected text. It never supplies names.
use super::{
    index,
    rephrase::{self, contains, starts},
};

pub(super) const ROLES: &[(&str, &str, &str)] = &[
    ("author", "wrote", "written"),
    ("writer", "wrote", "written"),
    ("designer", "designed", "designed"),
    ("architect", "designed", "designed"),
    ("director", "directed", "directed"),
    ("inventor", "invented", "invented"),
    ("composer", "composed", "composed"),
    ("creator", "created", "created"),
    ("founder", "founded", "founded"),
    ("painter", "painted", "painted"),
    ("discoverer", "discovered", "discovered"),
];

pub(super) struct Role<'a> {
    role: &'static str,
    active: &'static str,
    passive: &'static str,
    item: &'a str,
}
impl<'a> Role<'a> {
    pub fn parse(q: &'a str) -> Option<Self> {
        let q = q.trim();
        let s = starts(q.strip_suffix('?').unwrap_or(q), "who ")?;
        let (verb, item) = s.split_once(' ')?;
        let &(role, active, passive) = ROLES
            .iter()
            .find(|(_, active, _)| verb.eq_ignore_ascii_case(active))?;
        let item = item.trim();
        if !rephrase::name(item)
            || !rephrase::unqualified(item)
            || index::keywords(item).is_empty()
            || index::words(item).any(|w| {
                matches!(
                    w.as_str(),
                    "i" | "my"
                        | "your"
                        | "our"
                        | "his"
                        | "her"
                        | "this"
                        | "that"
                        | "it"
                        | "them"
                        | "these"
                        | "which"
                        | "by"
                        | "for"
                        | "from"
                        | "in"
                        | "during"
                        | "after"
                        | "before"
                        | "with"
                )
            })
        {
            return None;
        }
        Some(Self {
            role,
            active,
            passive,
            item,
        })
    }
    pub fn question(&self) -> String {
        format!("Who was the {} of {}?", self.role, self.item)
    }
    /// This check deals in complete simple assertions. Preserve the
    /// existing reading policy for an article or a cropped paragraph.
    pub fn single(text: &str) -> bool {
        let text = text.trim();
        text.chars().count() <= 200
            && !text
                .strip_suffix('.')
                .unwrap_or(text)
                .contains(['.', '\n', '\r'])
    }
    pub fn stated(&self, quote: &str, answer: &str) -> bool {
        let mut names = answer.split(" and ");
        if names.clone().count() > 2 || !names.all(|n| self.plausible(n)) {
            return false;
        }
        // A case-insensitive match needs the entire statement. Mere word
        // overlap cannot disambiguate a quotation, a rumor or a co-credit.
        let subject = starts(self.item, "the ").unwrap_or(self.item);
        let direct = |s: &str| {
            let year = |v: &str| v.len() == 4 && v.bytes().all(|b| b.is_ascii_digit());
            let core = if let Some((date, rest)) = starts(s, "in ").and_then(|v| v.split_once(", "))
                && year(date)
            {
                rest
            } else if let Some((prefix, date)) = s.rsplit_once(' ')
                && year(date)
            {
                rephrase::ends(prefix, " in").unwrap_or(s)
            } else {
                s
            };
            [subject, &format!("the {subject}")].iter().any(|item| {
                [
                    format!("{answer} {} {item}", self.active),
                    format!("{item} was {} by {answer}", self.passive),
                    format!("{item} is {} by {answer}", self.passive),
                    format!("{answer} was the {} of {item}", self.role),
                    format!("{answer} is the {} of {item}", self.role),
                    format!("the {} of {item} was {answer}", self.role),
                    format!("the {} of {item} is {answer}", self.role),
                ]
                .iter()
                .any(|form| core.eq_ignore_ascii_case(form))
            })
        };
        if !Self::single(quote)
            || quote.contains(['?', ';', '!', '“', '”', '"'])
            || !rephrase::unqualified(quote)
        {
            return false;
        }
        let text = quote.trim().trim_end_matches('.');
        direct(text)
    }
    fn plausible(&self, n: &str) -> bool {
        rephrase::name(n)
            && !contains(self.item, n)
            && n.chars().next().is_some_and(char::is_uppercase)
            && n.split_whitespace().all(|t| {
                t.chars().next().is_some_and(char::is_uppercase)
                    || matches!(
                        t,
                        "de" | "la" | "van" | "von" | "da" | "di" | "del" | "du" | "der"
                    )
            })
            && !index::words(n).any(|w| {
                matches!(
                    w.as_str(),
                    "someone"
                        | "somebody"
                        | "he"
                        | "she"
                        | "they"
                        | "it"
                        | "the"
                        | "a"
                        | "an"
                        | "we"
                        | "you"
                        | "nobody"
                        | "none"
                        | "no"
                        | "one"
                        | "noone"
                        | "unknown"
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn require_both_creators_and_the_same_object() {
        let role = Role::parse("Who designed the copper barometer?").unwrap();
        assert_eq!(
            role.question(),
            "Who was the designer of the copper barometer?"
        );
        for text in [
            "The copper barometer was designed by Lena Wren.",
            "Lena Wren designed the copper barometer in 1892.",
            "In 1892, Lena Wren designed the copper barometer.",
            "The designer of the copper barometer was Lena Wren.",
        ] {
            assert!(role.stated(text, "Lena Wren"), "{text}");
            assert!(!role.stated(text, "Lena"));
        }
        let both = "Lena Wren and Maren Voss designed the copper barometer.";
        assert!(role.stated(both, "Lena Wren and Maren Voss"));
        let q = Role::parse("Who designed the copper barometer").unwrap();
        assert!(q.stated(
            "Roos van der Meer designed the copper barometer.",
            "Roos van der Meer"
        ));
        for s in [
            both,
            "Lena Wren designed the copper barometer replica.",
            "Maren Voss said Lena Wren designed the copper barometer.",
            "Was the copper barometer designed by Lena Wren?",
            "Lena Wren did not design the copper barometer.",
            "Lena Wren directed the copper barometer.",
            "Lena Wren allegedly designed the copper barometer.",
            "In error, Lena Wren designed the copper barometer.",
            "In 1892, Lena Wren designed the copper barometer in 1888.",
            "Lena Wren designed the copper barometer in 1892, according to a rumor.",
            "Lena Wren designed the copper barometer. This is false.",
            "Lena Wren designed the glass barometer.",
            "Lena Wren designed the copper barometer in 1892?",
        ] {
            assert!(!role.stated(s, "Lena Wren"), "{s}");
        }
    }
    #[test]
    fn retain_the_original_policy_outside_simple_role_statements() {
        for q in [
            "Who designed it?",
            "Who painted the sky and the moon?",
            "Who created the widget in Paris?",
            "Who founded that company?",
            "Where was it written?",
            "Who invented this?",
            "Who wrote my book?",
            "Who wrote Vale? Why?",
        ] {
            assert!(Role::parse(q).is_none(), "{q}");
        }
        let q = "Who wrote the winter tale?";
        let text = "Lea Fields wrote the winter tale.";
        assert!(rephrase::alternative_for_passage(q, text, text).is_some());
        let full = format!("Museum guide. {text}");
        assert!(rephrase::alternative_for_passage(q, &full, text).is_none());
        assert!(rephrase::alternative_for_passage(q, &full, &full).is_none());
        assert_eq!(rephrase::review_floor("Where was Lena Wren born?"), 0.55);
    }
}
