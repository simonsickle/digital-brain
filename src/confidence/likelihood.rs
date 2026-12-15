//! The generator can report how predictable its own output was. Verify
//! byte alignment before retaining any aggregate. Token likelihood alone
//! cannot establish the truth of a claim.
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ReplyLikelihood {
    pub tokens: u16,
    pub minimum: f64,
    pub mean: f64,
}

impl ReplyLikelihood {
    /// Fixed predictors for the bundled 4B model's one-pass quiz prompt.
    /// The weakest token and the geometric mean carry different evidence.
    /// The last two terms use the beta calibration transformation. Work in
    /// log space so a rounded probability of one cannot produce infinity.
    pub fn quiz_features(self) -> Option<[f64; 4]> {
        if !self.valid() {
            return None;
        }
        let complement = (-self.mean.exp_m1()).max(1e-6);
        Some([1., self.minimum, self.mean, -complement.ln()])
    }
    pub fn valid(self) -> bool {
        // One of the tokens attained the minimum. Every other log
        // probability is nonpositive, so even their best possible sum
        // cannot exceed that minimum. For one token both values coincide.
        (1..=384).contains(&self.tokens)
            && (-1000.0..=0.).contains(&self.minimum)
            && (self.minimum..=self.minimum / f64::from(self.tokens)).contains(&self.mean)
    }

    /// Read one OpenAI-compatible choice. Ignore the action, field names
    /// and delimiters. A token spanning the boundary counts once. Require
    /// the bytes even when a tokenizer splits one Unicode scalar.
    pub fn measure(choice: &Value, reply: &str) -> Option<Self> {
        if choice.get("finish_reason")? != "stop" || reply.trim().is_empty() {
            return None;
        }
        let content = choice["message"]["content"].as_str()?;
        let encoded = serde_json::to_string(reply).ok()?;
        let (_, tail) = content.split_once("\"reply\"")?;
        let field = tail.trim_start().strip_prefix(':')?.trim_start();
        if !field.starts_with(&encoded) {
            return None;
        }
        let start = content.len() - field.len() + 1;
        let end = start + encoded.len() - 2;
        let parts = choice["logprobs"]["content"].as_array()?;
        if parts.len() > 385 {
            return None;
        }
        let mut offset = 0;
        let mut tokens = 0u16;
        let mut sum = 0.;
        let mut minimum = 0.0_f64;
        for part in parts {
            let bytes = part.get("bytes")?.as_array()?;
            let from = offset;
            for v in bytes {
                if v.as_u64()? != u64::from(*content.as_bytes().get(offset)?) {
                    return None;
                }
                offset += 1;
            }
            if offset > start && from < end && !bytes.is_empty() {
                let logp = part.get("logprob")?.as_f64()?;
                if !(-1000.0..=0.).contains(&logp) {
                    return None;
                }
                sum += logp;
                minimum = minimum.min(logp);
                tokens += 1;
            }
        }
        if offset != content.len() || tokens == 0 {
            return None;
        }
        let mean = (sum / f64::from(tokens)).max(minimum);
        Some(Self {
            tokens,
            minimum,
            mean,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn make(reply: &str) -> Value {
        let quoted = serde_json::to_string(reply).unwrap();
        let start = "{\"action\":\"respond\",\"reply\":\"";
        let end = "\"}";
        let content = format!("{}{}{}", start, &quoted[1..quoted.len() - 1], end);
        let mut parts = vec![json!({"bytes":start.as_bytes(),"logprob":-42.})];
        for (i, b) in quoted.as_bytes()[1..quoted.len() - 1].iter().enumerate() {
            parts.push(json!({"bytes":[b],"logprob":if i==0{-0.5}else{-0.25}}));
        }
        parts.push(json!({"bytes":end.as_bytes(),"logprob":-83.}));
        parts.push(json!({"bytes":[],"logprob":-99.}));
        json!({"finish_reason":"stop","message":{"content":content},"logprobs":{"content":parts}})
    }
    #[test]
    fn only_the_escaped_answer_contributes_even_for_split_unicode() {
        for s in ["respond", "São Tomé", "\n“hello” \"again\"", "東京"] {
            let measured = ReplyLikelihood::measure(&make(s), s).unwrap();
            let n = serde_json::to_string(s).unwrap().len() - 2;
            assert_eq!(usize::from(measured.tokens), n);
            assert_eq!(measured.minimum, -0.5);
            assert_eq!(measured.mean, -0.25 - 0.25 / n as f64);
            assert!(measured.valid());
        }
    }
    #[test]
    fn reject_aggregates_that_no_token_sequence_could_produce() {
        let stats = |tokens, mean| ReplyLikelihood {
            tokens,
            minimum: -2.,
            mean,
        };
        assert!(stats(1, -2.).valid());
        assert!(!stats(1, -1.99).valid());
        assert!(stats(4, -0.5).valid());
        assert!(!stats(4, -0.49).valid());
        assert!(!stats(384, 0.).valid());
        assert!(!stats(0, -2.).valid());
    }
    #[test]
    fn incomplete_misaligned_or_invalid_probabilities_have_no_score() {
        let choice = make("Paris");
        let score = |x: &Value| ReplyLikelihood::measure(x, "Paris");
        assert!(ReplyLikelihood::measure(&choice, "London").is_none());
        for (path, v) in [
            ("/finish_reason", json!("length")),
            ("/logprobs/content/2/bytes/0", json!(255)),
            ("/logprobs/content/0/bytes", json!([])),
            ("/logprobs/content/1/logprob", json!(0.1)),
            ("/logprobs/content/1/logprob", json!(-9999)),
            ("/logprobs/content/2/logprob", Value::Null),
            ("/logprobs", Value::Null),
        ] {
            let mut bad = choice.clone();
            *bad.pointer_mut(path).unwrap() = v;
            assert!(score(&bad).is_none(), "{path}");
        }
    }
}
