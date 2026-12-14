//! Fixed public search providers. Only Permission.topic crosses the network.
//! Citations are reconstructed from provider IDs. Returned URLs are never fetched.
use super::{Document, Origin, Permission, Provider};
use anyhow::{Context, Result, ensure};
use serde_json::Value;
use std::time::Duration;
use ureq::tls::{PemItem, RootCerts, TlsConfig, parse_pem};

#[derive(Clone)]
pub struct Web(ureq::Agent);
impl Default for Web {
    fn default() -> Self {
        let mut config = ureq::Agent::config_builder()
            .max_redirects(0)
            .timeout_global(Some(Duration::from_secs(28)))
            .user_agent("DigitalBrain/0.2 (https://github.com/simonsickle/digital-brain)");
        // Debian/Ubuntu installations may have additional managed CAs.
        // Other platforms retain the verified WebPKI root set.
        if let Ok(pem) = std::fs::read("/etc/ssl/certs/ca-certificates.crt") {
            let roots = RootCerts::from(parse_pem(&pem).filter_map(|item| match item {
                Ok(PemItem::Certificate(c)) => Some(c.to_owned()),
                _ => None,
            }));
            config = config.tls_config(TlsConfig::builder().root_certs(roots).build());
        }
        Self(config.build().into())
    }
}

fn body(mut response: ureq::http::Response<ureq::Body>) -> Result<Value> {
    ensure!(response.status().is_success(), "unexpected HTTP response");
    Ok(response
        .body_mut()
        .with_config()
        .limit(524288)
        .read_json()?)
}
impl Web {
    fn wikipedia(&self, topic: &str) -> Result<Vec<Document>> {
        let r = self
            .0
            .get("https://en.wikipedia.org/w/api.php")
            .query("action", "query")
            .query("generator", "search")
            .query("gsrsearch", topic)
            .query("gsrlimit", "4")
            .query("prop", "extracts|info")
            .query("exintro", "1")
            .query("explaintext", "1")
            .query("inprop", "url")
            .query("format", "json")
            .query("formatversion", "2")
            .call()?;
        wiki(&body(r)?)
    }
    fn papers(&self, topic: &str) -> Result<Vec<Document>> {
        let r = self
            .0
            .get("https://www.ebi.ac.uk/europepmc/webservices/rest/search")
            .query("query", topic)
            .query("format", "json")
            .query("pageSize", "3")
            .query("resultType", "core")
            .call()?;
        pmc(&body(r)?)
    }
    pub(super) fn search(
        &self,
        grant: &Permission,
        docs: &mut Vec<Document>,
        notes: &mut Vec<String>,
    ) {
        let topic = grant.topic();
        let mut append = |name: &str, result: Result<Vec<Document>>| {
            if let Ok(mut pages) = result {
                notes.push(format!(
                    "{name} returned {} readable documents.",
                    pages.len()
                ));
                docs.append(&mut pages)
            } else if let Err(e) = result {
                let reason = match e.downcast_ref::<ureq::Error>() {
                    Some(ureq::Error::Timeout(_)) => "timed out".to_owned(),
                    Some(ureq::Error::StatusCode(code)) => format!("returned HTTP {code}"),
                    Some(_) => "encountered a transport error".to_owned(),
                    None => "returned an unreadable response".to_owned(),
                };
                notes.push(format!(
                    "{name} {reason}. Other sources may still be available."
                ));
            }
        };
        match grant.provider {
            Provider::Wikipedia => append("Wikipedia", self.wikipedia(topic)),
            Provider::EuropePmc => append("Europe PMC", self.papers(topic)),
            Provider::Both => std::thread::scope(|scope| {
                let papers = scope.spawn(|| self.papers(topic));
                append("Wikipedia", self.wikipedia(topic));
                append(
                    "Europe PMC",
                    papers
                        .join()
                        .unwrap_or_else(|_| Err(anyhow::anyhow!("worker failed"))),
                )
            }),
        }
    }
}

/// Abstracts sometimes contain simple markup. Normalize explicitly before
/// selecting byte offsets and retain punctuation, including mathematical <.
fn plain(raw: &str, limit: usize) -> String {
    static TAG: std::sync::LazyLock<regex::Regex> =
        std::sync::LazyLock::new(|| regex::Regex::new(r"</?[A-Za-z][^<>]{0,100}>").unwrap());
    let clean = TAG
        .replace_all(raw, " ")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&amp;", "&");
    let text = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    text.chars()
        .filter(|c| !c.is_control())
        .take(limit)
        .collect()
}
fn wiki(data: &Value) -> Result<Vec<Document>> {
    ensure!(data.get("error").is_none(), "Wikipedia error");
    let mut docs = vec![];
    let Some(pages) = data["query"]["pages"].as_array() else {
        ensure!(
            data.get("batchcomplete").is_some(),
            "invalid Wikipedia reply"
        );
        return Ok(vec![]);
    };
    for p in pages.iter().take(4) {
        let (Some(id), Some(title), Some(text)) = (
            p["pageid"].as_u64(),
            p["title"].as_str(),
            p["extract"].as_str(),
        ) else {
            continue;
        };
        let title = plain(title, 160);
        let text = plain(text, 3200);
        if title.is_empty() || text.is_empty() || title.ends_with("(disambiguation)") {
            continue;
        }
        docs.push(Document {
            origin: Origin::Wikipedia,
            title,
            text,
            url: Some(format!("https://en.wikipedia.org/?curid={id}")),
        })
    }
    Ok(docs)
}

fn pmc(data: &Value) -> Result<Vec<Document>> {
    let pages = data["resultList"]["result"]
        .as_array()
        .context("invalid Europe PMC reply")?;
    let mut docs = vec![];
    for p in pages.iter().take(3) {
        let (Some(id), Some(src), Some(title), Some(text)) = (
            p["id"].as_str(),
            p["source"].as_str(),
            p["title"].as_str(),
            p["abstractText"].as_str(),
        ) else {
            continue;
        };
        let title = plain(title, 160);
        let text = plain(text, 3200);
        if title.is_empty() || text.is_empty() || ![src, id].iter().all(|v| identifier(v)) {
            continue;
        }
        docs.push(Document {
            origin: Origin::EuropePmc,
            title,
            text,
            url: Some(format!("https://europepmc.org/article/{src}/{id}")),
        })
    }
    Ok(docs)
}
fn identifier(value: &str) -> bool {
    (1..=40).contains(&value.len())
        && value
            .bytes()
            .all(|x| x.is_ascii_alphanumeric() || x == b'-')
}

const DBPEDIA: &str = "https://dbpedia.org/resource/";
fn safe_resource_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"_-~.(),".contains(&b)
}
/// Build the optional outbound link solely from the resource identifier.
/// Document metadata is never used as a URL or fetched by the agent.
pub(super) fn resource_url(id: &str) -> Option<String> {
    use std::fmt::Write;
    let name = id.strip_prefix("<dbpedia:")?.strip_suffix('>')?;
    let mut url = DBPEDIA.to_owned();
    for b in name.bytes() {
        if safe_resource_byte(b) {
            url.push(char::from(b));
        } else {
            write!(url, "%{b:02X}").ok()?;
        }
    }
    valid_url(Origin::Dbpedia, Some(&url)).then_some(url)
}

pub(super) fn valid_url(origin: Origin, url: Option<&str>) -> bool {
    match (origin, url) {
        (Origin::Dbpedia, Some(url)) => url.strip_prefix(DBPEDIA).is_some_and(|s| {
            if matches!(s, "" | "." | "..") || s.len() > 1536 {
                return false;
            }
            let mut chars = s.bytes();
            while let Some(c) = chars.next() {
                if c == b'%' {
                    if !(0..2).all(|_| chars.next().is_some_and(|b| b.is_ascii_hexdigit())) {
                        return false;
                    }
                } else if !safe_resource_byte(c) {
                    return false;
                }
            }
            true
        }),
        (Origin::Wikipedia, Some(url)) => url
            .strip_prefix("https://en.wikipedia.org/?curid=")
            .is_some_and(|id| id.parse::<u64>().is_ok() && id.bytes().all(|c| c.is_ascii_digit())),
        (Origin::EuropePmc, Some(url)) => url
            .strip_prefix("https://europepmc.org/article/")
            .and_then(|s| s.split_once('/'))
            .is_some_and(|(src, id)| identifier(src) && identifier(id)),
        (Origin::Reference | Origin::Library | Origin::Observation | Origin::Gist, None) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn ignore_provider_links_and_reject_malformed_ids() {
        let w=wiki(&json!({"query":{"pages":[{"pageid":42,"title":"Map","extract":"Rain fell.","fullurl":"http://localhost:80"}]}})).unwrap();
        assert_eq!(
            w[0].url.as_deref(),
            Some("https://en.wikipedia.org/?curid=42")
        );
        let p=pmc(&json!({"resultList":{"result":[
            {"source":"MED","id":"../","title":"Text","abstractText":"Skip."},
            {"source":"MED","id":"12","title":"Text","abstractText":"<p>Clean &amp; read. P &lt; 0.05</p>"}
        ]}})).unwrap();
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].text, "Clean & read. P < 0.05");
        assert!(valid_url(p[0].origin, p[0].url.as_deref()));
        assert!(!valid_url(
            p[0].origin,
            Some("https://europepmc.org/article/MED/2?redirect=3")
        ));
        assert!(wiki(&json!({"error":"timeout"})).is_err());
    }
}
