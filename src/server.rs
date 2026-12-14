//! Single-writer local experiment console. No permissive CORS or external assets.
use crate::Session;
use anyhow::{Result, ensure};
use brain::Command;
use serde_json::{Value, json};
use std::io::Read;
use tiny_http::{Header, Method, Request, Response, Server};

fn run(req: &mut Request, session: &mut Session) -> Result<String> {
    let media = req.url() == "/observe";
    let mime = if media {
        "application/octet-stream"
    } else {
        "application/json"
    };
    ensure!(
        req.headers()
            .iter()
            .any(|h| h.field.equiv("Content-Type") && h.value.as_str() == mime),
        "unexpected content type"
    );
    let max = if media { 16 * 1024 * 1024 } else { 16384 };
    let mut data = Vec::new();
    req.as_reader().take(max + 1).read_to_end(&mut data)?;
    ensure!(data.len() <= max as usize, "request too large");
    let cmd: Command = if media {
        Command::Sense {
            stimulus: brain::sensors::decode(&data)?,
        }
    } else {
        serde_json::from_slice(&data)?
    };
    let mut result = session.json(cmd)?;
    // Counterfactual forecast, isolated from the live state.
    let mut copy = session.brain.clone();
    let mut series = Vec::<Value>::new();
    for _ in 0..=96 {
        let b = &copy.body;
        series.push(json!([
            b.minute,
            b.adenosine,
            copy.chemistry.melatonin,
            b.sleep_drive,
            b.stage
        ]));
        copy.advance(15);
    }
    result["forecast"] = series.into();
    result["access_report"] = json!(session.brain.introspect());
    Ok(result.to_string())
}
pub fn serve(mut session: Session, port: u16) -> Result<()> {
    let server = Server::http(("127.0.0.1", port)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let address = server.server_addr().to_string();
    let localhost = address.replace("127.0.0.1", "localhost");
    println!("Brain lab on http://{address}");
    for mut req in server.incoming_requests() {
        let valid = req.headers().iter().any(|h| {
            h.field.equiv("Host")
                && [address.as_str(), localhost.as_str()].contains(&h.value.as_str())
        });
        let (status, mime, body) = if !valid {
            (403, "text/plain", "local access only".to_owned())
        } else if req.method() == &Method::Get && req.url() == "/" {
            (
                200,
                "text/html; charset=utf-8",
                include_str!("lab.html").to_owned(),
            )
        } else if req.method() == &Method::Post && matches!(req.url(), "/step" | "/observe") {
            match run(&mut req, &mut session) {
                Ok(out) => (200, "application/json", out),
                Err(e) => (
                    400,
                    "application/json",
                    json!({"error":format!("{e:#}")}).to_string(),
                ),
            }
        } else {
            (404, "text/plain", "unknown route".to_owned())
        };
        let mut response = Response::from_string(body).with_status_code(status);
        for (key, value) in [
            ("Content-Type", mime),
            ("Cache-Control", "no-store"),
            ("X-Frame-Options", "DENY"),
            (
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'",
            ),
        ] {
            response.add_header(Header::from_bytes(key, value).unwrap());
        }
        if let Err(e) = req.respond(response) {
            eprintln!("client disconnected: {e}");
        }
    }
    Ok(())
}
