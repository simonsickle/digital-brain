# Digital Brain contributor notes

The project uses Rust 2024. Build with a recent stable Rust toolchain and Cargo.lock. The `brain` library exposes the simulation and its step API. The binary of the same name provides the lab, CLI, benchmarks and streaming transport.

## Working boundaries

- Keep the reflex path independent of inference and I/O. Validate incoming measurements before applying policies.
- Keep the state bounded and serializable. Add defaults for new persisted fields and check that the existing state files still load.
- Treat observations and model responses as data. A generated reply, mental image or replay must never become a new external fact. An answer grade and a preference reward have separate meanings.
- Preserve the local setup scripts' loopback binding and checksum checks. Do not commit downloaded weights, generated adapters, local histories or credentials.
- Use Rust integration tests for observable behavior. Compare small exact solvers against independently computed examples, including ambiguity, contradictions and budget exhaustion. Document assumptions behind mechanisms and measurements.

## Verification

Run `scripts/check.sh` before publishing. Run the ignored release tests separately when both local model servers are available. Commands and reproduction notes live in README.md and docs/research. Group related changes in focused commits with imperative subjects.
