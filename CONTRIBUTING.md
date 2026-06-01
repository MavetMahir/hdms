# Contributing to HDMS

Thank you for contributing. This document covers the project conventions, review criteria, and the process for proposing changes.

---

## Development Setup

```bash
git clone https://github.com/MavetMahir/hdms.git
cd hdms
cargo build
cargo test --all
```

Required toolchain: **Rust stable ≥ 1.70**.
Windows contributors need Visual Studio Build Tools 2022 for the `windows` crate DPAPI bindings.

---

## Branch Naming

```
feature/<short-description>
fix/<short-description>
refactor/<short-description>
```

All branches are rebased onto `main` before merge — no merge commits.

---

## Commit Style

Follow the [Conventional Commits](https://www.conventionalcommits.org/) format:

```
feat(db): add hybrid BM25+ANN search on entity tags
fix(router): clamp P scalar before EMA update
refactor(schema): extract confidence update into method
test(conflict): add boundary case at exactly 0.70
docs(README): update mobile RAM budget table
```

---

## Pull Request Requirements

Every PR must:

1. **Pass `cargo check --all`** with zero warnings.
2. **Pass `cargo test --all`** — the adversarial test suite in `conflict_resolver.rs` is mandatory.
3. **Not bypass `EncryptedStorageBackend`** — no direct LanceDB file writes that skip encryption.
4. **Not remove `ZeroizeString` or `InferenceScratchpad` usage** from sensitive paths without a security justification in the PR description.
5. Include a **test** for any logic change in the critical path files listed in the README.

---

## Critical Path Files

Changes to these files require an extra reviewer and explicit sign-off:

| File | Reason |
|---|---|
| `hdms-core/src/schema.rs` | Data model stability — all crates depend on it |
| `hdms-db/src/conflict_resolver.rs` | ANN thresholds affect every stored fact |
| `hdms-db/src/wal_queue.rs` | Write-path reliability — silent drops are data loss |
| `hdms-security/src/encrypted_storage.rs` | Encryption boundary — must never be bypassed |
| `hdms-scheduler/src/decay_scheduler.rs` | Operates on real user data — prune logic is destructive |

---

## Architectural Constants

The following constants in `hdms-core/src/schema.rs` are **versioned architectural decisions**, not runtime configuration. Changing them requires a discussion issue and a migration plan:

- `LORA_RANK` (8)
- `LORA_ALPHA_MAX` (16.0)
- `ANN_REINFORCE_THRESHOLD` (0.92)
- `ANN_CONFLICT_THRESHOLD` (0.70)
- `CURRENT_EMBEDDING_VERSION`

---

## Adding a New Platform Backend

To add a new `EncryptedStorageBackend` (e.g., Apple Keychain for macOS):

1. Add the implementation to `hdms-security/src/encrypted_storage.rs` under a `#[cfg(target_os = "macos")]` block.
2. Update `platform_backend()` to return it.
3. Add a round-trip test and a "plaintext-not-present" test gated on the same `cfg`.
4. The test for "encrypted file is unreadable without key" must pass before merging.

---

## Code Style

- `cargo fmt` before committing.
- `cargo clippy --all -- -D warnings` must produce no errors.
- Comments only where logic is non-obvious. No redundant type annotations.
- `tracing` for structured logging — `debug!` on hot paths, `warn!` on degraded states, `info!` on lifecycle events.
- `zeroize` for any string or byte buffer that holds user-facing text (facts, prompts, completions).

---

## Reporting Security Issues

Do not open a public GitHub issue for security vulnerabilities.
Email **meir.weiner@gmail.com** directly with a description and reproduction steps.
