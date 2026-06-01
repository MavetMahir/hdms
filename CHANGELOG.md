# Changelog

All notable changes to HDMS are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [0.1.0] — 2026-06-01

### Added

**hdms-core**
- `AtomicFactRow` schema with full provenance (`session_id`, `source_type`), temporal (`valid_from`, `valid_until`), and lineage (`superseded_by`, `related_entities`) fields.
- `tags: Vec<String>` field for BM25 hybrid search (entity tags extracted at ingestion time).
- `DomainDecayConfig` with per-domain half-lives: Technical 90d, Episodic 7d, Casual 14d, Generic 30d.
- `ZeroizeString` wrapper — heap memory zeroed on drop via `zeroize` crate.
- Explicit confidence update rules: reinforce (Bayesian), soft conflict (×0.85), hard conflict (×0.50).
- `DecayConfigMap` startup lookup table.
- All architectural constants as named `pub const` values (LoRA rank, ANN thresholds, token budget splits, etc.).

**hdms-db**
- `ConflictResolver` — ANN threshold pipeline with 10-case adversarial test suite.
- `WalQueue` + `WalWorker` — async Write-Ahead Log using `tokio::sync::mpsc`. Non-blocking enqueue; single background worker drains to LanceDB. Graceful shutdown drains pending entries before exit.

**hdms-orchestrator**
- `ContextRouter` — 4-centroid cosine similarity classifier with formal R/P scalar derivation and `AMBIGUOUS` abstention path (margin < 0.15).
- `SessionAlphaState` — EMA alpha smoother (`gamma=0.7`) to prevent per-turn LoRA behavioral jitter.
- `ContextAssembler` — retrieved fact ranking, 25% token budget cap, temporal filter, LOW_RECALL detection.

**hdms-security**
- `EncryptedStorageBackend` trait — abstracts all LanceDB I/O behind platform encryption.
- `DpapiBackend` — Windows DPAPI implementation (user-scope, hardware-bound key).
- `platform_backend()` factory — panics on unsupported platforms.
- `InferenceScratchpad` — `Zeroizing<String>` buffers for system prompt, user query, completion, and streaming tokens. Explicit `scrub()` method.

**hdms-scheduler**
- `DecayScheduler` — 24-hour background Tokio task. Exponential decay, soft-delete at prune threshold, hard-delete after 7 days. Skips facts already superseded by live conflicts.
- `MobileTrainingGuard` — iOS BGProcessingTask budget guard. Checkpoint every 5 steps (was 50). Pre-flight check: if `avg_step_ms × 5 > 60% of remaining_window_ms`, yield before OS kills process. Abandon epoch after `max_resume_attempts`.

### Fixed

- **Alpha jitter (Fix A)**: raw `P × alpha_max` caused discontinuous LoRA weight shifts across turns. Replaced with EMA smoothing in `SessionAlphaState`.
- **Mutex write-lock deadlock (Fix B)**: 500ms Mutex timeout silently dropped facts under write contention. Replaced with non-blocking WAL queue.
- **iOS BGProcessingTask kill (Fix C)**: 50-step checkpoint frequency exceeded the 3-minute OS ceiling. Reduced to 5 steps, added pre-flight time budget check.
