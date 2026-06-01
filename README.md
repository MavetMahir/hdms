# HDMS — Hybrid Dual-Engine Local Memory System

> **Zero-knowledge · Fully local · Edge-native · Cross-platform**

HDMS is a production-grade local memory system for AI assistants. It gives a language model persistent, evolving, private memory — entirely on-device, with no external network calls and no cloud storage. Memory is encrypted at rest using hardware-bound platform keys (Windows DPAPI / Apple Keychain / Android Keystore).

---

## Table of Contents

- [Architecture Overview](#architecture-overview)
- [Crate Structure](#crate-structure)
- [Key Design Decisions](#key-design-decisions)
- [Component Reference](#component-reference)
  - [hdms-core — Schema & Constants](#hdms-core--schema--constants)
  - [hdms-db — Storage & Conflict Resolution](#hdms-db--storage--conflict-resolution)
  - [hdms-orchestrator — Routing & Assembly](#hdms-orchestrator--routing--assembly)
  - [hdms-security — Encryption & Scrubbing](#hdms-security--encryption--scrubbing)
  - [hdms-scheduler — Decay & Mobile Training](#hdms-scheduler--decay--mobile-training)
- [Memory Lifecycle](#memory-lifecycle)
- [Security Model](#security-model)
- [Performance Targets](#performance-targets)
- [Development Phases](#development-phases)
- [Getting Started](#getting-started)
- [Running Tests](#running-tests)
- [Contributing](#contributing)
- [License](#license)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        User Interface Layer                         │
│          (Desktop: Tauri [Rust/TS]  │  Mobile: SwiftUI / Kotlin)   │
└──────────────────────────────┬──────────────────────────────────────┘
                               │  IPC (Tauri commands + events)
                               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                   Rust Core Orchestrator                            │
│                                                                     │
│  ┌─────────────────────┐           ┌──────────────────────────┐    │
│  │   ContextRouter     │           │   Ingestion Pipeline     │    │
│  │  (Intent Gate)      │           │   ─ novelty filter       │    │
│  │  R scalar, P scalar │           │   ─ atomic proposition   │    │
│  │  + EMA alpha state  │           │     parser               │    │
│  └──────────┬──────────┘           └────────────┬─────────────┘    │
│             │                                   │                   │
│             ▼                                   ▼                   │
│  ┌─────────────────────┐           ┌──────────────────────────┐    │
│  │  ContextAssembler   │           │   WalQueue (async WAL)   │    │
│  │  (token budget,     │           │   ─ mpsc bounded channel │    │
│  │   temporal filter,  │           │   ─ WalWorker drains     │    │
│  │   fact ranking)     │           │     to LanceDB           │    │
│  └──────────┬──────────┘           └──────────────────────────┘    │
│             │                                                        │
└─────────────┼──────────────────────────────────────────────────────┘
              │
              ▼
┌─────────────────────────────────────────────────────────────────────┐
│              Data & Model Execution Layer                           │
│                                                                     │
│  ┌──────────────────────┐        ┌───────────────────────────┐     │
│  │    ONNX Runtime      │        │         LanceDB           │     │
│  │  (Base LLM + LoRA)   │        │  (Encrypted Vector Store) │     │
│  │  Desktop: CUDA/DML   │        │  ─ AtomicFactRow schema   │     │
│  │  Mobile: ExecuTorch  │        │  ─ ANN + BM25 hybrid      │     │
│  └──────────────────────┘        └───────────────────────────┘     │
└─────────────────────────────────────────────────────────────────────┘

Background tasks (Tokio):
  ┌──────────────────────┐   ┌─────────────────────────────────────┐
  │   DecayScheduler     │   │   MobileTrainingGuard (Phase 3)     │
  │   every 24h          │   │   LoRA sleep-cycle fine-tuning      │
  │   exp decay, prune   │   │   with iOS budget pre-flight check  │
  └──────────────────────┘   └─────────────────────────────────────┘
```

---

## Crate Structure

```
hdms/
├── Cargo.toml                  # Workspace root
│
├── hdms-core/                  # Shared types, schema, constants
│   └── src/
│       ├── schema.rs           # AtomicFactRow, DomainDecayConfig, enums
│       └── config.rs           # DecayConfigMap lookup table
│
├── hdms-db/                    # Data layer
│   └── src/
│       ├── conflict_resolver.rs  # ANN threshold pipeline (0.92 / 0.70)
│       └── wal_queue.rs          # Async Write-Ahead Log (mpsc channel)
│
├── hdms-orchestrator/          # Routing and context assembly
│   └── src/
│       ├── context_router.rs     # 4-centroid cosine router + EMA alpha
│       └── context_assembler.rs  # Fact ranking, token budget, temporal filter
│
├── hdms-security/              # Encryption and memory scrubbing
│   └── src/
│       ├── encrypted_storage.rs  # EncryptedStorageBackend trait + DPAPI
│       └── sanitizer.rs          # InferenceScratchpad (zeroize on drop)
│
└── hdms-scheduler/             # Background lifecycle tasks
    └── src/
        ├── decay_scheduler.rs        # Exponential memory decay + prune
        └── mobile_training_guard.rs  # iOS BGProcessingTask budget guard
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| **Rust orchestration** | No GC, memory safety guarantees, FFI via UniFFI (mobile) and Tauri (desktop). Single binary, no runtime install. |
| **LanceDB embedded** | In-process, zero daemon, zero-copy Arrow reads. No background service to manage on mobile. |
| **INT4 quantization (AWQ/GPTQ)** | 7B model fits in ~3.5GB VRAM; 1.8B model fits in the 1.8GB mobile RAM budget. AWQ for base LLM, GPTQ for router model, FP16 for LoRA adapters. |
| **LoRA personalization** | Shifts tone/vocabulary without modifying frozen base weights. Dynamic alpha gating (`alpha=0` for `P<0.3`) prevents personality injection from contaminating factual queries. |
| **EMA alpha smoothing** | Raw `P×alpha_max` causes behavioral jitter across turns. EMA with `gamma=0.7` smooths persona transitions over ~3 turns. |
| **Async WAL queue** | Ingestion never blocks on LanceDB write locks. The hot path is a non-blocking `mpsc::try_send`. A single background worker drains the queue sequentially. |
| **DPAPI / Keychain encryption** | Lance columnar files are plaintext by default. All I/O passes through `EncryptedStorageBackend` — key is hardware-bound to the user's platform credential, never stored on disk. |
| **Exponential memory decay** | `confidence = confidence × exp(-λ × elapsed_seconds)`. Domain-specific half-lives: Technical=90 days, Episodic=7 days, Casual=14 days. Facts below the prune threshold are soft-deleted, then hard-deleted after 7 days. |
| **Phased rollout** | Desktop MVP → sleep-cycle fine-tuning → mobile port. ExecuTorch + UniFFI + desktop features in parallel would multiply timeline risk. |

---

## Component Reference

### hdms-core — Schema & Constants

**`schema.rs`**

The single source of truth for the data model and all architectural constants.

```rust
pub struct AtomicFactRow {
    // Identity
    id: Uuid,
    session_id: Uuid,
    source_type: SourceType,        // user_input | inferred | reinforced | summary

    // Content
    vector: Vec<f32>,               // 384 or 768 dims (bge-small / bge-large)
    fact_atomic: ZeroizeString,     // zeroed from heap on drop
    domain: Domain,                 // technical | episodic | casual | generic
    embedding_model_version: String,// for migration detection on model upgrades
    tags: Vec<String>,              // NER/regex entity tags for BM25 hybrid search

    // Temporal
    created_at: i64,
    last_reinforced_at: i64,
    valid_from: i64,
    valid_until: Option<i64>,       // None = still valid

    // Memory dynamics
    confidence_score: f32,          // [0.0–1.0], Bayesian update rules
    frequency_count: u32,
    decay_rate: f32,                // λ = ln(2) / half_life

    // Lineage
    superseded_by: Option<Uuid>,    // audit chain on conflict
    related_entities: Vec<String>,
}
```

**Confidence update rules** (consistent across all callers):

| Event | Formula |
|---|---|
| Reinforce | `1.0 - (1.0 - confidence) * decay_factor` |
| Soft conflict (0.70–0.92) | `confidence * 0.85` |
| Hard conflict | `confidence * 0.50` |

**`DomainDecayConfig`** — per-domain forgetting curves:

| Domain | Half-life | Floor |
|---|---|---|
| Technical | 90 days | 0.10 |
| Episodic | 7 days | 0.00 |
| Casual | 14 days | 0.05 |
| Generic | 30 days | 0.05 |

---

### hdms-db — Storage & Conflict Resolution

**`conflict_resolver.rs`**

ANN threshold pipeline. All ingested propositions pass through this before touching LanceDB.

```
cosine ≥ 0.92  →  REINFORCE: increment frequency_count, boost confidence
0.70 ≤ cos < 0.92  →  CONFLICT: soft confidence penalty (×0.85), insert new row
cos < 0.70  →  INSERT: unique fact, write new AtomicFactRow
```

Includes a **10-case adversarial test suite** covering:
- Exact paraphrase, soft conflict, unrelated insert
- Empty candidate list
- Boundary values at exactly 0.92 and 0.70
- Just-below-threshold cases (most common source of off-by-one misclassification)
- Multi-candidate selection (picks highest similarity)
- Dimension mismatch error handling

**`wal_queue.rs`**

Async Write-Ahead Log. Prevents write-lock contention from silently dropping facts.

```rust
// Hot path — non-blocking, returns immediately
queue.enqueue(row)?;

// Background worker — spawned once at startup
WalWorker::new(capacity)
    .run(|row| async { lancedb.insert(row).await }, cancel_token)
    .await;
```

---

### hdms-orchestrator — Routing & Assembly

**`context_router.rs`**

Classifies each user turn into an intent domain and emits two scalars:

```
R = 0.6 × sim(episodic) + 0.4 × sim(technical)   // retrieval depth
P = clamp(sim(casual) - sim(generic), 0, 1)         // personality injection
```

Ambiguity guard: if the margin between the top-2 centroid similarities is `< 0.15`, emits `Intent::Ambiguous` → fallback `R=0.5, P=0.0`.

**EMA alpha smoothing** (`SessionAlphaState`):

```rust
// Per session — prevents per-turn LoRA jitter
alpha_effective = gamma × alpha_previous + (1 - gamma) × (P × alpha_max)
// Default gamma = 0.7
```

**`context_assembler.rs`**

Ranks retrieved facts and fits them into the context window budget.

Token budget split (4096-token model):
| Slot | Fraction | Tokens |
|---|---|---|
| System instructions | 10% | 409 |
| Retrieved memories | **25%** | 1024 |
| Conversation history | 40% | 1638 |
| Current turn + headroom | 25% | 1024 |

Ranking: `score = confidence_score × cosine_similarity_to_query` (descending).
Facts exceeding 50 tokens are truncated at the first sentence boundary.
Temporal filter: pass `(from, until)` timestamps to retrieve the historically-valid version of a fact.

---

### hdms-security — Encryption & Scrubbing

**`encrypted_storage.rs`**

`EncryptedStorageBackend` trait — all LanceDB I/O passes through this abstraction.

| Platform | Backend | Key binding |
|---|---|---|
| Windows | DPAPI (`CryptProtectData`) | Windows user account |
| macOS / iOS | Apple Keychain (Phase 3) | `kSecAttrAccessibleWhenUnlockedThisDeviceOnly` |
| Android | Android Keystore (Phase 3) | Hardware-backed on supported devices |

The system **panics at startup** on unsupported platforms — a memory system that cannot encrypt data must not silently proceed with plaintext storage.

**`sanitizer.rs`**

`InferenceScratchpad` — holds all sensitive per-turn text buffers as `Zeroizing<String>`.
Call `scrub()` after each inference turn to zero the system prompt, user query, completion, and all intermediate streaming buffers from the heap before the OS can snapshot them.

```rust
let mut pad = InferenceScratchpad::new();
pad.set_system_prompt(assembled_context);
pad.set_user_query(user_input);
let response = model.generate(pad.system_prompt(), pad.user_query());
pad.set_completion(response);
// ... deliver response to UI ...
pad.scrub(); // all heap buffers zeroed
```

---

### hdms-scheduler — Decay & Mobile Training

**`decay_scheduler.rs`**

Background Tokio task running every 24 hours:

1. For each active `AtomicFactRow`: `new_confidence = confidence × exp(-decay_rate × elapsed_seconds)`, clamped to the domain floor.
2. If `confidence < 0.05`: soft-delete (set `superseded_by = PRUNED_SENTINEL`, record `valid_until`).
3. After 7 days: hard-delete (remove from LanceDB).

**`mobile_training_guard.rs`**

Guards the iOS BGProcessingTask sleep-cycle fine-tuning loop against `0xDEADFA11` OS kills.

```
MAX_STEPS_BETWEEN_CHECKPOINTS = 5  (was 50 — fixed)

Before each 5-step batch:
  if avg_step_ms × 5 > 60% of remaining_window_ms:
      save checkpoint, yield gracefully
      (resume_count++)

if resume_count ≥ max_resume_attempts:
      abandon epoch, keep last committed .safetensors
```

---

## Memory Lifecycle

```
User turn
    │
    ▼
ContextRouter ──► R, P scalars
    │                   │
    │                   ▼
    │           SessionAlphaState ──► alpha_effective ──► LoRA injection
    │
    ▼
LanceDB ANN query (top-K by cosine similarity)
    │
    ▼
ContextAssembler
    ├── temporal filter
    ├── rank by confidence × cosine
    └── token budget fill (25% cap)
    │
    ▼
Inference (ONNX Runtime / ExecuTorch)
    │
    ▼
InferenceScratchpad.scrub()   ← sensitive buffers zeroed from heap
    │
    ▼ (background, after turn completes)
Ingestion pipeline
    ├── novelty filter: only episodic/technical + response > 50 tokens
    ├── parse into atomic propositions (Phi-3-mini)
    ├── entity extraction → tags[] for hybrid search
    └── WalQueue.enqueue(row)
            │
            ▼
        WalWorker ──► ConflictResolver ──► LanceDB write
                        ├── cosine ≥ 0.92 → REINFORCE
                        ├── 0.70–0.92     → CONFLICT (soft penalty)
                        └── < 0.70        → INSERT

Background (every 24h):
    DecayScheduler ──► exp decay ──► soft-delete ──► hard-delete (7d)
```

---

## Security Model

**In scope (protected):**
- All `fact_atomic` strings and vectors are encrypted at rest via platform hardware-bound keys.
- Process isolation: LanceDB files are ACL-restricted to the current user account.
- Backup exclusion: the data directory should be excluded from OS-managed iCloud/OneDrive sync, or encrypted before sync.
- Heap scrubbing: `ZeroizeString` and `InferenceScratchpad` wipe sensitive text from the Rust heap after use.

**Out of scope (explicitly documented):**
- Network-based adversaries (system is fully offline by design).
- Physical DRAM attacks (cold-boot, DMA).
- OS kernel compromise or malware running as the same user.

---

## Performance Targets

| Metric | Target | Reference Hardware |
|---|---|---|
| Context Router latency | < 15ms | 3.0GHz single core, no AVX-512 |
| Vector retrieval (< 50k facts) | < 8ms | 200 MB/s sequential storage |
| Desktop VRAM footprint | < 4.5GB | NVIDIA RTX 3060 12GB |
| Mobile RAM allocation | < 1.8GB total | iPhone 12 / Android (8GB RAM) |
| Cognitive degradation (fine-tuning) | ΔPerplexity < 0.05 | 1000-sample held-out set |
| WAL queue hot-path enqueue | non-blocking | — |

**Desktop VRAM budget (7B INT4):**

| Component | VRAM |
|---|---|
| Base LLM weights (INT4, 7B) | ~3.5 GB |
| LoRA adapter (FP16, r=8) | ~50 MB |
| ONNX Runtime session buffers | ~200 MB |
| KV cache (2048 token context) | ~400 MB |
| LanceDB memory-mapped pages | ~100 MB |
| **Total** | **~4.25 GB** |

**Mobile RAM budget (1.8B INT4, iOS):**

| Component | RAM |
|---|---|
| OS baseline | 300 MB |
| ExecuTorch + delegates | 200 MB |
| INT4 model (1.8B params) | ~875 MB |
| LanceDB index | ~75 MB |
| Rust orchestrator heap | ~50 MB |
| Swift/Kotlin UI | ~50 MB |
| **Total** | **~1.55 GB** |

---

## Development Phases

### Phase 1 — Desktop MVP (Weeks 1–6)
- [x] Rust workspace with all core crates
- [x] `AtomicFactRow` schema with full provenance, temporal, and lineage fields
- [x] `ContextRouter` with formal R/P derivation and EMA alpha smoothing
- [x] `ConflictResolver` with adversarial test suite
- [x] `ContextAssembler` with token budget and temporal filter
- [x] `EncryptedStorageBackend` trait + Windows DPAPI implementation
- [x] `DecayScheduler` background task
- [x] `WalQueue` async write pipeline
- [x] `InferenceScratchpad` heap scrubber
- [ ] LanceDB integration (write/read operations, ANN queries)
- [ ] ONNX Runtime integration (bge-small-en-v1.5 INT8 for routing)
- [ ] Tauri desktop UI (session management, memory introspection view)
- [ ] INT4 AWQ quantization pipeline for base LLM

### Phase 2 — Sleep-Cycle Fine-Tuning (Weeks 7–10)
- [ ] PEFT LoRA training loop with `MobileTrainingGuard` pre-flight checks
- [ ] Within-loop perplexity gate (rollback if ΔPerplexity > 0.05)
- [ ] Held-out validation set (1000 episodic samples + 200 router labels)
- [ ] Memory compression layer (trigger at 500 facts/domain)
- [ ] Entity/relationship graph (`EntityGraph` table alongside LanceDB)
- [ ] Data migration job (re-embed stale rows on embedding model upgrade)

### Phase 3 — Mobile Port (Weeks 11–16)
- [ ] UniFFI Swift/Kotlin bridge generation
- [ ] ExecuTorch with CoreML delegate (iOS NPU)
- [ ] ExecuTorch with QNN/NNAPI delegate (Android)
- [ ] Apple Keychain `EncryptedStorageBackend`
- [ ] Android Keystore `EncryptedStorageBackend`
- [ ] iOS BGProcessingTask sleep-cycle training integration
- [ ] OS lifecycle handlers (memory map flush on background transition)

---

## Getting Started

### Prerequisites

- Rust 1.70+ (`rustup update stable`)
- Windows: Visual Studio Build Tools 2022 (for `windows` crate DPAPI bindings)
- macOS: Xcode Command Line Tools

### Build

```bash
git clone https://github.com/MavetMahir/hdms.git
cd hdms
cargo build
```

### Check all crates

```bash
cargo check --all
```

### Run tests

```bash
cargo test --all
```

> **Note:** Test binaries require execution permission. On Windows, run from a standard terminal (not a restricted shell). On macOS/Linux, tests run directly.

---

## Running Tests

Each crate contains inline unit tests covering its critical paths:

| Crate | Test coverage |
|---|---|
| `hdms-core` | Schema construction, confidence update rules, domain decay half-lives, prune threshold |
| `hdms-db` | 10-case conflict resolver adversarial suite, WAL queue commit/full-queue/drain-on-cancel |
| `hdms-orchestrator` | Router intent classification, R/P scalar formulas, ambiguity path, EMA convergence |
| `hdms-scheduler` | Decay rates, technical floor, episodic prune, hard-delete expiry, iOS pre-flight budget |
| `hdms-security` | DPAPI round-trip, encrypted file is not plaintext (Windows only), sanitizer scrub |

```bash
# Run a specific crate's tests
cargo test -p hdms-core
cargo test -p hdms-db
cargo test -p hdms-orchestrator
cargo test -p hdms-scheduler
cargo test -p hdms-security
```

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

**Critical path files** (highest architectural risk — review carefully before merging):

| File | Why |
|---|---|
| `hdms-core/src/schema.rs` | All other crates depend on this data model being stable |
| `hdms-orchestrator/src/context_router.rs` | R/P scalars feed LoRA, retrieval, and assembly — correctness is foundational |
| `hdms-db/src/conflict_resolver.rs` | Highest-risk write path — adversarial test suite must pass before any ingestion changes |
| `hdms-db/src/wal_queue.rs` | Any change here risks silent fact loss — test cancel-drain behavior |
| `hdms-security/src/encrypted_storage.rs` | Must wrap all LanceDB I/O — never bypass for convenience |
| `hdms-scheduler/src/decay_scheduler.rs` | Prune logic runs on real user data — boundary conditions tested exhaustively |

---

## License

MIT — see [LICENSE](LICENSE).
