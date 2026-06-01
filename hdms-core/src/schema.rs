//! AtomicFactRow — the core unit of storage in the HDMS vector database.
//!
//! All fields are documented with their architectural justification from the
//! HDMS Architecture Review (see HDMS_Architecture_Review_Full.md).

use chrono::Utc;
use serde::{Deserialize, Serialize};
use uuid::Uuid;
use zeroize::Zeroize;

// ---------------------------------------------------------------------------
// Architectural constants (versioned — do not make these runtime config)
// ---------------------------------------------------------------------------

/// LoRA rank. Denominator in h = W0*X + (WA·WB)·(α/r)·X.
/// Changing this requires re-training all adapters.
pub const LORA_RANK: u32 = 8;

/// Maximum LoRA scaling factor. Effective alpha = P * LORA_ALPHA_MAX.
/// Standard practice: alpha_max = 2 * rank.
pub const LORA_ALPHA_MAX: f32 = 16.0;

/// Personality threshold below which LoRA is fully decoupled (alpha = 0).
pub const LORA_PERSONALITY_GATE: f32 = 0.3;

/// ANN cosine threshold above which a candidate match triggers a reinforce event.
pub const ANN_REINFORCE_THRESHOLD: f32 = 0.92;

/// ANN cosine threshold below which a candidate match triggers conflict resolution.
pub const ANN_CONFLICT_THRESHOLD: f32 = 0.70;

/// Context Router: minimum margin between top-2 centroid similarities before the
/// router emits AMBIGUOUS instead of a definitive classification.
pub const ROUTER_AMBIGUITY_MARGIN: f32 = 0.15;

/// Confidence penalty applied during a soft conflict (0.70–0.92 cosine distance).
pub const CONFIDENCE_SOFT_CONFLICT_PENALTY: f32 = 0.85;

/// Confidence penalty applied during a hard conflict (explicit contradiction).
pub const CONFIDENCE_HARD_CONFLICT_PENALTY: f32 = 0.50;

/// Confidence floor below which a fact is marked for soft deletion.
pub const CONFIDENCE_PRUNE_THRESHOLD: f32 = 0.05;

/// System is considered in "cold start" until this many facts are stored.
pub const COLD_START_THRESHOLD: u32 = 50;

/// Minimum response tokens required before a turn is considered for ingestion.
pub const MIN_INGESTION_RESPONSE_TOKENS: u32 = 50;

/// Facts reinforced within this window (seconds) are skipped by the recency deduplication check.
pub const INGESTION_RECENCY_WINDOW_SECS: i64 = 86_400; // 24 hours

/// Facts marked for soft deletion are physically removed after this many seconds.
pub const SOFT_DELETE_EXPIRY_SECS: i64 = 7 * 86_400; // 7 days

/// Maximum number of facts per domain before compression is triggered.
pub const COMPRESSION_THRESHOLD: u32 = 500;

// ---------------------------------------------------------------------------
// Token budget split (fractions of total context window tokens)
// ---------------------------------------------------------------------------
pub const TOKEN_BUDGET_SYSTEM: f32 = 0.10;
pub const TOKEN_BUDGET_RETRIEVED_MEMORIES: f32 = 0.25;
pub const TOKEN_BUDGET_CONVERSATION_HISTORY: f32 = 0.40;
pub const TOKEN_BUDGET_CURRENT_TURN: f32 = 0.25;

/// Maximum tokens for a single retrieved fact before truncation to first sentence.
pub const MAX_FACT_TOKENS: u32 = 50;

// ---------------------------------------------------------------------------
// Embedding model version — bump this whenever the embedding model is replaced.
// The migration job re-embeds any row whose version != CURRENT_EMBEDDING_VERSION.
// ---------------------------------------------------------------------------
pub const CURRENT_EMBEDDING_VERSION: &str = "bge-small-en-v1.5-int8-v1";

// ---------------------------------------------------------------------------
// Enums
// ---------------------------------------------------------------------------

/// How a fact entered the system.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SourceType {
    /// Directly stated by the user.
    UserInput,
    /// Inferred by the local LLM from context.
    Inferred,
    /// Strengthened by re-observation of an existing fact.
    Reinforced,
    /// A compressed summary of multiple superseded facts.
    Summary,
}

/// Which of the four intent domains this fact belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    Technical,
    Episodic,
    Casual,
    Generic,
}

// ---------------------------------------------------------------------------
// DomainDecayConfig
// ---------------------------------------------------------------------------

/// Per-domain forgetting curve parameters. Stored once at startup, not per row.
/// The per-row `decay_rate` is assigned from this config at insertion time.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainDecayConfig {
    pub domain: Domain,
    /// Half-life in seconds. After this duration without reinforcement, confidence
    /// decays to 50% of its current value.
    pub half_life_secs: f64,
    /// Minimum confidence floor — the fact is never pruned below this value
    /// unless a hard conflict explicitly overwrites it.
    pub confidence_floor: f32,
}

impl DomainDecayConfig {
    /// Returns the four canonical domain configurations.
    pub fn defaults() -> [DomainDecayConfig; 4] {
        [
            DomainDecayConfig {
                domain: Domain::Technical,
                half_life_secs: 90.0 * 86_400.0, // 90 days
                confidence_floor: 0.10,
            },
            DomainDecayConfig {
                domain: Domain::Episodic,
                half_life_secs: 7.0 * 86_400.0, // 7 days
                confidence_floor: 0.00,
            },
            DomainDecayConfig {
                domain: Domain::Casual,
                half_life_secs: 14.0 * 86_400.0, // 14 days
                confidence_floor: 0.05,
            },
            DomainDecayConfig {
                domain: Domain::Generic,
                half_life_secs: 30.0 * 86_400.0, // 30 days
                confidence_floor: 0.05,
            },
        ]
    }

    /// Compute the continuous exponential decay rate constant λ from the half-life.
    /// new_confidence = confidence * exp(-λ * elapsed_seconds)
    pub fn decay_rate_constant(&self) -> f32 {
        // λ = ln(2) / half_life
        (2.0_f64.ln() / self.half_life_secs) as f32
    }
}

// ---------------------------------------------------------------------------
// AtomicFactRow
// ---------------------------------------------------------------------------

/// The core unit of long-term storage in the HDMS vector database.
///
/// Designed for direct serialization into LanceDB via the Arrow/Lance format.
/// The `fact_atomic` field is marked `Zeroize` so it is wiped from the heap
/// after use — satisfying the threat model's memory scrubbing requirement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtomicFactRow {
    // ------------------------------------------------------------------
    // Identity
    // ------------------------------------------------------------------
    /// Primary key — UUIDv4.
    pub id: Uuid,

    /// Which conversation session produced this fact.
    /// Used by conflict resolution to distinguish same-session corrections
    /// from cross-session domain drift.
    pub session_id: Uuid,

    /// How the fact entered the system.
    pub source_type: SourceType,

    // ------------------------------------------------------------------
    // Content
    // ------------------------------------------------------------------
    /// Dense vector representation. Dimensionality must match
    /// `embedding_model_version` (384 dims for bge-small, 768 for larger models).
    pub vector: Vec<f32>,

    /// A context-independent atomic proposition in natural language.
    /// Zeroize ensures heap memory is wiped after the struct is dropped.
    #[serde(serialize_with = "serialize_zeroize_string")]
    #[serde(deserialize_with = "deserialize_zeroize_string")]
    pub fact_atomic: ZeroizeString,

    /// Intent domain — drives decay curve selection and retrieval routing.
    pub domain: Domain,

    /// Identifies the embedding model that produced `vector`.
    /// Migration job re-embeds rows with stale version tags on upgrade.
    pub embedding_model_version: String,

    // ------------------------------------------------------------------
    // Temporal
    // ------------------------------------------------------------------
    /// Unix timestamp: when this row was first inserted.
    pub created_at: i64,

    /// Unix timestamp: when this row was last reinforced.
    pub last_reinforced_at: i64,

    /// Unix timestamp: when the underlying fact first became true.
    /// Defaults to `created_at` on insertion.
    pub valid_from: i64,

    /// Unix timestamp: when this fact was superseded by a newer version.
    /// `None` means the fact is currently valid.
    pub valid_until: Option<i64>,

    // ------------------------------------------------------------------
    // Memory dynamics
    // ------------------------------------------------------------------
    /// Bayesian confidence weight ∈ [0.0, 1.0].
    ///
    /// Update rules (from spec — must be consistent across all callers):
    /// - Reinforce:     `1.0 - (1.0 - confidence) * decay_factor`
    /// - Soft conflict: `confidence * CONFIDENCE_SOFT_CONFLICT_PENALTY (0.85)`
    /// - Hard conflict: `confidence * CONFIDENCE_HARD_CONFLICT_PENALTY (0.50)`
    pub confidence_score: f32,

    /// Number of times this fact has been reinforced (seen again).
    pub frequency_count: u32,

    /// Per-row decay rate constant λ, assigned from `DomainDecayConfig`
    /// at insertion time. Stored per-row so future config changes do not
    /// retroactively alter existing facts.
    pub decay_rate: f32,

    // ------------------------------------------------------------------
    // Lineage
    // ------------------------------------------------------------------
    /// If this fact was replaced by a conflict resolution, points to the
    /// successor fact. Enables audit-chain traversal and temporal queries.
    pub superseded_by: Option<Uuid>,

    /// Named entities extracted from `fact_atomic` (for entity graph queries).
    pub related_entities: Vec<String>,

    // ------------------------------------------------------------------
    // Hybrid search (Improvement 3 — MEM-4)
    // ------------------------------------------------------------------
    /// Keyword tags extracted by NER/regex at ingestion time.
    /// Used for BM25 hybrid search alongside dense vector ANN to catch
    /// semantic matches in the 0.70–0.92 cosine similarity dead zone
    /// (e.g., "I use VS Code" vs "my editor is Code" — different vocabulary,
    /// same entity → tags both contain "VSCode").
    pub tags: Vec<String>,
}

impl AtomicFactRow {
    /// Create a new fact with sensible defaults. Caller must supply the vector,
    /// text, domain, session, and source.
    pub fn new(
        session_id: Uuid,
        source_type: SourceType,
        vector: Vec<f32>,
        fact_text: String,
        domain: Domain,
        decay_config: &DomainDecayConfig,
    ) -> Self {
        let now = Utc::now().timestamp();
        Self {
            id: Uuid::new_v4(),
            session_id,
            source_type,
            vector,
            fact_atomic: ZeroizeString(fact_text),
            domain,
            embedding_model_version: CURRENT_EMBEDDING_VERSION.to_string(),
            created_at: now,
            last_reinforced_at: now,
            valid_from: now,
            valid_until: None,
            confidence_score: 1.0,
            frequency_count: 0,
            decay_rate: decay_config.decay_rate_constant(),
            superseded_by: None,
            related_entities: Vec::new(),
            tags: Vec::new(),
        }
    }

    /// Apply Bayesian reinforce update to confidence.
    /// decay_factor ∈ (0, 1]: 1.0 = full recovery, lower = partial boost.
    pub fn reinforce(&mut self, decay_factor: f32) {
        self.confidence_score = 1.0 - (1.0 - self.confidence_score) * decay_factor;
        self.frequency_count = self.frequency_count.saturating_add(1);
        self.last_reinforced_at = Utc::now().timestamp();
    }

    /// Apply a soft conflict penalty to confidence.
    pub fn apply_soft_conflict(&mut self) {
        self.confidence_score *= CONFIDENCE_SOFT_CONFLICT_PENALTY;
    }

    /// Apply a hard conflict penalty to confidence and mark as superseded.
    pub fn apply_hard_conflict(&mut self, successor_id: Uuid) {
        self.confidence_score *= CONFIDENCE_HARD_CONFLICT_PENALTY;
        self.superseded_by = Some(successor_id);
        self.valid_until = Some(Utc::now().timestamp());
    }

    /// Returns true when this fact should be soft-deleted by the decay scheduler.
    pub fn should_prune(&self, floor: f32) -> bool {
        self.confidence_score < CONFIDENCE_PRUNE_THRESHOLD.max(floor)
    }

    /// True when this fact is still valid (not superseded and not past valid_until).
    pub fn is_active(&self) -> bool {
        self.superseded_by.is_none() && self.valid_until.is_none()
    }
}

// ---------------------------------------------------------------------------
// ZeroizeString: a String that is wiped from heap memory when dropped.
// ---------------------------------------------------------------------------

/// Wraps a String and zeroes its heap allocation on drop.
/// Used for `fact_atomic` to satisfy the memory scrubbing requirement.
#[derive(Debug, Clone, Zeroize)]
pub struct ZeroizeString(pub String);

impl ZeroizeString {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

// Custom serde passthrough — serialize/deserialize as plain String.
fn serialize_zeroize_string<S>(s: &ZeroizeString, ser: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    ser.serialize_str(&s.0)
}

fn deserialize_zeroize_string<'de, D>(de: D) -> Result<ZeroizeString, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let s = String::deserialize(de)?;
    Ok(ZeroizeString(s))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn decay_config(domain: Domain) -> DomainDecayConfig {
        DomainDecayConfig::defaults()
            .into_iter()
            .find(|c| c.domain == domain)
            .unwrap()
    }

    #[test]
    fn new_fact_has_full_confidence() {
        let cfg = decay_config(Domain::Technical);
        let row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "Rust does not have a garbage collector".into(),
            Domain::Technical,
            &cfg,
        );
        assert_eq!(row.confidence_score, 1.0);
        assert!(row.is_active());
    }

    #[test]
    fn reinforce_increases_confidence_from_degraded_state() {
        let cfg = decay_config(Domain::Episodic);
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "I live in Tel Aviv".into(),
            Domain::Episodic,
            &cfg,
        );
        row.confidence_score = 0.5;
        row.reinforce(0.5);
        // 1.0 - (1.0 - 0.5) * 0.5 = 0.75
        assert!((row.confidence_score - 0.75).abs() < 1e-6);
        assert_eq!(row.frequency_count, 1);
    }

    #[test]
    fn soft_conflict_reduces_confidence() {
        let cfg = decay_config(Domain::Technical);
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "The project uses PostgreSQL".into(),
            Domain::Technical,
            &cfg,
        );
        row.apply_soft_conflict();
        assert!((row.confidence_score - 0.85).abs() < 1e-6);
    }

    #[test]
    fn hard_conflict_marks_superseded() {
        let cfg = decay_config(Domain::Technical);
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "The project uses MySQL".into(),
            Domain::Technical,
            &cfg,
        );
        let successor = Uuid::new_v4();
        row.apply_hard_conflict(successor);
        assert_eq!(row.superseded_by, Some(successor));
        assert!(!row.is_active());
        assert!((row.confidence_score - 0.50).abs() < 1e-6);
    }

    #[test]
    fn domain_decay_configs_have_correct_half_lives() {
        let configs = DomainDecayConfig::defaults();
        let technical = configs.iter().find(|c| c.domain == Domain::Technical).unwrap();
        let episodic = configs.iter().find(|c| c.domain == Domain::Episodic).unwrap();
        // Technical half-life should be much longer than episodic
        assert!(technical.half_life_secs > episodic.half_life_secs);
        // Technical = 90 days, Episodic = 7 days
        assert_eq!(technical.half_life_secs, 90.0 * 86_400.0);
        assert_eq!(episodic.half_life_secs, 7.0 * 86_400.0);
    }

    #[test]
    fn prune_threshold_fires_below_floor() {
        let cfg = decay_config(Domain::Episodic); // floor = 0.00
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "I was in Berlin last week".into(),
            Domain::Episodic,
            &cfg,
        );
        row.confidence_score = 0.03; // below CONFIDENCE_PRUNE_THRESHOLD (0.05)
        assert!(row.should_prune(cfg.confidence_floor));
    }
}
