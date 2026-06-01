//! Context Router — classifies incoming user text into intent domains and
//! emits R (Retrievability) and P (Personality) scalars.
//!
//! Architecture:
//! - Four pre-compiled centroid embeddings represent intent classes.
//! - Cosine similarity between the input embedding and each centroid determines routing.
//! - R and P scalars are formally derived (not opaque) — see formulas below.
//! - Ambiguity detection: if the margin between top-2 similarities is < tau=0.15,
//!   emit AMBIGUOUS to prevent silent misrouting.
//!
//! Fix A (alpha jitter): raw `P * alpha_max` changes continuously across turns,
//! causing behavioral jitter in LoRA-driven formatting. The effective alpha is now
//! stabilized via an Exponential Moving Average (EMA) held in `SessionAlphaState`.
//!   alpha_effective = gamma * alpha_previous + (1 - gamma) * (P * alpha_max)
//! gamma = 0.7 by default (heavy smoothing); lower for faster persona adaptation.

use hdms_core::schema::{Domain, ROUTER_AMBIGUITY_MARGIN};
use thiserror::Error;
use tracing::{debug, instrument, warn};

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum RouterError {
    #[error("embedding dimension mismatch: expected {expected}, got {actual}")]
    DimensionMismatch { expected: usize, actual: usize },

    #[error("empty embedding vector")]
    EmptyEmbedding,
}

// ---------------------------------------------------------------------------
// RouterOutput
// ---------------------------------------------------------------------------

/// Output of a single Context Router classification pass.
#[derive(Debug, Clone)]
pub struct RouterOutput {
    /// Primary intent classification.
    pub intent: Intent,

    /// Retrievability scalar ∈ [0, 1].
    /// Formula: R = 0.6 * sim(episodic) + 0.4 * sim(technical)
    /// High R → more facts retrieved from LanceDB before inference.
    pub r: f32,

    /// Personality Adaptation Index ∈ [0, 1].
    /// Formula: P = clamp(sim(casual) - sim(generic), 0, 1)
    /// Drives alpha scaling in the LoRA injection layer.
    /// P < 0.3 → LoRA fully decoupled (alpha = 0).
    pub p: f32,

    /// Raw similarity scores for all four centroids (for logging and drift analysis).
    pub similarities: CentroidSimilarities,

    /// True if the router could not confidently classify the input.
    /// Triggers fallback: R = 0.5, P = 0.0.
    pub is_ambiguous: bool,
}

impl RouterOutput {
    /// Compute the raw (unsmoothed) target alpha for this turn.
    /// Callers should pass this through `SessionAlphaState::update` to get the
    /// EMA-smoothed value actually used during inference.
    pub fn raw_target_alpha(&self, alpha_max: f32) -> f32 {
        use hdms_core::schema::LORA_PERSONALITY_GATE;
        if self.p < LORA_PERSONALITY_GATE {
            0.0
        } else {
            self.p * alpha_max
        }
    }
}

/// All four centroid similarity scores (for observability).
#[derive(Debug, Clone)]
pub struct CentroidSimilarities {
    pub technical: f32,
    pub episodic: f32,
    pub casual: f32,
    pub generic: f32,
}

/// Intent domain inferred from the routing pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Intent {
    Technical,
    Episodic,
    Casual,
    Generic,
    /// Emitted when the top-2 centroid similarity margin < ROUTER_AMBIGUITY_MARGIN.
    Ambiguous,
}

impl From<Intent> for Domain {
    fn from(intent: Intent) -> Self {
        match intent {
            Intent::Technical | Intent::Ambiguous => Domain::Technical,
            Intent::Episodic => Domain::Episodic,
            Intent::Casual => Domain::Casual,
            Intent::Generic => Domain::Generic,
        }
    }
}

// ---------------------------------------------------------------------------
// ContextRouter
// ---------------------------------------------------------------------------

/// The Context Router. Holds pre-compiled centroid embeddings in memory.
///
/// The centroids are loaded once at startup and held in L3 cache after warmup.
/// With bge-small-en-v1.5 (384 dims, INT8), all four centroids fit in ~1.5KB.
pub struct ContextRouter {
    centroid_technical: Vec<f32>,
    centroid_episodic: Vec<f32>,
    centroid_casual: Vec<f32>,
    centroid_generic: Vec<f32>,
    dims: usize,
}

impl ContextRouter {
    /// Create the router with pre-computed centroid embeddings.
    /// All four centroids must have the same dimensionality.
    ///
    /// In production, these embeddings are computed offline by running
    /// representative prompt clusters through bge-small-en-v1.5-int8
    /// and storing the mean embedding per cluster.
    pub fn new(
        centroid_technical: Vec<f32>,
        centroid_episodic: Vec<f32>,
        centroid_casual: Vec<f32>,
        centroid_generic: Vec<f32>,
    ) -> Result<Self, RouterError> {
        let dims = centroid_technical.len();
        if dims == 0 {
            return Err(RouterError::EmptyEmbedding);
        }
        for (name, c) in [
            ("episodic", &centroid_episodic),
            ("casual", &centroid_casual),
            ("generic", &centroid_generic),
        ] {
            if c.len() != dims {
                return Err(RouterError::DimensionMismatch {
                    expected: dims,
                    actual: c.len(),
                });
            }
            let _ = name; // used in production logging
        }
        Ok(Self {
            centroid_technical,
            centroid_episodic,
            centroid_casual,
            centroid_generic,
            dims,
        })
    }

    /// Route an input embedding. Returns R/P scalars and intent classification.
    ///
    /// Timing target: < 15ms on 3.0GHz single core (no AVX-512).
    /// At 384 dims, cosine similarity is ~4 dot products of 384 f32s — well within budget.
    #[instrument(skip(self, embedding), fields(dims = embedding.len()))]
    pub fn route(&self, embedding: &[f32]) -> Result<RouterOutput, RouterError> {
        if embedding.is_empty() {
            return Err(RouterError::EmptyEmbedding);
        }
        if embedding.len() != self.dims {
            return Err(RouterError::DimensionMismatch {
                expected: self.dims,
                actual: embedding.len(),
            });
        }

        let tech_sim = cosine_similarity(embedding, &self.centroid_technical);
        let ep_sim   = cosine_similarity(embedding, &self.centroid_episodic);
        let cas_sim  = cosine_similarity(embedding, &self.centroid_casual);
        let gen_sim  = cosine_similarity(embedding, &self.centroid_generic);

        debug!(
            tech = tech_sim,
            episodic = ep_sim,
            casual = cas_sim,
            generic = gen_sim,
            "centroid similarities"
        );

        // Determine primary intent (highest cosine similarity)
        let scores = [
            (Intent::Technical, tech_sim),
            (Intent::Episodic,  ep_sim),
            (Intent::Casual,    cas_sim),
            (Intent::Generic,   gen_sim),
        ];

        let mut sorted = scores;
        sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let top_intent = sorted[0].0;
        let top_sim    = sorted[0].1;
        let second_sim = sorted[1].1;
        let margin     = top_sim - second_sim;

        // Ambiguity check: if margin < tau, emit AMBIGUOUS
        let is_ambiguous = margin < ROUTER_AMBIGUITY_MARGIN;
        if is_ambiguous {
            warn!(
                margin,
                top = ?top_intent,
                second = ?sorted[1].0,
                "router: ambiguous classification — emitting fallback R=0.5, P=0.0"
            );
        }

        let (r, p, intent) = if is_ambiguous {
            (0.5, 0.0, Intent::Ambiguous)
        } else {
            // R = 0.6 * episodic_sim + 0.4 * technical_sim
            let r = (0.6 * ep_sim + 0.4 * tech_sim).clamp(0.0, 1.0);
            // P = clamp(casual_sim - generic_sim, 0, 1)
            let p = (cas_sim - gen_sim).clamp(0.0, 1.0);
            (r, p, top_intent)
        };

        Ok(RouterOutput {
            intent,
            r,
            p,
            similarities: CentroidSimilarities {
                technical: tech_sim,
                episodic: ep_sim,
                casual: cas_sim,
                generic: gen_sim,
            },
            is_ambiguous,
        })
    }
}

// ---------------------------------------------------------------------------
// Cosine similarity
// ---------------------------------------------------------------------------

/// Compute cosine similarity between two equal-length f32 slices.
/// Returns a value in [-1, 1]. For normalized embeddings this is in [0, 1].
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len(), "cosine_similarity: dimension mismatch");
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
}

// ---------------------------------------------------------------------------
// SessionAlphaState — EMA alpha smoother (Fix A)
// ---------------------------------------------------------------------------

/// Per-session state that stabilizes LoRA alpha across turns via an
/// Exponential Moving Average (EMA).
///
/// Problem without this: if P fluctuates from 0.43 → 0.71 across two adjacent
/// turns, alpha jumps from 6.9 → 11.4 (at alpha_max=16). This shifts the model's
/// token-generation distribution discontinuously, breaking formatting constraints
/// (JSON, structured code) and causing behavioral jitter.
///
/// EMA formula:
///   alpha_effective = gamma * alpha_previous + (1 - gamma) * target_alpha
///
/// `gamma = 0.7` (default): strong smoothing — persona transitions over ~3 turns.
/// Lower gamma for faster adaptation; higher for stronger session consistency.
#[derive(Debug, Clone)]
pub struct SessionAlphaState {
    /// EMA smoothing factor ∈ (0, 1). Higher = slower adaptation.
    pub gamma: f32,
    /// Current EMA-smoothed alpha value. Updated on each call to `update`.
    pub current_alpha: f32,
}

impl SessionAlphaState {
    /// Default smoothing factor: 0.7 (balances stability vs. responsiveness).
    pub const DEFAULT_GAMMA: f32 = 0.7;

    pub fn new(gamma: f32) -> Self {
        assert!(
            gamma > 0.0 && gamma < 1.0,
            "gamma must be in (0, 1), got {}",
            gamma
        );
        Self { gamma, current_alpha: 0.0 }
    }

    /// Apply one EMA step and return the smoothed alpha to use this turn.
    ///
    /// Call this with the raw target alpha from `RouterOutput::raw_target_alpha`
    /// on every inference turn.
    pub fn update(&mut self, target_alpha: f32) -> f32 {
        self.current_alpha = self.gamma * self.current_alpha + (1.0 - self.gamma) * target_alpha;
        self.current_alpha
    }

    /// Reset to zero at session start (new conversation).
    pub fn reset(&mut self) {
        self.current_alpha = 0.0;
    }
}

impl Default for SessionAlphaState {
    fn default() -> Self {
        Self::new(Self::DEFAULT_GAMMA)
    }
}

// ---------------------------------------------------------------------------
// LOW_RECALL signal
// ---------------------------------------------------------------------------

/// Signal emitted by the orchestrator after retrieval when retrieved facts
/// are sparse or low-confidence. Used for centroid drift analysis.
#[derive(Debug, Clone)]
pub struct LowRecallEvent {
    /// Intent that was classified for this turn.
    pub intent: Intent,
    /// R value that was emitted.
    pub r: f32,
    /// SHA-256 hash of the query text (not the raw query — privacy).
    /// Used to cluster recurring low-recall queries without logging raw user text.
    pub query_hash: [u8; 32],
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Create a simple synthetic router with identity-like centroids for testing.
    fn make_router(dims: usize) -> ContextRouter {
        let mut tech = vec![0.0f32; dims];
        let mut ep   = vec![0.0f32; dims];
        let mut cas  = vec![0.0f32; dims];
        let mut gen  = vec![0.0f32; dims];
        // Assign each centroid to a different axis so they are maximally orthogonal
        tech[0] = 1.0;
        ep[1]   = 1.0;
        cas[2]  = 1.0;
        gen[3]  = 1.0;
        ContextRouter::new(tech, ep, cas, gen).unwrap()
    }

    #[test]
    fn routes_technical_query_correctly() {
        let router = make_router(8);
        // Embedding pointing at technical centroid axis
        let mut embedding = vec![0.0f32; 8];
        embedding[0] = 1.0;
        let output = router.route(&embedding).unwrap();
        assert_eq!(output.intent, Intent::Technical);
        assert!(!output.is_ambiguous);
    }

    #[test]
    fn routes_episodic_query_correctly() {
        let router = make_router(8);
        let mut embedding = vec![0.0f32; 8];
        embedding[1] = 1.0;
        let output = router.route(&embedding).unwrap();
        assert_eq!(output.intent, Intent::Episodic);
        assert!(output.r > 0.5, "episodic query should produce high R");
    }

    #[test]
    fn ambiguous_when_margin_below_tau() {
        let router = make_router(8);
        // Embedding exactly halfway between technical (axis 0) and episodic (axis 1)
        let mut embedding = vec![0.0f32; 8];
        embedding[0] = 1.0;
        embedding[1] = 1.0;
        let output = router.route(&embedding).unwrap();
        assert!(output.is_ambiguous, "equidistant embedding should trigger AMBIGUOUS");
        assert_eq!(output.r, 0.5);
        assert_eq!(output.p, 0.0);
    }

    #[test]
    fn personality_gated_below_threshold() {
        let router = make_router(8);
        // Generic query: P will be near 0
        let mut embedding = vec![0.0f32; 8];
        embedding[3] = 1.0;
        let output = router.route(&embedding).unwrap();
        let alpha = output.raw_target_alpha(16.0);
        // P = clamp(sim_casual - sim_generic, 0, 1)
        // For a pure-generic embedding: sim_casual ≈ 0, sim_generic ≈ 1 → P = 0
        assert_eq!(alpha, 0.0, "pure generic query must gate LoRA alpha to 0");
    }

    #[test]
    fn p_scalar_positive_for_casual_query() {
        let router = make_router(8);
        let mut embedding = vec![0.0f32; 8];
        embedding[2] = 1.0; // casual axis
        let output = router.route(&embedding).unwrap();
        assert!(output.p > 0.0, "casual query must produce positive P");
    }

    #[test]
    fn dimension_mismatch_returns_error() {
        let router = make_router(8);
        let short = vec![1.0f32; 4];
        assert!(matches!(
            router.route(&short),
            Err(RouterError::DimensionMismatch { .. })
        ));
    }

    #[test]
    fn r_scalar_in_unit_interval() {
        let router = make_router(8);
        for axis in 0..4 {
            let mut embedding = vec![0.0f32; 8];
            embedding[axis] = 1.0;
            let output = router.route(&embedding).unwrap();
            assert!(
                output.r >= 0.0 && output.r <= 1.0,
                "R must be in [0, 1], got {}",
                output.r
            );
        }
    }

    // --- EMA alpha smoothing tests (Fix A) ---

    #[test]
    fn ema_smooths_alpha_over_turns() {
        let mut state = SessionAlphaState::new(0.7);
        // Turn 1: high target (P≈1 → target = 16)
        let a1 = state.update(16.0);
        // Turn 2: low target (P≈0 → target = 0)
        let a2 = state.update(0.0);
        // Turn 3: low target again
        let a3 = state.update(0.0);

        // a1 = 0.7*0 + 0.3*16 = 4.8
        assert!((a1 - 4.8).abs() < 1e-4, "a1 = {}", a1);
        // a2 = 0.7*4.8 + 0.3*0 = 3.36
        assert!((a2 - 3.36).abs() < 1e-4, "a2 = {}", a2);
        // a3 = 0.7*3.36 + 0.3*0 = 2.352
        assert!((a3 - 2.352).abs() < 1e-4, "a3 = {}", a3);
        // Alpha decays gradually — no single-turn jump
        assert!(a1 < 16.0, "EMA must prevent instant jump to target");
    }

    #[test]
    fn ema_reset_zeroes_state() {
        let mut state = SessionAlphaState::default();
        state.update(16.0);
        state.reset();
        let after_reset = state.update(16.0);
        // After reset, starts from 0 again
        let expected = 0.0 * SessionAlphaState::DEFAULT_GAMMA + 16.0 * (1.0 - SessionAlphaState::DEFAULT_GAMMA);
        assert!((after_reset - expected).abs() < 1e-4);
    }

    #[test]
    fn ema_converges_to_target_when_stable() {
        let mut state = SessionAlphaState::new(0.7);
        let target = 10.0f32;
        // After many turns with the same target, EMA converges to target
        for _ in 0..100 {
            state.update(target);
        }
        assert!(
            (state.current_alpha - target).abs() < 0.01,
            "EMA must converge to stable target, got {}",
            state.current_alpha
        );
    }
}
