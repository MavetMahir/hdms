//! ConflictResolver — the ANN threshold pipeline for memory ingestion.
//!
//! This is the highest-risk write path in HDMS. All ingested propositions pass
//! through here before touching LanceDB.
//!
//! Threshold pipeline (from spec, with fixes from architecture review):
//!   cosine ≥ 0.92  → REINFORCE: increment frequency_count, reset confidence to 1.0
//!   0.70 ≤ cos < 0.92 → CONFLICT: apply soft conflict penalty, flag for temporal analysis
//!   cos < 0.70     → INSERT: unique information, write new AtomicFactRow
//!
//! Adversarial test suite is defined inline in the tests module.

use hdms_core::schema::{
    AtomicFactRow, ANN_REINFORCE_THRESHOLD, ANN_CONFLICT_THRESHOLD,
};
use thiserror::Error;
use tracing::{debug, instrument, warn};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum ConflictError {
    #[error("dimension mismatch: candidate has {candidate} dims, row has {existing} dims")]
    DimensionMismatch { candidate: usize, existing: usize },

    #[error("empty candidate vector")]
    EmptyVector,
}

// ---------------------------------------------------------------------------
// Resolution outcome
// ---------------------------------------------------------------------------

/// The decision made by the conflict resolver for a single candidate proposition.
#[derive(Debug, Clone, PartialEq)]
pub enum Resolution {
    /// A sufficiently similar fact already exists. It was reinforced in-place.
    /// The existing row's `frequency_count`, `last_reinforced_at`, and `confidence_score`
    /// were updated. No new row should be inserted.
    Reinforce {
        existing_id: Uuid,
        cosine_similarity: f32,
    },

    /// A potentially conflicting fact was found (cosine in [0.70, 0.92)).
    /// The existing fact's confidence was penalized.
    /// The candidate should be inserted as a new row with `superseded_by = None`.
    /// The conflict handler should set `valid_until` on the old row if temporal
    /// context confirms the new fact supersedes the old one.
    Conflict {
        existing_id: Uuid,
        cosine_similarity: f32,
    },

    /// No similar fact found. The candidate should be inserted as a new row.
    Insert,
}

// ---------------------------------------------------------------------------
// ConflictResolver
// ---------------------------------------------------------------------------

/// Stateless resolver that operates on in-memory rows.
///
/// In production, the `candidates` list is the result of an ANN query from LanceDB
/// (top-K approximate nearest neighbors of the incoming proposition's embedding).
/// The resolver is called with the pre-fetched candidates — it does not interact
/// with LanceDB directly.
pub struct ConflictResolver;

impl ConflictResolver {
    pub fn new() -> Self {
        Self
    }

    /// Resolve a candidate embedding against a set of existing rows.
    ///
    /// `candidates`: rows returned by the LanceDB ANN query, pre-sorted
    ///               by descending cosine similarity (most similar first).
    ///
    /// Returns the resolution decision and mutates the matching row in-place
    /// (for Reinforce and Conflict outcomes).
    #[instrument(skip(self, candidate_embedding, candidates), fields(num_candidates = candidates.len()))]
    pub fn resolve(
        &self,
        candidate_embedding: &[f32],
        candidates: &mut Vec<AtomicFactRow>,
    ) -> Result<Resolution, ConflictError> {
        if candidate_embedding.is_empty() {
            return Err(ConflictError::EmptyVector);
        }

        if candidates.is_empty() {
            debug!("no candidates — INSERT path");
            return Ok(Resolution::Insert);
        }

        // Find the highest-similarity candidate
        let mut best_sim = f32::NEG_INFINITY;
        let mut best_idx = 0;

        for (i, row) in candidates.iter().enumerate() {
            if row.vector.len() != candidate_embedding.len() {
                return Err(ConflictError::DimensionMismatch {
                    candidate: candidate_embedding.len(),
                    existing: row.vector.len(),
                });
            }
            let sim = cosine_similarity(candidate_embedding, &row.vector);
            if sim > best_sim {
                best_sim = sim;
                best_idx = i;
            }
        }

        debug!(best_sim, best_idx, "best ANN candidate found");

        if best_sim >= ANN_REINFORCE_THRESHOLD {
            // REINFORCE path
            let row = &mut candidates[best_idx];
            row.reinforce(0.5); // decay_factor=0.5: partial confidence recovery
            debug!(
                row_id = %row.id,
                frequency_count = row.frequency_count,
                confidence = row.confidence_score,
                "REINFORCE: existing fact strengthened"
            );
            Ok(Resolution::Reinforce {
                existing_id: row.id,
                cosine_similarity: best_sim,
            })
        } else if best_sim >= ANN_CONFLICT_THRESHOLD {
            // CONFLICT path
            let row = &mut candidates[best_idx];
            let existing_id = row.id;
            row.apply_soft_conflict();
            warn!(
                row_id = %existing_id,
                cosine_sim = best_sim,
                new_confidence = row.confidence_score,
                "CONFLICT: soft confidence penalty applied — candidate will be inserted as new row"
            );
            Ok(Resolution::Conflict {
                existing_id,
                cosine_similarity: best_sim,
            })
        } else {
            // INSERT path
            debug!(best_sim, "INSERT: no similar fact found");
            Ok(Resolution::Insert)
        }
    }
}

impl Default for ConflictResolver {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Cosine similarity (local copy — avoids cross-crate dependency for DB layer)
// ---------------------------------------------------------------------------

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
    let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }
    (dot / (norm_a * norm_b)).clamp(-1.0, 1.0)
}

// ---------------------------------------------------------------------------
// Adversarial test suite
// ---------------------------------------------------------------------------
//
// These tests must pass before ANY ingestion code is merged.
// They cover the boundary conditions most likely to produce misclassification.

#[cfg(test)]
mod tests {
    use super::*;
    use hdms_core::schema::{DomainDecayConfig, Domain, SourceType};
    use uuid::Uuid;

    fn make_row(vector: Vec<f32>, domain: Domain) -> AtomicFactRow {
        let decay_cfg = DomainDecayConfig::defaults()
            .into_iter()
            .find(|c| c.domain == domain)
            .unwrap();
        AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vector,
            "test fact".into(),
            domain,
            &decay_cfg,
        )
    }

    /// Normalize a vector in-place.
    fn normalize(v: &mut Vec<f32>) {
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in v.iter_mut() {
                *x /= norm;
            }
        }
    }

    /// Create a vector with cosine similarity `target_sim` relative to a unit base vector.
    /// The base vector points along axis 0. The result adds a perpendicular component.
    fn vector_with_sim(dims: usize, target_sim: f32) -> Vec<f32> {
        assert!(dims >= 2);
        // v = target_sim * base + sqrt(1 - target_sim^2) * orthogonal
        let perp = (1.0 - target_sim * target_sim).max(0.0).sqrt();
        let mut v = vec![0.0f32; dims];
        v[0] = target_sim;
        v[1] = perp;
        v // Already unit norm by construction
    }

    const DIMS: usize = 16;
    const BASE: fn() -> Vec<f32> = || {
        let mut v = vec![0.0f32; DIMS];
        v[0] = 1.0;
        v
    };

    // --- Test 1: Exact paraphrase insert (cosine ≥ 0.92) → REINFORCE ---
    #[test]
    fn exact_paraphrase_triggers_reinforce() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);
        let initial_frequency = existing.frequency_count;

        let mut candidates = vec![existing];
        // Candidate with cosine similarity = 0.97 (above reinforce threshold)
        let candidate = vector_with_sim(DIMS, 0.97);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();

        assert!(
            matches!(resolution, Resolution::Reinforce { cosine_similarity, .. }
                if cosine_similarity >= ANN_REINFORCE_THRESHOLD),
            "exact paraphrase must trigger REINFORCE, got {:?}", resolution
        );
        assert_eq!(
            candidates[0].frequency_count,
            initial_frequency + 1,
            "frequency_count must be incremented on reinforce"
        );
    }

    // --- Test 2: Soft conflict (0.70 ≤ cosine < 0.92) → CONFLICT ---
    #[test]
    fn soft_conflict_insert_triggers_conflict_path() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);
        let initial_confidence = existing.confidence_score;

        let mut candidates = vec![existing];
        // Cosine similarity = 0.80 (in conflict zone)
        let candidate = vector_with_sim(DIMS, 0.80);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();

        assert!(
            matches!(resolution, Resolution::Conflict { cosine_similarity, .. }
                if cosine_similarity >= ANN_CONFLICT_THRESHOLD
                    && cosine_similarity < ANN_REINFORCE_THRESHOLD),
            "soft conflict must trigger CONFLICT, got {:?}", resolution
        );
        // Confidence must have been penalized
        assert!(
            candidates[0].confidence_score < initial_confidence,
            "confidence must decrease after soft conflict"
        );
    }

    // --- Test 3: Unrelated insert (cosine < 0.70) → INSERT ---
    #[test]
    fn unrelated_fact_triggers_insert() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);

        let mut candidates = vec![existing];
        // Cosine similarity = 0.40 (clearly unrelated)
        let candidate = vector_with_sim(DIMS, 0.40);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();

        assert_eq!(resolution, Resolution::Insert, "unrelated fact must INSERT");
    }

    // --- Test 4: Empty candidates → INSERT ---
    #[test]
    fn empty_candidates_always_inserts() {
        let resolver = ConflictResolver::new();
        let mut candidates: Vec<AtomicFactRow> = vec![];
        let candidate = vector_with_sim(DIMS, 0.99);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();
        assert_eq!(resolution, Resolution::Insert);
    }

    // --- Test 5: Boundary at exactly 0.92 → REINFORCE ---
    #[test]
    fn boundary_at_reinforce_threshold_triggers_reinforce() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);

        let mut candidates = vec![existing];
        let candidate = vector_with_sim(DIMS, ANN_REINFORCE_THRESHOLD);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();
        assert!(
            matches!(resolution, Resolution::Reinforce { .. }),
            "cosine exactly at reinforce threshold must REINFORCE"
        );
    }

    // --- Test 6: Boundary just below 0.92 → CONFLICT ---
    #[test]
    fn boundary_just_below_reinforce_triggers_conflict() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);

        let mut candidates = vec![existing];
        // Just below 0.92
        let candidate = vector_with_sim(DIMS, ANN_REINFORCE_THRESHOLD - 0.01);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();
        assert!(
            matches!(resolution, Resolution::Conflict { .. }),
            "cosine just below reinforce threshold must CONFLICT, got {:?}", resolution
        );
    }

    // --- Test 7: Boundary at exactly 0.70 → CONFLICT ---
    #[test]
    fn boundary_at_conflict_threshold_triggers_conflict() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);

        let mut candidates = vec![existing];
        let candidate = vector_with_sim(DIMS, ANN_CONFLICT_THRESHOLD);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();
        assert!(
            matches!(resolution, Resolution::Conflict { .. }),
            "cosine exactly at conflict threshold must CONFLICT, got {:?}", resolution
        );
    }

    // --- Test 8: Boundary just below 0.70 → INSERT ---
    #[test]
    fn boundary_just_below_conflict_triggers_insert() {
        let resolver = ConflictResolver::new();
        let base = BASE();
        let existing = make_row(base.clone(), Domain::Technical);

        let mut candidates = vec![existing];
        let candidate = vector_with_sim(DIMS, ANN_CONFLICT_THRESHOLD - 0.01);

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();
        assert_eq!(
            resolution,
            Resolution::Insert,
            "cosine just below conflict threshold must INSERT"
        );
    }

    // --- Test 9: Dimension mismatch returns error ---
    #[test]
    fn dimension_mismatch_returns_error() {
        let resolver = ConflictResolver::new();
        let existing = make_row(vec![1.0f32; DIMS], Domain::Technical);
        let mut candidates = vec![existing];
        let short_candidate = vec![1.0f32; DIMS / 2];

        let result = resolver.resolve(&short_candidate, &mut candidates);
        assert!(
            matches!(result, Err(ConflictError::DimensionMismatch { .. })),
            "dimension mismatch must return error"
        );
    }

    // --- Test 10: Multiple candidates — selects highest similarity ---
    #[test]
    fn selects_highest_similarity_candidate() {
        let resolver = ConflictResolver::new();

        // Two existing rows: low similarity and high similarity
        let low_row  = make_row(vector_with_sim(DIMS, 0.3), Domain::Technical);
        let high_row = make_row(vector_with_sim(DIMS, 0.95), Domain::Technical);
        let high_id = high_row.id;

        let mut candidates = vec![low_row, high_row];
        let candidate = BASE();

        let resolution = resolver.resolve(&candidate, &mut candidates).unwrap();

        // Must pick the high_row (0.95 sim → REINFORCE)
        match resolution {
            Resolution::Reinforce { existing_id, .. } => {
                assert_eq!(existing_id, high_id, "must select highest-similarity candidate");
            }
            other => panic!("expected Reinforce, got {:?}", other),
        }
    }
}
