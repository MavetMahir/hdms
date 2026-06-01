//! DecayScheduler — background Tokio task that periodically applies exponential
//! confidence decay to all stored facts.
//!
//! Without this scheduler, `confidence_score` never decreases and the system
//! accumulates stale facts indefinitely. Memory decay is core to HDMS's value.
//!
//! Decay model:
//!   new_confidence = max(confidence * exp(-decay_rate * elapsed_seconds), domain_floor)
//!
//! Prune pipeline:
//!   - Soft delete: when confidence falls below CONFIDENCE_PRUNE_THRESHOLD, set
//!     `superseded_by = PRUNED_SENTINEL` and record `valid_until = now`.
//!   - Hard delete: 7 days after soft delete, physically remove the row.

use chrono::Utc;
use hdms_core::schema::{
    AtomicFactRow, SOFT_DELETE_EXPIRY_SECS,
};
use hdms_core::config::DecayConfigMap;
use thiserror::Error;
use tracing::{debug, info, instrument, warn};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Sentinel UUID for soft-deleted rows
// ---------------------------------------------------------------------------

/// A fixed sentinel UUID that marks a fact as "pruned by decay scheduler".
/// Distinct from a real `superseded_by` link (which points to a live successor).
pub const PRUNED_SENTINEL: Uuid = Uuid::from_u128(0xDEAD_BEEF_DEAD_BEEF_DEAD_BEEF_DEAD_BEEF);

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum DecayError {
    #[error("decay run aborted: {0}")]
    Aborted(String),
}

// ---------------------------------------------------------------------------
// DecayResult
// ---------------------------------------------------------------------------

/// Statistics from a single decay scheduler run.
#[derive(Debug, Default)]
pub struct DecayResult {
    pub facts_processed: u32,
    pub facts_decayed: u32,
    pub facts_soft_deleted: u32,
    pub facts_hard_deleted: u32,
    pub run_timestamp: i64,
}

// ---------------------------------------------------------------------------
// DecayScheduler
// ---------------------------------------------------------------------------

pub struct DecayScheduler {
    decay_config: DecayConfigMap,
}

impl DecayScheduler {
    pub fn new() -> Self {
        Self {
            decay_config: DecayConfigMap::new(),
        }
    }

    /// Run a single decay pass over a mutable slice of facts.
    ///
    /// In production, this operates on the LanceDB-backed row set.
    /// Here it accepts `&mut Vec<AtomicFactRow>` for testability — the LanceDB
    /// integration layer calls this with the deserialized rows.
    ///
    /// After the pass:
    /// - Decayed facts have updated `confidence_score`.
    /// - Soft-deleted facts have `superseded_by = PRUNED_SENTINEL` and a `valid_until`.
    /// - Hard-deleted candidates (soft-deleted > 7 days ago) are drained from the vec.
    #[instrument(skip(self, facts), fields(num_facts = facts.len()))]
    pub fn run_decay_pass(&self, facts: &mut Vec<AtomicFactRow>) -> Result<DecayResult, DecayError> {
        let now = Utc::now().timestamp();
        let mut result = DecayResult {
            run_timestamp: now,
            ..Default::default()
        };

        for fact in facts.iter_mut() {
            result.facts_processed += 1;

            // Skip facts that are already superseded by a live conflict (not our job)
            if let Some(sup) = fact.superseded_by {
                if sup != PRUNED_SENTINEL {
                    continue;
                }
                // Already soft-deleted by a previous decay pass — check for hard delete
                let deleted_at = fact.valid_until.unwrap_or(now);
                if now - deleted_at > SOFT_DELETE_EXPIRY_SECS {
                    // Will be removed in the drain pass below
                    continue;
                }
                // Not yet ready for hard delete
                continue;
            }

            // Apply exponential decay: new_conf = conf * exp(-λ * elapsed)
            let elapsed_secs = (now - fact.last_reinforced_at) as f64;
            let decay_factor = (-fact.decay_rate as f64 * elapsed_secs).exp() as f32;
            let domain_config = self.decay_config.get(&fact.domain);
            let floor = domain_config.confidence_floor;

            let new_confidence = (fact.confidence_score * decay_factor).max(floor);

            if new_confidence < fact.confidence_score {
                debug!(
                    id = %fact.id,
                    old = fact.confidence_score,
                    new = new_confidence,
                    elapsed_days = elapsed_secs / 86_400.0,
                    "applying decay"
                );
                fact.confidence_score = new_confidence;
                result.facts_decayed += 1;
            }

            // Soft-delete if confidence dropped below prune threshold (and floor allows it)
            if fact.should_prune(floor) {
                warn!(
                    id = %fact.id,
                    confidence = fact.confidence_score,
                    domain = ?fact.domain,
                    "soft-deleting fact below prune threshold"
                );
                fact.superseded_by = Some(PRUNED_SENTINEL);
                fact.valid_until = Some(now);
                result.facts_soft_deleted += 1;
            }
        }

        // Hard delete: remove rows that were soft-deleted > SOFT_DELETE_EXPIRY_SECS ago
        let before_len = facts.len();
        facts.retain(|fact| {
            if fact.superseded_by == Some(PRUNED_SENTINEL) {
                let deleted_at = fact.valid_until.unwrap_or(now);
                // Keep if still within the 7-day window
                now - deleted_at <= SOFT_DELETE_EXPIRY_SECS
            } else {
                true
            }
        });
        result.facts_hard_deleted = (before_len - facts.len()) as u32;

        if result.facts_hard_deleted > 0 {
            info!(
                hard_deleted = result.facts_hard_deleted,
                "hard-deleted expired soft-deleted facts"
            );
        }

        Ok(result)
    }

    /// Spawn the decay scheduler as a background Tokio task.
    /// Runs every 24 hours while the runtime is alive.
    ///
    /// `facts_store` is an `Arc<Mutex<Vec<AtomicFactRow>>>` representing the
    /// in-memory view of the fact store. In production this is backed by LanceDB.
    pub fn spawn(
        self,
        facts_store: std::sync::Arc<tokio::sync::Mutex<Vec<AtomicFactRow>>>,
        cancel: tokio_util::sync::CancellationToken,
    ) -> tokio::task::JoinHandle<()> {
        tokio::spawn(async move {
            let interval_secs = 86_400u64; // 24 hours
            loop {
                tokio::select! {
                    _ = tokio::time::sleep(tokio::time::Duration::from_secs(interval_secs)) => {
                        let mut facts = facts_store.lock().await;
                        match self.run_decay_pass(&mut facts) {
                            Ok(result) => {
                                info!(
                                    processed = result.facts_processed,
                                    decayed   = result.facts_decayed,
                                    soft_del  = result.facts_soft_deleted,
                                    hard_del  = result.facts_hard_deleted,
                                    "decay pass complete"
                                );
                            }
                            Err(e) => {
                                warn!("decay pass failed: {}", e);
                            }
                        }
                    }
                    _ = cancel.cancelled() => {
                        info!("decay scheduler: cancellation received, stopping");
                        break;
                    }
                }
            }
        })
    }
}

impl Default for DecayScheduler {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use hdms_core::schema::{DomainDecayConfig, Domain, SourceType, CONFIDENCE_PRUNE_THRESHOLD};
    use uuid::Uuid;

    fn decay_cfg(domain: Domain) -> DomainDecayConfig {
        DomainDecayConfig::defaults()
            .into_iter()
            .find(|c| c.domain == domain)
            .unwrap()
    }

    fn make_fact(domain: Domain, confidence: f32, last_reinforced_at: i64) -> AtomicFactRow {
        let cfg = decay_cfg(domain);
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "test fact".into(),
            domain,
            &cfg,
        );
        row.confidence_score = confidence;
        row.last_reinforced_at = last_reinforced_at;
        row.created_at = last_reinforced_at;
        row.decay_rate = cfg.decay_rate_constant();
        row
    }

    /// Simulate N days ago timestamp.
    fn days_ago(n: f64) -> i64 {
        Utc::now().timestamp() - (n * 86_400.0) as i64
    }

    #[test]
    fn technical_fact_decays_slowly() {
        let scheduler = DecayScheduler::new();
        // Technical half-life = 90 days. After 45 days: confidence ≈ 0.71
        let fact = make_fact(Domain::Technical, 1.0, days_ago(45.0));
        let mut facts = vec![fact];
        let result = scheduler.run_decay_pass(&mut facts).unwrap();

        assert_eq!(result.facts_decayed, 1);
        let confidence = facts[0].confidence_score;
        // After 45 days (half of 90-day half-life), confidence should be ~0.71
        assert!(
            confidence > 0.65 && confidence < 0.80,
            "technical fact at 45 days should be ~0.71, got {}",
            confidence
        );
    }

    #[test]
    fn episodic_fact_decays_quickly() {
        let scheduler = DecayScheduler::new();
        // Episodic half-life = 7 days. After 7 days: confidence ≈ 0.5
        let fact = make_fact(Domain::Episodic, 1.0, days_ago(7.0));
        let mut facts = vec![fact];
        scheduler.run_decay_pass(&mut facts).unwrap();

        let confidence = facts[0].confidence_score;
        assert!(
            confidence > 0.4 && confidence < 0.6,
            "episodic fact at 7 days should be ~0.5, got {}",
            confidence
        );
    }

    #[test]
    fn technical_fact_stays_above_floor_even_after_long_time() {
        let scheduler = DecayScheduler::new();
        // Technical floor = 0.10. After 2 years: should clamp to floor.
        let fact = make_fact(Domain::Technical, 1.0, days_ago(730.0));
        let mut facts = vec![fact];
        scheduler.run_decay_pass(&mut facts).unwrap();

        let confidence = facts[0].confidence_score;
        let floor = decay_cfg(Domain::Technical).confidence_floor;
        assert!(
            confidence >= floor,
            "technical fact confidence must not drop below floor {floor}, got {confidence}"
        );
        // Must not be pruned (floor > CONFIDENCE_PRUNE_THRESHOLD for Technical)
        assert!(facts[0].superseded_by.is_none());
    }

    #[test]
    fn episodic_fact_pruned_when_below_threshold() {
        let scheduler = DecayScheduler::new();
        // Episodic floor = 0.00, so it can fall below CONFIDENCE_PRUNE_THRESHOLD
        let fact = make_fact(Domain::Episodic, CONFIDENCE_PRUNE_THRESHOLD * 0.5, days_ago(0.0));
        let mut facts = vec![fact];
        // Confidence already below threshold at creation — prune immediately
        let result = scheduler.run_decay_pass(&mut facts).unwrap();

        assert_eq!(result.facts_soft_deleted, 1);
        assert_eq!(facts[0].superseded_by, Some(PRUNED_SENTINEL));
        assert!(facts[0].valid_until.is_some());
    }

    #[test]
    fn hard_delete_fires_after_expiry_window() {
        let scheduler = DecayScheduler::new();
        // A fact that was soft-deleted 8 days ago (> 7-day expiry)
        let mut fact = make_fact(Domain::Episodic, 0.01, days_ago(8.0));
        fact.superseded_by = Some(PRUNED_SENTINEL);
        // Set valid_until to 8 days ago
        fact.valid_until = Some(days_ago(8.0));

        let mut facts = vec![fact];
        let result = scheduler.run_decay_pass(&mut facts).unwrap();

        assert_eq!(result.facts_hard_deleted, 1, "fact should be hard-deleted");
        assert!(facts.is_empty(), "fact should be removed from vec");
    }

    #[test]
    fn fact_reinforced_recently_is_not_decayed() {
        let scheduler = DecayScheduler::new();
        // Reinforced 1 minute ago — negligible decay
        let fact = make_fact(Domain::Episodic, 0.9, Utc::now().timestamp() - 60);
        let original_confidence = fact.confidence_score;
        let mut facts = vec![fact];
        scheduler.run_decay_pass(&mut facts).unwrap();

        let confidence = facts[0].confidence_score;
        assert!(
            (confidence - original_confidence).abs() < 0.001,
            "recently-reinforced fact should not meaningfully decay, got {}",
            confidence
        );
    }

    #[test]
    fn already_conflict_superseded_facts_are_skipped() {
        let scheduler = DecayScheduler::new();
        // A fact superseded by a real conflict (not PRUNED_SENTINEL)
        let mut fact = make_fact(Domain::Technical, 0.5, days_ago(100.0));
        let conflict_id = Uuid::new_v4();
        fact.superseded_by = Some(conflict_id);

        let mut facts = vec![fact];
        let result = scheduler.run_decay_pass(&mut facts).unwrap();

        // Scheduler must not touch conflict-superseded facts
        assert_eq!(result.facts_decayed, 0, "conflict-superseded facts should be skipped");
        assert_eq!(facts[0].superseded_by, Some(conflict_id));
    }
}
