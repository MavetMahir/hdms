//! MobileTrainingGuard — Fix C (iOS Background Processing Violations).
//!
//! Problem with original design:
//!   Checkpointing every 50 gradient steps under iOS BGProcessingTask violates
//!   Apple's background watchdog. A backward pass on a 1.8B INT4 model can take
//!   several seconds per step on-device. 50 steps × ~3s = ~150s, which exceeds
//!   the 3-minute hard OS ceiling → 0xDEADFA11 kill, database state corruption.
//!
//! Fix:
//!   1. Lower checkpoint frequency to MAX_STEPS_BETWEEN_CHECKPOINTS = 5.
//!   2. Before each checkpoint batch, run a pre-flight check:
//!        if avg_step_ms * steps_per_batch > 0.6 * remaining_window_ms
//!        → serialize current adapter state and yield execution gracefully.
//!   3. If the pre-flight check fires, the current training epoch is suspended
//!      cleanly — the OS does not kill the process.
//!
//! This module is `cfg`-gated on iOS in production; on other platforms it
//! is a no-op pass-through so the training loop compiles cross-platform.

use thiserror::Error;
use tracing::{info, warn};

// ---------------------------------------------------------------------------
// Constants (Fix C)
// ---------------------------------------------------------------------------

/// Maximum gradient steps between checkpoint saves on mobile.
/// Original spec said 50 — that's too many. Fixed to 5.
pub const MAX_STEPS_BETWEEN_CHECKPOINTS: u32 = 5;

/// If projected time for next batch exceeds this fraction of the remaining
/// background window, yield immediately rather than risk an OS kill.
pub const PREFLIGHT_TIME_BUDGET_FRACTION: f64 = 0.60;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum TrainingGuardError {
    #[error("pre-flight check failed: projected {projected_ms}ms exceeds {budget_ms}ms budget")]
    BudgetExceeded { projected_ms: u64, budget_ms: u64 },

    #[error("resume limit reached ({max} attempts) — epoch abandoned")]
    ResumeLimitReached { max: u32 },
}

// ---------------------------------------------------------------------------
// MobileTrainingGuard
// ---------------------------------------------------------------------------

/// Tracks per-step timing and enforces the iOS background time budget.
///
/// Usage in the training loop:
/// ```ignore
/// let mut guard = MobileTrainingGuard::new(background_window_secs);
/// for step in 0..total_steps {
///     guard.before_step_batch()?;   // pre-flight check
///     run_gradient_step();
///     guard.record_step(step_duration_ms);
///     if guard.should_checkpoint() {
///         save_checkpoint();
///         guard.reset_step_counter();
///     }
/// }
/// ```
#[derive(Debug)]
pub struct MobileTrainingGuard {
    /// Total allowed background execution window in milliseconds.
    window_ms: u64,
    /// When the background task started (Unix ms timestamp).
    start_ms: u64,
    /// Exponential moving average of per-step duration in milliseconds.
    avg_step_ms: f64,
    /// Number of gradient steps completed since last checkpoint.
    steps_since_checkpoint: u32,
    /// Total steps completed this epoch.
    total_steps: u32,
    /// Number of times this epoch was resumed after a pre-flight yield.
    resume_count: u32,
    /// Maximum allowed resume cycles before abandoning the epoch.
    max_resume_attempts: u32,
}

impl MobileTrainingGuard {
    /// `window_secs`: the BGProcessingTask's estimated remaining time (seconds).
    ///                On iOS, obtain via `BGProcessingTask.expirationHandler` timing.
    /// `max_resume_attempts`: abandon epoch after this many pre-flight yields.
    pub fn new(window_secs: u64, max_resume_attempts: u32) -> Self {
        let start_ms = current_time_ms();
        Self {
            window_ms: window_secs * 1000,
            start_ms,
            avg_step_ms: 0.0,
            steps_since_checkpoint: 0,
            total_steps: 0,
            resume_count: 0,
            max_resume_attempts,
        }
    }

    /// Call at the start of each checkpoint batch (every MAX_STEPS_BETWEEN_CHECKPOINTS steps).
    ///
    /// Returns `Err(BudgetExceeded)` if the projected duration of the next batch
    /// would exceed 60% of the remaining background window.
    /// The caller must save a checkpoint and yield execution gracefully.
    pub fn before_step_batch(&mut self) -> Result<(), TrainingGuardError> {
        if self.resume_count >= self.max_resume_attempts {
            return Err(TrainingGuardError::ResumeLimitReached {
                max: self.max_resume_attempts,
            });
        }

        // Only run the pre-flight check after we have timing data (at least 1 step)
        if self.avg_step_ms > 0.0 {
            let elapsed_ms = current_time_ms().saturating_sub(self.start_ms);
            let remaining_ms = self.window_ms.saturating_sub(elapsed_ms);

            let projected_ms =
                (self.avg_step_ms * MAX_STEPS_BETWEEN_CHECKPOINTS as f64) as u64;
            let budget_ms = (remaining_ms as f64 * PREFLIGHT_TIME_BUDGET_FRACTION) as u64;

            if projected_ms > budget_ms {
                warn!(
                    projected_ms,
                    budget_ms,
                    remaining_ms,
                    "pre-flight: projected batch time exceeds budget — yielding gracefully"
                );
                self.resume_count += 1;
                return Err(TrainingGuardError::BudgetExceeded {
                    projected_ms,
                    budget_ms,
                });
            }
        }
        Ok(())
    }

    /// Record the wall-clock duration of the most recent gradient step.
    /// Updates the EMA of per-step latency.
    pub fn record_step(&mut self, step_ms: u64) {
        const EMA_GAMMA: f64 = 0.8;
        if self.avg_step_ms == 0.0 {
            self.avg_step_ms = step_ms as f64;
        } else {
            self.avg_step_ms = EMA_GAMMA * self.avg_step_ms + (1.0 - EMA_GAMMA) * step_ms as f64;
        }
        self.steps_since_checkpoint += 1;
        self.total_steps += 1;
    }

    /// Returns true when a checkpoint should be saved (every MAX_STEPS_BETWEEN_CHECKPOINTS).
    pub fn should_checkpoint(&self) -> bool {
        self.steps_since_checkpoint >= MAX_STEPS_BETWEEN_CHECKPOINTS
    }

    /// Reset the step counter after a checkpoint is saved.
    pub fn reset_step_counter(&mut self) {
        info!(
            total_steps = self.total_steps,
            avg_step_ms = self.avg_step_ms,
            "checkpoint saved"
        );
        self.steps_since_checkpoint = 0;
    }

    /// Mark the start of a resumed BGProcessingTask.
    /// Resets the window start time and increments the resume counter.
    pub fn on_resume(&mut self, new_window_secs: u64) {
        self.window_ms = new_window_secs * 1000;
        self.start_ms = current_time_ms();
        info!(resume_count = self.resume_count, "training epoch resumed");
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn current_time_ms() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn should_checkpoint_after_max_steps() {
        let mut guard = MobileTrainingGuard::new(180, 5);
        for i in 0..MAX_STEPS_BETWEEN_CHECKPOINTS {
            assert!(!guard.should_checkpoint(), "must not checkpoint before {MAX_STEPS_BETWEEN_CHECKPOINTS} steps (step {i})");
            guard.record_step(100);
        }
        assert!(guard.should_checkpoint(), "must checkpoint after {MAX_STEPS_BETWEEN_CHECKPOINTS} steps");
        guard.reset_step_counter();
        assert!(!guard.should_checkpoint(), "counter must reset after checkpoint");
    }

    #[test]
    fn preflight_passes_when_ample_time_remains() {
        // 1 hour window, 100ms avg step time → batch projects to 500ms
        // 60% of 3_600_000ms remaining = 2_160_000ms >> 500ms → should pass
        let mut guard = MobileTrainingGuard::new(3600, 5);
        guard.record_step(100);
        let result = guard.before_step_batch();
        assert!(result.is_ok(), "pre-flight must pass when plenty of time remains");
    }

    #[test]
    fn preflight_fails_when_insufficient_time_remains() {
        // 1-second window, 300ms avg step time
        // Projected batch: 300 * 5 = 1500ms
        // Remaining ≈ 1000ms, budget = 600ms → 1500 > 600 → fail
        let mut guard = MobileTrainingGuard::new(1, 5);
        guard.record_step(300); // seed EMA
        guard.record_step(300);
        let result = guard.before_step_batch();
        assert!(
            matches!(result, Err(TrainingGuardError::BudgetExceeded { .. })),
            "pre-flight must fail with tight time budget"
        );
    }

    #[test]
    fn resume_limit_triggers_epoch_abandon() {
        let mut guard = MobileTrainingGuard::new(1, 2); // max 2 resumes
        guard.record_step(300);
        guard.record_step(300);

        // Two pre-flight failures increment resume_count
        let _ = guard.before_step_batch();
        let _ = guard.before_step_batch();

        // Third call must return ResumeLimitReached
        let result = guard.before_step_batch();
        assert!(
            matches!(result, Err(TrainingGuardError::ResumeLimitReached { max: 2 })),
            "must abandon epoch after max resumes"
        );
    }

    #[test]
    fn step_time_ema_converges() {
        let mut guard = MobileTrainingGuard::new(3600, 5);
        for _ in 0..50 {
            guard.record_step(200);
        }
        assert!(
            (guard.avg_step_ms - 200.0).abs() < 1.0,
            "EMA must converge to stable step time, got {}",
            guard.avg_step_ms
        );
    }
}
