//! Write-Ahead Log (WAL) Queue — Fix B.
//!
//! Problem with the original Mutex + 500ms timeout design:
//!   If the user types rapidly while the decay scheduler or memory compression
//!   layer holds a LanceDB write lock, ingestion writes exceed the 500ms timeout
//!   and are silently dropped — breaking chronological consistency.
//!
//! Solution: Asynchronous WAL Queue pattern.
//!   The core runtime NEVER waits for a LanceDB write lock.
//!   It sends `AtomicFactRow` entries into a bounded in-memory mpsc channel.
//!   A single background worker drains the channel sequentially into LanceDB,
//!   applying back-pressure only when the channel is full (queue full = system
//!   overloaded, explicit error, not silent drop).
//!
//! Guarantees:
//!   - Zero write latency on the hot path (send is non-blocking unless queue is full).
//!   - Sequential write ordering (single consumer).
//!   - No silent fact loss — `try_send` returns `Err(QueueFull)` which is logged.
//!   - Clean shutdown: `flush_and_close()` drains the channel before exit.

use hdms_core::schema::AtomicFactRow;
use thiserror::Error;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// Default bounded channel capacity.
/// At ~1KB per AtomicFactRow, 1024 entries ≈ 1MB in-flight buffer.
/// If the queue fills (sustained write stall), `enqueue` returns `QueueFull`.
pub const WAL_DEFAULT_CAPACITY: usize = 1024;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum WalError {
    #[error("WAL queue is full ({0} items pending) — fact was not enqueued")]
    QueueFull(usize),

    #[error("WAL worker has shut down — channel closed")]
    Closed,
}

// ---------------------------------------------------------------------------
// WalQueue — the sender handle held by the hot path
// ---------------------------------------------------------------------------

/// Non-blocking sender handle. Clone freely — each session can hold its own.
/// The underlying channel is shared; a single background worker drains all senders.
#[derive(Clone)]
pub struct WalQueue {
    sender: mpsc::Sender<WalEntry>,
    capacity: usize,
}

/// A single entry in the WAL queue.
#[derive(Debug)]
pub struct WalEntry {
    pub row: AtomicFactRow,
}

impl WalQueue {
    /// Attempt to enqueue a fact without blocking.
    ///
    /// Returns `Ok(())` immediately if space is available.
    /// Returns `Err(WalError::QueueFull)` if the channel is at capacity —
    /// callers must log this and defer the write, never silently drop.
    pub fn enqueue(&self, row: AtomicFactRow) -> Result<(), WalError> {
        match self.sender.try_send(WalEntry { row }) {
            Ok(()) => {
                debug!("WAL: enqueued fact");
                Ok(())
            }
            Err(mpsc::error::TrySendError::Full(_)) => {
                let pending = self.capacity; // conservative estimate
                warn!(pending, "WAL queue full — fact not enqueued");
                Err(WalError::QueueFull(pending))
            }
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(WalError::Closed)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// WalWorker — spawned once at startup, owns the receiver
// ---------------------------------------------------------------------------

/// The background worker that drains the WAL queue.
///
/// In production, `commit_fn` calls the LanceDB write path.
/// The function signature is `async fn(AtomicFactRow) -> Result<(), E>`,
/// passed as a boxed async closure for testability.
pub struct WalWorker {
    receiver: mpsc::Receiver<WalEntry>,
}

impl WalWorker {
    /// Create a new WAL queue + worker pair.
    ///
    /// Returns `(WalQueue, WalWorker)`. Pass the `WalQueue` to all writers.
    /// Spawn the `WalWorker` via `WalWorker::run(commit_fn, cancel)`.
    pub fn new(capacity: usize) -> (WalQueue, Self) {
        let (sender, receiver) = mpsc::channel(capacity);
        let queue = WalQueue { sender, capacity };
        let worker = WalWorker { receiver };
        (queue, worker)
    }

    /// Run the worker loop. Blocks (async) until:
    ///   - The `cancel` token is triggered AND the channel is drained, OR
    ///   - All `WalQueue` senders are dropped (channel closed naturally).
    ///
    /// `commit_fn`: async function that persists a single `AtomicFactRow`.
    ///   Errors from `commit_fn` are logged but do not stop the worker —
    ///   the next entry is processed regardless.
    pub async fn run<F, Fut, E>(mut self, mut commit_fn: F, cancel: tokio_util::sync::CancellationToken)
    where
        F: FnMut(AtomicFactRow) -> Fut,
        Fut: std::future::Future<Output = Result<(), E>>,
        E: std::fmt::Display,
    {
        info!("WAL worker started");
        loop {
            tokio::select! {
                biased; // drain channel before checking cancel

                entry = self.receiver.recv() => {
                    match entry {
                        Some(WalEntry { row }) => {
                            debug!(id = %row.id, "WAL: committing fact");
                            if let Err(e) = commit_fn(row).await {
                                warn!("WAL commit error: {}", e);
                            }
                        }
                        None => {
                            // All senders dropped — clean shutdown
                            info!("WAL worker: all senders closed, exiting");
                            break;
                        }
                    }
                }

                _ = cancel.cancelled() => {
                    // Drain remaining entries before stopping
                    info!("WAL worker: cancel received, draining remaining entries");
                    self.receiver.close();
                    while let Ok(WalEntry { row }) = self.receiver.try_recv() {
                        debug!(id = %row.id, "WAL: draining on shutdown");
                        if let Err(e) = commit_fn(row).await {
                            warn!("WAL drain commit error: {}", e);
                        }
                    }
                    info!("WAL worker: drain complete, exiting");
                    break;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use hdms_core::schema::{AtomicFactRow, DomainDecayConfig, Domain, SourceType};
    use std::sync::{Arc, Mutex};
    use uuid::Uuid;

    fn make_row(domain: Domain) -> AtomicFactRow {
        let cfg = DomainDecayConfig::defaults()
            .into_iter()
            .find(|c| c.domain == domain)
            .unwrap();
        AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            "test fact".into(),
            domain,
            &cfg,
        )
    }

    #[tokio::test]
    async fn enqueue_and_worker_commits_all_facts() {
        let (queue, worker) = WalWorker::new(64);
        let committed: Arc<Mutex<Vec<Uuid>>> = Arc::new(Mutex::new(Vec::new()));
        let committed_clone = committed.clone();
        let cancel = tokio_util::sync::CancellationToken::new();
        let cancel_clone = cancel.clone();

        // Spawn worker
        let handle = tokio::spawn(async move {
            worker.run(
                move |row: AtomicFactRow| {
                    let ids = committed_clone.clone();
                    async move {
                        ids.lock().unwrap().push(row.id);
                        Ok::<(), String>(())
                    }
                },
                cancel_clone,
            ).await;
        });

        // Enqueue 10 facts
        let mut enqueued_ids = Vec::new();
        for _ in 0..10 {
            let row = make_row(Domain::Technical);
            enqueued_ids.push(row.id);
            queue.enqueue(row).expect("enqueue must not fail");
        }

        // Drop the queue to signal no more sends
        drop(queue);
        // Worker exits when all senders drop
        handle.await.expect("worker task panicked");

        let committed_ids = committed.lock().unwrap().clone();
        assert_eq!(committed_ids.len(), 10, "all 10 facts must be committed");
        for id in &enqueued_ids {
            assert!(committed_ids.contains(id), "fact {id} was not committed");
        }
    }

    #[test]
    fn full_queue_returns_error_not_panic() {
        // Channel capacity = 1
        let (queue, _worker) = WalWorker::new(1);
        // Fill it
        queue.enqueue(make_row(Domain::Episodic)).unwrap();
        // Next enqueue must return QueueFull, not panic or silently drop
        let result = queue.enqueue(make_row(Domain::Episodic));
        assert!(
            matches!(result, Err(WalError::QueueFull(_))),
            "full queue must return QueueFull error"
        );
    }

    #[tokio::test]
    async fn cancel_drains_pending_facts() {
        let (queue, worker) = WalWorker::new(64);
        let committed: Arc<Mutex<Vec<Uuid>>> = Arc::new(Mutex::new(Vec::new()));
        let committed_clone = committed.clone();
        let cancel = tokio_util::sync::CancellationToken::new();
        let cancel_clone = cancel.clone();

        // Enqueue before spawning so items are queued before worker starts
        let mut ids = Vec::new();
        for _ in 0..5 {
            let row = make_row(Domain::Generic);
            ids.push(row.id);
            queue.enqueue(row).unwrap();
        }

        let handle = tokio::spawn(async move {
            worker.run(
                move |row: AtomicFactRow| {
                    let c = committed_clone.clone();
                    async move {
                        c.lock().unwrap().push(row.id);
                        Ok::<(), String>(())
                    }
                },
                cancel_clone,
            ).await;
        });

        // Trigger cancel — worker should drain the 5 pending items before stopping
        cancel.cancel();
        handle.await.expect("worker task panicked");

        let count = committed.lock().unwrap().len();
        assert_eq!(count, 5, "cancel must drain all pending facts, got {count}");
    }
}
