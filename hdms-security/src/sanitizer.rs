//! Sanitizer — post-inference memory scrubbing.
//!
//! Problem addressed:
//!   After each inference call, the Rust heap retains sensitive text buffers:
//!   the injected system prompt (containing retrieved fact_atomic strings),
//!   the user query, and the generated completion. Without active scrubbing,
//!   these strings persist in heap memory until the allocator overwrites them —
//!   potentially seconds or minutes later.
//!
//!   On mobile, iOS/Android memory snapshotting (for crash reports or diagnostic
//!   logging) can capture these heap regions. This violates the zero-knowledge
//!   deployment requirement.
//!
//! Solution:
//!   `InferenceScratchpad` holds all sensitive string buffers for a single
//!   inference turn. When the turn completes, calling `scrub()` (or simply
//!   dropping the struct) zeroes every byte via the `zeroize` crate before
//!   the allocator reclaims the memory.
//!
//! Usage:
//!   ```ignore
//!   let mut pad = InferenceScratchpad::new();
//!   pad.set_system_prompt(build_system_prompt(...));
//!   pad.set_user_query(user_input.clone());
//!   let response = model.generate(pad.system_prompt(), pad.user_query());
//!   pad.set_completion(response);
//!   // ... use the completion ...
//!   pad.scrub(); // all buffers zeroed from heap
//!   ```

use zeroize::Zeroizing;

// ---------------------------------------------------------------------------
// InferenceScratchpad
// ---------------------------------------------------------------------------

/// Holds all sensitive text buffers for one inference turn.
/// All fields use `Zeroizing<String>` — the allocator-managed string bytes are
/// zeroed when `Zeroizing<T>` is dropped.
///
/// Call `scrub()` explicitly once inference is complete to guarantee the buffers
/// are wiped before the struct is returned to the pool or dropped.
#[derive(Debug, Default)]
pub struct InferenceScratchpad {
    /// The assembled system prompt, including injected retrieved memories.
    system_prompt: Zeroizing<String>,

    /// The raw user query for this turn.
    user_query: Zeroizing<String>,

    /// The generated model completion.
    completion: Zeroizing<String>,

    /// Intermediate text buffers (e.g., partial streamed tokens before assembly).
    intermediate_buffers: Vec<Zeroizing<String>>,
}

impl InferenceScratchpad {
    pub fn new() -> Self {
        Self::default()
    }

    // --- Setters ---

    pub fn set_system_prompt(&mut self, prompt: String) {
        self.system_prompt = Zeroizing::new(prompt);
    }

    pub fn set_user_query(&mut self, query: String) {
        self.user_query = Zeroizing::new(query);
    }

    pub fn set_completion(&mut self, text: String) {
        self.completion = Zeroizing::new(text);
    }

    /// Push a partial/intermediate buffer (streamed tokens, scratch text).
    pub fn push_intermediate(&mut self, buf: String) {
        self.intermediate_buffers.push(Zeroizing::new(buf));
    }

    // --- Getters (borrow only — never clone into an unprotected String) ---

    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    pub fn user_query(&self) -> &str {
        &self.user_query
    }

    pub fn completion(&self) -> &str {
        &self.completion
    }

    // --- Scrubbing ---

    /// Explicitly zero all buffers.
    ///
    /// After this call all strings are empty, but their heap allocations have
    /// been overwritten with zeros. The struct may be reused (call setters again)
    /// or dropped — either way, sensitive data is gone from the heap.
    pub fn scrub(&mut self) {
        // Zeroizing<String> does not expose zeroize() directly on the inner String,
        // but replacing it with a new empty Zeroizing drops (and zeroes) the old one.
        self.system_prompt = Zeroizing::new(String::new());
        self.user_query = Zeroizing::new(String::new());
        self.completion = Zeroizing::new(String::new());
        // Clearing the vec drops each Zeroizing<String>, zeroing each buffer.
        self.intermediate_buffers.clear();
    }

    /// Returns true if all buffers are empty (scrub has been called or nothing was set).
    pub fn is_scrubbed(&self) -> bool {
        self.system_prompt.is_empty()
            && self.user_query.is_empty()
            && self.completion.is_empty()
            && self.intermediate_buffers.is_empty()
    }
}

// Drop impl is automatic — Zeroizing<T> zeroes on drop.
// The explicit `scrub()` is provided so callers can zero eagerly before the
// struct goes out of scope (e.g., in a reuse pool).

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrub_clears_all_buffers() {
        let mut pad = InferenceScratchpad::new();
        pad.set_system_prompt("system: you are a helpful assistant\n- fact: user lives in TLV".into());
        pad.set_user_query("What do you know about me?".into());
        pad.set_completion("You live in Tel Aviv.".into());
        pad.push_intermediate("You live".into());

        assert!(!pad.is_scrubbed(), "pad must not be scrubbed before explicit call");

        pad.scrub();

        assert!(pad.is_scrubbed(), "pad must be empty after scrub");
        assert!(pad.system_prompt().is_empty());
        assert!(pad.user_query().is_empty());
        assert!(pad.completion().is_empty());
    }

    #[test]
    fn scrubbed_pad_can_be_reused() {
        let mut pad = InferenceScratchpad::new();
        pad.set_user_query("first query".into());
        pad.scrub();

        // Reuse for a second turn
        pad.set_user_query("second query".into());
        assert_eq!(pad.user_query(), "second query");
    }

    #[test]
    fn default_pad_is_scrubbed() {
        let pad = InferenceScratchpad::new();
        assert!(pad.is_scrubbed(), "new pad must start in scrubbed state");
    }

    #[test]
    fn intermediate_buffers_cleared_on_scrub() {
        let mut pad = InferenceScratchpad::new();
        for i in 0..10 {
            pad.push_intermediate(format!("token fragment {i}"));
        }
        pad.scrub();
        assert!(pad.intermediate_buffers.is_empty());
        assert!(pad.is_scrubbed());
    }
}
