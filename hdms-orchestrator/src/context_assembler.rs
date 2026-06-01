//! ContextAssembler — ranks and truncates retrieved facts to fit the context window.
//!
//! This component sits between LanceDB retrieval and the inference pipeline.
//! Without it, retrieval has no defined output format and cannot be tested end-to-end.
//!
//! Responsibilities:
//! 1. Rank retrieved facts by score = confidence_score * cosine_similarity_to_query
//! 2. Apply a hard token budget cap (25% of total context window)
//! 3. Apply temporal filtering when the query contains temporal markers
//! 4. Format assembled facts for injection into the system prompt

use hdms_core::schema::{
    AtomicFactRow, MAX_FACT_TOKENS, TOKEN_BUDGET_RETRIEVED_MEMORIES,
};
use tracing::{debug, instrument};

// ---------------------------------------------------------------------------
// Assembly configuration
// ---------------------------------------------------------------------------

/// Configuration for a single assembly pass.
#[derive(Debug, Clone)]
pub struct AssemblyConfig {
    /// Total context window token capacity for the current model.
    pub total_context_tokens: u32,

    /// Optional temporal filter: only include facts valid within this Unix timestamp range.
    /// `(from, until_inclusive)`. If `None`, no temporal filtering is applied.
    pub temporal_filter: Option<(i64, i64)>,

    /// If true, include the fact's confidence score as inline metadata.
    /// Useful during development/debugging.
    pub include_confidence_metadata: bool,
}

impl AssemblyConfig {
    /// Default config for a 4096-token context window (typical 1B–3B INT4 model).
    pub fn default_4k() -> Self {
        Self {
            total_context_tokens: 4096,
            temporal_filter: None,
            include_confidence_metadata: false,
        }
    }

    /// Compute the hard token cap for retrieved memories.
    pub fn memory_token_budget(&self) -> u32 {
        (self.total_context_tokens as f32 * TOKEN_BUDGET_RETRIEVED_MEMORIES) as u32
    }
}

// ---------------------------------------------------------------------------
// ScoredFact
// ---------------------------------------------------------------------------

/// A retrieved fact tagged with its ranking score and cosine similarity.
#[derive(Debug, Clone)]
pub struct ScoredFact {
    pub row: AtomicFactRow,
    /// Cosine similarity between this fact's vector and the current query embedding.
    pub cosine_similarity: f32,
}

impl ScoredFact {
    /// Ranking score = confidence_score * cosine_similarity.
    /// Higher is better.
    pub fn ranking_score(&self) -> f32 {
        self.row.confidence_score * self.cosine_similarity
    }
}

// ---------------------------------------------------------------------------
// AssembledContext
// ---------------------------------------------------------------------------

/// The output of a single assembly pass, ready for injection into the model context.
#[derive(Debug)]
pub struct AssembledContext {
    /// The formatted string to prepend to the system prompt.
    pub formatted_block: String,

    /// Number of facts included (after ranking, filtering, and truncation).
    pub facts_included: usize,

    /// Number of facts excluded due to token budget exhaustion.
    pub facts_excluded_budget: usize,

    /// Number of facts excluded due to temporal filter.
    pub facts_excluded_temporal: usize,

    /// Estimated token count of the assembled block.
    /// Approximated as `char_count / 4` (standard English approximation).
    pub estimated_tokens: u32,

    /// True when the LOW_RECALL condition was detected (zero facts with confidence > 0.6).
    pub low_recall: bool,
}

// ---------------------------------------------------------------------------
// ContextAssembler
// ---------------------------------------------------------------------------

pub struct ContextAssembler;

impl ContextAssembler {
    pub fn new() -> Self {
        Self
    }

    /// Assemble retrieved facts into a context window block.
    ///
    /// `candidate_facts`: scored facts returned by the LanceDB ANN query,
    ///                    each tagged with cosine similarity to the current query.
    /// `config`: controls token budget and temporal filtering.
    ///
    /// Returns an `AssembledContext` ready to inject into the system prompt.
    #[instrument(skip(self, candidate_facts), fields(num_candidates = candidate_facts.len()))]
    pub fn assemble(
        &self,
        mut candidate_facts: Vec<ScoredFact>,
        config: &AssemblyConfig,
    ) -> AssembledContext {
        let memory_budget = config.memory_token_budget();
        let mut used_tokens: u32 = 0;
        let mut formatted_lines: Vec<String> = Vec::new();
        let mut facts_excluded_budget = 0;
        let mut facts_excluded_temporal = 0;

        // LOW_RECALL detection: check before filtering
        let low_recall = candidate_facts
            .iter()
            .filter(|sf| sf.row.confidence_score > 0.6)
            .count()
            == 0;

        if low_recall {
            debug!("LOW_RECALL: no high-confidence facts retrieved");
        }

        // Step 1: apply temporal filter
        if let Some((from, until)) = config.temporal_filter {
            let before = candidate_facts.len();
            candidate_facts.retain(|sf| {
                // Include if the fact was valid during the requested window
                let valid_start = sf.row.valid_from;
                let valid_end = sf.row.valid_until.unwrap_or(i64::MAX);
                valid_start <= until && valid_end >= from
            });
            facts_excluded_temporal = before - candidate_facts.len();
            debug!(
                excluded = facts_excluded_temporal,
                "temporal filter applied"
            );
        }

        // Step 2: rank by confidence * cosine_similarity (descending)
        candidate_facts.sort_by(|a, b| {
            b.ranking_score()
                .partial_cmp(&a.ranking_score())
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // Step 3: fill context window greedily until budget is exhausted
        for sf in &candidate_facts {
            let fact_text = sf.row.fact_atomic.as_str();
            // Truncate to MAX_FACT_TOKENS if too long
            let truncated = truncate_to_first_sentence(fact_text, MAX_FACT_TOKENS);
            let token_estimate = estimate_tokens(&truncated);

            if used_tokens + token_estimate > memory_budget {
                facts_excluded_budget += 1;
                continue;
            }

            let line = if config.include_confidence_metadata {
                format!(
                    "- {} [conf={:.2}]",
                    truncated,
                    sf.row.confidence_score
                )
            } else {
                format!("- {}", truncated)
            };

            formatted_lines.push(line);
            used_tokens += token_estimate;
        }

        let facts_included = formatted_lines.len();

        let formatted_block = if formatted_lines.is_empty() {
            String::new()
        } else {
            format!(
                "[Retrieved memories]\n{}\n[End memories]",
                formatted_lines.join("\n")
            )
        };

        debug!(
            facts_included,
            facts_excluded_budget,
            estimated_tokens = used_tokens,
            "assembly complete"
        );

        AssembledContext {
            formatted_block,
            facts_included,
            facts_excluded_budget,
            facts_excluded_temporal,
            estimated_tokens: used_tokens,
            low_recall,
        }
    }
}

impl Default for ContextAssembler {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Estimate token count as char_count / 4 (English approximation).
fn estimate_tokens(text: &str) -> u32 {
    ((text.len() as f32) / 4.0).ceil() as u32
}

/// Truncate text to approximately `max_tokens` by cutting at the first sentence
/// boundary within that limit. Falls back to a hard character cut if no sentence
/// boundary is found.
fn truncate_to_first_sentence(text: &str, max_tokens: u32) -> String {
    let max_chars = (max_tokens * 4) as usize;
    if text.len() <= max_chars {
        return text.to_string();
    }
    // Try to cut at first sentence boundary (. ! ?) within the limit
    let window = &text[..max_chars.min(text.len())];
    for (i, ch) in window.char_indices().rev() {
        if matches!(ch, '.' | '!' | '?') {
            return text[..=i].to_string();
        }
    }
    // No sentence boundary found — hard truncate with ellipsis
    format!("{}…", &text[..max_chars.saturating_sub(1)])
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use hdms_core::schema::{AtomicFactRow, DomainDecayConfig, Domain, SourceType};
    use uuid::Uuid;

    fn make_scored_fact(text: &str, confidence: f32, cosine: f32, domain: Domain) -> ScoredFact {
        let decay_cfg = DomainDecayConfig::defaults()
            .into_iter()
            .find(|c| c.domain == domain)
            .unwrap();
        let mut row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vec![0.1; 384],
            text.to_string(),
            domain,
            &decay_cfg,
        );
        row.confidence_score = confidence;
        ScoredFact { row, cosine_similarity: cosine }
    }

    #[test]
    fn assembles_facts_sorted_by_score() {
        let assembler = ContextAssembler::new();
        let facts = vec![
            make_scored_fact("Low-ranked fact", 0.3, 0.5, Domain::Technical),
            make_scored_fact("High-ranked fact", 0.9, 0.9, Domain::Technical),
            make_scored_fact("Medium-ranked fact", 0.6, 0.7, Domain::Technical),
        ];
        let config = AssemblyConfig::default_4k();
        let ctx = assembler.assemble(facts, &config);

        assert_eq!(ctx.facts_included, 3);
        // High-ranked fact must appear first
        assert!(
            ctx.formatted_block.contains("High-ranked fact"),
            "high-ranked fact must be in output"
        );
        let high_pos = ctx.formatted_block.find("High-ranked fact").unwrap();
        let med_pos  = ctx.formatted_block.find("Medium-ranked fact").unwrap();
        assert!(high_pos < med_pos, "high-ranked fact must appear before medium-ranked");
    }

    #[test]
    fn respects_token_budget() {
        let assembler = ContextAssembler::new();
        // Create 100 facts; at ~5 tokens each they sum to ~500 tokens
        // Memory budget for 4k context = 4096 * 0.25 = 1024 tokens
        // 100 * 5 = 500 < 1024, so all should fit
        let facts: Vec<_> = (0..100)
            .map(|i| make_scored_fact(&format!("Fact {i}"), 0.8, 0.8, Domain::Technical))
            .collect();
        let config = AssemblyConfig::default_4k();
        let ctx = assembler.assemble(facts, &config);

        assert!(
            ctx.estimated_tokens <= config.memory_token_budget(),
            "assembled block must not exceed memory token budget"
        );
    }

    #[test]
    fn temporal_filter_excludes_superseded_facts() {
        let assembler = ContextAssembler::new();

        let mut current = make_scored_fact("Current fact", 0.9, 0.9, Domain::Episodic);
        current.row.valid_from = 1_700_000_000;
        current.row.valid_until = None;

        let mut old = make_scored_fact("Old fact", 0.9, 0.9, Domain::Episodic);
        old.row.valid_from = 1_600_000_000;
        old.row.valid_until = Some(1_650_000_000); // superseded

        let config = AssemblyConfig {
            total_context_tokens: 4096,
            // Query temporal filter: within 1_700_000_000 ± 1_000_000
            temporal_filter: Some((1_699_000_000, 1_701_000_000)),
            include_confidence_metadata: false,
        };

        let ctx = assembler.assemble(vec![current, old], &config);

        assert_eq!(ctx.facts_included, 1, "only the current fact should pass temporal filter");
        assert_eq!(ctx.facts_excluded_temporal, 1);
    }

    #[test]
    fn low_recall_detected_when_no_high_confidence_facts() {
        let assembler = ContextAssembler::new();
        let facts = vec![
            make_scored_fact("Weak fact 1", 0.3, 0.8, Domain::Episodic),
            make_scored_fact("Weak fact 2", 0.4, 0.7, Domain::Episodic),
        ];
        let config = AssemblyConfig::default_4k();
        let ctx = assembler.assemble(facts, &config);
        assert!(ctx.low_recall, "low_recall must be true when all confidences <= 0.6");
    }

    #[test]
    fn empty_candidates_produces_empty_block() {
        let assembler = ContextAssembler::new();
        let ctx = assembler.assemble(vec![], &AssemblyConfig::default_4k());
        assert_eq!(ctx.formatted_block, "");
        assert_eq!(ctx.facts_included, 0);
        assert!(ctx.low_recall);
    }

    #[test]
    fn long_fact_is_truncated() {
        let long_text = "a ".repeat(500); // ~1000 chars → ~250 tokens, exceeds MAX_FACT_TOKENS=50
        let truncated = truncate_to_first_sentence(&long_text, MAX_FACT_TOKENS);
        let token_estimate = estimate_tokens(&truncated);
        assert!(
            token_estimate <= MAX_FACT_TOKENS + 1,
            "truncated fact must be within token limit, got {} tokens",
            token_estimate
        );
    }
}
