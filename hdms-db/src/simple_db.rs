use crate::conflict_resolver::ConflictResolver;
use hdms_core::schema::{AtomicFactRow, Domain, SourceType, DomainDecayConfig};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use uuid::Uuid;
use anyhow::Result;

#[derive(Serialize, Deserialize, Default)]
struct DbSchema {
    facts: Vec<AtomicFactRow>,
}

pub struct SimpleDb {
    path: PathBuf,
    resolver: ConflictResolver,
}

impl SimpleDb {
    pub fn new(path: PathBuf) -> Self {
        if !path.exists() {
            let initial = DbSchema::default();
            let json = serde_json::to_string(&initial).unwrap();
            fs::write(&path, json).ok();
        }
        Self {
            path,
            resolver: ConflictResolver::new(),
        }
    }

    fn read_db(&self) -> DbSchema {
        let content = fs::read_to_string(&self.path).unwrap_or_else(|_| "{\"facts\":[]}".to_string());
        serde_json::from_str(&content).unwrap_or_default()
    }

    fn write_db(&self, db: &DbSchema) -> Result<()> {
        let json = serde_json::to_string(db)?;
        fs::write(&self.path, json)?;
        Ok(())
    }

    pub fn ingest(&self, text: String, domain: Domain) -> Result<()> {
        let mut db = self.read_db();
        let decay_configs = DomainDecayConfig::defaults();
        let cfg = decay_configs.iter().find(|c| c.domain == domain).unwrap();
        
        // Mock vector (since we don't have an embedding model yet)
        // In a real system, we'd call an embedding model here.
        let vector = vec![0.0; 384]; 

        let row = AtomicFactRow::new(
            Uuid::new_v4(),
            SourceType::UserInput,
            vector,
            text,
            domain,
            cfg,
        );

        db.facts.push(row);
        self.write_db(&db)?;
        Ok(())
    }

    pub fn query(&self, query_text: &str) -> Vec<AtomicFactRow> {
        let db = self.read_db();
        // Simple keyword search for now since we don't have real vectors
        let keywords: Vec<String> = query_text.to_lowercase()
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();

        db.facts.into_iter()
            .filter(|f| {
                let text = f.fact_atomic.as_str().to_lowercase();
                keywords.iter().any(|kw| text.contains(kw))
            })
            .collect()
    }
}
