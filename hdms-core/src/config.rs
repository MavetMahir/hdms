//! System-wide configuration and startup parameters.

use crate::schema::{DomainDecayConfig, Domain};
use std::collections::HashMap;

/// Lookup table from Domain → DomainDecayConfig, built once at startup.
pub struct DecayConfigMap(HashMap<Domain, DomainDecayConfig>);

impl DecayConfigMap {
    pub fn new() -> Self {
        let map = DomainDecayConfig::defaults()
            .into_iter()
            .map(|c| (c.domain, c))
            .collect();
        Self(map)
    }

    pub fn get(&self, domain: &Domain) -> &DomainDecayConfig {
        self.0
            .get(domain)
            .expect("all Domain variants must be in the decay config map")
    }
}

impl Default for DecayConfigMap {
    fn default() -> Self {
        Self::new()
    }
}
