//! Lease-safe, byte-budgeted registry for multi-model serving.

use std::collections::BTreeMap;
use std::sync::Arc;

#[derive(Debug)]
struct ModelEntry<T> {
    model: Arc<T>,
    file_key: Option<String>,
    bytes: u64,
    last_used: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegistryError {
    ModelExceedsBudget,
    CapacityPinnedByActiveRequests,
}

#[derive(Debug)]
pub struct ModelRegistry<T> {
    entries: BTreeMap<String, ModelEntry<T>>,
    budget_bytes: u64,
    resident_bytes: u64,
    clock: u64,
}

impl<T> ModelRegistry<T> {
    pub fn new(budget_bytes: u64) -> Self {
        Self {
            entries: BTreeMap::new(),
            budget_bytes,
            resident_bytes: 0,
            clock: 0,
        }
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    pub fn model_names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }

    pub fn set_file_key(&mut self, name: &str, key: String) {
        if let Some(entry) = self.entries.get_mut(name) {
            entry.file_key = Some(key);
        }
    }

    pub fn file_key(&self, name: &str) -> Option<&str> {
        self.entries.get(name)?.file_key.as_deref()
    }

    pub fn get(&mut self, name: &str) -> Option<Arc<T>> {
        self.clock = self.clock.wrapping_add(1);
        let entry = self.entries.get_mut(name)?;
        entry.last_used = self.clock;
        Some(Arc::clone(&entry.model))
    }

    pub fn install(&mut self, name: String, model: T, bytes: u64) -> Result<(), RegistryError> {
        if bytes > self.budget_bytes {
            return Err(RegistryError::ModelExceedsBudget);
        }
        if self
            .entries
            .get(&name)
            .is_some_and(|entry| Arc::strong_count(&entry.model) > 1)
        {
            return Err(RegistryError::CapacityPinnedByActiveRequests);
        }
        let replaced_bytes = self.entries.get(&name).map_or(0, |entry| entry.bytes);
        let projected = u128::from(self.resident_bytes - replaced_bytes) + u128::from(bytes);
        self.evict_until(projected, Some(&name))?;
        if let Some(replaced) = self.entries.remove(&name) {
            self.resident_bytes -= replaced.bytes;
        }
        self.clock = self.clock.wrapping_add(1);
        self.entries.insert(
            name,
            ModelEntry {
                model: Arc::new(model),
                file_key: None,
                bytes,
                last_used: self.clock,
            },
        );
        self.resident_bytes += bytes;
        Ok(())
    }

    fn evict_until(
        &mut self,
        mut projected_bytes: u128,
        protected_name: Option<&str>,
    ) -> Result<(), RegistryError> {
        if projected_bytes <= u128::from(self.budget_bytes) {
            return Ok(());
        }
        let mut candidates: Vec<_> = self
            .entries
            .iter()
            .filter(|(name, entry)| {
                Some(name.as_str()) != protected_name && Arc::strong_count(&entry.model) == 1
            })
            .map(|(name, entry)| (name.clone(), entry.bytes, entry.last_used))
            .collect();
        let reclaimable: u128 = candidates
            .iter()
            .map(|(_, bytes, _)| u128::from(*bytes))
            .sum();
        if projected_bytes.saturating_sub(reclaimable) > u128::from(self.budget_bytes) {
            return Err(RegistryError::CapacityPinnedByActiveRequests);
        }
        candidates.sort_by_key(|(_, _, last_used)| *last_used);
        for (candidate, _, _) in candidates {
            if projected_bytes <= u128::from(self.budget_bytes) {
                break;
            }
            let removed = self.entries.remove(&candidate).expect("candidate existed");
            self.resident_bytes -= removed.bytes;
            projected_bytes -= u128::from(removed.bytes);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{ModelRegistry, RegistryError};

    #[test]
    fn failed_admission_preserves_evictable_models() {
        let mut registry = ModelRegistry::new(100);
        registry.install("idle".into(), 1, 30).unwrap();
        registry.install("active".into(), 2, 70).unwrap();
        let lease = registry.get("active").unwrap();
        assert_eq!(
            registry.install("new".into(), 3, 80),
            Err(RegistryError::CapacityPinnedByActiveRequests)
        );
        assert_eq!(registry.resident_bytes(), 100);
        assert_eq!(*registry.get("idle").unwrap(), 1);
        assert_eq!(*lease, 2);
    }

    #[test]
    fn admission_does_not_saturate_projected_usage() {
        let mut registry = ModelRegistry::new(u64::MAX);
        registry.install("active".into(), 1, u64::MAX).unwrap();
        let _lease = registry.get("active").unwrap();
        assert_eq!(
            registry.install("new".into(), 2, 1),
            Err(RegistryError::CapacityPinnedByActiveRequests)
        );
        assert_eq!(registry.resident_bytes(), u64::MAX);
    }

    #[test]
    fn active_leases_prevent_eviction_and_release_allows_it() {
        let mut registry = ModelRegistry::new(100);
        registry.install("a".into(), "model-a", 60).unwrap();
        let lease = registry.get("a").unwrap();
        assert_eq!(
            registry.install("b".into(), "model-b", 60),
            Err(RegistryError::CapacityPinnedByActiveRequests)
        );
        drop(lease);
        registry.install("b".into(), "model-b", 60).unwrap();
        assert!(registry.get("a").is_none());
        assert_eq!(*registry.get("b").unwrap(), "model-b");
    }

    #[test]
    fn hot_replacement_accounts_only_the_new_model() {
        let mut registry = ModelRegistry::new(100);
        registry.install("chat".into(), 1, 80).unwrap();
        registry.install("chat".into(), 2, 90).unwrap();
        assert_eq!(registry.resident_bytes(), 90);
        assert_eq!(*registry.get("chat").unwrap(), 2);
    }

    #[test]
    fn hot_replacement_cannot_hide_a_live_model_lease() {
        let mut registry = ModelRegistry::new(100);
        registry.install("chat".into(), 1, 80).unwrap();
        let lease = registry.get("chat").unwrap();
        assert_eq!(
            registry.install("chat".into(), 2, 90),
            Err(RegistryError::CapacityPinnedByActiveRequests)
        );
        assert_eq!(registry.resident_bytes(), 80);
        assert_eq!(*lease, 1);
    }
}
