//! Bounded consecutive identical tool failures and edit-oscillation detection within one agent turn.
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

#[derive(Default)]
pub(crate) struct FailureLoop {
    previous: Option<[u8; 32]>,
    count: usize,
    file_hashes: HashMap<String, Vec<String>>,
    file_reverts: HashMap<String, usize>,
    thrash_warned: HashSet<String>,
}
impl FailureLoop {
    pub(crate) fn reset(&mut self) {
        self.previous = None;
        self.count = 0;
    }
    /// Track post-edit file SHA-256 hashes across a turn to detect `A -> B -> A` oscillation.
    /// Returns `(emit_warning, stop_no_progress)`.
    pub(crate) fn observe_file_hash(&mut self, path: &str, sha256: &str) -> (bool, bool) {
        let hist = self.file_hashes.entry(path.to_owned()).or_default();
        let reverted =
            hist.last().is_some_and(|last| last != sha256) && hist.iter().any(|h| h == sha256);
        if hist.last().map(String::as_str) != Some(sha256) {
            hist.push(sha256.to_owned());
        }
        if !reverted {
            return (false, false);
        }
        let rev_count = self.file_reverts.entry(path.to_owned()).or_default();
        *rev_count += 1;
        if *rev_count >= 2 {
            return (false, true);
        }
        let warn = self.thrash_warned.insert(path.to_owned());
        (warn, false)
    }
    pub(crate) fn observe(&mut self, call: &Value, error: Option<&str>) -> bool {
        if is_waiting_tool_call(call) {
            return false;
        }
        let Some(error) = error else {
            self.reset();
            return false;
        };
        let arguments = call["function"]["arguments"].as_str().unwrap_or("");
        let arguments =
            serde_json::from_str::<Value>(arguments).unwrap_or_else(|_| json!(arguments));
        let signature: [u8; 32] = Sha256::digest(
            serde_json::to_vec(&json!([call["function"]["name"], arguments, error])).unwrap(),
        )
        .into();
        self.count = if self.previous == Some(signature) {
            self.count + 1
        } else {
            1
        };
        self.previous = Some(signature);
        self.count >= 3
    }
}

fn is_waiting_tool_call(call: &Value) -> bool {
    let name = call["function"]["name"].as_str().unwrap_or("");
    if matches!(name, "wait_agent" | "ask_user_question" | "terminal_read") {
        return true;
    }
    if name == "background" {
        let raw_args = call["function"]["arguments"].as_str().unwrap_or("");
        if let Ok(args) = serde_json::from_str::<Value>(raw_args) {
            return matches!(
                args.get("action").and_then(Value::as_str),
                Some("wait" | "output")
            );
        }
    }
    false
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn equivalent_arguments_repeat_but_success_changed_error_and_steering_reset() {
        let call = json!({"function":{"name":"read_file","arguments":"{\"path\":\"missing\",\"offset\":0}"}});
        let reordered = json!({"function":{"name":"read_file","arguments":"{ \"offset\": 0, \"path\": \"missing\" }"}});
        let mut guard = FailureLoop::default();
        assert!(!guard.observe(&call, Some("missing")));
        assert!(!guard.observe(&reordered, Some("missing")));
        assert!(guard.observe(&call, Some("missing")));
        assert!(!guard.observe(&call, None));
        assert!(!guard.observe(&call, Some("missing")));
        assert!(!guard.observe(&call, Some("permission")));
        guard.reset();
        assert!(!guard.observe(&call, Some("permission")));
    }

    #[test]
    fn waiting_and_polling_calls_do_not_trigger_repeated_call_stop() {
        let mut guard = FailureLoop::default();
        let wait = json!({"function":{"name":"wait_agent","arguments":"{\"agent_id\":\"a1\"}"}});
        let bg_wait = json!({"function":{"name":"background","arguments":"{\"action\":\"wait\",\"task_id\":\"t1\"}"}});
        for _ in 0..5 {
            assert!(!guard.observe(&wait, Some("timeout")));
            assert!(!guard.observe(&bg_wait, Some("still running")));
        }
    }

    #[test]
    fn oscillating_file_edits_warn_then_stop_thrash() {
        let mut guard = FailureLoop::default();
        assert_eq!(guard.observe_file_hash("a.rs", "h1"), (false, false));
        assert_eq!(guard.observe_file_hash("a.rs", "h2"), (false, false));
        // First cycle back to h1 emits a warning, does not stop yet
        assert_eq!(guard.observe_file_hash("a.rs", "h1"), (true, false));
        // Second oscillation triggers stop
        assert_eq!(guard.observe_file_hash("a.rs", "h2"), (false, true));
    }
}
