// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Target-specific replay policy for OpenAI Responses reasoning items.

use serde_json::{Map, Value};
use switchyard_protocol::ResponsesReasoningPolicy;

/// Normalizes a Responses request body sent to `model` at `base_url`.
pub(crate) fn normalize(
    policy: ResponsesReasoningPolicy,
    body: &mut Value,
    base_url: &str,
    model: &str,
) {
    let policy = match policy {
        ResponsesReasoningPolicy::Auto if is_openai_target(base_url, model) => {
            ResponsesReasoningPolicy::PreserveEncrypted
        }
        ResponsesReasoningPolicy::Auto => ResponsesReasoningPolicy::PreservePlaintext,
        policy => policy,
    };
    let has_stored_reasoning = body.get("store").and_then(Value::as_bool) != Some(false);
    let Some(Value::Array(input)) = body.get_mut("input") else {
        return;
    };
    // ⛔ prod/minisrv. A Responses item that reaches an upstream without a `type` is
    // rejected as "Cannot determine type of 'item'" — measured against llama.cpp
    // 2026-09-16. A `{role, content}` item unambiguously IS a message, so name it rather
    // than forward an unroutable shape; dropping it would delete conversation content.
    //
    // ⚠ This is reached when one provider's replayed output is sent to another,
    // which is exactly what a tier switch does: a hosted turn's assistant items are
    // replayed to a local model on the next turn and the whole request 400s.
    // Measured asymmetry: a typeless item with `role: "user"` round-trips fine and
    // only the assistant side loses its `type`, so this normalises the case that is
    // actually broken rather than every item that omits the field.
    for item in input.iter_mut().filter_map(Value::as_object_mut) {
        if !item.contains_key("type") && item.contains_key("role") {
            item.insert("type".to_string(), Value::from("message"));
        }
    }
    let mut stats = Stats::default();
    input.retain_mut(|item| match item.as_object_mut() {
        Some(item) if item.get("type").and_then(Value::as_str) == Some("reasoning") => {
            stats.items += 1;
            let keep = keep(
                policy,
                item,
                has_stored_reasoning,
                &mut stats.removed_payloads,
            );
            stats.removed_items += usize::from(!keep);
            keep
        }
        // ⛔ prod/minisrv (upstream PR #955 proposes the same rule). A hosted provider's
        // server-side web search is replayed as a `web_search_call` item, which llama.cpp
        // also rejects as "Cannot determine type of 'item'" — measured 2026-10-08: a
        // mini-team session whose planner had searched the web 400'd on every later turn,
        // in the box judge, before any target was chosen. Its findings live in the
        // assistant message that follows it. A local upstream cannot run or read it, so
        // `Drop` (the policy every local client sets) removes it like reasoning.
        Some(item)
            if policy == ResponsesReasoningPolicy::Drop
                && item.get("type").and_then(Value::as_str) == Some("web_search_call") =>
        {
            false
        }
        _ => true,
    });
    if stats.items > 0 {
        tracing::trace!(
            policy = ?policy,
            reasoning_items = stats.items,
            removed_items = stats.removed_items,
            removed_payloads = stats.removed_payloads,
            "normalized Responses reasoning"
        );
    }
}

// Returns whether to keep a reasoning item, after removing parts the target cannot use.
// Stored reasoning can be replayed by ID without encrypted content.
fn keep(
    policy: ResponsesReasoningPolicy,
    item: &mut Map<String, Value>,
    has_stored_reasoning: bool,
    removed_payloads: &mut usize,
) -> bool {
    let encrypted_content = item
        .get("encrypted_content")
        .and_then(Value::as_str)
        .filter(|content| !content.is_empty());
    let has_stored_id = has_stored_reasoning
        && item
            .get("id")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.is_empty());
    match policy {
        ResponsesReasoningPolicy::PreserveEncrypted => {
            if encrypted_content.is_some_and(switchyard_translation::is_anthropic_thinking_envelope)
                || (encrypted_content.is_none() && !has_stored_id)
            {
                return false;
            }
            item.insert("content".to_string(), Value::Array(Vec::new()));
            true
        }
        ResponsesReasoningPolicy::PreservePlaintext => {
            let has_plaintext = ["summary", "content"].into_iter().any(|field| {
                item.get(field)
                    .and_then(Value::as_array)
                    .is_some_and(|parts| !parts.is_empty())
            });
            if encrypted_content.is_none() {
                return has_plaintext || has_stored_id;
            }
            // The item ID belongs to the payload's issuer, so it cannot stand alone.
            item.remove("encrypted_content");
            *removed_payloads += 1;
            has_plaintext
        }
        // `normalize` resolves `Auto` before calling this.
        ResponsesReasoningPolicy::Auto | ResponsesReasoningPolicy::Drop => false,
    }
}

// Counts for one request. They hold no prompt or reasoning text.
#[derive(Default)]
struct Stats {
    items: usize,
    removed_items: usize,
    removed_payloads: usize,
}

// OpenAI and Azure OpenAI reject plaintext reasoning in Responses input. A shared
// gateway hostname says nothing about the model behind it, so other hosts are judged
// by the upstream model name alone.
fn is_openai_target(base_url: &str, model: &str) -> bool {
    let host = reqwest::Url::parse(base_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase));
    if host.is_some_and(|host| host == "api.openai.com" || host.ends_with(".openai.azure.com")) {
        return true;
    }
    let name = model
        .rsplit('/')
        .next()
        .unwrap_or(model)
        .to_ascii_lowercase();
    let is_o_series = name
        .strip_prefix('o')
        .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit()));
    (name.starts_with("gpt-") && !name.starts_with("gpt-oss"))
        || name.starts_with("codex-")
        || is_o_series
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const LOCAL: &str = "http://127.0.0.1:8080/v1";

    fn mixed_history() -> Value {
        json!({
            "input": [
                {"type": "message", "role": "user", "content": []},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "plaintext"}],
                    "encrypted_content": ""
                },
                {"type": "function_call", "call_id": "call_1"},
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
                {
                    "type": "reasoning",
                    "content": [{"type": "reasoning_text", "text": "must be removed"}],
                    "encrypted_content": "encrypted"
                }
            ]
        })
    }

    #[test]
    fn a_typeless_assistant_item_is_named_rather_than_forwarded() {
        // Reached on a tier switch: a hosted turn's assistant output replayed to a
        // local model. Without a `type` the upstream answers 400 and the turn dies.
        let mut body = json!({
            "input": [
                {"role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}
            ]
        });
        normalize(ResponsesReasoningPolicy::Drop, &mut body, LOCAL, "local");
        assert_eq!(body["input"][0]["type"], "message");
        assert_eq!(body["input"][0]["role"], "assistant");
        assert_eq!(
            body["input"][0]["content"][0]["text"], "hi",
            "content must survive being named"
        );
    }

    #[test]
    fn an_item_that_already_has_a_type_is_left_alone() {
        let mut body = json!({
            "input": [{"type": "function_call", "call_id": "c1", "role": "assistant"}]
        });
        normalize(ResponsesReasoningPolicy::Drop, &mut body, LOCAL, "local");
        assert_eq!(body["input"][0]["type"], "function_call");
    }

    #[test]
    fn drop_removes_a_hosted_web_search_and_keeps_the_answer() {
        let search = json!({
            "type": "web_search_call",
            "id": "ws_1",
            "status": "completed",
            "action": {"type": "search", "query": "codex skills"}
        });
        let answer = json!({
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "A skill is a folder."}]
        });
        let mut body = json!({"input": [search.clone(), answer.clone()]});
        normalize(ResponsesReasoningPolicy::Drop, &mut body, LOCAL, "local");
        assert_eq!(body["input"], json!([answer]));

        // A hosted upstream ran the search itself, so it gets the item back unchanged.
        let mut body = json!({"input": [search.clone()]});
        normalize(
            ResponsesReasoningPolicy::PreserveEncrypted,
            &mut body,
            "https://api.openai.com/v1",
            "gpt-6-luna",
        );
        assert_eq!(body["input"], json!([search]));
    }

    #[test]
    fn drop_removes_all_reasoning_and_keeps_tool_history() {
        let mut body = mixed_history();
        normalize(ResponsesReasoningPolicy::Drop, &mut body, LOCAL, "local");

        let input = body["input"].as_array().expect("input array");
        assert!(input.iter().all(|item| item["type"] != "reasoning"));
        assert!(input.iter().any(|item| item["type"] == "function_call"));
        assert!(
            input
                .iter()
                .any(|item| item["type"] == "function_call_output")
        );
    }

    #[test]
    fn openai_targets_come_from_host_or_model_name() {
        let hub = "https://inference-api.nvidia.com/v1";
        let proxy = "http://inference-proxy.internal:8080/v1";
        for (base_url, model, expected) in [
            ("https://api.openai.com/v1", "my-alias", true),
            (
                "https://acme.openai.azure.com/openai/v1",
                "deployment",
                true,
            ),
            (hub, "openai/openai/gpt-5.5", true),
            (proxy, "azure/openai/gpt-5.6-sol", true),
            (hub, "openai/o4-mini", true),
            (proxy, "codex-mini-latest", true),
            (hub, "nvidia/zai-org/glm-5.3-flash", false),
            (proxy, "nvidia/zai-org/glm-5.3-flash", false),
            (hub, "openai/gpt-oss-120b", false),
            (proxy, "switchyard", false),
            ("not a url", "deepseek-v4-pro", false),
        ] {
            assert_eq!(
                is_openai_target(base_url, model),
                expected,
                "{base_url} {model}"
            );
        }
    }
}
