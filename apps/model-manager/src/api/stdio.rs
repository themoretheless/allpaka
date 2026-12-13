//! Line-delimited MCP stdio. stdout is exclusively JSON-RPC.
use super::{tools, Api, MAX_INPUT};
use anyhow::Result;
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}
impl Api {
    fn rpc(&mut self, code_mode: bool, req: Value) -> Option<Value> {
        let id = &req["id"];
        if req["jsonrpc"] != "2.0"
            || !req["method"].is_string()
            || !(id.is_null() || id.is_i64() || id.is_u64() || id.is_string())
        {
            return Some(error(&Value::Null, -32600, "Invalid request"));
        }
        req.get("id")?;
        let params = &req["params"];
        let reply = match req["method"].as_str()? {
            "initialize" => {
                const SUPPORTED: [&str; 4] =
                    ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];
                let version = params["protocolVersion"]
                    .as_str()
                    .filter(|v| SUPPORTED.contains(v))
                    .unwrap_or(SUPPORTED[0]);
                json!({"protocolVersion":version,"capabilities":{"tools":{"listChanged":false}},
                    "serverInfo":{"name":"allpaka-models","version":env!("CARGO_PKG_VERSION")},
                    "instructions":"List/download GGUF models and check their local runtime. Use search and execute for Code Mode. Confirm before discarding partial files."})
            }
            "ping" => json!({}),
            "tools/list" => {
                let mut catalog = tools();
                if code_mode {
                    catalog.retain(|t| t["name"] == "search" || t["name"] == "execute");
                }
                json!({"tools":catalog})
            }
            "tools/call" => {
                let Some(name) = params["name"].as_str() else {
                    return Some(error(id, -32602, "Tool name required"));
                };
                if !tools().iter().any(|t| t["name"] == name) {
                    return Some(error(id, -32602, "Unknown tool"));
                }
                let args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                match self.call(name, &args) {
                    Ok(data) => {
                        json!({"isError":false,"content":[{"type":"text","text":data.to_string()}],"structuredContent":data})
                    }
                    Err(e) => {
                        json!({"isError":true,"content":[{"type":"text","text":format!("{e:#}")}]})
                    }
                }
            }
            _ => return Some(error(id, -32601, "Method not found")),
        };
        Some(json!({"jsonrpc":"2.0","id":id,"result":reply}))
    }
    pub(super) fn stdio(
        &mut self,
        code_mode: bool,
        mut input: impl BufRead,
        mut output: impl Write,
    ) -> Result<()> {
        let mut line = Vec::new();
        loop {
            line.clear();
            let n = input
                .by_ref()
                .take((MAX_INPUT + 1) as u64)
                .read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            let response = if n > MAX_INPUT {
                if !line.ends_with(b"\n") {
                    input.skip_until(b'\n')?;
                }
                Some(error(&Value::Null, -32600, "Request exceeds 1 MiB"))
            } else if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            } else {
                match serde_json::from_slice(&line) {
                    Ok(req) => self.rpc(code_mode, req),
                    Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
                }
            };
            if let Some(response) = response {
                serde_json::to_writer(&mut output, &response)?;
                output.write_all(b"\n")?;
                output.flush()?;
            }
        }
        Ok(())
    }
}
