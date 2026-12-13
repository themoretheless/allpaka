//! Bounded, declarative Code Mode. References resolve against earlier steps
//! only. Neither eval nor shell interpolation is used.
use super::{tools, Api};
use anyhow::{bail, ensure, Context, Result};
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) fn search(args: &Value) -> Value {
    let query = args["query"].as_str().unwrap_or("").to_ascii_lowercase();
    let schema = args["includeSchema"].as_bool().unwrap_or(false);
    let out = tools()
        .into_iter()
        .filter(|t| {
            let text = format!("{} {}", t["name"], t["description"]).to_ascii_lowercase();
            query.split_whitespace().all(|word| text.contains(word))
        })
        .take(args["limit"].as_u64().unwrap_or(64) as usize)
        .map(|mut t| {
            if !schema {
                t.as_object_mut().unwrap().remove("inputSchema");
            }
            t
        })
        .collect::<Vec<_>>();
    json!({"tools":out,"operations":["get","len","first","filter","pluck"]})
}

type Bindings = BTreeMap<String, Value>;
const MAX_PLAN: usize = 8 * 1024 * 1024;
fn select<'a>(mut value: &'a Value, expr: &str) -> Result<&'a Value> {
    for field in expr.split('.').filter(|f| !f.is_empty()) {
        value = match value {
            Value::Object(o) => o.get(field),
            Value::Array(a) => a.get(field.parse::<usize>().context("Invalid array index")?),
            _ => None,
        }
        .with_context(|| format!("Unknown field or index {field}"))?;
    }
    Ok(value)
}

fn resolve(value: &Value, vars: &Bindings, budget: &mut usize) -> Result<Value> {
    match value {
        Value::String(text) if text.starts_with('$') => {
            let key = &text[1..];
            let (name, rest) = key.split_once('.').unwrap_or((key, ""));
            let root = vars
                .get(name)
                .with_context(|| format!("Unknown binding {name}"))?;
            let found = select(root, rest)?;
            *budget = budget
                .checked_sub(serde_json::to_vec(found)?.len())
                .context("Reference expansion limit exceeded")?;
            Ok(found.clone())
        }
        Value::Object(map) => Ok(Value::Object(
            map.iter()
                .map(|(k, v)| Ok((k.clone(), resolve(v, vars, budget)?)))
                .collect::<Result<_>>()?,
        )),
        Value::Array(array) => Ok(Value::Array(
            array
                .iter()
                .map(|v| resolve(v, vars, budget))
                .collect::<Result<_>>()?,
        )),
        _ => Ok(value.clone()),
    }
}

fn operation(op: &str, step: &Value, vars: &Bindings, budget: &mut usize) -> Result<Value> {
    let input = resolve(step.get("input").context("Missing input")?, vars, budget)?;
    let field = step["field"].as_str().unwrap_or("");
    let array = || input.as_array().context("Expected an array");
    match op {
        "len" => match input {
            Value::Array(a) => Ok(json!(a.len())),
            Value::Object(o) => Ok(json!(o.len())),
            Value::String(text) => Ok(json!(text.chars().count())),
            _ => bail!("Expected an array, object or string"),
        },
        "get" => Ok(select(&input, field)?.clone()),
        "first" => Ok(array()?.first().cloned().unwrap_or(Value::Null)),
        "pluck" => Ok(Value::Array(
            array()?
                .iter()
                .map(|v| select(v, field).cloned())
                .collect::<Result<_>>()?,
        )),
        "filter" => {
            let equals = resolve(step.get("equals").context("Missing equals")?, vars, budget)?;
            let mut selected = Vec::new();
            for row in array()? {
                if *select(row, field)? == equals {
                    selected.push(row.clone())
                }
            }
            Ok(Value::Array(selected))
        }
        _ => bail!("Unsupported operation {op}"),
    }
}

impl Api {
    pub(super) fn execute(&mut self, args: &Value) -> Result<Value> {
        let steps = args["steps"].as_array().context("Expected steps")?;
        ensure!((1..=32).contains(&steps.len()), "Expected 1..32 steps");
        let mut vars = Bindings::new();
        let mut budget = MAX_PLAN;
        let mut last = String::new();
        for (i, step) in steps.iter().enumerate() {
            let name = match step.get("as") {
                Some(v) => v.as_str().context("Invalid binding")?.to_owned(),
                None => format!("s{i}"),
            };
            ensure!(
                (1..=64).contains(&name.len())
                    && name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    && !vars.contains_key(&name),
                "Invalid or duplicate binding {name}"
            );
            let result = (|| -> Result<Value> {
                match (step["tool"].as_str(), step["op"].as_str()) {
                    (Some("execute"), _) => bail!("Nested execution is not allowed"),
                    (Some(tool), None) => {
                        let arguments = match step.get("args") {
                            Some(v) => resolve(v, &vars, &mut budget)?,
                            None => json!({}),
                        };
                        self.call(tool, &arguments)
                    }
                    (None, Some(op)) => operation(op, step, &vars, &mut budget),
                    _ => bail!("Expected one tool or op"),
                }
            })()
            .with_context(|| format!("Step {} ({name})", i + 1))?;
            budget = budget
                .checked_sub(serde_json::to_vec(&result)?.len())
                .context("Plan result exceeds memory limit")?;
            last = name.clone();
            vars.insert(name, result);
        }
        let output = match args.get("return") {
            Some(value) => resolve(value, &vars, &mut budget)?,
            None => vars.remove(&last).unwrap(),
        };
        Ok(json!({"result":output,"stepsExecuted":steps.len()}))
    }
}
