//! Compare the native tokenizer to externally generated token IDs without
//! loading inference weights or putting a model in the test fixtures.
use allpaka_model::Tokenizer;
use anyhow::{ensure, Result};
use serde::Deserialize;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Corpus {
    model: PathBuf,
    cases: Vec<(String, Vec<u32>)>,
}

#[test]
#[ignore = "requires ALLPAKA_TOKENIZER_CASES pointing to reference token sequences"]
fn reference_token_ids() -> Result<()> {
    let file = std::env::var("ALLPAKA_TOKENIZER_CASES")?;
    let corpora: Vec<Corpus> = serde_json::from_slice(&std::fs::read(file)?)?;
    ensure!(!corpora.is_empty(), "empty reference corpus");
    let mut mismatches = 0;
    for corpus in corpora {
        ensure!(!corpus.cases.is_empty(), "empty token sequence list");
        let gguf = allpaka_gguf::GgufFile::open(&corpus.model)?;
        let t = Tokenizer::from_gguf(&gguf)?;
        t.self_check()?;
        let mut failed = 0;
        for (text, expected) in &corpus.cases {
            let ids = t.encode(text)?;
            if &ids != expected {
                if failed < 3 {
                    eprintln!("input {text:?}: got {ids:?}, expected {expected:?}");
                }
                failed += 1;
            }
        }
        eprintln!(
            "{}: {failed}/{} mismatches",
            corpus.model.display(),
            corpus.cases.len()
        );
        mismatches += failed;
    }
    ensure!(
        mismatches == 0,
        "{mismatches} token sequences did not match"
    );
    Ok(())
}
