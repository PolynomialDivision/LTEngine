//! `ltengine bench`: run a test set through the engine and record outputs and
//! times. No HTTP server; prompts, settings and post-processing are those of
//! the API.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::task::JoinSet;
use tracing::{info, warn};

use crate::Args;
use crate::engine::{Engine, Output, PrefixUse};
use crate::languages::{Language, get_language_from_code};
use crate::metrics::Metrics;

#[derive(clap::Args, Debug, Clone)]
pub struct BenchArgs {
    /// Test set, one JSON object per line: id, src, text, and optionally
    /// refs (target language to reference translation) and tags
    #[arg(long)]
    testset: PathBuf,

    /// Result file (.jsonl) or a directory for <label>.jsonl; the summary goes next to it
    #[arg(long)]
    out: PathBuf,

    /// Name of the run [default: name of the model file]
    #[arg(long)]
    label: Option<String>,

    /// Request all targets of a message at once, or one after the other
    #[arg(long, value_enum, default_value_t = Mode::Pair)]
    mode: Mode,

    /// Run the test set this many times; run n > 1 goes to <label>.r<n>.jsonl
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..))]
    repeat: u32,

    /// Every message is translated into the others of these languages
    #[arg(long, value_delimiter = ',', default_value = "de,en,uk")]
    languages: Vec<String>,

    /// Only these messages: comma separated ids, or a number n for every n-th
    #[arg(long)]
    only: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "lowercase")]
enum Mode {
    Pair,
    Single,
}

#[derive(Debug, Clone, Deserialize)]
struct Message {
    id: String,
    src: String,
    text: String,
    #[serde(default)]
    refs: BTreeMap<String, String>,
    #[serde(default)]
    tags: Vec<String>,
}

/// One line of the result file.
#[derive(Debug, Serialize)]
struct Record {
    id: String,
    src: String,
    tgt: String,
    text: String,
    /// Empty after an error.
    out: String,
    #[serde(rename = "ref")]
    reference: String,
    tags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
    /// From the request to the answer.
    seconds: f64,
    /// Until the last target of the message was there.
    message_seconds: f64,
    queue_seconds: f64,
    inference_seconds: f64,
    input_tokens: usize,
    output_tokens: usize,
    prefix_cache: PrefixUse,
}

/// Lines of a test set, reduced to `only`.
fn parse_testset(content: &str, only: Option<&str>) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    for (index, line) in content.lines().enumerate() {
        if !line.trim().is_empty() {
            let message: Message = serde_json::from_str(line)
                .with_context(|| format!("invalid message in line {}", index + 1))?;
            messages.push(message);
        }
    }
    match only.map(|only| (only, only.parse::<usize>())) {
        None => {}
        Some((_, Ok(n))) => {
            ensure!(n > 0, "--only 0 leaves no message");
            messages = messages.into_iter().step_by(n).collect();
        }
        Some((ids, Err(_))) => {
            let ids: Vec<&str> = ids.split(',').map(str::trim).collect();
            messages.retain(|message| ids.contains(&message.id.as_str()));
        }
    }
    ensure!(!messages.is_empty(), "the test set has no messages");
    Ok(messages)
}

/// Result file of run `run`, counted from 1.
fn result_file(out: &Path, label: &str, run: u32) -> PathBuf {
    let file = if out.extension().is_some_and(|e| e == "jsonl") {
        out.to_owned()
    } else {
        out.join(format!("{label}.jsonl"))
    };
    match run {
        1 => file,
        n => file.with_extension(format!("r{n}.jsonl")),
    }
}

fn rounded(seconds: f64) -> f64 {
    (seconds * 1000.0).round() / 1000.0
}

/// Mean, median, 90th percentile and maximum.
fn statistics(values: impl IntoIterator<Item = f64>) -> Value {
    let mut values: Vec<f64> = values.into_iter().collect();
    values.sort_by(f64::total_cmp);
    let Some(&max) = values.last() else {
        return Value::Null;
    };
    let n = values.len();
    let median = f64::midpoint(values[(n - 1) / 2], values[n / 2]);
    let p90 = values[((n - 1) as f64 * 0.9).round() as usize];
    json!({
        "mean": rounded(values.iter().sum::<f64>() / n as f64),
        "median": rounded(median),
        "p90": rounded(p90),
        "max": rounded(max),
    })
}

/// Counters of the engine at one moment.
#[derive(Clone, Copy)]
struct Counters {
    input: u64,
    output: u64,
    reused: u64,
    prompt: Duration,
    generation: Duration,
    hits: u64,
    misses: u64,
    skipped: u64,
}

impl Counters {
    fn read(metrics: &Metrics) -> Self {
        let load = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        Counters {
            input: load(&metrics.input_tokens),
            output: load(&metrics.output_tokens),
            reused: load(&metrics.prefix_tokens),
            prompt: Duration::from_micros(load(&metrics.prompt_micros)),
            generation: Duration::from_micros(load(&metrics.generation_micros)),
            hits: load(&metrics.prefix_hits),
            misses: load(&metrics.prefix_misses),
            skipped: load(&metrics.prefix_skipped),
        }
    }

    /// Tokens and speed since `before`.
    fn since(self, before: Self) -> Value {
        let rate = |tokens: u64, time: Duration| {
            (!time.is_zero()).then(|| (tokens as f64 / time.as_secs_f64() * 10.0).round() / 10.0)
        };
        let (input, output) = (self.input - before.input, self.output - before.output);
        let reused = self.reused - before.reused;
        let prompt = self.prompt.saturating_sub(before.prompt);
        let generation = self.generation.saturating_sub(before.generation);
        json!({
            "input_tokens": input,
            "input_tokens_reused": reused,
            "output_tokens": output,
            "prompt_seconds": rounded(prompt.as_secs_f64()),
            "generation_seconds": rounded(generation.as_secs_f64()),
            "prompt_tokens_per_second": rate(input.saturating_sub(reused), prompt),
            "generation_tokens_per_second": rate(output, generation),
            "prefix_cache_hits": self.hits - before.hits,
            "prefix_cache_misses": self.misses - before.misses,
            "prefix_cache_skipped": self.skipped - before.skipped,
        })
    }
}

/// Highest memory use of this process so far. Includes the pages of the model
/// file that are mapped into memory.
fn peak_rss_mib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let line = status.lines().find_map(|l| l.strip_prefix("VmHWM:"))?;
    let kib: u64 = line.split_whitespace().next()?.parse().ok()?;
    Some(kib / 1024)
}

struct Bench {
    engine: Arc<Engine>,
    languages: Vec<&'static Language>,
    mode: Mode,
}

impl Bench {
    /// Translate one message into all other languages.
    async fn message(&self, message: &Message, source: &'static Language) -> Vec<Record> {
        let targets = self.languages.iter().filter(|l| l.code != source.code);
        let started = Instant::now();
        let mut jobs = JoinSet::new();
        let mut done = Vec::new();
        for (index, &target) in targets.enumerate() {
            let engine = self.engine.clone();
            let text = message.text.clone();
            jobs.spawn(async move {
                let started = Instant::now();
                let result = engine
                    .translate_text(&text, Some(source), target, "text")
                    .await;
                (index, target, started.elapsed(), result)
            });
            if self.mode == Mode::Single {
                done.extend(jobs.join_next().await);
            }
        }
        while let Some(result) = jobs.join_next().await {
            done.push(result);
        }
        let message_seconds = rounded(started.elapsed().as_secs_f64());

        let mut done: Vec<_> = done.into_iter().flatten().collect();
        done.sort_by_key(|(index, ..)| *index);
        done.into_iter()
            .map(|(_, target, elapsed, result)| {
                let (output, error) = match result {
                    Ok(output) => (output, None),
                    Err(err) => (Output::default(), Some(err.to_string())),
                };
                Record {
                    id: message.id.clone(),
                    src: message.src.clone(),
                    tgt: target.code.to_owned(),
                    text: message.text.clone(),
                    out: output.text,
                    reference: message.refs.get(target.code).cloned().unwrap_or_default(),
                    tags: message.tags.clone(),
                    error,
                    seconds: rounded(elapsed.as_secs_f64()),
                    message_seconds,
                    queue_seconds: rounded(output.queue_time.as_secs_f64()),
                    inference_seconds: rounded(output.inference_time.as_secs_f64()),
                    input_tokens: output.input_tokens,
                    output_tokens: output.output_tokens,
                    prefix_cache: output.prefix,
                }
            })
            .collect()
    }
}

fn language(code: &str) -> Result<&'static Language> {
    get_language_from_code(code).with_context(|| format!("unknown language {code:?}"))
}

/// Run the benchmark and write its files.
pub async fn run(
    bench: &BenchArgs,
    args: &Args,
    engine: Arc<Engine>,
    metrics: &Metrics,
) -> Result<()> {
    let content = std::fs::read_to_string(&bench.testset)
        .with_context(|| format!("unable to read {}", bench.testset.display()))?;
    let messages = parse_testset(&content, bench.only.as_deref())?
        .into_iter()
        .map(|message| Ok((language(&message.src)?, message)))
        .collect::<Result<Vec<_>>>()?;
    let languages = bench
        .languages
        .iter()
        .map(|code| language(code))
        .collect::<Result<Vec<_>>>()?;
    let model_file = Path::new(&args.model_file)
        .file_name()
        .map_or_else(|| args.model.clone(), |f| f.to_string_lossy().into_owned());
    let label = bench
        .label
        .clone()
        .unwrap_or_else(|| model_file.trim_end_matches(".gguf").to_owned());
    let first_file = result_file(&bench.out, &label, 1);
    if let Some(directory) = first_file.parent() {
        std::fs::create_dir_all(directory)
            .with_context(|| format!("unable to create {}", directory.display()))?;
    }

    // A failed load ends the process.
    while engine.state() == "loading" {
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    let model = engine.model()?;
    let runner = Bench {
        engine,
        languages,
        mode: bench.mode,
    };

    // Loading the model's pages is not part of a message's time.
    let (from, to) = (language("de")?, language("en")?);
    if let Err(err) = runner
        .engine
        .translate_text("Guten Morgen zusammen!", Some(from), to, "text")
        .await
    {
        warn!("warm-up failed: {err}");
    }

    let started = Instant::now();
    let before = Counters::read(metrics);
    let (mut message_seconds, mut seconds) = (Vec::new(), Vec::new());
    let (mut errors, mut changed) = (0, 0);
    let mut first_outputs = Vec::new();
    for run in 1..=bench.repeat {
        let mut lines = String::new();
        let mut outputs = Vec::new();
        for (index, (source, message)) in messages.iter().enumerate() {
            let records = runner.message(message, source).await;
            let took = records.first().map_or(0.0, |r| r.message_seconds);
            info!(
                run,
                seconds = took,
                "message {}/{}",
                index + 1,
                messages.len()
            );
            message_seconds.push(took);
            for record in records {
                if let Some(err) = &record.error {
                    warn!(id = record.id, target = record.tgt, "failed: {err}");
                    errors += 1;
                }
                seconds.push(record.seconds);
                lines += &serde_json::to_string(&record)?;
                lines.push('\n');
                outputs.push(record.out);
            }
        }
        let file = result_file(&bench.out, &label, run);
        std::fs::write(&file, lines)
            .with_context(|| format!("unable to write {}", file.display()))?;
        if run == 1 {
            first_outputs = outputs;
        } else {
            changed += outputs
                .iter()
                .zip(&first_outputs)
                .filter(|(a, b)| a != b)
                .count();
        }
    }
    let wall = started.elapsed();

    let summary = json!({
        "label": label,
        "mode": bench.mode,
        "repeat": bench.repeat,
        "messages": message_seconds.len(),
        "translations": seconds.len(),
        "errors": errors,
        "outputs_changed_between_runs": changed,
        "wall_seconds": rounded(wall.as_secs_f64()),
        "message_seconds": statistics(message_seconds),
        "translation_seconds": statistics(seconds),
        "engine": Counters::read(metrics).since(before),
        "prefix_cache_bytes": metrics.prefix_bytes.load(Ordering::Relaxed),
        "peak_rss_mib": peak_rss_mib(),
        "model_file": model_file,
        "model": model.facts,
        "settings": args.settings(),
        "build": {
            "ltengine": env!("CARGO_PKG_VERSION"),
            "llama_cpp": crate::engine::llama_cpp_version(),
            "llama_cpp_rs": env!("LLAMA_CPP_RS"),
        },
    });
    let summary_file = first_file.with_extension("summary.json");
    std::fs::write(
        &summary_file,
        serde_json::to_string_pretty(&summary)? + "\n",
    )
    .with_context(|| format!("unable to write {}", summary_file.display()))?;
    info!("results: {}", first_file.display());
    info!("summary: {}", summary_file.display());
    println!("{summary}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const TESTSET: &str = r#"{"id": "a", "src": "de", "tags": ["x"], "text": "Hallo", "refs": {"en": "Hi"}}

{"id": "b", "src": "en", "text": "Bye"}
{"id": "c", "src": "uk", "text": "Так"}
"#;

    #[test]
    fn testset_selection() {
        let ids = |only| -> Vec<String> {
            let messages = parse_testset(TESTSET, only).unwrap();
            messages.into_iter().map(|m| m.id).collect()
        };
        assert_eq!(ids(None), ["a", "b", "c"]);
        assert_eq!(ids(Some("2")), ["a", "c"]);
        assert_eq!(ids(Some("c, a")), ["a", "c"]);
        assert!(parse_testset(TESTSET, Some("z")).is_err());
        assert!(parse_testset(TESTSET, Some("0")).is_err());
        let err = parse_testset("{\"id\": 1}", None).unwrap_err();
        assert!(err.to_string().contains("line 1"));
    }

    #[test]
    fn result_files() {
        let path = |out: &str, run| {
            result_file(Path::new(out), "gemma-4.Q4", run)
                .to_string_lossy()
                .into_owned()
        };
        assert_eq!(path("results", 1), "results/gemma-4.Q4.jsonl");
        assert_eq!(path("results", 2), "results/gemma-4.Q4.r2.jsonl");
        assert_eq!(path("x/a.jsonl", 1), "x/a.jsonl");
        assert_eq!(path("x/a.jsonl", 3), "x/a.r3.jsonl");
    }

    #[test]
    fn summary_statistics() {
        assert_eq!(statistics([]), Value::Null);
        assert_eq!(
            statistics([4.0, 1.0, 2.0, 3.0]),
            json!({"mean": 2.5, "median": 2.5, "p90": 4.0, "max": 4.0})
        );
    }

    #[test]
    fn records_have_the_fields_scoring_needs() {
        let record = Record {
            id: "a".into(),
            src: "de".into(),
            tgt: "en".into(),
            text: "Hallo".into(),
            out: "Hi".into(),
            reference: "Hello".into(),
            tags: vec![],
            error: None,
            seconds: 1.0,
            message_seconds: 1.0,
            queue_seconds: 0.0,
            inference_seconds: 1.0,
            input_tokens: 5,
            output_tokens: 1,
            prefix_cache: PrefixUse::Hit,
        };
        let value = serde_json::to_value(&record).unwrap();
        assert_eq!(value["ref"], "Hello");
        assert_eq!(value["prefix_cache"], "hit");
        assert!(value.get("error").is_none());
    }
}
