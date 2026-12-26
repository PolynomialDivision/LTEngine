//! Post-processing of generated text.
//!
//! Kept deliberately conservative: a valid translation should come out
//! unchanged apart from surrounding whitespace.

/// Start and end of a reasoning block: Gemma 4, then Qwen and many others.
const REASONING: [(&str, &str); 2] = [("<|channel>thought", "<channel|>"), ("<think>", "</think>")];

/// What models write at the end of a turn if it is not an end token.
const END_OF_TURN: [&str; 4] = ["<end_of_turn>", "<eos>", "<turn|>", "<|im_end|>"];

/// The tokens of the markers above. A model may write them besides text:
/// `clean_model_output` takes them out again.
pub const OUTPUT_MARKERS: [&str; 8] = [
    "<|channel>",
    "<channel|>",
    "<think>",
    "</think>",
    "<end_of_turn>",
    "<eos>",
    "<turn|>",
    "<|im_end|>",
];

/// Strip model control markers from raw generated text.
///
/// Only removes markers in the positions where models emit them (reasoning
/// blocks at the start, trailing end-of-turn markers) so that literal
/// occurrences inside a translation survive. Markers that `source`, the
/// translated text, contains itself are left alone. `in_reasoning` says that
/// the prompt ended inside a `<think>` block.
pub fn clean_model_output<'o>(output: &'o str, source: &str, in_reasoning: bool) -> &'o str {
    let mut output = output.trim();
    if in_reasoning {
        // Without an end, all of it is reasoning.
        output = output
            .split_once("</think>")
            .map_or("", |(_, answer)| answer.trim_start());
    }
    for (start, end) in REASONING {
        if source.contains(start) || source.contains(end) {
            continue;
        }
        while let Some(rest) = output.strip_prefix(start) {
            output = match rest.split_once(end) {
                Some((_, answer)) => answer.trim_start(),
                None if rest.starts_with('\n') => "",
                None => rest.trim_start(),
            };
        }
        output = output.strip_prefix(end).unwrap_or(output).trim_start();
    }

    while let Some(rest) = END_OF_TURN
        .iter()
        .filter(|marker| !source.contains(**marker))
        .find_map(|marker| output.strip_suffix(marker))
    {
        output = rest.trim_end();
    }
    output
}

const TERMINAL_PUNCTUATION: [char; 6] = ['!', '?', '.', ',', ';', '。'];

/// Align trailing punctuation and letter case of `translation` with the
/// source text. Chat messages often omit a final full stop, and LLMs tend to
/// add one.
pub fn match_source_style(source: &str, translation: &str) -> String {
    let source = source.trim();
    let mut result = translation.trim().to_owned();
    let (Some(source_last), Some(result_last)) =
        (source.chars().next_back(), result.chars().next_back())
    else {
        return result;
    };

    let source_punct = TERMINAL_PUNCTUATION.contains(&source_last);
    let result_punct = TERMINAL_PUNCTUATION.contains(&result_last);
    if source_punct && !result_punct {
        result.push(source_last);
    } else if !source_punct && result_punct {
        result.pop();
        result.truncate(result.trim_end().len());
    } else if source_punct
        && source_last != result_last
        && source_last.is_ascii()
        && result_last.is_ascii()
    {
        // e.g. "!" flattened to "."; leave script-specific marks like "。" alone.
        result.pop();
        result.push(source_last);
    }

    // Preserve SHOUTING. All-lowercase input is deliberately not forced onto
    // the output: that would break German noun capitalisation and "I".
    let shouting = source.chars().filter(|c| c.is_uppercase()).count() >= 2
        && !source.chars().any(char::is_lowercase);
    if shouting {
        result = result.to_uppercase();
    }

    // Sentence-initial capital: only upgrade, never lowercase.
    if let (Some(s0), Some(r0)) = (source.chars().next(), result.chars().next())
        && s0.is_uppercase()
        && r0.is_lowercase()
    {
        let upper: String = r0.to_uppercase().collect();
        result.replace_range(..r0.len_utf8(), &upper);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_markers_cover_what_is_cleaned() {
        for (start, end) in REASONING {
            assert!(OUTPUT_MARKERS.iter().any(|token| start.starts_with(token)));
            assert!(OUTPUT_MARKERS.contains(&end));
        }
        for marker in END_OF_TURN {
            assert!(OUTPUT_MARKERS.contains(&marker));
        }
    }

    #[test]
    fn cleanup_only_removes_control_markers_at_the_edges() {
        let clean = |output| clean_model_output(output, "", false);
        assert_eq!(
            clean("literal <channel|> content"),
            "literal <channel|> content"
        );
        assert_eq!(clean("a <end_of_turn> b"), "a <end_of_turn> b");
        assert_eq!(clean(" translation<end_of_turn>\n"), "translation");
        assert_eq!(clean("translation<turn|>"), "translation");
        assert_eq!(
            clean("<|channel>thought\nreasoning<channel|>answer"),
            "answer"
        );
        assert_eq!(clean("<|channel>thought answer"), "answer");
    }

    #[test]
    fn reasoning_never_reaches_the_translation() {
        let clean = |output| clean_model_output(output, "Hallo", false);
        assert_eq!(clean("<think>\nHm.\n</think>\n\nHello"), "Hello");
        assert_eq!(clean("<think>\n\n</think>\n\nHello"), "Hello");
        assert_eq!(clean("</think>\n\nHello"), "Hello");
        assert_eq!(
            clean("<|channel>thought\n<channel|><|channel>thought\nHm.<channel|>\nHello"),
            "Hello"
        );
        // A block without an end is all reasoning.
        assert_eq!(clean("<think>\nHm, the user"), "");
        assert_eq!(clean("<|channel>thought\nHm, the user"), "");

        // The prompt opened the block.
        assert_eq!(
            clean_model_output("Hm.\n</think>\n\nHello", "Hallo", true),
            "Hello"
        );
        assert_eq!(clean_model_output("Hm, the user", "Hallo", true), "");
    }

    #[test]
    fn markers_of_the_message_itself_are_kept() {
        assert_eq!(
            clean_model_output("<think> about it", "<think> mal nach", false),
            "<think> about it"
        );
        assert_eq!(
            clean_model_output(
                "stop with <end_of_turn>",
                "Schluss mit <end_of_turn>",
                false
            ),
            "stop with <end_of_turn>"
        );
    }

    #[test]
    fn trailing_punctuation_follows_source() {
        assert_eq!(
            match_source_style("Hallo Welt", "Hello world."),
            "Hello world"
        );
        assert_eq!(
            match_source_style("Hallo Welt!", "Hello world"),
            "Hello world!"
        );
        assert_eq!(
            match_source_style("Wie geht's?", "How are you?"),
            "How are you?"
        );
        // Different but valid punctuation is left alone.
        assert_eq!(match_source_style("你好。", "Hello."), "Hello.");
    }

    #[test]
    fn keeps_german_noun_capitalisation_for_lowercase_input() {
        assert_eq!(
            match_source_style("the house is big", "Das Haus ist groß"),
            "Das Haus ist groß"
        );
        assert_eq!(match_source_style("ich gehe", "I'm going"), "I'm going");
    }

    #[test]
    fn preserves_all_caps_across_spaces_and_punctuation() {
        assert_eq!(
            match_source_style("HELLO WORLD!", "Hallo Welt."),
            "HALLO WELT!"
        );
        assert_eq!(match_source_style("OK 123", "Добре 123"), "ДОБРЕ 123");
        assert_eq!(match_source_style("123", "123"), "123");
    }

    #[test]
    fn capitalises_first_letter_like_source() {
        assert_eq!(match_source_style("Hallo", "привіт"), "Привіт");
    }
}
