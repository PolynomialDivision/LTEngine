//! The `--prompt-config` file: which prompt a model gets and how the
//! translation should sound.
//!
//! Every text is parsed into literals and placeholders when the file is read,
//! so a typo stops the engine at startup instead of reaching the model.
//! Placeholders are filled in one pass: nothing inside a filled value is
//! looked at again.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use crate::languages::{Language, get_language_from_code};

/// Instructions for generic chat models, unless the file has its own.
const SYSTEM: &str = "You are an expert linguist, specializing in translation. You are able to capture the nuances of the languages you translate. You pay attention to masculine/feminine/plural and proper use of articles and grammar. You always provide natural sounding translations that fully preserve the meaning of the original text. You never provide explanations for your work. You always answer with the translated text and nothing else.";
const SYSTEM_HTML: &str = "You are an expert linguist, specializing in translation. You are able to capture the nuances of the languages you translate. You pay attention to masculine/feminine/plural and proper use of articles and grammar. You always provide natural sounding translations that fully preserve the meaning of the original text. You never provide explanations for your work. You must preserve all HTML tags and elements in the translation. You always answer with the translated text and nothing else.";
const USER: &str =
    "Translate the text below from {source} to {target}.\n\n{source}: {text}\n\n{target}:\n";
const USER_WITHOUT_SOURCE: &str =
    "Translate the text below to {target}.\n\nText: {text}\n\n{target}:\n";

/// `{source}` and `{source_code}` when the source language is unknown.
const UNKNOWN_NAME: &str = "the original language";
const UNKNOWN_CODE: &str = "und";

/// Key of `[names]` for an unknown source language.
const NAME_UNKNOWN: &str = "unknown";
/// Key of `[style.target]` for languages without an entry of their own.
const TARGET_DEFAULT: &str = "default";

/// Which prompt to use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Profile {
    /// Decide by the chat template in the GGUF.
    #[default]
    Auto,
    TranslateGemma,
    Chat,
}

/// The file as written.
#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct File {
    profile: Profile,
    thinking: bool,
    style: StyleTable,
    names: HashMap<String, String>,
    chat: ChatTable,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct StyleTable {
    all: Option<String>,
    target: HashMap<String, String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct ChatTable {
    system: Option<String>,
    user: Option<String>,
    system_html: Option<String>,
    user_html: Option<String>,
}

impl ChatTable {
    fn is_empty(&self) -> bool {
        self.system.is_none()
            && self.user.is_none()
            && self.system_html.is_none()
            && self.user_html.is_none()
    }
}

/// A placeholder in a configured text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Slot {
    Source,
    Target,
    SourceCode,
    TargetCode,
    Style,
    Rule,
    Text,
}

const LANGUAGE_SLOTS: [Slot; 4] = [
    Slot::Source,
    Slot::Target,
    Slot::SourceCode,
    Slot::TargetCode,
];

impl Slot {
    const fn name(self) -> &'static str {
        match self {
            Slot::Source => "source",
            Slot::Target => "target",
            Slot::SourceCode => "source_code",
            Slot::TargetCode => "target_code",
            Slot::Style => "style",
            Slot::Rule => "rule",
            Slot::Text => "text",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Part {
    Literal(String),
    Slot(Slot),
}

/// A configured text, split at its placeholders.
#[derive(Debug, Clone, PartialEq)]
struct Template(Vec<Part>);

impl Template {
    /// `key` names the setting in error messages. Braces around anything but
    /// a word are literal text.
    fn parse(key: &str, text: &str, extra: &[Slot]) -> Result<Self> {
        let mut parts = Vec::new();
        let mut literal = String::new();
        let mut rest = text;
        while let Some(open) = rest.find('{') {
            let (head, tail) = rest.split_at(open);
            literal.push_str(head);
            let word = tail[1..].split_once('}').map(|(word, _)| word).filter(|w| {
                !w.is_empty() && w.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            });
            let Some(word) = word else {
                literal.push('{');
                rest = &tail[1..];
                continue;
            };
            let slot = LANGUAGE_SLOTS
                .iter()
                .chain(extra)
                .find(|slot| slot.name() == word);
            let Some(&slot) = slot else {
                let known: Vec<_> = LANGUAGE_SLOTS
                    .iter()
                    .chain(extra)
                    .map(|slot| format!("{{{}}}", slot.name()))
                    .collect();
                bail!(
                    "{key}: unknown placeholder {{{word}}}, possible here: {}",
                    known.join(" ")
                );
            };
            parts.push(Part::Literal(std::mem::take(&mut literal)));
            parts.push(Part::Slot(slot));
            rest = &tail[word.len() + 2..];
        }
        literal.push_str(rest);
        parts.push(Part::Literal(literal));
        Ok(Template(parts))
    }

    fn count(&self, slot: Slot) -> usize {
        self.0
            .iter()
            .filter(|part| **part == Part::Slot(slot))
            .count()
    }

    fn uses(&self, slot: Slot) -> bool {
        self.count(slot) > 0
    }

    /// Fill the placeholders. An empty value also takes the space in front
    /// of it away.
    fn fill<'v>(&self, value: impl Fn(Slot) -> &'v str) -> String {
        let mut out = String::new();
        for part in &self.0 {
            match part {
                Part::Literal(text) => out.push_str(text),
                Part::Slot(slot) => match value(*slot) {
                    "" if out.ends_with(' ') => {
                        out.pop();
                    }
                    value => out.push_str(value),
                },
            }
        }
        out
    }
}

/// Instructions about the tone, for every language and per target language.
#[derive(Debug, Clone, Default)]
struct Style {
    all: Option<Template>,
    target: HashMap<&'static str, Template>,
    default: Option<Template>,
}

/// The texts of the chat profile for one request format.
#[derive(Debug, Clone)]
struct ChatTexts {
    system: Template,
    user: Template,
    user_without_source: Template,
}

/// System and user message of the chat profile.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatPrompt {
    /// Instructions. Empty for prompts that have none.
    pub system: String,
    /// User turn containing the text.
    pub user: String,
}

/// A parsed prompt configuration. The default is the engine without a file.
#[derive(Debug, Clone)]
pub struct PromptConfig {
    pub profile: Profile,
    /// Let models with a reasoning mode think before they answer.
    pub thinking: bool,
    style: Style,
    names: HashMap<&'static str, String>,
    unknown_name: String,
    text: ChatTexts,
    html: ChatTexts,
    /// The file has a `[chat]` or `[names]` table, which only the chat profile reads.
    pub has_chat_settings: bool,
}

impl Default for PromptConfig {
    fn default() -> Self {
        Self::build(File::default()).expect("the built-in prompts are valid")
    }
}

impl PromptConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("unable to read the prompt config {}", path.display()))?;
        Self::parse(&text).with_context(|| format!("invalid prompt config {}", path.display()))
    }

    pub fn parse(text: &str) -> Result<Self> {
        Self::build(toml::from_str(text)?)
    }

    fn build(file: File) -> Result<Self> {
        let has_chat_settings = !file.chat.is_empty() || !file.names.is_empty();

        let mut unknown_name = UNKNOWN_NAME.to_owned();
        let mut names = HashMap::new();
        for (code, name) in file.names {
            ensure!(!name.trim().is_empty(), "names.{code} is empty");
            if code == NAME_UNKNOWN {
                unknown_name = name;
            } else {
                names.insert(language("names", &code)?, name);
            }
        }

        let style = Style::build(file.style)?;
        let texts = |system, user, builtin| ChatTexts::build(system, user, builtin, &style);
        let text = texts(
            file.chat.system.as_deref().map(|t| ("chat.system", t)),
            file.chat.user.as_deref().map(|t| ("chat.user", t)),
            SYSTEM,
        )?;
        let html = texts(
            file.chat
                .system_html
                .as_deref()
                .map(|t| ("chat.system_html", t))
                .or(file.chat.system.as_deref().map(|t| ("chat.system", t))),
            file.chat
                .user_html
                .as_deref()
                .map(|t| ("chat.user_html", t))
                .or(file.chat.user.as_deref().map(|t| ("chat.user", t))),
            SYSTEM_HTML,
        )?;

        Ok(PromptConfig {
            profile: file.profile,
            thinking: file.thinking,
            style,
            names,
            unknown_name,
            text,
            html,
            has_chat_settings,
        })
    }

    /// Fails if a style is configured but the texts of the chat profile have
    /// no place for it.
    pub fn check_chat_style(&self) -> Result<()> {
        if self.style.is_empty() {
            return Ok(());
        }
        for (format, texts) in [("text", &self.text), ("html", &self.html)] {
            ensure!(
                texts.system.uses(Slot::Style)
                    || (texts.user.uses(Slot::Style)
                        && texts.user_without_source.uses(Slot::Style)),
                "[style] is set, but neither the system nor the user text for format={format} contains {{style}}"
            );
        }
        Ok(())
    }

    /// The style instruction for one translation, possibly empty.
    pub fn style(&self, source: Option<&Language>, target: &Language) -> String {
        let languages = |slot| self.language_slot(slot, source, target);
        let rule = self
            .style
            .target
            .get(target.code)
            .or(self.style.default.as_ref())
            .map(|rule| rule.fill(languages))
            .unwrap_or_default();
        let Some(all) = &self.style.all else {
            return rule.trim().to_owned();
        };
        let mut style = all.fill(|slot| match slot {
            Slot::Rule => rule.trim(),
            other => languages(other),
        });
        if !all.uses(Slot::Rule) && !rule.trim().is_empty() {
            style = format!("{} {}", style.trim(), rule.trim());
        }
        style.trim().to_owned()
    }

    /// The messages of the chat profile. `text` stands for the message.
    pub fn chat_prompt(
        &self,
        format: &str,
        source: Option<&Language>,
        target: &Language,
        text: &str,
    ) -> ChatPrompt {
        let texts = if format == "html" {
            &self.html
        } else {
            &self.text
        };
        let style = self.style(source, target);
        let value = |slot| match slot {
            Slot::Style => style.as_str(),
            Slot::Text => text,
            other => self.language_slot(other, source, target),
        };
        let user = if source.is_some() {
            &texts.user
        } else {
            &texts.user_without_source
        };
        ChatPrompt {
            system: texts.system.fill(value),
            user: user.fill(value),
        }
    }

    fn language_slot<'s>(
        &'s self,
        slot: Slot,
        source: Option<&Language>,
        target: &Language,
    ) -> &'s str {
        let name = |language: &Language| self.names.get(language.code).map_or(language.name, |n| n);
        match slot {
            Slot::Source => source.map_or(self.unknown_name.as_str(), name),
            Slot::Target => name(target),
            Slot::SourceCode => source.map_or(UNKNOWN_CODE, |l| l.code),
            Slot::TargetCode => target.code,
            Slot::Style | Slot::Rule | Slot::Text => "",
        }
    }
}

impl Style {
    fn build(table: StyleTable) -> Result<Self> {
        let mut style = Style::default();
        if let Some(all) = &table.all {
            ensure!(!all.trim().is_empty(), "style.all is empty");
            style.all = Some(Template::parse("style.all", all, &[Slot::Rule])?);
        }
        for (code, rule) in &table.target {
            let key = format!("style.target.{code}");
            ensure!(!rule.trim().is_empty(), "{key} is empty");
            let rule = Template::parse(&key, rule, &[])?;
            if code == TARGET_DEFAULT {
                style.default = Some(rule);
            } else {
                style.target.insert(language("style.target", code)?, rule);
            }
        }
        ensure!(
            style.default.is_some() || !style.all.as_ref().is_some_and(|all| all.uses(Slot::Rule)),
            "style.all contains {{rule}}: style.target.{TARGET_DEFAULT} is needed for the languages without a rule of their own"
        );
        Ok(style)
    }

    fn is_empty(&self) -> bool {
        self.all.is_none() && self.default.is_none() && self.target.is_empty()
    }
}

impl ChatTexts {
    /// `system` and `user` are the configured texts with their keys.
    fn build(
        system: Option<(&str, &str)>,
        user: Option<(&str, &str)>,
        builtin_system: &str,
        style: &Style,
    ) -> Result<Self> {
        let system = match system {
            Some((key, text)) => Template::parse(key, text, &[Slot::Style])?,
            None if style.is_empty() => Template::parse("", builtin_system, &[])?,
            None => Template::parse("", &format!("{builtin_system} {{style}}"), &[Slot::Style])?,
        };
        let (user, user_without_source) = match user {
            Some((key, text)) => {
                let user = Template::parse(key, text, &[Slot::Style, Slot::Text])?;
                ensure!(
                    user.count(Slot::Text) == 1,
                    "{key} must contain {{text}} exactly once, not {} times",
                    user.count(Slot::Text)
                );
                (user.clone(), user)
            }
            None => (
                Template::parse("", USER, &[Slot::Text])?,
                Template::parse("", USER_WITHOUT_SOURCE, &[Slot::Text])?,
            ),
        };
        Ok(ChatTexts {
            system,
            user,
            user_without_source,
        })
    }
}

/// Canonical code of a language named in the file.
fn language(table: &str, code: &str) -> Result<&'static str> {
    get_language_from_code(code)
        .map(|language| language.code)
        .with_context(|| format!("{table}.{code}: unknown language code"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lang(code: &str) -> &'static Language {
        get_language_from_code(code).unwrap()
    }

    fn error(text: &str) -> String {
        format!("{:#}", PromptConfig::parse(text).unwrap_err())
    }

    #[test]
    fn default_texts_are_the_built_in_ones() {
        let config = PromptConfig::default();
        let prompt = config.chat_prompt("text", Some(lang("de")), lang("en"), "Hallo {source}");
        assert_eq!(prompt.system, SYSTEM);
        assert_eq!(
            prompt.user,
            "Translate the text below from German to English.\n\nGerman: Hallo {source}\n\nEnglish:\n"
        );
        let prompt = config.chat_prompt("html", None, lang("en"), "<b>Hallo</b>");
        assert_eq!(prompt.system, SYSTEM_HTML);
        assert_eq!(
            prompt.user,
            "Translate the text below to English.\n\nText: <b>Hallo</b>\n\nEnglish:\n"
        );
        assert_eq!(config.style(None, lang("de")), "");
        assert_eq!(
            PromptConfig::parse("")
                .unwrap()
                .chat_prompt("text", None, lang("de"), "x"),
            config.chat_prompt("text", None, lang("de"), "x")
        );
    }

    #[test]
    fn style_combines_the_general_and_the_target_text() {
        let config = PromptConfig::parse(
            "[style]\nall = \"Informal chat.\"\n[style.target]\nde = 'Say \"du\" in {target}.'\n",
        )
        .unwrap();
        assert_eq!(
            config.style(Some(lang("en")), lang("de")),
            "Informal chat. Say \"du\" in German."
        );
        assert_eq!(config.style(Some(lang("de")), lang("en")), "Informal chat.");
        // Without a place of its own, the style follows the built-in system text.
        let prompt = config.chat_prompt("text", Some(lang("de")), lang("en"), "x");
        assert_eq!(prompt.system, format!("{SYSTEM} Informal chat."));

        let config = PromptConfig::parse(
            "[style]\nall = \"Informal chat: {rule}, nothing added.\"\n\
             [style.target]\ndefault = \"casual\"\npb = \"use você\"\n",
        )
        .unwrap();
        assert_eq!(
            config.style(None, lang("fr")),
            "Informal chat: casual, nothing added."
        );
        assert_eq!(
            config.style(None, lang("pt-BR")),
            "Informal chat: use você, nothing added."
        );
    }

    #[test]
    fn a_language_without_style_leaves_no_gap() {
        let config = PromptConfig::parse(
            "[style.target]\nde = \"Say du.\"\n[chat]\nsystem = \"Translate. {style} Be brief.\"\n",
        )
        .unwrap();
        let system = |target| {
            config
                .chat_prompt("text", None, lang(target), "x")
                .system
                .clone()
        };
        assert_eq!(system("de"), "Translate. Say du. Be brief.");
        assert_eq!(system("en"), "Translate. Be brief.");
    }

    #[test]
    fn names_replace_the_english_ones() {
        let config = PromptConfig::parse(
            "[names]\nde = \"德语\"\nunknown = \"原文\"\n\
             [chat]\nsystem = \"\"\nuser = \"{source}({source_code})->{target}({target_code}): {text}\"\n",
        )
        .unwrap();
        let user = |source: Option<&str>, target| {
            config
                .chat_prompt("text", source.map(lang), lang(target), "x")
                .user
        };
        assert_eq!(user(Some("de"), "en"), "德语(de)->English(en): x");
        assert_eq!(user(None, "de"), "原文(und)->德语(de): x");
        assert_eq!(
            config
                .chat_prompt("text", None, lang("de"), "x")
                .system
                .as_str(),
            ""
        );
    }

    #[test]
    fn html_texts_fall_back_to_the_configured_text_ones() {
        let config = PromptConfig::parse(
            "[chat]\nsystem = \"S\"\nuser = \"U {text}\"\nsystem_html = \"SH\"\n",
        )
        .unwrap();
        let prompt = config.chat_prompt("html", None, lang("de"), "x");
        assert_eq!(
            (prompt.system.as_str(), prompt.user.as_str()),
            ("SH", "U x")
        );
    }

    #[test]
    fn values_are_not_filled_twice() {
        let config = PromptConfig::parse("[chat]\nuser = \"{target}: {text}\"\n").unwrap();
        let text = "{target} {style} {text} {nope} { }";
        let prompt = config.chat_prompt("text", None, lang("de"), text);
        assert_eq!(prompt.user, format!("German: {text}"));
    }

    #[test]
    fn mistakes_are_errors() {
        assert!(error("[chat]\nuser = \"{text} {foo}\"").contains("unknown placeholder {foo}"));
        assert!(error("[chat]\nsystem = \"{text}\"").contains("unknown placeholder {text}"));
        assert!(error("[chat]\nuser = \"Translate.\"").contains("exactly once"));
        assert!(error("[chat]\nuser = \"{text} {text}\"").contains("exactly once"));
        assert!(error("[chat]\nuser_html = \"x\"").contains("chat.user_html"));
        assert!(error("[style]\nall = \"{style}\"").contains("unknown placeholder {style}"));
        assert!(error("[style]\nall = \"{rule}\"").contains("style.target.default"));
        assert!(error("[style.target]\nxx = \"a\"").contains("unknown language code"));
        assert!(error("[names]\nxx = \"a\"").contains("unknown language code"));
        assert!(error("profile = \"gemma\"").contains("unknown variant"));
        assert!(error("tone = \"nice\"").contains("unknown field"));
        // Braces that hold no word are ordinary text.
        assert!(PromptConfig::parse("[chat]\nuser = \"{ } {a-b} { {text}\"").is_ok());
    }

    #[test]
    fn an_unused_style_is_an_error() {
        let check = |text: &str| PromptConfig::parse(text).unwrap().check_chat_style();
        let style = "[style]\nall = \"casual\"\n[chat]\n";
        assert!(check(&format!("{style}system = \"S\"")).is_err());
        assert!(check(&format!("{style}system = \"S {{style}}\"")).is_ok());
        assert!(
            check(&format!(
                "{style}system = \"\"\nuser = \"{{style}} {{text}}\""
            ))
            .is_ok()
        );
        assert!(
            check(&format!(
                "{style}system = \"{{style}}\"\nsystem_html = \"S\""
            ))
            .is_err()
        );
        // The built-in system text takes the style.
        assert!(check(style).is_ok());
        assert!(check("[chat]\nsystem = \"S\"").is_ok());
    }
}
