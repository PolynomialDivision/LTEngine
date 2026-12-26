//! Model-specific prompt construction.
//!
//! LTEngine talks to two families of models:
//!
//! * **TranslateGemma**: a translation fine-tune of Gemma 3 whose chat template
//!   takes a structured user message (`source_lang_code`, `target_lang_code`,
//!   `text`) and renders Google's own translation instruction. llama.cpp's
//!   built-in template engine cannot express that structure. It only sees
//!   `<start_of_turn>` and falls back to a plain Gemma wrapper. So we render
//!   the Jinja template embedded in the GGUF ourselves with minijinja.
//! * **Generic chat models** (Gemma 3/4, Qwen, …): a system and a user message
//!   rendered through the model's own chat template (`chat_template.rs`). Their
//!   texts come from the prompt config (`prompt_config.rs`).
//!
//! Templates never see the message. They are rendered around a stand-in, and
//! the message goes into the resulting [`Frame`] as it is. All a frame knows
//! about the message is [`Contents`]: which of four fixed variants to use.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow};
use minijinja::{Environment, ErrorKind, context};
use tracing::{info, warn};

use crate::chat_template::{ChatTemplate, SpecialTokens};
use crate::languages::Language;
use crate::prompt_config::{Contents, Profile, PromptConfig};

const TEMPLATE_NAME: &str = "chat";

/// A rendered prompt without its message: what the template puts before and
/// after it. Depends on the languages and the format of a request and on
/// [`Contents`], so there are at most four frames per language pair and
/// format, and none of them holds anything of a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub before: String,
    pub after: String,
}

impl Frame {
    /// Stands for the message while a template is rendered. Private-use
    /// characters keep it apart from any real text.
    pub const TEXT: &'static str = "\u{E000}message\u{E001}";

    /// Cut a prompt that was rendered with [`Frame::TEXT`] as its message.
    pub fn split(rendered: &str) -> Result<Self> {
        let mut parts = rendered.split(Self::TEXT);
        let (Some(before), Some(after), None) = (parts.next(), parts.next(), parts.next()) else {
            return Err(anyhow!(
                "the template does not contain the message exactly once"
            ));
        };
        Ok(Frame {
            before: before.to_owned(),
            after: after.to_owned(),
        })
    }

    /// The complete prompt for a message (without BOS, which the tokenizer
    /// adds). Whitespace around the message is dropped.
    pub fn prompt(&self, text: &str) -> String {
        [&self.before, text.trim(), &self.after].concat()
    }

    /// The prompt ends inside a reasoning block, so the output starts in it.
    pub fn opens_thinking(&self) -> bool {
        self.after.trim_end().ends_with("<think>")
    }
}

/// How the loaded model expects translation requests to be phrased.
#[derive(Debug)]
pub enum PromptFormat {
    /// Native TranslateGemma prompt with explicit language codes.
    TranslateGemma(Box<TranslateGemma>),
    /// Instruction prompt rendered through the model's chat template.
    Chat {
        /// Use a hardcoded Gemma turn format if the GGUF template cannot be
        /// applied. Only safe for models whose architecture is Gemma.
        gemma_fallback: bool,
    },
}

impl PromptFormat {
    /// Pick the prompt format from GGUF metadata.
    pub fn detect(architecture: Option<&str>, chat_template: Option<&str>) -> Self {
        if let Some(template) = chat_template.filter(|t| is_translategemma_template(t)) {
            match TranslateGemma::from_template(template) {
                Ok(tg) => return PromptFormat::TranslateGemma(Box::new(tg)),
                Err(err) => tracing::warn!(
                    "GGUF looks like TranslateGemma but its chat template could not be compiled ({err:#}); \
                     using the built-in TranslateGemma prompt"
                ),
            }
            return PromptFormat::TranslateGemma(Box::new(TranslateGemma::builtin()));
        }

        PromptFormat::Chat {
            gemma_fallback: architecture.is_some_and(|a| a.starts_with("gemma")),
        }
    }

    /// Short human-readable name for logs.
    pub fn name(&self) -> &'static str {
        match self {
            PromptFormat::TranslateGemma(tg) if tg.env.is_some() => {
                "translategemma (GGUF template)"
            }
            PromptFormat::TranslateGemma(_) => "translategemma (built-in template)",
            PromptFormat::Chat { .. } => "generic chat",
        }
    }

    /// Whether HTML must be translated as Markdown. TranslateGemma has no
    /// HTML instruction and turns tags into Markdown on its own.
    pub fn translates_html_as_markdown(&self) -> bool {
        matches!(self, PromptFormat::TranslateGemma(_))
    }

    /// Whether the model accepts `code` as a source/target language.
    /// Generic chat models are prompted with language names and accept every
    /// language LTEngine knows.
    pub fn supports_language(&self, code: &str) -> bool {
        match self {
            PromptFormat::TranslateGemma(tg) => tg.language_name(code).is_some(),
            PromptFormat::Chat { .. } => true,
        }
    }
}

/// Builds the prompts for the loaded model.
#[derive(Debug)]
pub struct Prompter {
    format: PromptFormat,
    config: PromptConfig,
    /// How a chat model wants its messages; `None` for TranslateGemma.
    chat: Option<ChatTemplate>,
}

impl Prompter {
    /// Pick the prompt for a model and try it, so that a config or template
    /// that does not work stops the engine at startup. `legacy` renders one
    /// user message with llama.cpp's built-in version of the chat template.
    pub fn new(
        config: PromptConfig,
        architecture: Option<&str>,
        template: Option<&str>,
        tokens: SpecialTokens,
        legacy: impl Fn(&str) -> Result<String>,
    ) -> Result<Self> {
        let detected = PromptFormat::detect(architecture, template);
        let is_translategemma = matches!(detected, PromptFormat::TranslateGemma(_));
        let format = match config.profile {
            Profile::TranslateGemma if !is_translategemma => {
                warn!("the prompt config forces the TranslateGemma prompt on another model");
                PromptFormat::TranslateGemma(Box::new(TranslateGemma::builtin()))
            }
            Profile::Chat if is_translategemma => {
                warn!("the prompt config forces the chat prompt on a TranslateGemma model");
                PromptFormat::Chat {
                    gemma_fallback: true,
                }
            }
            _ => detected,
        };

        let chat = match format {
            PromptFormat::TranslateGemma(_) => {
                if config.has_chat_settings {
                    warn!("[chat] and [names] of the prompt config do not apply to TranslateGemma");
                }
                None
            }
            PromptFormat::Chat { gemma_fallback } => {
                config.check_chat_style()?;
                let template =
                    ChatTemplate::new(template, tokens, config.thinking, legacy, gemma_fallback)?;
                info!(template = template.name(), "chat prompt");
                Some(template)
            }
        };

        let prompter = Prompter {
            format,
            config,
            chat,
        };
        prompter.probe().context("the prompt cannot be rendered")?;
        Ok(prompter)
    }

    /// Render every kind of request once.
    fn probe(&self) -> Result<()> {
        let language = |code| {
            crate::languages::get_language_from_code(code)
                .ok_or_else(|| anyhow!("no language {code}"))
        };
        let (source, target) = (language("en")?, language("de")?);
        let mut opens_thinking = false;
        for format in ["text", "html"] {
            for contents in Contents::ALL {
                let frame = self.frame(Some(source), target, format, contents)?;
                opens_thinking |= frame.opens_thinking();
                if self.chat.is_some() {
                    self.frame(None, target, format, contents)?;
                }
            }
        }
        if opens_thinking && !self.config.thinking {
            warn!("the chat template always opens a reasoning block: expect slow translations");
        }
        Ok(())
    }

    /// The prompt around a message. `source` is `None` when the source
    /// language is unknown.
    pub fn frame(
        &self,
        source: Option<&Language>,
        target: &Language,
        format: &str,
        contents: Contents,
    ) -> Result<Frame> {
        match (&self.format, &self.chat) {
            (PromptFormat::TranslateGemma(tg), _) => {
                let source = source.context("source language is required")?;
                let style = self.config.style(Some(source), target, contents);
                tg.frame(source.code, target.code, &style)
            }
            (PromptFormat::Chat { .. }, Some(template)) => {
                let prompt = self
                    .config
                    .chat_prompt(format, source, target, contents, Frame::TEXT);
                Frame::split(&template.render(&prompt)?)
            }
            (PromptFormat::Chat { .. }, None) => Err(anyhow!("no chat template")),
        }
    }

    /// Whether the model is asked to reason before it answers.
    pub fn thinking(&self) -> bool {
        self.config.thinking && self.chat.is_some()
    }

    /// TranslateGemma's prompt names the source language; chat models can do
    /// without.
    pub fn needs_source(&self) -> bool {
        matches!(self.format, PromptFormat::TranslateGemma(_))
    }

    /// See [`PromptFormat::name`].
    pub fn name(&self) -> &'static str {
        self.format.name()
    }

    /// See [`PromptFormat::translates_html_as_markdown`].
    pub fn translates_html_as_markdown(&self) -> bool {
        self.format.translates_html_as_markdown()
    }

    /// See [`PromptFormat::supports_language`].
    pub fn supports_language(&self, code: &str) -> bool {
        self.format.supports_language(code)
    }
}

/// The TranslateGemma chat template keys its user message on these fields.
fn is_translategemma_template(template: &str) -> bool {
    template.contains("source_lang_code") && template.contains("target_lang_code")
}

/// TranslateGemma prompt renderer.
#[derive(Debug)]
pub struct TranslateGemma {
    /// Compiled GGUF chat template, if the model carries one.
    env: Option<Environment<'static>>,
    /// Language code → English name, as used inside the prompt.
    languages: HashMap<String, String>,
}

impl TranslateGemma {
    /// Compile the chat template shipped in the GGUF.
    pub fn from_template(template: &str) -> Result<Self> {
        let languages = parse_language_map(template);
        if languages.is_empty() {
            return Err(anyhow!("no language map found in chat template"));
        }

        let mut env = Environment::new();
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template_owned(TEMPLATE_NAME, template.to_owned())
            .context("invalid chat template")?;

        let tg = TranslateGemma {
            env: Some(env),
            languages,
        };
        // Fail early (and fall back to the built-in renderer) if the template
        // does not render for a trivial request.
        tg.render("en", "de", "test")
            .context("chat template does not render")?;
        Ok(tg)
    }

    /// Renderer used when the GGUF has no usable template. Produces exactly
    /// what the official template renders.
    pub fn builtin() -> Self {
        TranslateGemma {
            env: None,
            languages: BUILTIN_LANGUAGES
                .iter()
                .map(|&(code, name)| (code.to_owned(), name.to_owned()))
                .collect(),
        }
    }

    /// English language name for a code (`de`, `pt-BR`, `pt_BR`, …).
    pub fn language_name(&self, code: &str) -> Option<&str> {
        self.languages
            .get(&code.replace('_', "-"))
            .map(String::as_str)
    }

    /// Render the complete prompt (without BOS, which the tokenizer adds).
    pub fn render(&self, source: &str, target: &str, text: &str) -> Result<String> {
        Ok(self.frame(source, target, "")?.prompt(text))
    }

    /// The prompt around a message. `style` is an extra instruction, which
    /// the official template has no place for: with one, the built-in copy of
    /// the template is used.
    pub fn frame(&self, source: &str, target: &str, style: &str) -> Result<Frame> {
        let source_name = self
            .language_name(source)
            .ok_or_else(|| anyhow!("language '{source}' is not supported by this model"))?;
        let target_name = self
            .language_name(target)
            .ok_or_else(|| anyhow!("language '{target}' is not supported by this model"))?;

        let Some(env) = self.env.as_ref().filter(|_| style.is_empty()) else {
            return Ok(builtin_frame(
                source,
                source_name,
                target,
                target_name,
                style,
            ));
        };
        let content = context! {
            type => "text",
            source_lang_code => source,
            target_lang_code => target,
            text => Frame::TEXT,
        };
        let messages = vec![context! { role => "user", content => vec![content] }];
        Frame::split(&env.get_template(TEMPLATE_NAME)?.render(context! {
            messages => messages,
            bos_token => "",
            add_generation_prompt => true,
        })?)
    }
}

fn builtin_frame(
    source: &str,
    source_name: &str,
    target: &str,
    target_name: &str,
    style: &str,
) -> Frame {
    let source = source.replace('_', "-");
    let target = target.replace('_', "-");
    let gap = if style.is_empty() { "" } else { " " };
    Frame {
        before: format!(
            "<start_of_turn>user\n\
             You are a professional {source_name} ({source}) to {target_name} ({target}) translator. \
             Your goal is to accurately convey the meaning and nuances of the original {source_name} text \
             while adhering to {target_name} grammar, vocabulary, and cultural sensitivities.{gap}{style}\n\
             Produce only the {target_name} translation, without any additional explanations or commentary. \
             Please translate the following {source_name} text into {target_name}:\n\n\n"
        ),
        after: "<end_of_turn>\n<start_of_turn>model\n".to_owned(),
    }
}

/// Extract `"code": "Name"` pairs from the `{% set languages = {...} %}` block.
fn parse_language_map(template: &str) -> HashMap<String, String> {
    let Some(start) = template.find("set languages") else {
        return HashMap::new();
    };
    let block = &template[start..];
    let block = &block[..block.find('}').unwrap_or(block.len())];

    block
        .lines()
        .filter_map(|line| {
            let (key, value) = line.trim().trim_end_matches(',').split_once(':')?;
            let key = key.trim().strip_prefix('"')?.strip_suffix('"')?;
            let value = value.trim().strip_prefix('"')?.strip_suffix('"')?;
            Some((key.to_owned(), value.to_owned()))
        })
        .collect()
}

/// Language names used by the official template for LTEngine's languages.
const BUILTIN_LANGUAGES: &[(&str, &str)] = &[
    ("ar", "Arabic"),
    ("az", "Azerbaijani"),
    ("bg", "Bulgarian"),
    ("bn", "Bengali"),
    ("ca", "Catalan"),
    ("cs", "Czech"),
    ("da", "Danish"),
    ("de", "German"),
    ("el", "Greek"),
    ("en", "English"),
    ("eo", "Esperanto"),
    ("es", "Spanish"),
    ("et", "Estonian"),
    ("eu", "Basque"),
    ("fa", "Persian"),
    ("fi", "Finnish"),
    ("fr", "French"),
    ("ga", "Irish"),
    ("gl", "Galician"),
    ("he", "Hebrew"),
    ("hi", "Hindi"),
    ("hu", "Hungarian"),
    ("id", "Indonesian"),
    ("it", "Italian"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("lt", "Lithuanian"),
    ("lv", "Latvian"),
    ("ms", "Malay"),
    ("nb", "Norwegian Bokmål"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("pt", "Portuguese"),
    ("pt-BR", "Portuguese"),
    ("ro", "Romanian"),
    ("ru", "Russian"),
    ("sk", "Slovak"),
    ("sl", "Slovenian"),
    ("sq", "Albanian"),
    ("sr", "Serbian"),
    ("sv", "Swedish"),
    ("th", "Thai"),
    ("tl", "Tagalog"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
    ("ur", "Urdu"),
    ("vi", "Vietnamese"),
    ("zh", "Chinese"),
    ("zh-Hans", "Chinese"),
    ("zh-Hant", "Chinese"),
];

#[cfg(test)]
mod tests {
    use super::*;

    const TEMPLATE: &str = include_str!("../tests/fixtures/translategemma_chat_template.jinja");

    #[test]
    fn detects_translategemma_from_gguf_template() {
        let format = PromptFormat::detect(Some("gemma3"), Some(TEMPLATE));
        assert!(matches!(format, PromptFormat::TranslateGemma(ref tg) if tg.env.is_some()));
        for code in ["de", "en", "uk"] {
            assert!(format.supports_language(code), "{code}");
        }
        assert!(!format.supports_language("xx"));
    }

    #[test]
    fn plain_gemma_uses_chat_prompt() {
        let format =
            PromptFormat::detect(Some("gemma3"), Some("{{ bos_token }}<start_of_turn>user"));
        assert!(matches!(
            format,
            PromptFormat::Chat {
                gemma_fallback: true
            }
        ));
        let format = PromptFormat::detect(Some("llama"), None);
        assert!(matches!(
            format,
            PromptFormat::Chat {
                gemma_fallback: false
            }
        ));
    }

    #[test]
    fn gguf_template_renders_native_prompt() {
        let tg = TranslateGemma::from_template(TEMPLATE).unwrap();
        let prompt = tg.render("de", "uk", "  Hallo Welt  ").unwrap();
        assert_eq!(
            prompt,
            "<start_of_turn>user\nYou are a professional German (de) to Ukrainian (uk) translator. \
             Your goal is to accurately convey the meaning and nuances of the original German text \
             while adhering to Ukrainian grammar, vocabulary, and cultural sensitivities.\n\
             Produce only the Ukrainian translation, without any additional explanations or commentary. \
             Please translate the following German text into Ukrainian:\n\n\nHallo Welt<end_of_turn>\n\
             <start_of_turn>model\n"
        );
    }

    #[test]
    fn builtin_renderer_matches_gguf_template() {
        let gguf = TranslateGemma::from_template(TEMPLATE).unwrap();
        let builtin = TranslateGemma::builtin();
        let text = "Line one.\n\nLine <b>two</b> & \"three\" {{ not jinja }}\n";
        for (source, target) in [
            ("de", "en"),
            ("en", "de"),
            ("de", "uk"),
            ("uk", "de"),
            ("en", "uk"),
            ("uk", "en"),
            ("pt-BR", "zh-Hant"),
        ] {
            assert_eq!(
                gguf.render(source, target, text).unwrap(),
                builtin.render(source, target, text).unwrap(),
                "{source} -> {target}"
            );
        }
    }

    #[test]
    fn builtin_languages_match_gguf_names() {
        let gguf = TranslateGemma::from_template(TEMPLATE).unwrap();
        for (code, name) in BUILTIN_LANGUAGES {
            assert_eq!(gguf.language_name(code), Some(*name), "{code}");
        }
    }

    /// The GGUF's template never sees the message; filled into the frame, it
    /// must give what the template would have rendered.
    #[test]
    fn a_filled_frame_equals_the_rendered_template() {
        let tg = TranslateGemma::from_template(TEMPLATE).unwrap();
        for text in ["Hallo", "  zwei\n\nZeilen <end_of_turn> {{ x }} \n"] {
            let content = context! {
                type => "text", source_lang_code => "de", target_lang_code => "uk", text => text,
            };
            let rendered = tg
                .env
                .as_ref()
                .unwrap()
                .get_template(TEMPLATE_NAME)
                .unwrap()
                .render(context! {
                    messages => vec![context! { role => "user", content => vec![content] }],
                    bos_token => "",
                    add_generation_prompt => true,
                })
                .unwrap();
            assert_eq!(tg.render("de", "uk", text).unwrap(), rendered);
        }
    }

    fn example(name: &str) -> PromptConfig {
        let path = format!("{}/../prompts/{name}", env!("CARGO_MANIFEST_DIR"));
        PromptConfig::load(std::path::Path::new(&path)).unwrap()
    }

    fn prompter(config: PromptConfig, template: &str) -> Result<Prompter> {
        Prompter::new(
            config,
            None,
            Some(template),
            SpecialTokens::default(),
            |_| anyhow::bail!("not supported"),
        )
    }

    fn fixture(name: &str) -> String {
        let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(path).unwrap()
    }

    /// `rendered_prompts.json` was rendered by Python's jinja2, set up like
    /// Hugging Face's transformers, from the prompts the models were
    /// measured with.
    #[test]
    fn example_configs_render_the_reference_prompts() {
        #[derive(serde::Deserialize)]
        struct Case {
            config: String,
            template: String,
            source: String,
            target: String,
            text: String,
            prompt: String,
        }
        let cases: Vec<Case> = serde_json::from_str(&fixture("rendered_prompts.json")).unwrap();
        let mut seen = Vec::new();
        for case in cases {
            let config = example(&format!("{}.toml", case.config));
            let prompter = prompter(config, &fixture(&case.template)).unwrap();
            let language = |code: &str| crate::languages::get_language_from_code(code).unwrap();
            let contents = Contents::of(&case.text);
            seen.push((case.config.clone(), contents));
            let frame = prompter
                .frame(
                    Some(language(&case.source)),
                    language(&case.target),
                    "text",
                    contents,
                )
                .unwrap();
            assert_eq!(frame.prompt(&case.text), case.prompt, "{}", case.config);
        }
        for config in ["translategemma", "gemma4", "qingqiu-mt", "index-translate"] {
            for contents in Contents::ALL {
                assert!(seen.contains(&(config.to_owned(), contents)), "{config}");
            }
        }
    }

    /// Models make up what a rule names if the message has nothing like it.
    #[test]
    fn example_configs_name_placeholders_and_emojis_only_when_needed() {
        let language = |code| crate::languages::get_language_from_code(code).unwrap();
        for (name, template) in [
            ("translategemma.toml", TEMPLATE.to_owned()),
            ("gemma4.toml", fixture("gemma4_chat_template.jinja")),
            ("qingqiu-mt.toml", fixture("qwen35_chat_template.jinja")),
            (
                "index-translate.toml",
                fixture("qwen35_chat_template.jinja"),
            ),
        ] {
            let prompter = prompter(example(name), &template).unwrap();
            for target in ["en", "de", "uk", "fr"] {
                for format in ["text", "html"] {
                    for contents in Contents::ALL {
                        let frame = prompter
                            .frame(Some(language("pl")), language(target), format, contents)
                            .unwrap();
                        let text = frame.before + &frame.after;
                        assert_eq!(text.contains("@@"), contents.placeholder, "{name}");
                        let emoji = text.contains("emoji") || text.contains("表情");
                        assert_eq!(emoji, contents.emoji, "{name}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_example_config_loads() {
        let dir = format!("{}/../prompts", env!("CARGO_MANIFEST_DIR"));
        let mut n = 0;
        for entry in std::fs::read_dir(dir).unwrap() {
            let name = entry.unwrap().file_name().into_string().unwrap();
            let config = example(&name);
            let template = match config.profile {
                Profile::TranslateGemma => TEMPLATE.to_owned(),
                _ => fixture("qwen35_chat_template.jinja"),
            };
            prompter(config, &template).unwrap_or_else(|err| panic!("{name}: {err:#}"));
            n += 1;
        }
        assert!(n >= 4);
    }

    #[test]
    fn the_profile_follows_the_model_or_the_config() {
        let config = |text| PromptConfig::parse(text).unwrap();
        let qwen = fixture("qwen35_chat_template.jinja");
        assert!(prompter(config(""), TEMPLATE).unwrap().needs_source());
        assert!(!prompter(config(""), &qwen).unwrap().needs_source());
        let forced = prompter(config("profile = \"translategemma\""), &qwen).unwrap();
        assert!(forced.needs_source() && forced.translates_html_as_markdown());
        // A style nothing uses must not go unnoticed.
        let unused = "[style]\nall = \"casual\"\n[chat]\nsystem = \"S\"";
        assert!(prompter(config(unused), &qwen).is_err());
        assert!(prompter(config(unused), TEMPLATE).is_ok());
    }

    #[test]
    fn a_style_is_part_of_the_translategemma_prompt() {
        let config = PromptConfig::parse("[style.target]\nde = \"Say du.\"").unwrap();
        let prompter = prompter(config, TEMPLATE).unwrap();
        let language = |code| crate::languages::get_language_from_code(code).unwrap();
        let frame = |target| {
            prompter
                .frame(
                    Some(language("en")),
                    language(target),
                    "text",
                    Contents::default(),
                )
                .unwrap()
        };
        assert!(
            frame("de")
                .before
                .contains("cultural sensitivities. Say du.\nProduce only the German")
        );
        let tg = TranslateGemma::from_template(TEMPLATE).unwrap();
        assert_eq!(frame("uk"), tg.frame("en", "uk", "").unwrap());
    }

    #[test]
    fn unsupported_language_is_an_error() {
        let tg = TranslateGemma::builtin();
        assert!(tg.render("de", "tlh", "Hallo").is_err());
    }
}
