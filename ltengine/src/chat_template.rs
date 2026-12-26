//! Turns a system and a user message into the prompt of a chat model.
//!
//! The template in the GGUF is rendered with minijinja. llama.cpp's own
//! `llama_chat_apply_template` is not a Jinja engine: it recognises a list of
//! known templates and cannot pass `enable_thinking`. It stays as the
//! fallback for templates minijinja cannot render, with the instructions
//! merged into the user turn.

use anyhow::{Context, Result, ensure};
use minijinja::{Environment, ErrorKind, context};
use tracing::warn;

use crate::prompt::Frame;
use crate::prompt_config::ChatPrompt;

const TEMPLATE_NAME: &str = "chat";

/// Tokens of the model that a template may want to write itself.
#[derive(Debug, Clone, Default)]
pub struct SpecialTokens {
    pub bos: String,
    pub eos: String,
    /// The tokenizer puts the BOS token in front of every prompt.
    pub adds_bos: bool,
}

/// How a chat model wants its messages.
#[derive(Debug)]
pub enum ChatTemplate {
    /// The template of the GGUF.
    Jinja {
        env: Box<Environment<'static>>,
        tokens: SpecialTokens,
        thinking: bool,
        /// The template takes a system message.
        system_role: bool,
    },
    /// Fixed text around a single user turn.
    UserTurn {
        head: String,
        tail: String,
        /// Whitespace at the ends of the turn is dropped.
        trims: bool,
        name: &'static str,
    },
}

impl ChatTemplate {
    /// Pick the first way that works: the GGUF's template, llama.cpp's
    /// built-in version of it (`legacy` renders one user message with it),
    /// then the Gemma turn format if the model is a Gemma.
    pub fn new(
        template: Option<&str>,
        tokens: SpecialTokens,
        thinking: bool,
        legacy: impl Fn(&str) -> Result<String>,
        gemma_fallback: bool,
    ) -> Result<Self> {
        let jinja = template
            .context("the GGUF has no chat template")
            .and_then(|template| Self::jinja(template, tokens, thinking));
        let err = match jinja {
            Ok(jinja) => return Ok(jinja),
            Err(err) => err,
        };
        warn!(
            "the chat template of the GGUF cannot be rendered ({err:#}); \
             falling back to a single user turn, which cannot switch thinking off"
        );
        match Self::user_turn(legacy) {
            Ok(turn) => Ok(turn),
            Err(_) if gemma_fallback => Ok(ChatTemplate::UserTurn {
                head: "<start_of_turn>user\n".to_owned(),
                tail: "<end_of_turn>\n<start_of_turn>model\n".to_owned(),
                trims: false,
                name: "built-in Gemma turns",
            }),
            Err(legacy) => Err(err.context(format!(
                "no usable chat template (llama.cpp's own: {legacy:#})"
            ))),
        }
    }

    /// Compile the GGUF's template and try it.
    fn jinja(template: &str, tokens: SpecialTokens, thinking: bool) -> Result<Self> {
        let mut env = Environment::new();
        // What Hugging Face's and llama.cpp's renderers set.
        env.set_trim_blocks(true);
        env.set_lstrip_blocks(true);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.add_function(
            "raise_exception",
            |msg: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(ErrorKind::InvalidOperation, msg))
            },
        );
        env.add_template_owned(TEMPLATE_NAME, template.to_owned())
            .context("invalid chat template")?;

        let with_system = |system_role| ChatTemplate::Jinja {
            env: Box::new(env.clone()),
            tokens: tokens.clone(),
            thinking,
            system_role,
        };
        // Some templates have no system role: they raise an error or leave
        // the system message out.
        let native = with_system(true);
        let template = if native.probe().is_ok() {
            native
        } else {
            let merged = with_system(false);
            merged.probe()?;
            merged
        };
        Ok(template)
    }

    /// Learn from llama.cpp's renderer what it puts around a user message.
    fn user_turn(legacy: impl Fn(&str) -> Result<String>) -> Result<Self> {
        let frame = Frame::split(&legacy(Frame::TEXT)?)?;
        let padded = Frame::split(&legacy(&format!(" {} ", Frame::TEXT))?)?;
        let trims = padded == frame;
        ensure!(
            trims
                || (padded.before == format!("{} ", frame.before)
                    && padded.after == format!(" {}", frame.after)),
            "the template changes the message"
        );
        Ok(ChatTemplate::UserTurn {
            head: frame.before,
            tail: frame.after,
            trims,
            name: "llama.cpp's built-in template",
        })
    }

    /// Both messages must come out exactly once and in order.
    fn probe(&self) -> Result<()> {
        let rendered = self.render(&ChatPrompt {
            system: "SYSTEM-PROBE".to_owned(),
            user: format!("Translate:\n{}", Frame::TEXT),
        })?;
        let frame = Frame::split(&rendered)?;
        ensure!(
            frame.before.matches("SYSTEM-PROBE").count() == 1
                && !frame.after.contains("SYSTEM-PROBE"),
            "the template drops the system message"
        );
        Ok(())
    }

    /// The prompt for these messages, without the BOS token if the tokenizer
    /// adds it.
    pub fn render(&self, prompt: &ChatPrompt) -> Result<String> {
        let system = prompt.system.trim();
        let merged = || {
            if system.is_empty() {
                prompt.user.clone()
            } else {
                format!("{system}\n\n{}", prompt.user)
            }
        };
        match self {
            ChatTemplate::Jinja {
                env,
                tokens,
                thinking,
                system_role,
            } => {
                let messages = if *system_role && !system.is_empty() {
                    vec![
                        context! { role => "system", content => system },
                        context! { role => "user", content => prompt.user },
                    ]
                } else {
                    vec![context! { role => "user", content => merged() }]
                };
                let rendered = env.get_template(TEMPLATE_NAME)?.render(context! {
                    messages => messages,
                    add_generation_prompt => true,
                    enable_thinking => thinking,
                    bos_token => tokens.bos,
                    eos_token => tokens.eos,
                })?;
                if tokens.adds_bos
                    && !tokens.bos.is_empty()
                    && let Some(rest) = rendered.strip_prefix(&tokens.bos)
                {
                    return Ok(rest.to_owned());
                }
                Ok(rendered)
            }
            ChatTemplate::UserTurn {
                head, tail, trims, ..
            } => {
                let user = merged();
                let user = if *trims { user.trim() } else { &user };
                Ok(format!("{head}{user}{tail}"))
            }
        }
    }

    /// Short description for logs.
    pub fn name(&self) -> &'static str {
        match self {
            ChatTemplate::Jinja {
                system_role: true, ..
            } => "GGUF template with a system message",
            ChatTemplate::Jinja { .. } => "GGUF template, instructions in the user turn",
            ChatTemplate::UserTurn { name, .. } => name,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GEMMA4: &str = include_str!("../tests/fixtures/gemma4_chat_template.jinja");
    const QWEN35: &str = include_str!("../tests/fixtures/qwen35_chat_template.jinja");
    /// Shortened from Gemma 3: the system text goes into the user turn.
    const GEMMA3: &str = "{{ bos_token }}{%- if messages[0]['role'] == 'system' -%}\
        {%- set prefix = messages[0]['content'] + '\n\n' -%}{%- set loop_messages = messages[1:] -%}\
        {%- else -%}{%- set prefix = '' -%}{%- set loop_messages = messages -%}{%- endif -%}\
        {%- for message in loop_messages -%}{{ '<start_of_turn>' + message['role'] + '\n' + prefix }}\
        {{ message['content'] | trim }}{{ '<end_of_turn>\n' }}{%- endfor -%}\
        {%- if add_generation_prompt -%}{{ '<start_of_turn>model\n' }}{%- endif -%}";
    /// Shortened from Gemma 2.
    const NO_SYSTEM_ROLE: &str = "{{ bos_token }}{% if messages[0]['role'] == 'system' %}\
        {{ raise_exception('System role not supported') }}{% endif %}\
        {% for message in messages %}{{ '[' + message['role'] + ']' + message['content'] | trim }}{% endfor %}";

    fn no_legacy(_: &str) -> Result<String> {
        anyhow::bail!("not supported")
    }

    fn template(source: &str, thinking: bool) -> ChatTemplate {
        let tokens = SpecialTokens {
            bos: "<bos>".into(),
            eos: "<eos>".into(),
            adds_bos: true,
        };
        ChatTemplate::new(Some(source), tokens, thinking, no_legacy, false).unwrap()
    }

    fn prompt(system: &str, user: &str) -> ChatPrompt {
        ChatPrompt {
            system: system.into(),
            user: user.into(),
        }
    }

    #[test]
    fn thinking_is_off_unless_asked_for() {
        let messages = prompt("S", "U");
        assert_eq!(
            template(GEMMA4, false).render(&messages).unwrap(),
            "<|turn>system\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        );
        assert_eq!(
            template(GEMMA4, true).render(&messages).unwrap(),
            "<|turn>system\n<|think|>\nS<turn|>\n<|turn>user\nU<turn|>\n<|turn>model\n"
        );
        let qwen = template(QWEN35, false).render(&messages).unwrap();
        assert_eq!(
            qwen,
            "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nU<|im_end|>\n\
             <|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert!(
            template(QWEN35, true)
                .render(&messages)
                .unwrap()
                .ends_with("<think>\n")
        );
    }

    #[test]
    fn an_empty_system_text_sends_no_system_message() {
        let rendered = template(QWEN35, false).render(&prompt(" ", "U")).unwrap();
        assert!(
            rendered.starts_with("<|im_start|>user\nU<|im_end|>"),
            "{rendered}"
        );
    }

    /// Gemma 3 got the instructions merged into the user turn before the
    /// GGUF's own template was used; its prompt must not have changed.
    #[test]
    fn gemma3_keeps_its_prompt() {
        let template = template(GEMMA3, false);
        assert_eq!(
            template
                .render(&prompt("System.", "Translate.\n\nGerman: x\n\nEnglish:\n"))
                .unwrap(),
            "<start_of_turn>user\nSystem.\n\nTranslate.\n\nGerman: x\n\nEnglish:<end_of_turn>\n\
             <start_of_turn>model\n"
        );
    }

    #[test]
    fn templates_without_a_system_role_get_it_in_the_user_turn() {
        let template = template(NO_SYSTEM_ROLE, false);
        assert_eq!(template.render(&prompt("S", "U")).unwrap(), "[user]S\n\nU");
        assert!(template.name().contains("user turn"));
    }

    #[test]
    fn unusable_templates_fall_back() {
        let new = |source, legacy: fn(&str) -> Result<String>, gemma| {
            ChatTemplate::new(source, SpecialTokens::default(), false, legacy, gemma)
        };
        let broken = Some("{% if %}");
        let drops_the_message = Some("{{ messages[0]['role'] }}");

        let legacy = new(broken, |user| Ok(format!("<u>{}</u>", user.trim())), true).unwrap();
        assert_eq!(
            legacy.render(&prompt("S", "U\n")).unwrap(),
            "<u>S\n\nU</u>",
            "whitespace is dropped where llama.cpp's template does it"
        );
        let legacy = new(drops_the_message, |user| Ok(format!("<u>{user}</u>")), true).unwrap();
        assert_eq!(
            legacy.render(&prompt("S", "U\n")).unwrap(),
            "<u>S\n\nU\n</u>"
        );
        let gemma = new(None, no_legacy, true).unwrap();
        assert_eq!(
            gemma.render(&prompt("S", "U")).unwrap(),
            "<start_of_turn>user\nS\n\nU<end_of_turn>\n<start_of_turn>model\n"
        );
        assert!(new(broken, no_legacy, false).is_err());
    }
}
