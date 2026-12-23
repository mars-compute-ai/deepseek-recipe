//! Encode rendered prompts into token IDs.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use tokenizers::{AddedVocabulary, ModelWrapper, Tokenizer};

/// Plain text longer than this many bytes is cut into pieces of about this
/// size, encoded in parallel with the rest of the batch.
const CUT_BYTES: usize = 16 * 1024;

/// The pre-tokenizer of the V4 and V4.1 `tokenizer.json`, for which
/// [`next_cut`] finds only places where it splits the text anyway.
const CUTTABLE_PRE_TOKENIZER: &str = r##"{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"\\p{N}{1,3}"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[一-龥぀-ゟ゠-ヿ]+"},"behavior":"Isolated","invert":false},{"type":"Split","pattern":{"Regex":"[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}]}"##;

/// An encoder that maps prompt text to model token IDs.
///
/// Implemented for [`PromptTokenizer`]; other tokenizers can implement it to
/// provide token encoding for a prompt encoding.
pub trait TokenizerEncoder: Send + Sync {
    /// Encode `text` into token IDs.
    ///
    /// `special_ranges` are the byte ranges of `text` that hold explicit
    /// special tokens. The caller must pass ranges in ascending order that do
    /// not overlap, lie within `text`, and start and end on `char` boundaries;
    /// [`RenderedPrompt::special_ranges`] meets these conditions.
    ///
    /// The implementation must encode each range as the token ID of its
    /// spelling and the plain text between the ranges without the added
    /// vocabulary, so a special-token spelling in plain text encodes as the
    /// token IDs of its characters. The implementation must add no tokens,
    /// such as a BOS token, beyond those that the text encodes to.
    ///
    /// # Errors
    ///
    /// Returns an error message when the implementation cannot encode `text`.
    ///
    /// [`RenderedPrompt::special_ranges`]: crate::RenderedPrompt::special_ranges
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String>;
}

/// A tokenizer prepared for prompt encoding.
///
/// It holds a copy of the tokenizer without its added vocabulary, which
/// encodes plain text, and the added vocabulary, which supplies special token
/// IDs.
#[derive(Clone)]
pub struct PromptTokenizer {
    plain_tokenizer: Tokenizer,
    added_vocabulary: HashMap<String, u32>,
    /// Whether long plain text may be cut into pieces encoded in parallel:
    /// only for a tokenizer that splits text where [`next_cut`] cuts it, so
    /// the pieces encode to the IDs of the whole text.
    cuts_plain_text: bool,
}

impl PromptTokenizer {
    /// Prepare `tokenizer` for prompt encoding. This clones the tokenizer once.
    pub fn new(tokenizer: &Tokenizer) -> Self {
        let added_vocabulary = tokenizer
            .get_added_vocabulary()
            .get_vocab()
            .iter()
            .map(|(token, &id)| (token.clone(), id))
            .collect();
        let mut plain_tokenizer = tokenizer.clone();
        plain_tokenizer.with_added_vocabulary(AddedVocabulary::new());
        let cuts_plain_text = splits_where_cut(&plain_tokenizer);
        Self {
            plain_tokenizer,
            added_vocabulary,
            cuts_plain_text,
        }
    }

    fn special_token_id(&self, token: &str) -> Result<u32, String> {
        self.added_vocabulary
            .get(token)
            .copied()
            .ok_or_else(|| format!("special token {token:?} is not in the added vocabulary"))
    }
}

impl TokenizerEncoder for PromptTokenizer {
    /// Encode the plain text regions as one batch with the tokenizer without
    /// its added vocabulary, and each special range as the added-vocabulary
    /// token ID of its spelling. The batch runs in parallel unless the
    /// `TOKENIZERS_PARALLELISM` environment variable disables it. With the V4
    /// and V4.1 tokenizers, a region longer than 16 KiB goes into the batch
    /// as pieces cut where the pre-tokenizer splits anyway, so one long
    /// message is encoded in parallel too, to the same IDs. The
    /// tokenizer adds no tokens, such as a BOS token, beyond those that the
    /// text encodes to, provided that it has no padding configured.
    ///
    /// # Errors
    ///
    /// Returns an error message when the tokenizer fails to encode a plain
    /// text region or the spelling of a special range is not in the added
    /// vocabulary.
    ///
    /// # Panics
    ///
    /// Panics if a range starts before the end of the previous range, ends
    /// before it starts, extends past the end of `text`, or does not start and
    /// end on `char` boundaries.
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        // The plain region before each special range, then the one after the
        // last range; a region can be empty.
        let mut regions = Vec::with_capacity(special_ranges.len() + 1);
        let mut start = 0;
        for range in special_ranges {
            regions.push(&text[start..range.start]);
            start = range.end;
        }
        regions.push(&text[start..]);
        // The regions' pieces in order, and how many pieces each region has.
        let mut pieces = Vec::with_capacity(regions.len());
        let mut piece_counts = Vec::with_capacity(regions.len());
        for region in regions {
            let before = pieces.len();
            if self.cuts_plain_text {
                push_pieces(region, CUT_BYTES, &mut pieces);
            } else {
                pieces.push(region);
            }
            piece_counts.push(pieces.len() - before);
        }
        let encodings = self
            .plain_tokenizer
            .encode_batch_fast(pieces, false)
            .map_err(|error| error.to_string())?;

        let mut ids = Vec::new();
        let mut encodings = encodings.iter();
        let mut piece_counts = piece_counts.into_iter();
        for range in special_ranges {
            let count = piece_counts.next().unwrap_or(0);
            for encoding in encodings.by_ref().take(count) {
                ids.extend_from_slice(encoding.get_ids());
            }
            ids.push(self.special_token_id(&text[range.clone()])?);
        }
        for encoding in encodings {
            ids.extend_from_slice(encoding.get_ids());
        }
        Ok(ids)
    }
}

/// Whether `tokenizer` splits text where [`next_cut`] cuts it, so that the
/// pieces encode to the IDs of the whole: the V4 and V4.1 pre-tokenizer, no
/// normalization, a BPE model without dropout, and no padding or truncation.
/// BPE encodes each pre-token on its own, and none of the pre-tokenizer's
/// patterns looks at text before the place where its match starts.
fn splits_where_cut(tokenizer: &Tokenizer) -> bool {
    let Ok(cuttable) = serde_json::from_str::<serde_json::Value>(CUTTABLE_PRE_TOKENIZER) else {
        return false;
    };
    let is_pre_tokenizer_cuttable = tokenizer
        .get_pre_tokenizer()
        .and_then(|pre_tokenizer| serde_json::to_value(pre_tokenizer).ok())
        .is_some_and(|pre_tokenizer| pre_tokenizer == cuttable);
    let is_unnormalized = tokenizer.get_normalizer().is_none_or(|normalizer| {
        serde_json::to_value(normalizer).ok()
            == Some(serde_json::json!({"type": "Sequence", "normalizers": []}))
    });
    is_pre_tokenizer_cuttable
        && is_unnormalized
        && matches!(tokenizer.get_model(), ModelWrapper::BPE(bpe) if bpe.dropout.is_none())
        && tokenizer.get_padding().is_none()
        && tokenizer.get_truncation().is_none()
}

/// Whether `c` is in the V4 pre-tokenizer's CJK class `[一-龥぀-ゟ゠-ヿ]`.
fn is_cjk(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FA5}' | '\u{3040}'..='\u{309F}' | '\u{30A0}'..='\u{30FF}')
}

/// The first byte offset at or after `from` where the V4 pre-tokenizer
/// splits `text` whatever precedes and follows that place, or `None` if there
/// is none before the end:
///
/// - before a space between two ASCII letters: the letters before it end a
///   match there, and the space starts the match of the word after it
///   whatever came before;
/// - at the start of a run of the CJK class after a character outside it:
///   the class's runs are split out before the last pattern applies.
///
/// No cut falls inside a run of digits, which are grouped in threes from its
/// start.
fn next_cut(text: &str, from: usize) -> Option<usize> {
    let mut at = from;
    while !text.is_char_boundary(at) {
        at += 1;
    }
    let mut previous = text[..at].chars().next_back()?;
    let mut rest = text[at..].char_indices().peekable();
    while let Some((offset, current)) = rest.next() {
        let is_cut = if current == ' ' {
            previous.is_ascii_alphabetic()
                && rest
                    .peek()
                    .is_some_and(|&(_, next)| next.is_ascii_alphabetic())
        } else {
            is_cjk(current) && !is_cjk(previous)
        };
        if is_cut {
            return Some(at + offset);
        }
        previous = current;
    }
    None
}

/// Push `text` onto `pieces`, cut at [`next_cut`] into pieces of at least
/// `target` bytes where it can be. The pieces joined are `text`.
fn push_pieces<'t>(text: &'t str, target: usize, pieces: &mut Vec<&'t str>) {
    let mut start = 0;
    while text.len() - start > target {
        let Some(cut) = next_cut(text, start + target) else {
            break;
        };
        pieces.push(&text[start..cut]);
        start = cut;
    }
    pieces.push(&text[start..]);
}

impl<T: TokenizerEncoder + ?Sized> TokenizerEncoder for Arc<T> {
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        (**self).encode_ids(text, special_ranges)
    }
}

#[cfg(test)]
mod tests {
    use tokenizers::normalizers::unicode::NFC;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::{PaddingParams, TruncationParams};

    use super::*;

    fn tokenizer(version: &str) -> Tokenizer {
        let path = format!(
            "{}/../static/tokenizers/{version}/tokenizer.json",
            env!("CARGO_MANIFEST_DIR")
        );
        Tokenizer::from_file(path).expect("the tokenizer loads")
    }

    fn plain_ids(prompt: &PromptTokenizer, text: &str) -> Vec<u32> {
        prompt
            .plain_tokenizer
            .encode_fast(text, false)
            .expect("plain text encodes")
            .get_ids()
            .to_vec()
    }

    /// Characters that meet each pattern of the pre-tokenizer at and around
    /// the places it may be cut: ASCII letters and spaces (the space cut),
    /// both ends of the CJK class and characters just outside it (the CJK
    /// cut), digits of several scripts, marks, punctuation and symbols, line
    /// breaks and other whitespace, and characters of four UTF-8 bytes.
    const ALPHABET: &str = "aaaaabbbcdeeefghiklmnoooprsstuuyzAZQX          \
        的是了人在大中国一龥\u{9FA6}\u{4DFF}\u{3040}ぁゟ゠アヿ\u{3100}한국ㄱ\
        0123456789١٢٣\u{0301}\u{0308}é,.;:!?'\"()[]{}-_/\\@#$%^&*+=<>|~`\
        ，。！？、「」\r\n\n\t\u{00A0}\u{3000}\u{200B}😀🚀";

    /// A deterministic xorshift stream.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn text(&mut self, alphabet: &[char], length: usize) -> String {
            (0..length)
                .map(|_| alphabet[(self.next() % alphabet.len() as u64) as usize])
                .collect()
        }
    }

    #[test]
    fn pieces_encode_to_the_ids_of_the_whole_text() {
        let alphabet: Vec<char> = ALPHABET.chars().collect();
        for version in ["v4", "v41"] {
            let prompt = PromptTokenizer::new(&tokenizer(version));
            assert!(prompt.cuts_plain_text, "{version}");
            let mut stream = Stream(0x9E37_79B9_7F4A_7C15);
            let mut cuts = 0;
            for _ in 0..400 {
                let length = 20 + (stream.next() % 1500) as usize;
                let text = stream.text(&alphabet, length);
                let whole = plain_ids(&prompt, &text);
                // a target of one byte cuts at every place next_cut finds
                for target in [1, 7, 64, 500] {
                    let mut pieces = Vec::new();
                    push_pieces(&text, target, &mut pieces);
                    assert_eq!(pieces.concat(), text);
                    cuts += pieces.len() - 1;
                    let ids: Vec<u32> = pieces
                        .iter()
                        .flat_map(|piece| plain_ids(&prompt, piece))
                        .collect();
                    assert_eq!(ids, whole, "{version}: {text:?} cut every {target} bytes");
                }
            }
            assert!(cuts > 10_000, "{version}: only {cuts} cuts were tried");
        }
    }

    #[test]
    fn cuts_fall_only_where_the_pre_tokenizer_splits_anyway() {
        assert_eq!(next_cut("ab cd", 1), Some(2));
        assert_eq!(next_cut("ab 1d ef", 1), Some(5));
        assert_eq!(next_cut("ab  cd", 1), None);
        assert_eq!(next_cut("1 2 3", 1), None);
        assert_eq!(next_cut("ab cd", 3), None);
        assert_eq!(next_cut("x中文", 1), Some(1));
        assert_eq!(next_cut("中文字", 1), None);
        assert_eq!(next_cut("，中", 1), Some(3));
        assert_eq!(next_cut("é中", 1), Some(2));
        assert_eq!(next_cut("", 0), None);
    }

    #[test]
    fn a_long_message_encodes_in_pieces_to_the_same_ids() {
        let prompt = PromptTokenizer::new(&tokenizer("v41"));
        let whole = PromptTokenizer {
            cuts_plain_text: false,
            ..prompt.clone()
        };
        let mut stream = Stream(7);
        let words: Vec<&str> =
            "the model reads a long prompt 数据 推理 请求，用户 2026 3.14 (x) [1],\n"
                .split(' ')
                .collect();
        let mut long = String::new();
        while long.len() < 300 * 1024 {
            long.push_str(words[(stream.next() % words.len() as u64) as usize]);
            long.push(' ');
        }
        let special = prompt
            .added_vocabulary
            .keys()
            .next()
            .expect("the tokenizer has special tokens")
            .clone();
        let short = "a short turn";
        let text = format!("{long}{special}{short}{special}{long}{special}");
        let mut special_ranges = Vec::new();
        for start in [long.len(), 2 * long.len() + short.len() + special.len()] {
            special_ranges.push(start..start + special.len());
        }
        let end = text.len();
        special_ranges.push(end - special.len()..end);
        let mut pieces = Vec::new();
        push_pieces(&long, CUT_BYTES, &mut pieces);
        assert!(pieces.len() >= 18, "{} pieces", pieces.len());
        assert_eq!(
            prompt.encode_ids(&text, &special_ranges),
            whole.encode_ids(&text, &special_ranges)
        );
    }

    #[test]
    fn other_tokenizers_are_never_cut() {
        let mut other_pre_tokenizer = tokenizer("v41");
        other_pre_tokenizer.with_pre_tokenizer(Some(Whitespace));
        let mut normalized = tokenizer("v41");
        normalized
            .with_normalizer(Some(NFC))
            .expect("the normalizer is set");
        let mut dropout = tokenizer("v41");
        let ModelWrapper::BPE(mut bpe) = dropout.get_model().clone() else {
            panic!("the V4.1 tokenizer is BPE");
        };
        bpe.dropout = Some(0.1);
        dropout.with_model(bpe);
        let mut padded = tokenizer("v41");
        padded.with_padding(Some(PaddingParams::default()));
        let mut truncated = tokenizer("v41");
        truncated
            .with_truncation(Some(TruncationParams::default()))
            .expect("the truncation is set");
        for (name, other) in [
            ("pre-tokenizer", other_pre_tokenizer),
            ("normalizer", normalized),
            ("dropout", dropout),
            ("padding", padded),
            ("truncation", truncated),
        ] {
            assert!(!PromptTokenizer::new(&other).cuts_plain_text, "{name}");
        }
    }
}
