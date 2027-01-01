"""The grammar of a forced tool call: what its JSON strings allow, and how long xgrammar takes inside one."""

import random
import re
import time

import pytest
import xgrammar
from deepinfer_server.forced_tools import ForcedParameter
from deepinfer_server.forced_tools import ForcedTool
from deepinfer_server.forced_tools import ForcedToolChoice
from test_guards import TOKENIZER
from test_guards import TOKENIZER_PATH

DSML = ForcedToolChoice.DSML
END_OF_SENTENCE = "<｜end▁of▁sentence｜>"
# what JSON allows between a string's quotes
JSON_STRING_BODY = re.compile(r'(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*')
CLOSING_TAG_START = f"</{DSML}"[:3]


def grammar(value_rule: str) -> str:
    """The grammar of a forced call to one tool with one required parameter, `value`, of the given value rule."""
    tool = ForcedTool("pick", [ForcedParameter("value", value_rule, True)], False)
    return ForcedToolChoice(b"", [tool], False).grammar()


def call(value: str) -> tuple[str, str]:
    """The call block before and after a JSON `value` of the parameter."""
    before = f'\n\n<{DSML} calls>\n<{DSML} invoke name="pick">\n<{DSML} parameter name="value" string="false">'
    return before, f"{value}</{DSML} parameter>\n</{DSML} invoke>\n</{DSML} calls>"


@pytest.fixture(scope="module")
def compiler() -> xgrammar.GrammarCompiler:
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH), eos_token=END_OF_SENTENCE)
    return xgrammar.GrammarCompiler(xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer)))


def list_strings() -> list[str]:
    """Strings of letters, escapes good and bad, quotes, control letters and pieces of the closing tag."""
    parts = ["a", "é", " ", "<", "/", "｜", '"', "\\", '\\"', "\\n", "\\/", "\\u00e9", "\\u12", "\\x", "\x01", "}"]
    rnd = random.Random(54)
    list_random = ["".join(rnd.choice(parts) for _ in range(rnd.randint(0, 16))) for _ in range(1500)]
    return ["", "a<b</c", "</", "<", "</｜", "<</｜x", "</</｜", "<\\/｜", '\\"', '"', "\\x", "\x01", *list_random]


@pytest.mark.parametrize("value_rule", ["object_value", "any_value", "array_value"])
def test_a_json_string_holds_what_json_allows_but_the_closing_tag(compiler, value_rule: str) -> None:
    """Inside a JSON value a string takes what JSON allows in any order, "<" and "/" too, but not "</｜": the closing
    tag the parser cuts at. An escape counts as one letter, so "<\\/｜" passes."""
    matcher = xgrammar.GrammarMatcher(compiler.compile_grammar(grammar(value_rule)))
    [end_id] = TOKENIZER.encode(END_OF_SENTENCE)
    for text in list_strings():
        value = f'{{"k": "{text}"}}' if value_rule != "array_value" else f'["{text}", "b"]'
        before, after = call(value)
        matcher.reset()
        is_allowed = matcher.accept_string(before + after) and matcher.accept_token(end_id)
        assert is_allowed == (JSON_STRING_BODY.fullmatch(text) is not None and CLOSING_TAG_START not in text), text


def test_xgrammar_is_quick_inside_a_json_string(compiler) -> None:
    """A mask inside a JSON string took xgrammar ~50 ms when the string's rules could end empty and named their letters
    in rules of their own (six masks an engine step, so ~300 ms a step for every request in the engine); now it takes
    about what a mask in a text value takes. The bound leaves room for a slow machine."""
    compiled = compiler.compile_grammar(grammar("object_value"))
    matcher = xgrammar.GrammarMatcher(compiled)
    before, _ = call("")
    words = "The report lists each shipment by date, origin and destination, with the weight in kilograms. " * 8
    list_tokens = TOKENIZER.encode(before + '{"k": "') + TOKENIZER.encode(words)[:200]
    bitmask = xgrammar.allocate_token_bitmask(1, compiled.tokenizer_info.vocab_size)
    list_seconds = []
    for index, token in enumerate(list_tokens):
        started = time.perf_counter()
        matcher.fill_next_token_bitmask(bitmask)
        list_seconds.append(time.perf_counter() - started)
        assert matcher.accept_token(token), index
    inside = list_seconds[-150:]
    assert sum(inside) / len(inside) < 0.005
