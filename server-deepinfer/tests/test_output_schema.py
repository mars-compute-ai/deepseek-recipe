"""What of a request's JSON Schema the engine is asked to enforce: schemas that do not compile, and strict tools."""

import json
import locale
import subprocess
import sys
from pathlib import Path
import pytest
import xgrammar
from deepinfer_server.output_schema import OutputSchema
from deepinfer_server.output_schema import StrictTools
from deepseek_recipe import ChatCompletionRequest
from deepseek_recipe import ConversionOptions
from deepseek_recipe import DeepseekV41Encoding
from test_compat import SpyBackend
from test_compat import messages_body
from test_compat import post
from test_compat import sampling_arguments
from test_guards import TOKENIZER
from test_guards import TOKENIZER_PATH

DSML = StrictTools.DSML
END_OF_SENTENCE = "<｜end▁of▁sentence｜>"


def field(schema, **map_extra) -> dict:
    return {"type": "object", "properties": {"p": schema}, "required": ["p"], **map_extra}


def format_body(protocol: str, schema, strict: bool = False) -> dict:
    """A request whose answer must be JSON of `schema`, in each protocol's own field."""
    if protocol == "chat_completions":
        json_schema = {"name": "r", "strict": strict, "schema": schema}
        return {"messages": [{"role": "user", "content": "json"}],
                "response_format": {"type": "json_schema", "json_schema": json_schema}}
    if protocol == "responses":
        return {"input": "json", "text": {"format": {"type": "json_schema", "name": "r", "strict": strict, "schema": schema}}}
    return messages_body(output_config={"format": {"type": "json_schema", "schema": schema}})


def engine_schema(schema, protocol: str = "chat_completions", strict: bool = False):
    """The schema the DeepInfer backend hands the engine for a request with `schema`."""
    spy = SpyBackend()
    response = post(spy, protocol, format_body(protocol, schema, strict))
    assert response.status_code == 200, response.text
    so_args = sampling_arguments(spy.list_requests[-1])["so_args"]
    assert so_args["schema_type"] == "json"
    return json.loads(so_args["schema"])


# ---- schemas of a JSON answer


TEXT = {"type": "string"}


@pytest.mark.parametrize("protocol", ["chat_completions", "responses", "messages"])
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "not_strict"])
@pytest.mark.parametrize("pattern", ["^[0-9]{3}$", "^.{1,4000}$", r"\bfoo\b", r"^\p{L}+$", r"^(a)\1$", "("],
                         ids=["digits", "counted", "word_boundary", "any_letter", "backreference", "malformed"])
def test_a_pattern_is_left_out(protocol: str, strict: bool, pattern: str) -> None:
    """Some are slow, and with some that do not compile the engine ended the answer at once. The other rules stay."""
    schema = field({"type": "string", "pattern": pattern, "minLength": 2}, additionalProperties=False)
    assert engine_schema(schema, protocol, strict) == field({"type": "string", "minLength": 2}, additionalProperties=False)


def test_patterns_are_left_out_in_every_place() -> None:
    """In every place a schema can stand; a property called `pattern` and a value that looks like a schema are kept."""
    def schema(text: dict) -> dict:
        return {
            "type": "object",
            "properties": {
                "pattern": text,
                "a": {"type": "array", "items": text},
                "b": {"anyOf": [text, {"type": "null"}]},
                "c": {"$ref": "#/$defs/C"},
                "d": {"const": {"pattern": "^x+$"}},
                "e": {"$ref": "#/components/a~1b%20c"},
                "f": {"type": "array", "prefixItems": [text], "items": False},
                "g": {"type": "object", "patternProperties": {"^x": text}, "additionalProperties": False},
                "h": {"$ref": "#"},
            },
            "required": ["pattern", "d"],
            "$defs": {"C": {"type": "object", "additionalProperties": text}},
            "components": {"a/b c": text},
        }

    assert engine_schema(schema({"type": "string", "pattern": "^x+$"})) == schema(TEXT)


def test_a_reference_to_the_properties_keeps_one_called_pattern() -> None:
    schema = {"type": "object", "properties": {"pattern": TEXT}, "$defs": {"P": {"$ref": "#/properties"}}}
    assert engine_schema(schema) == schema


def test_everything_but_the_pattern_is_enforced(compiler) -> None:
    schema = {
        "type": "object",
        "properties": {
            "code": {"type": "string", "pattern": "^[A-Z]{3}$", "maxLength": 5},
            "kind": {"enum": ["a", "b"]},
            "count": {"type": "integer"},
            "day": {"type": "string", "format": "date"},
            "tags": {"type": "array", "items": {"type": "string", "pattern": "^#"}, "minItems": 1, "maxItems": 2},
        },
        "required": ["code", "kind", "count", "day", "tags"],
        "additionalProperties": False,
    }
    grammar = str(xgrammar.Grammar.from_json_schema(json.dumps(engine_schema(schema)), strict_mode=True))
    good = {"code": "ABC", "kind": "a", "count": 1, "day": "2026-12-24", "tags": ["#x"]}

    def is_answer(value: dict) -> bool:
        return is_allowed(compiler, grammar, json.dumps(value))

    assert is_answer(good)
    assert is_answer({**good, "code": "abc", "tags": ["x"]})
    for wrong in ({"code": "ABCDEF"}, {"kind": "c"}, {"count": "1"}, {"day": "24-12-2026"}, {"tags": []},
                  {"tags": ["#a", "#b", "#c"]}, {"extra": 1}):
        assert not is_answer({**good, **wrong}), wrong
    for name in good:
        assert not is_answer({key: value for key, value in good.items() if key != name}), name


def test_the_model_still_reads_the_patterns_of_a_json_answer(caplog) -> None:
    def prompt(text: dict) -> list[int]:
        spy = SpyBackend()
        assert post(spy, "chat_completions", format_body("chat_completions", field(text))).status_code == 200
        return spy.list_requests[-1].list_token_ids

    list_texts = [TEXT, {**TEXT, "pattern": "^.{1,4321}$"}, {**TEXT, "pattern": "^.{1,4322}$"}]
    list_prompts = [prompt(text) for text in list_texts]
    assert len(list_prompts[0]) < len(list_prompts[1])
    assert list_prompts[1] != list_prompts[2]
    assert "a JSON answer's schema with 1 patterns, which are not enforced" in caplog.text
    assert "4321" not in caplog.text


@pytest.mark.parametrize(
    "schema",
    [
        field({"$ref": "#/$defs/None"}),
        field({"enum": []}),
        field(False),
        field({"type": "integer", "minimum": 5, "maximum": 1}),
        {"type": "object", "patternProperties": {"(": TEXT}},
        {"$schema": "http://json-schema.org/draft-07/schema#", **field({"type": "array", "items": [TEXT]})},
    ],
    ids=["ref_to_nothing", "empty_enum", "false", "empty_range", "pattern_properties", "items_list"],
)
def test_any_json_when_the_rest_does_not_compile_either(schema) -> None:
    assert engine_schema(schema) == {}


@pytest.mark.parametrize(
    "schema",
    [
        field({"type": "string", "minLength": 2, "maxLength": 4000, "format": "email"}),
        field({"$ref": "#/$defs/M"}, **{"$defs": {"M": TEXT}}),
        {"type": "object"},
        True,
    ],
    ids=["text", "ref", "object", "true"],
)
def test_a_schema_without_patterns_reaches_the_engine_as_written(schema) -> None:
    assert engine_schema(schema) == schema


def test_json_object_still_takes_any_json() -> None:
    spy = SpyBackend()
    body = {"messages": [{"role": "user", "content": "json"}], "response_format": {"type": "json_object"}}
    assert post(spy, "chat_completions", body).status_code == 200
    assert spy.list_requests[-1].enforced_schema is None
    assert sampling_arguments(spy.list_requests[-1])["so_args"]["schema"] == "{}"


def test_a_schema_over_the_cache_limit_is_handled_alike() -> None:
    bad = {"type": "string", "pattern": r"\bx", "description": "d" * OutputSchema.MAX_CACHED_CHARS}
    assert engine_schema(field(bad)) == field({key: value for key, value in bad.items() if key != "pattern"})


# ---- strict tools


TOOLS = [
    ("pick", {"type": "object", "properties": {
        "colour": {"anyOf": [{"$ref": "#/$defs/Colour"}, {"type": "null"}]},
        "count": {"type": "integer"},
        "city": {"type": "object", "properties": {"name": {"enum": ["北京", "Paris"]}}, "required": ["name"],
                 "additionalProperties": False},
    }, "required": ["colour"], "additionalProperties": False, "$defs": {"Colour": {"enum": ["red", "a<b"]}}}),
    ("say", {"type": "object", "properties": {"text": TEXT}, "required": ["text"]}),
    ("ping", {"type": "object", "properties": {}}),
]


def chat_tools(strict=True, list_tools=TOOLS) -> list[dict]:
    return [{"type": "function", "function": {"name": name, "description": "d", "strict": strict, "parameters": schema}}
            for name, schema in list_tools]


def responses_tools(strict=True) -> list[dict]:
    return [{"type": "function", "name": name, "description": "d", "strict": strict, "parameters": schema}
            for name, schema in TOOLS]


def call_block(*list_calls: tuple[str, dict]) -> str:
    """The tool-call block the V4.1 encoding renders for calls in the history, which is what the model writes."""
    list_tool_calls = [
        {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(map_arguments)}}
        for index, (name, map_arguments) in enumerate(list_calls)
    ]
    list_results = [{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in list_tool_calls]
    body = {"model": "DeepSeek-V4.1-Flash", "thinking": {"type": "disabled"}, "tools": chat_tools(None), "messages": [
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "", "tool_calls": list_tool_calls},
        *list_results]}
    conversation = ChatCompletionRequest(body).convert(ConversionOptions()).conversation
    prompt = DeepseekV41Encoding().render_conversation(conversation).prompt
    end = prompt.rindex(StrictTools.CALLS_END) + len(StrictTools.CALLS_END)
    return prompt[prompt.rindex(f"\n\n{StrictTools.CALLS_BEGIN}", 0, end):end]


@pytest.fixture(scope="module")
def compiler() -> xgrammar.GrammarCompiler:
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_file=str(TOKENIZER_PATH), eos_token=END_OF_SENTENCE)
    return xgrammar.GrammarCompiler(xgrammar.TokenizerInfo.from_huggingface(tokenizer, vocab_size=len(tokenizer)))


def is_allowed(compiler: xgrammar.GrammarCompiler, grammar: str, text: str) -> bool:
    """Whether the engine lets the model write `text` and end: compiled over the model's vocabulary, token by token."""
    matcher = xgrammar.GrammarMatcher(compiler.compile_grammar(grammar))
    [end_id] = TOKENIZER.encode(END_OF_SENTENCE)
    return all(matcher.accept_token(token_id) for token_id in [*TOKENIZER.encode(text), end_id])


@pytest.mark.parametrize(
    ("list_calls", "is_accepted"),
    [
        ([("pick", {"colour": "red"})], True),
        ([("pick", {"colour": "a<b", "count": -12, "city": {"name": "北京"}})], True),
        ([("pick", {"colour": None})], True),
        ([("say", {"text": 'a "quote", <b>tags</b> </ and\n\nlines'})], True),
        ([("ping", {})], True),
        ([("pick", {"colour": "red"}), ("say", {"text": "hi"}), ("ping", {})], True),
        ([("pick", {"colour": "zebra"})], False),
        ([("pick", {"colour": "red", "count": "three"})], False),
        ([("pick", {"colour": "red", "count": 1.5})], False),
        ([("pick", {"count": 3})], False),
        ([("pick", {"colour": "red", "size": 1})], False),
        ([("pick", {"colour": "red", "city": {"name": "Rome"}})], False),
        ([("pick", {"colour": "red", "city": {"name": "Paris", "unit": "c"}})], False),
        ([("ping", {"text": "hi"})], False),
        ([("paint", {"colour": "red"})], False),
        ([("say", {"text": "hi"}), ("pick", {"colour": "zebra"})], False),
    ],
    ids=["enum", "nested", "null", "text", "no_parameters", "three_calls", "enum_broken", "text_for_integer",
         "number_for_integer", "required_missing", "undeclared", "nested_enum_broken", "nested_undeclared",
         "undeclared_alone", "unknown_tool", "second_call_broken"],
)
def test_a_strict_call_must_meet_its_schema(compiler, list_calls, is_accepted: bool) -> None:
    """The block as the encoding renders it, after text, alone, forced, and inside the block a prompt opened."""
    tools, block = json.dumps(chat_tools()), call_block(*list_calls)
    grammar = StrictTools.grammar(tools, StrictTools.START_TEXT, True)
    assert is_allowed(compiler, grammar, block) == is_accepted
    assert is_allowed(compiler, grammar, f"Let me see.{block}") == is_accepted
    grammar = StrictTools.grammar(tools, StrictTools.START_CALLS, True)
    assert is_allowed(compiler, grammar, block) == is_accepted
    grammar = StrictTools.grammar(tools, StrictTools.START_INSIDE_CALLS, True)
    assert is_allowed(compiler, grammar, block.removeprefix(f"\n\n{StrictTools.CALLS_BEGIN}")) == is_accepted


def test_where_a_strict_answer_may_be_text(compiler) -> None:
    """Text alone is an answer unless a call is forced; nothing follows the block; one call where calls are not
    parallel."""
    tools, text = json.dumps(chat_tools()), "a < b, <b>x</b> and </think"
    one, two = call_block(("ping", {})), call_block(("ping", {}), ("ping", {}))
    free = StrictTools.grammar(tools, StrictTools.START_TEXT, True)
    forced = StrictTools.grammar(tools, StrictTools.START_CALLS, True)
    single = StrictTools.grammar(tools, StrictTools.START_CALLS, False)
    assert is_allowed(compiler, free, text) and not is_allowed(compiler, forced, text)
    assert not is_allowed(compiler, free, f"{one} and more")
    assert is_allowed(compiler, forced, two)
    assert is_allowed(compiler, single, one) and not is_allowed(compiler, single, two)


@pytest.mark.parametrize(
    ("schema", "map_good", "map_bad"),
    [
        ({"$ref": "#/$defs/M", "$defs": {"M": field({"enum": ["x"]})}}, {"p": "x"}, {"p": "y"}),
        ({"anyOf": [field({"const": "x"}), {"type": "object", "properties": {"q": TEXT}, "required": ["q"]}]},
         {"q": "y"}, {"p": "y"}),
        ({}, {"p": "y"}, None),
        ({"properties": {"p": {"type": "string", "pattern": r"\bx"}, "n": {"type": "integer"}}, "type": "object"},
         {"p": "y", "n": 1}, {"p": "y", "n": "1"}),
        (field({"$ref": "#/$defs/None"}), {"p": "y"}, None),
    ],
    ids=["ref", "any_of", "empty", "bad_pattern", "ref_to_nothing"],
)
def test_strict_tools_with_unusual_schemas(compiler, schema, map_good, map_bad) -> None:
    """What compiles of one tool's schema is enforced, and another tool's is not affected."""
    tools = json.dumps(chat_tools(list_tools=[("odd", schema), *TOOLS]))
    grammar = StrictTools.grammar(tools, StrictTools.START_TEXT, True)
    assert is_allowed(compiler, grammar, call_block(("odd", map_good)))
    assert map_bad is None or not is_allowed(compiler, grammar, call_block(("odd", map_bad)))
    assert not is_allowed(compiler, grammar, call_block(("pick", {"colour": "zebra"})))


LONG = StrictTools.LONG_TEXT + 1
LIMITED_TEXT = {"type": "string", "minLength": 2, "maxLength": 4000, "pattern": "^.{1,4000}$", "format": "markdown"}


def grammar_of(schema) -> str:
    """The grammar of one strict tool, `t`, with `schema`."""
    return StrictTools.grammar(json.dumps(chat_tools(list_tools=[("t", schema)])), StrictTools.START_TEXT, True)


@pytest.mark.parametrize(
    "place",
    [
        lambda text: field(text),
        lambda text: field({"anyOf": [text, {"type": "null"}]}),
        lambda text: field({"oneOf": [text, {"type": "integer"}]}),
        lambda text: field({"allOf": [text]}),
        lambda text: field({**text, "type": ["string", "null"]}),
        lambda text: field({"$ref": "#/$defs/T"}, **{"$defs": {"T": text}}),
        lambda text: field({"$ref": "#/definitions/a~1b%20c"}, definitions={"a/b c": text}),
        lambda text: field({"$ref": "#/$defs/T/anyOf/1"}, **{"$defs": {"T": {"anyOf": [{"type": "null"}, text]}}}),
        lambda text: field({"anyOf": [{"$ref": "#/$defs/U"}]}, **{"$defs": {"U": {"$ref": "#/$defs/T"}, "T": text}}),
        lambda text: {"type": "object", "additionalProperties": text},
        lambda text: {"type": "object", "properties": {}, "unevaluatedProperties": text},
        lambda text: {"type": "object", "patternProperties": {"^x": text}, "additionalProperties": False},
        lambda text: {"type": "object", "propertyNames": text, "additionalProperties": TEXT},
        lambda text: {"$ref": "#/$defs/R", "$defs": {"R": field(text)}},
        lambda text: {"anyOf": [field(text), field({"type": "integer"})]},
        lambda text: {"allOf": [field(text)]},
        lambda text: {"$ref": "#/$defs/N", "$defs": {"N": {"type": "object", "properties": {
            "p": {"anyOf": [text, {"$ref": "#/$defs/N"}]}}}}},
        lambda text: {"anyOf": [{"type": "object", "properties": {"q": TEXT}}, text]},
        lambda text: {"$ref": "#/$defs/L", "$defs": {"L": {"type": "array", "items": text}}},
        lambda text: {"$ref": "#/$defs/L", "$defs": {"L": {"type": "array", "prefixItems": [text], "items": False}}},
    ],
    ids=["plain", "nullable", "one_of", "all_of", "type_list", "ref", "ref_escaped", "ref_index", "ref_chain",
         "additional", "unevaluated", "pattern_properties", "names", "root_ref", "root_any_of", "root_all_of",
         "recursive", "root_text", "root_list", "root_prefix_items"],
)
def test_rules_of_a_text_parameter_are_left_out(place) -> None:
    """In each place; the grammar is that of the tool without them."""
    assert grammar_of(place(LIMITED_TEXT)) == grammar_of(place(TEXT))


@pytest.mark.parametrize(
    "reference",
    ["#", "#/properties/p", "#/$defs/None", "#/anyOf/1", f"#/anyOf/{'9' * 5000}", "#/anyOf/²", "#/anyOf/-1",
     "#/type/obj", "#anchor", "http://example.com/s", 5],
    ids=["root", "itself", "nothing", "index_past_end", "index_of_5000_digits", "index_no_digit", "index_negative",
         "inside_a_text", "anchor", "other_document", "no_text"],
)
def test_the_search_for_limits_ends_on_any_reference(reference) -> None:
    """A request with such a reference is answered, as before."""
    schema = {**field({"$ref": reference}), "anyOf": [{}]}
    assert StrictTools._loosen_texts(schema) == (0, 0)
    assert schema == {**field({"$ref": reference}), "anyOf": [{}]}


@pytest.mark.parametrize(
    "rules",
    [{"minLength": 1}, {"maxLength": 50}, {"minLength": LONG}, {"maxLength": 4000.0}, {"pattern": r"^[\s\S]*$"},
     {"pattern": "^[^]*$"}, {"pattern": r"^[^\x1b]*$"}, {"pattern": r"\bx"}, {"pattern": "("},
     {"pattern": r"^(https?:\/\/)?([\da-z\.-]+)\.([a-z\.]{2,6})([\/\w \.-]*)*\/?$"}, {"format": "markdown"},
     {"format": "json-pointer"}, {"format": "uri-template"}, {"format": ["email"]}],
    ids=["min", "max", "long_min", "float", "any_text", "empty_class", "escape", "word_boundary", "malformed", "url",
         "unknown_format", "json_pointer", "uri_template", "format_no_text"],
)
def test_the_parameters_after_a_text_without_its_rules_meet_the_schema(compiler, rules: dict) -> None:
    """The text ends at its tag. With some of these rules xgrammar read the tag as more text, and a wrong value passed
    before a right one."""
    def tool(text: dict) -> str:
        return grammar_of({"type": "object", "required": ["text", "kind"], "additionalProperties": False,
                           "properties": {"text": text, "kind": {"enum": ["a", "b"]}}})

    grammar = tool({**TEXT, **rules})
    assert grammar == tool(TEXT)
    good = call_block(("t", {"text": "x y", "kind": "a"}))
    kind = f'<{DSML} parameter name="kind" string="true">a</{DSML} parameter>\n'
    assert good.count(kind) == 1 and is_allowed(compiler, grammar, good)
    for wrong in (kind.replace(">a<", ">zebra<"), kind.replace("kind", "size")):
        assert not is_allowed(compiler, grammar, good.replace(kind, wrong + kind))


@pytest.mark.parametrize(
    ("name", "good", "bad"),
    [("uuid", "123e4567-e89b-12d3-a456-426614174000", "123e4567"), ("email", "anna@example.org", "anna"),
     ("date", "2026-12-24", "24-12-2026"), ("ipv4", "10.0.0.1", "10.0.0")],
)
def test_a_known_format_is_enforced(compiler, name: str, good: str, bad: str) -> None:
    grammar = grammar_of(field({**TEXT, "format": name, "maxLength": 254}))
    assert is_allowed(compiler, grammar, call_block(("t", {"p": good})))
    assert not is_allowed(compiler, grammar, call_block(("t", {"p": bad})))


def test_text_inside_an_object_or_a_list_loses_only_its_pattern(compiler) -> None:
    def tool(inner: dict) -> dict:
        return {"type": "object", "additionalProperties": False, "properties": {
            "map": field(inner), "list": {"type": "array", "items": inner}}}

    grammar = grammar_of(tool({**TEXT, "maxLength": LONG}))
    for size, is_accepted in ((LONG, True), (LONG + 1, False)):
        assert is_allowed(compiler, grammar, call_block(("t", {"map": {"p": "a" * size}}))) == is_accepted
        assert is_allowed(compiler, grammar, call_block(("t", {"list": ["a" * size]}))) == is_accepted
    assert grammar_of(tool({**TEXT, "pattern": "^x$"})) == grammar_of(tool(TEXT))


def test_any_name_can_still_be_written_where_a_pattern_for_names_is_left_out(compiler) -> None:
    grammar = grammar_of({"type": "object", "propertyNames": {"pattern": "^x-[a-z]+$"}, "additionalProperties": TEXT})
    assert is_allowed(compiler, grammar, call_block(("t", {"x-trace": "1"})))


def test_a_name_or_a_value_that_looks_like_a_rule_is_kept() -> None:
    def grammar(maximum: int) -> str:
        value = {"const": {"maxLength": maximum, "pattern": "x"}}
        return grammar_of({"type": "object", "properties": {"maxLength": TEXT, "pattern": TEXT, "p": value}})

    assert "maxLength" in grammar(4000) and grammar(4000) != grammar(5000)


@pytest.mark.parametrize("schema", [LIMITED_TEXT, field(LIMITED_TEXT)], ids=["text", "object"])
def test_the_schema_of_a_json_answer_loses_only_its_pattern(schema: dict) -> None:
    text = {keyword: value for keyword, value in LIMITED_TEXT.items() if keyword != "pattern"}
    assert engine_schema(schema, strict=True) == (text if schema is LIMITED_TEXT else field(text))


def test_the_model_still_reads_the_rules_that_are_left_out(caplog) -> None:
    def prompt(strict: bool, *list_texts: dict) -> list[int]:
        list_tools = [(f"t{index}", field(text)) for index, text in enumerate(list_texts)]
        return tool_request("chat_completions", chat_tools(strict, list_tools), False).list_token_ids

    list_limited = [{**TEXT, "maxLength": 4321}, {**TEXT, "maxLength": 4322}, {**TEXT, "pattern": "^.{1,4323}$"}]
    assert prompt(True, *list_limited) == prompt(False, *list_limited) != prompt(True, TEXT, TEXT, TEXT)
    message = "strict tools with 2 texts limited to over 128 characters and 1 patterns, which are not enforced"
    assert message in caplog.text


def tool_request(protocol: str, tools: list[dict], is_thinking: bool, **map_extra):
    """The request the backend gets for a body with `tools`."""
    if protocol == "chat_completions":
        body = {"messages": [{"role": "user", "content": "hi"}],
                "thinking": {"type": "enabled" if is_thinking else "disabled"}}
    else:
        body = {"input": "hi", "reasoning": {"effort": "high" if is_thinking else "none"}}
    spy = SpyBackend()
    response = post(spy, protocol, {**body, "tools": tools, **map_extra})
    assert response.status_code == 200, response.text
    return spy.list_requests[-1]


MAP_TOOLS = {"chat_completions": chat_tools, "responses": responses_tools}
MAP_NAMED = {"chat_completions": {"type": "function", "function": {"name": "say"}},
             "responses": {"type": "function", "name": "say"}}


@pytest.mark.parametrize("is_thinking", [True, False], ids=["thinking", "no_thinking"])
@pytest.mark.parametrize("protocol", list(MAP_TOOLS))
@pytest.mark.parametrize("choice", ["auto", "required", "named"])
def test_strict_tools_reach_the_engine_as_a_grammar(compiler, protocol: str, choice: str, is_thinking: bool) -> None:
    """The grammar starts where the prompt ends: after the thinking block, and inside the tool-call block when a choice
    forced outside thinking mode opened it. A named choice allows its tool alone."""
    tool_choice = MAP_NAMED[protocol] if choice == "named" else choice
    request = tool_request(protocol, MAP_TOOLS[protocol](), is_thinking, tool_choice=tool_choice)
    expected = {"schema_type": "ebnf", "schema": request.tool_call_grammar}
    if is_thinking:
        expected["trigger_token_ids"] = [2]
    assert sampling_arguments(request)["so_args"] == expected
    opened = f"\n\n{StrictTools.CALLS_BEGIN}"
    is_opened = request.list_token_ids[-len(TOKENIZER.encode(opened)):] == TOKENIZER.encode(opened)
    assert is_opened == (choice != "auto" and not is_thinking)
    for list_calls, is_accepted in (
        ([("say", {"text": "hi"})], True),
        ([("say", {"text": "hi", "size": 1})], False),
        ([("pick", {"colour": "red"})], choice != "named"),
    ):
        text = call_block(*list_calls)
        text = text.removeprefix(opened) if is_opened else text
        assert is_allowed(compiler, request.tool_call_grammar, text) == is_accepted
    assert is_allowed(compiler, request.tool_call_grammar, "Hello.") == (choice == "auto")


@pytest.mark.parametrize("strict", [False, None], ids=["strict_off", "strict_left_out"])
@pytest.mark.parametrize("protocol", list(MAP_TOOLS))
def test_tools_that_are_not_strict_stay_free(protocol: str, strict) -> None:
    request = tool_request(protocol, MAP_TOOLS[protocol](strict), False)
    assert request.tool_call_grammar is None
    assert "so_args" not in sampling_arguments(request)


def test_strict_tools_with_tool_choice_none_stay_free() -> None:
    request = tool_request("chat_completions", chat_tools(), False, tool_choice="none")
    assert request.tool_call_grammar is None


def test_parallel_tool_calls_false_holds_a_forced_strict_choice_to_one_call(compiler) -> None:
    request = tool_request("chat_completions", chat_tools(), True, tool_choice="required", parallel_tool_calls=False)
    assert is_allowed(compiler, request.tool_call_grammar, call_block(("ping", {})))
    assert not is_allowed(compiler, request.tool_call_grammar, call_block(("ping", {}), ("ping", {})))


def test_the_prompt_of_strict_tools_is_that_of_the_same_tools_without() -> None:
    list_prompts = [tool_request("chat_completions", chat_tools(strict), False).list_token_ids for strict in (True, False)]
    assert list_prompts[0] == list_prompts[1]


@pytest.mark.parametrize("schema", [{}, True, {"$ref": "#/$defs/M", "$defs": {"M": {"type": "object"}}},
                                    {"type": ["object", "null"]}], ids=["empty", "true", "ref", "object_or_null"])
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "not_strict"])
def test_tools_without_a_top_level_object_type_are_served(schema, strict: bool) -> None:
    """DeepSeek's API takes these; the recipe refused them with a 400."""
    request = tool_request("chat_completions", chat_tools(strict, [("odd", schema)]), False)
    assert (request.tool_call_grammar is not None) == strict


def test_the_same_tools_are_turned_into_a_grammar_once() -> None:
    tools = json.dumps(chat_tools(list_tools=[("once", {"type": "object"})]))
    assert StrictTools.grammar(tools, StrictTools.START_TEXT, True) is StrictTools.grammar(tools, StrictTools.START_TEXT, True)


def test_a_tool_list_too_long_to_enforce_is_served_free() -> None:
    long = {"type": "object", "description": "d" * StrictTools.MAX_CHARS}
    assert tool_request("chat_completions", chat_tools(list_tools=[("long", long)]), False).tool_call_grammar is None


@pytest.fixture
def _names_as_on_linux():
    """macOS counts single bytes of a letter outside ASCII as letters, and there xgrammar cuts a name inside one."""
    before = locale.setlocale(locale.LC_CTYPE)
    if sys.platform == "darwin":
        locale.setlocale(locale.LC_CTYPE, "C")
    yield
    locale.setlocale(locale.LC_CTYPE, before)


@pytest.mark.usefixtures("_names_as_on_linux")
@pytest.mark.parametrize("keyword", ["$defs", "definitions"])
@pytest.mark.parametrize(("name", "other"), [("颜色", "尺寸"), ("é", "è"), ("颜色size", "size")],
                         ids=["chinese", "accents", "partly_ascii"])
def test_definitions_with_names_that_are_not_ascii_are_enforced(compiler, keyword: str, name: str, other: str) -> None:
    """xgrammar leaves the letters out of its rules' names, so two names can become one; each keeps its own values."""
    schema = {"type": "object", "required": ["p", "q"],
              "properties": {"p": {"$ref": f"#/{keyword}/{name}"}, "q": {"$ref": f"#/{keyword}/{other}"}},
              keyword: {name: {"enum": ["a", "b"]}, other: {"enum": ["c", "d"]}}}
    grammar = tool_request("chat_completions", chat_tools(list_tools=[("t", schema)]), False).tool_call_grammar
    assert is_allowed(compiler, grammar, call_block(("t", {"p": "a", "q": "d"})))
    for map_bad in ({"p": "c", "q": "d"}, {"p": "a", "q": "b"}, {"p": "zebra", "q": "d"}, {"p": "a"}):
        assert not is_allowed(compiler, grammar, call_block(("t", map_bad)))


def test_a_strict_tool_whose_grammar_is_no_text_is_served_free(monkeypatch) -> None:
    """What a name cut inside a letter does on macOS: the request is answered, not a 500."""
    monkeypatch.setattr(xgrammar.Grammar, "__str__", lambda _: b"\xe9".decode())
    assert tool_request("chat_completions", chat_tools(list_tools=[("cut", field(TEXT))]), False).tool_call_grammar is None


def test_the_service_modules_do_not_bring_the_grammar_library() -> None:
    """A rank process imports them before it sets up its environment, and the library imports torch."""
    code = "import sys, deepinfer_server.__main__; sys.exit('xgrammar' in sys.modules or 'torch' in sys.modules)"
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True)
