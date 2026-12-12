//! JSON Schema validation for tool parameters and `json_schema` output.

use jsonschema::Draft;

/// Validate `schema` against the meta-schema of the draft its `$schema` names,
/// or of Draft 2020-12 when it names none or an unknown one.
///
/// As on DeepSeek's API, whether a `$ref` finds its target and whether a
/// regular expression compiles are not checked: the backend decides how much
/// of such a schema it enforces. DeepSeek's API reads every schema as Draft
/// 2020-12; a schema that names an older draft, such as one with an `items`
/// list, is valid here.
///
/// # Errors
///
/// Returns the message of the `jsonschema` crate for an invalid schema.
pub(crate) fn validate_schema(schema: &serde_json::Value) -> Result<(), String> {
    let result = match Draft::default().detect(schema) {
        Draft::Unknown => jsonschema::draft202012::meta::validate(schema),
        _ => jsonschema::meta::validate(schema),
    };
    result.map_err(|err| err.to_string())
}
