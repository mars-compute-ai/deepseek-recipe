//! JSON Schema validation for tool parameters and `json_schema` output.

/// Validate `schema` as a JSON Schema with remote references disabled.
///
/// # Errors
///
/// Returns the message of the `jsonschema` crate for an invalid schema.
pub(crate) fn validate_schema(schema: &serde_json::Value) -> Result<(), String> {
    jsonschema::options()
        .offline()
        .build(schema)
        .map(|_| ())
        .map_err(|err| err.to_string())
}
