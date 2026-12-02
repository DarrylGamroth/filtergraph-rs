// The caller supplies main() from the production FGN declaration selection.
use filtergraph_algorithms::*;
use serde_json::{Value, json};

fn element_name(element: ElementType) -> &'static str {
    match element {
        ElementType::Bool8 => "Bool",
        ElementType::I8 => "Int8",
        ElementType::U8 => "UInt8",
        ElementType::I16 => "Int16",
        ElementType::U16 => "UInt16",
        ElementType::I32 => "Int32",
        ElementType::U32 => "UInt32",
        ElementType::I64 => "Int64",
        ElementType::U64 => "UInt64",
        ElementType::F32 => "Float32",
        ElementType::F64 => "Float64",
    }
}

fn describe<D: AlgorithmDeclaration>() -> Value {
    let ports: Vec<_> = D::PORTS.iter().map(|p| json!({
        "name": p.name(), "input": p.direction() == PortDirection::Input,
        "parameter": p.role() == PortRole::Parameter, "type": element_name(p.element_type()),
        "metadata_from": p.metadata_source().unwrap_or(""),
        "conditional": p.publication() == PortPublication::Conditional
    })).collect();
    let fields: Vec<_> = D::CONFIGURATION.iter().map(|field| {
        let mut info = json!({"name": field.name(), "rebuild": field.update() == ConfigurationUpdate::GraphRebuild,
                              "required": field.required()});
        if let Some(value) = field.default_value().filter(|v| *v != ConfigurationValue::None) {
            info["default"] = json!(value);
        }
        info
    }).collect();
    json!({"ports": ports, "fields": fields, "runtime_properties": D::PROPERTIES == PropertyPolicy::Runtime})
}
