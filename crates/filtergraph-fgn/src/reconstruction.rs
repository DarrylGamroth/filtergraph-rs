//! Resolve indexed measurement links before the host binds fixed FGN ports.
use filtergraph_algorithms::{
    AlgorithmDeclaration, DenseVectorReconstructorF32 as Dense,
    DenseVectorReconstructorF32Configuration as Projection, ExecutionStrategy,
    IncrementalDenseReconstructorF32 as Indexed, PyramidMeasurementBlockF32,
    PyramidReadoutMeasurementBlockF32, PyramidReadoutReconstructorF32, PyramidRowReconstructorF32,
    ShackHartmannMeasurementBlockF32, ShackHartmannReadoutMeasurementBlockF32,
    ShackHartmannReadoutReconstructorF32, ShackHartmannRowReconstructorF32,
    ShackHartmannWeightedMeasurementBlockF32, schemas,
};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

fn decode<T: DeserializeOwned>(config: &Value) -> Result<T, String> {
    let mut value = config.clone();
    value
        .as_object_mut()
        .ok_or("expected node configuration")?
        .remove("rate");
    serde_json::from_value(value).map_err(|e| e.to_string())
}

// All current WFS publishers can emit the complete measurement in one block.
// Ask the declaration for the calibrated extent and callback rate.
fn geometry<D: AlgorithmDeclaration>(config: &Value) -> Result<(usize, u32), String>
where
    D::Configuration: DeserializeOwned,
{
    let source =
        D::prepare(decode(config)?).map_err(|_| format!("invalid {} configuration", D::NAME))?;
    let format = D::PORTS
        .iter()
        .zip(source.formats())
        .find(|(p, _)| p.name() == "measurements")
        .ok_or("missing measurements")?
        .1;
    Ok((format.shape()[0] as usize, format.rate_ratio().0))
}

fn bounded(config: &Projection) -> bool {
    // The independent sensor commits the gain before projection. Fuse only
    // if every partial sum stays finite. At most 2^20 ordered FP32 FMAs
    // amplify the absolute sum by less than 1.07, and 1.07 * 7/8 < 1.
    config.input_count <= 1 << 20
        && config.initial_reconstructor.as_ref().is_none_or(|values| {
            values
                .chunks(config.input_count)
                .all(|row| row.iter().map(|&v| f64::from(v).abs()).sum::<f64>() <= 0.875)
        })
}

fn endpoint(e: &Value) -> Option<&str> {
    e.as_str().or_else(|| e.get("endpoint")?.as_str())
}

fn node(e: &Value) -> Option<&str> {
    let s = endpoint(e)?;
    Some(s.split_once(':').map_or(s, |(name, _)| name))
}

// PipeWire derives an unnamed export from the original node and port.
// Keep that public name even when preparation removes the original node.
fn redirect(
    exports: &mut [Value],
    links: &mut [Value],
    direction: &str,
    owner: &str,
    port: &str,
    target: String,
) -> Result<(), String> {
    let original = format!("{owner}:{port}");
    for e in exports.iter_mut().filter(|e| node(e) == Some(owner)) {
        if !matches!(endpoint(e), Some(s) if s == owner || s == original) {
            return Err(format!("invalid {owner} {direction}"));
        }
        if e.is_string() {
            *e = json!({"name": original, "endpoint": target});
        } else {
            e["endpoint"] = json!(target);
        }
    }
    for link in links {
        let e = &mut link[direction];
        if node(e) == Some(owner) {
            if e != &original {
                return Err(format!("invalid {owner} {direction} link"));
            }
            *e = json!(target);
        }
    }
    Ok(())
}

/// Convert a strict JSON filter graph into the fixed-port form accepted by FGN.
///
/// Connect the WFS `measurements` output to `ordered-input` on a dense projection
/// with its complete coordinate and matrix schemas. Explicit sparse links and
/// full-frame links pass through unchanged. The host still validates the final
/// graph and owns execution. Use `Materialized` for indexed worker schedules.
/// Provide all external parameter bindings in `inputs` before calling this function.
pub fn prepare_reconstruction(
    mut document: Value,
    strategy: ExecutionStrategy,
) -> Result<Value, String> {
    let graph = if document.get("filter.graph").is_some() {
        &mut document["filter.graph"]
    } else {
        &mut document
    };
    if graph.get("links").is_none() {
        return Ok(document);
    }
    let serial = graph
        .pointer("/workers/helpers")
        .is_none_or(|n| n.as_u64() == Some(0));
    let mut take = |key: &str| match graph.get_mut(key).map(Value::take) {
        Some(Value::Array(items)) => Ok(items),
        _ => Err(format!("expected array of {key}")),
    };
    let mut nodes = take("nodes")?;
    let mut links = take("links")?;
    let mut inputs = take("inputs")?;
    let mut outputs = take("outputs")?;
    if inputs.iter().chain(&outputs).any(|e| node(e).is_none()) {
        return Err("invalid external endpoint".into());
    }
    let mut index = 0;
    while index < links.len() {
        let link = &links[index];
        index += 1;
        let Some(from) = link["output"]
            .as_str()
            .and_then(|s| s.strip_suffix(":measurements"))
        else {
            continue;
        };
        let Some(to) = link["input"]
            .as_str()
            .and_then(|s| s.strip_suffix(":ordered-input"))
        else {
            continue;
        };
        let lookup = |name: &str| {
            let mut hits = nodes.iter().enumerate().filter(|(_, n)| n["name"] == name);
            let (i, _) = hits.next().ok_or("unknown node")?;
            if hits.next().is_some() {
                return Err("duplicate node");
            };
            Ok(i)
        };
        let (i, j) = (lookup(from)?, lookup(to)?);
        let (sensor, dense) = (&nodes[i], &nodes[j]);
        if dense["label"] != Dense::NAME {
            continue;
        }
        let c = &sensor["config"];
        let (geometry, pyramid, fused) = match sensor["label"].as_str() {
            Some(PyramidMeasurementBlockF32::NAME) => (
                geometry::<PyramidMeasurementBlockF32>(c)?,
                true,
                Some(PyramidRowReconstructorF32::NAME),
            ),
            Some(PyramidReadoutMeasurementBlockF32::NAME) => (
                geometry::<PyramidReadoutMeasurementBlockF32>(c)?,
                true,
                Some(PyramidReadoutReconstructorF32::NAME),
            ),
            Some(ShackHartmannMeasurementBlockF32::NAME) => (
                geometry::<ShackHartmannMeasurementBlockF32>(c)?,
                false,
                Some(ShackHartmannRowReconstructorF32::NAME),
            ),
            Some(ShackHartmannReadoutMeasurementBlockF32::NAME) => (
                geometry::<ShackHartmannReadoutMeasurementBlockF32>(c)?,
                false,
                Some(ShackHartmannReadoutReconstructorF32::NAME),
            ),
            Some(ShackHartmannWeightedMeasurementBlockF32::NAME) => (
                geometry::<ShackHartmannWeightedMeasurementBlockF32>(c)?,
                false,
                None,
            ),
            _ => continue,
        };
        let (columns, rate) = geometry;
        let d = &dense["config"];
        let config: Projection = decode(d)?;
        let basis = if pyramid {
            (
                schemas::PYRAMID_RECONSTRUCTION_PIXELS_V1,
                schemas::PWFS_RECONSTRUCTOR_V1,
            )
        } else {
            (
                schemas::SHACK_HARTMANN_SLOPES_V1,
                schemas::SHWFS_RECONSTRUCTOR_V1,
            )
        };
        if (
            config.input_schema.as_str(),
            config.reconstructor_schema.as_str(),
        ) != basis
            || config.input_count != columns
            || c.get("rate") != d.get("rate")
        {
            return Err("measurement basis, column count or rate mismatch".into());
        }
        if link.as_object().is_none_or(|m| m.len() != 2) {
            return Err("indexed projection requires a plain measurement link".into());
        }
        let parameter = format!("{to}:reconstructor");
        if links
            .iter()
            .filter(|l| node(&l["input"]) == Some(to))
            .count()
            != 1
            || inputs
                .iter()
                .any(|e| node(e) == Some(to) && endpoint(e) != Some(parameter.as_str()))
        {
            return Err("indexed projection needs one measurement source".into());
        }
        let block = if c.get("block_lines").is_some() {
            "readout-block"
        } else {
            "row-block"
        };
        let data = format!("{from}:{block}");
        let direct = fused.filter(|_| {
            strategy == ExecutionStrategy::Auto
                && serial
                && j == i + 1
                && !nodes.iter().any(|n| n["measurement-source"] == from)
                && sensor.as_object().is_some_and(|n| {
                    n.keys().all(|key| {
                        matches!(
                            key.as_str(),
                            "name" | "label" | "type" | "plugin" | "config"
                        )
                    })
                })
                && sensor["plugin"] == dense["plugin"]
                && sensor["type"] == dense["type"]
                && dense.get("props").is_none()
                && config.coefficient_storage == "fp32"
                && (!pyramid || bounded(&config))
                && !inputs.iter().any(|e| {
                    node(e) == Some(to)
                        || (node(e) == Some(from)
                            && !matches!(endpoint(e), Some(s) if s == from || s == data))
                })
                && !outputs.iter().any(|e| node(e) == Some(from))
                && links
                    .iter()
                    .filter(|l| node(&l["output"]) == Some(from))
                    .count()
                    == 1
        });
        let mut prepared = if direct.is_some() {
            c.clone()
        } else {
            json!({
                "measurement_count":columns, "measurement_block_capacity":columns,"blocks_per_sample":rate,
                "coefficient_storage":config.coefficient_storage, "reconstructor_schema":config.reconstructor_schema,
            })
        };
        for field in [
            "measurements_schema",
            "column_indices_schema",
            "measurement_count_schema",
        ] {
            if direct.is_some() {
                prepared.as_object_mut().unwrap().remove(field);
            } else {
                prepared[field] = c[field].clone();
            }
        }
        if let Some(rate) = d.get("rate") {
            prepared["rate"] = rate.clone();
        }
        prepared["initial_reconstructor"] = d["initial_reconstructor"].clone();
        prepared["reconstructed_count"] = d["output_count"].clone();
        prepared["reconstructed_schema"] = d["output_schema"].clone();
        let (from, to) = (from.to_owned(), to.to_owned());
        let mut replacement = dense.clone();
        replacement["label"] = json!(direct.unwrap_or(Indexed::NAME));
        replacement["config"] = prepared;
        nodes[j] = replacement;
        index -= 1;
        links.remove(index);
        if direct.is_some() {
            nodes.remove(i);
            redirect(
                &mut inputs,
                &mut links,
                "input",
                &from,
                block,
                format!("{to}:{block}"),
            )?;
        } else {
            for port in ["measurements", "columns", "count"] {
                links.push(
                    json!({"output":format!("{from}:{port}"),"input":format!("{to}:{port}")}),
                );
            }
        }
        redirect(
            &mut outputs,
            &mut links,
            "output",
            &to,
            "output",
            format!("{to}:reconstructed"),
        )?;
    }
    graph["inputs"] = Value::Array(inputs);
    graph["outputs"] = Value::Array(outputs);
    graph["nodes"] = Value::Array(nodes);
    graph["links"] = Value::Array(links);
    Ok(document)
}
