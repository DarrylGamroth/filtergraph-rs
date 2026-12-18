//! Resolve composed reconstruction before loading a JSON graph into PipeWire.
use filtergraph_algorithms::ExecutionStrategy;
use filtergraph_fgn::reconstruction::prepare_reconstruction;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let strategy = match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => ExecutionStrategy::Auto,
        [s] if s == "--materialized" => ExecutionStrategy::Materialized,
        _ => {
            return Err(
                "usage: prepare-reconstruction [--materialized] < input.json > output.json".into(),
            );
        }
    };
    let document = serde_json::from_reader(std::io::stdin().lock())?;
    serde_json::to_writer_pretty(
        std::io::stdout().lock(),
        &prepare_reconstruction(document, strategy)?,
    )?;
    Ok(())
}
