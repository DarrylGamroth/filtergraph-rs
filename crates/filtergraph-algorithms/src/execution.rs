//! Storage choices made while preparing a graph, independent of numerical policy.

/// Policy for optional private detector intermediates. A public port, retained
/// state or shared value always keeps the storage required by its consumers.
/// Neither policy authorizes a change of precision, reduction order or backend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExecutionStrategy {
    /// Allow a proven direct read or compact representation for this backend.
    #[default]
    Auto,
    /// Keep the complete intermediate even when a private shortcut is available.
    Materialized,
}

/// Effective storage at one prepared producer-consumer boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntermediateStorage {
    /// The consumer reads samples from the original input.
    Direct,
    /// Store only the part of the producer used downstream.
    Compact,
    /// Store all the producer's output elements.
    Materialized,
}
