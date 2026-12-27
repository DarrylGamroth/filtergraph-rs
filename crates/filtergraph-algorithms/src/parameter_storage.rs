//! Instance-local storage for immutable coefficient replacements.

use alloc::sync::Arc;
use alloc::vec::Vec;

/// Two or optionally three private arrays per port, provisioned on first use.
/// A plan may outlive adoption because a buffer is writable only while
/// exclusively owned here. Startup coefficients are never cached.
#[derive(Default)]
pub struct ParameterStorage {
    ports: Vec<(usize, ParameterBuffers)>,
    triple: bool,
}

/// A declaration's private FP32 parameter buffers on the control path.
#[derive(Default)]
pub struct ParameterBuffers {
    buffers: [Option<Arc<[f32]>>; 3],
    triple: bool,
}

impl ParameterStorage {
    /// Cache up to three coefficient arrays per participating port.
    pub fn triple_buffered() -> Self {
        Self {
            ports: Vec::new(),
            triple: true,
        }
    }

    /// Used by the declaration macro for a storage-aware replacement.
    #[doc(hidden)]
    pub fn port(&mut self, port: usize) -> &mut ParameterBuffers {
        let index = self
            .ports
            .iter()
            .position(|(i, _)| *i == port)
            .unwrap_or_else(|| {
                self.ports.push((
                    port,
                    ParameterBuffers {
                        triple: self.triple,
                        ..Default::default()
                    },
                ));
                self.ports.len() - 1
            });
        &mut self.ports[index].1
    }
}

impl ParameterBuffers {
    /// Copy a complete borrowed array before scientific validation. A failed
    /// transaction drops the candidate and makes its storage available again.
    pub fn copy(&mut self, values: &[f32]) -> Arc<[f32]> {
        self.fill(
            values.len(),
            |dest| dest.copy_from_slice(values),
            || values.into(),
        )
    }

    /// Gather a checked acquisition mapping without an intermediate plane.
    pub(crate) fn gather(&mut self, values: &[f32], indices: &[usize]) -> Arc<[f32]> {
        self.fill(
            indices.len(),
            |dest| {
                for (out, &index) in dest.iter_mut().zip(indices) {
                    *out = values[index];
                }
            },
            || indices.iter().map(|&index| values[index]).collect(),
        )
    }

    fn fill(
        &mut self,
        len: usize,
        write: impl FnOnce(&mut [f32]),
        allocate: impl FnOnce() -> Arc<[f32]>,
    ) -> Arc<[f32]> {
        let capacity = if self.triple { 3 } else { 2 };
        let buffers = &mut self.buffers[..capacity];
        for buffer in buffers.iter_mut().flatten() {
            if buffer.len() == len
                && let Some(dest) = Arc::get_mut(buffer)
            {
                write(dest);
                return Arc::clone(buffer);
            }
        }
        let owned = allocate();
        // A native caller can retain all plans. Keep the cache bounded and
        // return detached storage until a buffer becomes exclusive again.
        if let Some(slot) = buffers.iter_mut().find(|slot| match slot {
            None => true,
            Some(old) => old.len() != len && Arc::strong_count(old) == 1,
        }) {
            *slot = Some(Arc::clone(&owned));
        }
        owned
    }
}
