//! Three serial, separately captured groups sharing stable device ports.
//! Only the coordinator holds all three executables. Every stage completes
//! before another may read or update the same correction or feedback.
use super::{
    CudaExecutionGroup as Group,
    CudaGroupInput::{External, Link},
    CudaGroupNode as Node, CudaGroupOptions, CudaGroupStage as Stage, Publication, Slice, Step,
};
use crate::{
    CudaCenterOfGravity, CudaClosedLoopIntegrator, CudaCommandConditioning,
    CudaDenseVectorReconstructor, CudaGraphBuilder, CudaMirrorProjection, CudaSccChoppedResidual,
    CudaVdmShapeOffset, CudaVectorGraph, Error,
    driver::{DeviceBuffer, kernel_stream, write_parameter},
};
use filtergraph_algorithms::{
    CameraFrame, DenseVectorReconstructorPlan, DualControlPlan, DualStages, IntermediateStorage,
    LowOrderCentroid, SccPixelResidualError, VectorLinearCombinationPlan,
};
use std::sync::Arc;

struct Ports {
    corrections: [DeviceBuffer<f32>; 2],
    feedback: [DeviceBuffer<f32>; 2],
}

fn span(b: &DeviceBuffer<f32>) -> Slice {
    [b.cu_deviceptr(), b.len() as u64]
}

#[derive(Clone)]
pub(super) struct Binding {
    ports: Arc<Ports>,
    camera: Option<usize>,
    host_centroid: bool,
}

impl Binding {
    pub(super) fn resident(&self) -> Option<Slice> {
        self.camera
            .is_none()
            .then(|| span(&self.ports.corrections[0]))
    }

    pub(super) fn connect(&self, steps: &mut [Step<'_>], mode: u32) -> Result<(), Error> {
        // Only the typed constructors below issue bindings. The integrator and
        // modal projection are the final two members of either camera branch.
        if let Some(i) = self.camera {
            let [sensor @ .., controller, projection] = steps else {
                return Err(Error::Invalid("missing camera control"));
            };
            let feedback = controller
                .feedback
                .take()
                .ok_or(Error::Invalid("missing controller feedback"))?;
            controller.bind(feedback, span(&self.ports.feedback[i]))?;
            if i == 1 {
                let valid = if self.host_centroid {
                    // One host transfer packs two offsets and a byte gate in
                    // the first byte of the last word. The GEMV sees only xy.
                    let [xy, 3] = sensor[0].input else {
                        return Err(Error::Invalid("invalid host centroid extent"));
                    };
                    sensor[0].outputs.push([xy, 2]);
                    [xy + 2 * size_of::<f32>() as u64, 1]
                } else {
                    sensor[1]
                        .validity
                        .ok_or(Error::Invalid("missing centroid validity"))?
                };
                let target = controller
                    .validity
                    .take()
                    .ok_or(Error::Invalid("missing measurement gate"))?;
                controller.bind(target, valid)?;
            }
            // Priming still updates the chopped exposure, but may coincide with
            // an independent centroid publication. Keep the prior correction.
            if i != 0 || mode != 0 {
                projection.bind(projection.outputs[0], span(&self.ports.corrections[i]))?;
            }
        } else {
            let [sum, _, _, _, _, first, second] = steps else {
                return Err(Error::Invalid("missing mirror stages"));
            };
            let right = sum
                .second_input
                .take()
                .ok_or(Error::Invalid("missing second correction"))?;
            sum.bind(right, span(&self.ports.corrections[1]))?;
            first.bind(first.outputs[0], span(&self.ports.feedback[0]))?;
            second.bind(second.outputs[0], span(&self.ports.feedback[1]))?;
        }
        Ok(())
    }
}

/// Captured stages for [filtergraph_algorithms::DualController]. A branch
/// returns status only. Mirror publication reads back the demanded command.
/// A failed stage requires reset. A driver fault requires a new controller.
pub struct CudaDualStages {
    device: usize,
    options: CudaGroupOptions,
    cameras: [Group; 2],
    shared: Group,
    ports: Arc<Ports>,
    lengths: [usize; 2],
    host_centroid: Option<LowOrderCentroid>,
}

fn push(nodes: &mut Vec<Node>, stage: Stage, source: Option<(usize, usize)>) {
    let input = source.map_or(External, |(node, port)| Link { node, port });
    nodes.push(Node {
        stage,
        inputs: vec![input],
        outputs: vec![false],
    });
}

/// Location and numerical order for a dual controller's centroid.
/// A storage strategy must never change the reference calibration.
#[derive(Clone, Copy, Debug, Default)]
pub enum CentroidExecution {
    /// Ordered CPU measurement followed by device control.
    Host,
    /// Calibrated detector order on the device.
    #[default]
    Ordered,
    /// Opt into the guarded parallel reduction on eligible windows.
    Guarded,
}

impl CudaDualStages {
    /// Effective selected-pixel storage for SCC and the low-order camera.
    /// On CUDA an identity selection already occupies the full input port.
    pub fn selection_storage(&self) -> [IntermediateStorage; 2] {
        [
            self.cameras[0]
                .detector_storage()
                .expect("SCC is the first camera stage"),
            self.host_centroid.as_ref().map_or(
                IntermediateStorage::Materialized,
                LowOrderCentroid::selection_storage,
            ),
        ]
    }

    /// Capture a full-support SCC residual, a selected-pixel centroid and
    /// one shared DM with per-camera anti-windup. Bind calibration up front.
    pub fn new(device: usize, plan: DualControlPlan<'_>) -> Result<Self, Error> {
        Self::with_options(
            device,
            plan,
            CentroidExecution::Ordered,
            CudaGroupOptions::default(),
        )
    }

    /// Measure the ordered low-order centroid on the host, then run all
    /// control, SCC and mirror stages on the selected CUDA device.
    pub fn with_host_centroid(device: usize, plan: DualControlPlan<'_>) -> Result<Self, Error> {
        Self::with_options(
            device,
            plan,
            CentroidExecution::Host,
            CudaGroupOptions::default(),
        )
    }

    /// Accept rotating page-locked camera sources for synchronous replay.
    /// The optional host centroid still uploads only its packed measurement.
    pub fn with_registered_inputs(
        device: usize,
        plan: DualControlPlan<'_>,
        host_centroid: bool,
    ) -> Result<Self, Error> {
        Self::with_options(
            device,
            plan,
            if host_centroid {
                CentroidExecution::Host
            } else {
                CentroidExecution::Ordered
            },
            CudaGroupOptions {
                registered_inputs: true,
                ..Default::default()
            },
        )
    }

    /// Opt into [CudaCenterOfGravity::with_parallel_reduction] for the low-order sensor.
    pub fn with_parallel_centroid(
        device: usize,
        plan: DualControlPlan<'_>,
        registered_inputs: bool,
    ) -> Result<Self, Error> {
        Self::with_options(
            device,
            plan,
            CentroidExecution::Guarded,
            CudaGroupOptions {
                registered_inputs,
                ..Default::default()
            },
        )
    }

    /// Capture with independent storage, registration and centroid policies.
    pub fn with_options(
        device: usize,
        plan: DualControlPlan<'_>,
        centroid: CentroidExecution,
        options: CudaGroupOptions,
    ) -> Result<Self, Error> {
        let registered_inputs = options.registered_inputs;
        let host_centroid = matches!(centroid, CentroidExecution::Host);
        if !plan.compatible() {
            return Err(Error::Invalid("dual controller dimensions"));
        }
        let lengths = [
            plan.scc.selection().image_extent(),
            plan.low_order_pixels.image_extent(),
        ];
        let extent = plan.cameras[0].projection.rows();
        let stream = kernel_stream(device)?;
        let zero = |n| DeviceBuffer::zeroed(&stream, n);
        let ports = Arc::new(Ports {
            corrections: [zero(extent)?, zero(extent)?],
            feedback: [
                zero(plan.cameras[0].controller.state_length())?,
                zero(plan.cameras[1].controller.state_length())?,
            ],
        });
        stream.synchronize()?;
        let dense = |matrix: &DenseVectorReconstructorPlan| -> Result<_, Error> {
            Ok(Stage::Dense(Box::new(CudaDenseVectorReconstructor::new(
                device, matrix,
            )?)))
        };
        let capture = |nodes, camera| {
            Group::prepare(
                device,
                nodes,
                None,
                false,
                Some(Binding {
                    ports: ports.clone(),
                    camera,
                    host_centroid,
                }),
                CudaGroupOptions {
                    registered_inputs: registered_inputs && !(host_centroid && camera == Some(1)),
                    ..options
                },
            )
        };
        let camera = |i: usize| -> Result<Group, Error> {
            let control = &plan.cameras[i];
            let mut nodes = Vec::new();
            let integrator = if i == 0 {
                push(
                    &mut nodes,
                    Stage::Chopped(Box::new(CudaSccChoppedResidual::new(device, plan.scc)?)),
                    None,
                );
                CudaClosedLoopIntegrator::new(device, control.controller)?
            } else {
                let mut b = CudaGraphBuilder::new(device)?;
                if host_centroid {
                    let input = b.input_f32(3)?;
                    let output = b.ndarray_copy_f32(&input)?;
                    push(
                        &mut nodes,
                        Stage::Copy(Box::new(b.build_host(input, output)?)),
                        None,
                    );
                    nodes[0].outputs.push(false);
                } else {
                    let input = b.input_f32(lengths[1])?;
                    let output = b.pixel_selection_f32(&input, plan.low_order_pixels)?;
                    push(
                        &mut nodes,
                        Stage::Selection(Box::new(b.build_host(input, output)?)),
                        None,
                    );
                    push(
                        &mut nodes,
                        Stage::Centroid(Box::new(
                            if matches!(centroid, CentroidExecution::Guarded) {
                                CudaCenterOfGravity::with_parallel_reduction(device, plan.centroid)?
                            } else {
                                CudaCenterOfGravity::new(device, plan.centroid)?
                            },
                        )),
                        Some((0, 0)),
                    );
                }
                CudaClosedLoopIntegrator::with_measurement_validity(device, control.controller, 1)?
            };
            let sensor = nodes.len() - 1;
            let port = usize::from(i == 1 && host_centroid);
            push(
                &mut nodes,
                dense(control.reconstruction)?,
                Some((sensor, port)),
            );
            push(
                &mut nodes,
                Stage::Vector(Box::new(CudaVectorGraph::offset(
                    device,
                    control.reference,
                )?)),
                Some((sensor + 1, 0)),
            );
            push(
                &mut nodes,
                Stage::Controller(Box::new(integrator)),
                Some((sensor + 2, 0)),
            );
            push(
                &mut nodes,
                dense(control.projection)?,
                Some((sensor + 3, 0)),
            );
            capture(nodes, Some(i))
        };
        let cameras = [camera(0)?, camera(1)?];
        let mut nodes = Vec::new();
        let sum = VectorLinearCombinationPlan::new(extent, 1., 1.)?;
        push(
            &mut nodes,
            Stage::Vector(Box::new(CudaVectorGraph::linear_combination(device, &sum)?)),
            None,
        );
        push(
            &mut nodes,
            Stage::Shape(Box::new(CudaVdmShapeOffset::new(device, plan.shape)?)),
            Some((0, 0)),
        );
        push(
            &mut nodes,
            Stage::Projection(Box::new(CudaMirrorProjection::vdm_to_pdm(
                device,
                plan.completion,
            )?)),
            Some((1, 0)),
        );
        push(
            &mut nodes,
            Stage::Command(Box::new(CudaCommandConditioning::pdm(
                device,
                plan.command,
            )?)),
            Some((2, 0)),
        );
        nodes[3].outputs = vec![true, false];
        push(&mut nodes, dense(plan.feedback)?, Some((3, 1)));
        for selector in plan.selectors {
            push(&mut nodes, dense(selector)?, Some((4, 0)));
        }
        let shared = capture(nodes, None)?;
        Ok(Self {
            device,
            options,
            cameras,
            shared,
            ports,
            lengths,
            host_centroid: host_centroid
                .then(|| {
                    LowOrderCentroid::with_strategy(
                        plan.low_order_pixels,
                        plan.centroid,
                        options.strategy,
                    )
                })
                .transpose()
                .map_err(|_| Error::Invalid("host centroid calibration"))?,
        })
    }
}

impl DualStages for CudaDualStages {
    type Error = Error;
    fn image_lengths(&self) -> [usize; 2] {
        self.lengths
    }
    fn scc(&mut self, frame: CameraFrame<'_>) -> Result<bool, Error> {
        let group = &mut self.cameras[0];
        match group.process_chopped(frame.pixels, Some(frame.metadata)) {
            Ok(true) => Ok(true),
            Ok(false) => Err(Error::Invalid("SCC control rejected")),
            Err(Error::SccPixelResidual(SccPixelResidualError::IncompletePair)) => Ok(false),
            Err(e) => Err(e),
        }
    }
    fn low_order(&mut self, frame: CameraFrame<'_>) -> Result<(), Error> {
        let packed;
        let input = if let Some(measurement) = &mut self.host_centroid {
            let ([x, y], valid) = measurement
                .measure(frame.pixels)
                .map_err(|_| Error::Invalid("low-order measurement rejected"))?;
            packed = [x, y, f32::from_ne_bytes([u8::from(valid), 0, 0, 0])];
            &packed[..]
        } else {
            frame.pixels
        };
        if self.cameras[1].process_f32(input)? {
            Ok(())
        } else {
            Err(Error::Invalid("low-order branch rejected"))
        }
    }
    fn mirror(&mut self) -> Result<(), Error> {
        self.shared.execute_staged()?;
        if self.shared.complete_staged(Publication::Whole)? {
            Ok(())
        } else {
            Err(Error::Invalid("shared mirror rejected"))
        }
    }
    fn demanded(&self) -> Option<&[f32]> {
        self.shared.output(3, 0)
    }
    fn reset(&mut self) -> Result<(), Error> {
        for group in self.cameras.iter_mut().chain([&mut self.shared]) {
            if group.is_faulted() {
                return Err(Error::Faulted);
            }
            group.reset();
        }
        for buffer in self.ports.corrections.iter().chain(&self.ports.feedback) {
            write_parameter(buffer, &vec![0.; buffer.len()])?;
        }
        Ok(())
    }
}

impl CudaDualStages {
    /// Reuse the configured stages, omitting camera uploads and command
    /// readback from the captures. Called before the first exposure.
    pub(crate) fn prepare_device(&mut self) -> Result<(), Error> {
        if self.host_centroid.is_some() {
            return Err(Error::Invalid("device frames require a device centroid"));
        }
        for (index, group) in self
            .cameras
            .iter_mut()
            .chain([&mut self.shared])
            .enumerate()
        {
            group.stream.synchronize()?;
            let mut prepared = group.prepared.take().ok_or(Error::Faulted)?;
            let binding = prepared.boundary.dual.clone();
            let mut nodes = std::mem::take(&mut prepared.nodes);
            drop(prepared);
            if index == 2 {
                nodes[3].outputs[0] = false;
            }
            *group = Group::prepare(
                self.device,
                nodes,
                None,
                false,
                binding,
                CudaGroupOptions {
                    registered_inputs: true,
                    ..self.options
                },
            )?;
            if index < 2 && group.prepared.as_ref().unwrap().boundary.upload.is_none() {
                return Err(Error::Invalid("missing device input"));
            }
        }
        Ok(())
    }

    pub(crate) fn update_device(
        &mut self,
        io: &crate::DeviceFrame<'_>,
        index: usize,
        sample: filtergraph_algorithms::SampleMetadata,
    ) -> Result<bool, Error> {
        let group = &mut self.cameras[index];
        if group.fallback || group.faulted {
            return Err(Error::Faulted);
        }
        let boundary = &group.prepared.as_ref().unwrap().boundary;
        let dst = boundary
            .upload
            .ok_or(Error::Invalid("expected detached input"))?;
        io.load_range(index, dst, boundary.input.len())?;
        io.wait()?;
        if index == 0 {
            group.chopped_staged = true;
            match group.finish_chopped(Some(sample), super::FrameInput::Device) {
                Ok(true) => Ok(true),
                Err(Error::SccPixelResidual(SccPixelResidualError::IncompletePair)) => Ok(false),
                Ok(false) => Err(Error::Invalid("SCC control rejected")),
                Err(e) => Err(e),
            }
        } else {
            group.launch_mode(0, super::FrameInput::Device)?;
            if !group.complete_staged(Publication::Sequential)? {
                return Err(Error::Invalid("low-order branch rejected"));
            }
            Ok(true)
        }
    }

    pub(crate) fn publish_device(&self, io: &crate::DeviceFrame<'_>) -> Result<(), Error> {
        let p = self.shared.prepared.as_ref().ok_or(Error::Faulted)?;
        let Stage::Command(command) = &p.nodes[3].stage else {
            return Err(Error::Invalid("missing mirror command"));
        };
        io.publish(0, command.demanded_device_address()?)
    }

    pub(crate) fn check_device(&self, io: &crate::DeviceFrame<'_>) -> Result<(), Error> {
        let p = self.shared.prepared.as_ref().ok_or(Error::Faulted)?;
        let bytes = p.paired_publications[3]
            .first()
            .ok_or(Error::Invalid("missing command size"))?
            .bytes;
        io.check(
            &self.shared.stream,
            &std::array::from_fn::<_, 2, _>(|i| {
                if io.present(i) {
                    4 * self.lengths[i]
                } else {
                    0
                }
            }),
            &[bytes],
        )
    }
}

/// A dual-camera controller with device inputs and a device mirror command.
pub struct DeviceDual(filtergraph_algorithms::DualController<CudaDualStages>);
impl DeviceDual {
    /// Retain the existing camera calibrations and command identity domain.
    pub fn prepare(
        mut owner: filtergraph_algorithms::DualController<CudaDualStages>,
    ) -> Result<Self, Error> {
        owner
            .prepare_storage(CudaDualStages::prepare_device)
            .map_err(|_| Error::Invalid("dual device preparation"))?;
        Ok(Self(owner))
    }

    /// Reset camera histories, controller state and command generation together.
    pub fn reset(&mut self) -> Result<(), Error> {
        self.0.reset().map_err(|_| Error::Faulted)
    }

    pub(crate) fn process(
        &mut self,
        io: &crate::DeviceFrame<'_>,
        samples: [Option<filtergraph_algorithms::SampleMetadata>; 2],
    ) -> Result<Option<filtergraph_algorithms::SampleMetadata>, Error> {
        use filtergraph_algorithms::DualControlError;
        let arrivals = std::array::from_fn(|i| samples[i].map(|meta| (meta, io.elements(i))));
        self.0
            .process_with(
                arrivals,
                |stages, i, sample| {
                    stages.check_device(io)?;
                    stages.update_device(io, i, sample)
                },
                |stages| stages.publish_device(io).map_err(DualControlError::Stage),
            )
            .map(|publication| publication.map(|p| p.metadata))
            .map_err(|e| match e {
                DualControlError::Stage(error) => error,
                _ => Error::Invalid("dual camera frame"),
            })
    }
}
