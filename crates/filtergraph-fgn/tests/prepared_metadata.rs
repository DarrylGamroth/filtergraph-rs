//! Native buffer admission, sample metadata, and publication.
use core::ffi::{CStr, c_void};
use filtergraph_algorithms::{
    AlgorithmConfiguration, AlgorithmDeclaration, AlgorithmInputs, AlgorithmOutputs, AlgorithmPort,
    AlgorithmProcessResult, ChoppedDetectorDifferenceF32, ChoppedImageDifferenceF32 as Chopped,
    ClosedLoopIntegratorF32, LeakyIntegratorF32, PreparedAlgorithm, SccPixelResidualF32,
    ValidityGatedClosedLoopIntegratorF32,
};
use filtergraph_fgn::{
    AlgorithmDescriptor, Bool8, DeclaredPlugin, ExposureMatchF32, abi, descriptor,
};
use std::sync::atomic::{AtomicUsize, Ordering};

const STRICT: &CStr =
    c"{\"pixel_count\":2,\"trigger_high_is_fringed\":true,\"require_acquisition_identity\":true}";
const DEFAULT: &CStr = c"{\"pixel_count\":2,\"trigger_high_is_fringed\":true}";

// This test-only forwarding declaration counts entry to the real Chopped
// scientific call, so rejection by FGN preflight is distinguishable from a
// later rejection by the algorithm's own metadata guards.
struct CountedChopped;
static SCIENTIFIC_CALLS: AtomicUsize = AtomicUsize::new(0);
impl AlgorithmDeclaration for CountedChopped {
    type Configuration = <Chopped as AlgorithmDeclaration>::Configuration;
    type Plan = <Chopped as AlgorithmDeclaration>::Plan;
    type Workspace = <Chopped as AlgorithmDeclaration>::Workspace;
    type PreparationError = <Chopped as AlgorithmDeclaration>::PreparationError;
    type ProcessError = <Chopped as AlgorithmDeclaration>::ProcessError;
    type ScalarProperties = <Chopped as AlgorithmDeclaration>::ScalarProperties;
    type Parameters = <Chopped as AlgorithmDeclaration>::Parameters;
    type ParameterError = <Chopped as AlgorithmDeclaration>::ParameterError;
    const NAME: &'static str = Chopped::NAME;
    const CONFIGURATION: &'static [AlgorithmConfiguration] = Chopped::CONFIGURATION;
    const PORTS: &'static [AlgorithmPort] = Chopped::PORTS;
    fn required_sample_metadata(plan: &Self::Plan, port: usize) -> &'static [&'static str] {
        Chopped::required_sample_metadata(plan, port)
    }
    fn prepare(c: Self::Configuration) -> Result<PreparedAlgorithm<Self>, Self::PreparationError> {
        let (plan, workspace, formats) = Chopped::prepare(c)?.into_parts();
        Ok(PreparedAlgorithm::new(plan, workspace, formats))
    }
    fn process(
        plan: &Self::Plan,
        workspace: &mut Self::Workspace,
        inputs: AlgorithmInputs<'_, '_>,
        outputs: AlgorithmOutputs<'_, '_>,
    ) -> Result<AlgorithmProcessResult, Self::ProcessError> {
        SCIENTIFIC_CALLS.fetch_add(1, Ordering::SeqCst);
        <Chopped as AlgorithmDeclaration>::process(plan, workspace, inputs, outputs)
    }
}

struct Instance<'a> {
    descriptor: &'a abi::Descriptor,
    data: *mut c_void,
    _executor: Box<abi::Executor>,
}
impl<'a> Instance<'a> {
    fn new(descriptor: &'a abi::Descriptor, config: &CStr) -> Result<Self, i32> {
        let executor = Box::new(abi::Executor {
            struct_size: size_of::<abi::Executor>() as u32,
            version: abi::EXECUTOR_VERSION,
            flags: 0,
            n_lanes: 1,
            data: core::ptr::null_mut(),
            run_dense_f32: None,
            run_lanes: None,
            cache_line_size: 64,
            reserved: 0,
        });
        let mut data = core::ptr::null_mut();
        // SAFETY: descriptor tables, executor, config and result are live and aligned.
        let result = unsafe {
            descriptor.instantiate.unwrap()(descriptor, config.as_ptr(), &*executor, &mut data)
        };
        if result != 0 {
            assert!(data.is_null(), "failed admission published an instance");
            return Err(result);
        }
        assert!(!data.is_null());
        Ok(Self {
            descriptor,
            data,
            _executor: executor,
        })
    }
    fn formats<const N: usize>(&self) -> [*const abi::Format; N] {
        let mut formats = [core::ptr::null(); N];
        for (port, format) in formats.iter_mut().enumerate() {
            // SAFETY: this instance and each writable format pointer remain live.
            assert_eq!(
                unsafe { self.descriptor.get_port_format.unwrap()(self.data, port as u32, format) },
                0
            );
        }
        formats
    }
}
impl Drop for Instance<'_> {
    fn drop(&mut self) {
        // SAFETY: the unique successfully admitted instance is cleaned up once.
        unsafe { self.descriptor.cleanup.unwrap()(self.data) };
    }
}

// Clone POD ABI tables into local owned storage, never mutating descriptor globals.
struct DescriptorCopy {
    descriptor: Box<abi::Descriptor>,
    _ports: Box<[abi::PortInfo]>,
    _metas: Vec<Box<[abi::SpaMetaRequirement]>>,
}
impl DescriptorCopy {
    fn input_layouts(
        source: &abi::Descriptor,
        change: impl FnOnce(&mut Vec<abi::SpaMetaRequirement>),
    ) -> Self {
        // SAFETY: AlgorithmDescriptor owns complete immutable POD ABI tables.
        let mut descriptor = Box::new(unsafe { core::ptr::read(source) });
        let mut ports: Box<[_]> = (0..source.n_ports as usize)
            .map(|i| unsafe { core::ptr::read(source.ports.add(i)) })
            .collect();
        let mut tables = Vec::new();
        let mut change = Some(change);
        for (index, port) in ports.iter_mut().enumerate() {
            let mut records = if port.n_metas == 0 {
                Vec::new()
            } else {
                // SAFETY: the original metadata array has the declared extent.
                unsafe { core::slice::from_raw_parts(port.metas, port.n_metas as usize) }.to_vec()
            };
            if index == 0 {
                change.take().unwrap()(&mut records);
            }
            let records = records.into_boxed_slice();
            port.n_metas = records.len() as u32;
            port.metas = records.as_ptr();
            tables.push(records);
        }
        descriptor.ports = ports.as_ptr();
        Self {
            descriptor,
            _ports: ports,
            _metas: tables,
        }
    }
}

#[test]
fn prepared_requirements_admit_layouts_before_publishing_an_instance() {
    let owned = AlgorithmDescriptor::new_with_metadata::<Chopped>(&[]).unwrap();
    let source = owned.as_abi();
    // SAFETY: source owns its immutable metadata table for this test's lifetime.
    let original = unsafe {
        core::slice::from_raw_parts((*source.ports).metas, (*source.ports).n_metas as usize)
    };
    let snapshot: Vec<_> = original
        .iter()
        .map(|r| (r.type_, r.size, r.flags, r.reserved))
        .collect();
    assert_eq!(snapshot.len(), 4);
    assert!(snapshot.iter().all(|r| r.2 == 0));
    Instance::new(source, STRICT).unwrap();
    let kind_only = DescriptorCopy::input_layouts(source, |records| {
        records.retain(|r| r.type_ == abi::META_OPTICAL_CHOPPING)
    });
    Instance::new(&kind_only.descriptor, DEFAULT).unwrap();
    for required in [
        abi::META_ACQUISITION_IDENTITY,
        abi::META_EXPOSURE_TIMING,
        abi::META_OPTICAL_CHOPPING,
    ] {
        let omitted = DescriptorCopy::input_layouts(source, |records| {
            records.retain(|r| r.type_ != required)
        });
        assert_eq!(
            Instance::new(&omitted.descriptor, STRICT).err(),
            Some(-abi::EINVAL)
        );
        let wrong_size = DescriptorCopy::input_layouts(source, |records| {
            records
                .iter_mut()
                .find(|r| r.type_ == required)
                .unwrap()
                .size += 8
        });
        assert_eq!(
            Instance::new(&wrong_size.descriptor, STRICT).err(),
            Some(-abi::EINVAL)
        );
    }
    assert_eq!(
        original
            .iter()
            .map(|r| (r.type_, r.size, r.flags, r.reserved))
            .collect::<Vec<_>>(),
        snapshot
    );
}

// All pointers target stable owned allocations, including eight-byte metadata
// payloads; moving Packet never relocates payload, descriptors, or chunks.
struct Packet<T> {
    payload: Box<[T]>,
    chunk: Box<abi::SpaChunk>,
    header: Box<abi::SpaMetaHeader>,
    identity: Box<abi::SpaMetaAcquisitionIdentity>,
    exposure: Box<abi::SpaMetaExposureTiming>,
    optical: Box<abi::SpaMetaOpticalChopping>,
    _trigger: Box<abi::SpaMetaElectricalTrigger>,
    _metas: Box<[abi::SpaMeta]>,
    _data: Box<abi::SpaData>,
    buffer: Box<abi::SpaBuffer>,
}
impl<T> Packet<T> {
    fn new(values: Vec<T>, extras: &[u32]) -> Self {
        let mut payload = values.into_boxed_slice();
        let bytes = size_of_val(&*payload) as u64;
        let mut chunk = Box::new(abi::SpaChunk {
            offset: 0,
            size: bytes,
            stride: size_of::<T>() as i64,
            flags: 0,
            reserved: 0,
        });
        let mut header = Box::new(abi::SpaMetaHeader {
            flags: 0,
            offset: 0,
            pts: 0,
            dts_offset: 0,
            seq: 100,
        });
        let mut identity = Box::<abi::SpaMetaAcquisitionIdentity>::default();
        let mut exposure = Box::<abi::SpaMetaExposureTiming>::default();
        let mut optical = Box::<abi::SpaMetaOpticalChopping>::default();
        let mut trigger = Box::<abi::SpaMetaElectricalTrigger>::default();
        fn meta<U>(type_: u32, value: &mut U) -> abi::SpaMeta {
            abi::SpaMeta {
                type_,
                size: size_of::<U>() as u32,
                data: core::ptr::from_mut(value).cast(),
            }
        }
        let mut metas = vec![meta(abi::META_HEADER, &mut *header)];
        for &type_ in extras {
            metas.push(match type_ {
                abi::META_ACQUISITION_IDENTITY => meta(type_, &mut *identity),
                abi::META_EXPOSURE_TIMING => meta(type_, &mut *exposure),
                abi::META_OPTICAL_CHOPPING => meta(type_, &mut *optical),
                abi::META_ELECTRICAL_TRIGGER => meta(type_, &mut *trigger),
                _ => panic!("unsupported test record"),
            });
        }
        let mut metas = metas.into_boxed_slice();
        let mut data = Box::new(abi::SpaData {
            type_: 0,
            flags: 0,
            fd: -1,
            mapoffset: 0,
            maxsize: bytes,
            data: payload.as_mut_ptr().cast(),
            chunk: &mut *chunk,
        });
        let buffer = Box::new(abi::SpaBuffer {
            n_metas: metas.len() as u32,
            n_datas: 1,
            metas: metas.as_mut_ptr(),
            datas: &mut *data,
        });
        Self {
            payload,
            chunk,
            header,
            identity,
            exposure,
            optical,
            _trigger: trigger,
            _metas: metas,
            _data: data,
            buffer,
        }
    }
    fn abi(&mut self, format: *const abi::Format) -> abi::Buffer {
        abi::Buffer {
            buffer: &mut *self.buffer,
            format,
        }
    }
    fn acquisition(&mut self, physical_sequence: u64, publication_sequence: u64, kind: u32) {
        self.header.seq = publication_sequence;
        *self.identity = abi::SpaMetaAcquisitionIdentity {
            flags: 1,
            reserved: 0,
            domain: [1; 16],
            generation: 1,
            sequence: physical_sequence,
        };
        *self.exposure = abi::SpaMetaExposureTiming {
            flags: 2,
            clock: 0,
            start_nsec: 0,
            duration_nsec: 20,
        };
        *self.optical = abi::SpaMetaOpticalChopping {
            flags: 1,
            classification: kind,
        };
    }
}
const ALL: &[u32] = &[
    abi::META_OPTICAL_CHOPPING,
    abi::META_ELECTRICAL_TRIGGER,
    abi::META_ACQUISITION_IDENTITY,
    abi::META_EXPOSURE_TIMING,
];

#[test]
fn scc_residual_rejects_unusable_samples_and_keeps_buffer_faults_fatal() {
    let owned = AlgorithmDescriptor::new::<SccPixelResidualF32>().unwrap();
    let descriptor = owned.as_abi();
    assert_eq!(descriptor.process_flags, abi::PROCESS_FLAG_SAMPLE_REJECTION);
    assert_eq!(
        AlgorithmDescriptor::new::<LeakyIntegratorF32>()
            .unwrap()
            .as_abi()
            .process_flags,
        0
    );
    let instance = Instance::new(
        descriptor,
        c"{\"pixel_count\":3,\"mask\":[true,false,true],\"initial_reference_image\":[0.5,0,-0.25],\"minimum_valid_fraction\":0.5}",
    )
    .unwrap();
    let formats = instance.formats::<8>();
    let mut invalid_reference = Packet::new(vec![f32::NAN, 0., 0.], &[]);
    let mut prepared = core::ptr::null_mut();
    // SAFETY: the parameter, instance, and writable token pointer are live.
    assert_eq!(
        unsafe {
            descriptor.prepare_parameter.unwrap()(
                instance.data,
                6,
                &invalid_reference.abi(formats[6]),
                &mut prepared,
            )
        },
        -abi::EINVAL
    );
    assert!(prepared.is_null());

    let mut difference = Packet::new(vec![1.0f32, 2., 3.], &[]);
    let mut upstream_validity = Packet::new(vec![1u8; 3], &[]);
    let mut pair = Packet::new(vec![1u8], &[]);
    let mut residuals = Packet::new(vec![71.0f32; 2], &[]);
    let mut selected_validity = Packet::new(vec![1u8; 2], &[]);
    let mut fraction = Packet::new(vec![71.0f32], &[]);

    let bytes = difference.chunk.size;
    let cases = [
        (1, [1, 1, 1], bytes, 0),
        (0, [1, 1, 1], bytes, abi::SAMPLE_REJECTED),
        (255, [1, 1, 1], bytes, abi::SAMPLE_REJECTED),
        (1, [0, 1, 0], bytes, abi::SAMPLE_REJECTED),
        (0, [1, 1, 1], bytes - 4, -abi::EMSGSIZE),
        (0, [2, 1, 1], bytes, -abi::EINVAL),
        (1, [1, 1, 0], bytes, 0),
    ];
    for (index, (status, validity, difference_bytes, expected)) in cases.into_iter().enumerate() {
        difference.chunk.size = difference_bytes;
        difference.header.seq = index as u64 + 101;
        upstream_validity.payload.copy_from_slice(&validity);
        pair.payload[0] = status;
        let disconnected = abi::Buffer {
            buffer: core::ptr::null_mut(),
            format: core::ptr::null(),
        };
        let inputs = [
            difference.abi(formats[0]),
            upstream_validity.abi(formats[1]),
            pair.abi(formats[2]),
            disconnected,
            disconnected,
        ];
        let mut outputs = [
            residuals.abi(formats[3]),
            selected_validity.abi(formats[4]),
            fraction.abi(formats[5]),
        ];
        // SAFETY: each ABI buffer borrows distinct, live packet storage.
        assert_eq!(
            unsafe {
                descriptor.process.unwrap()(
                    instance.data,
                    inputs.as_ptr(),
                    5,
                    outputs.as_mut_ptr(),
                    3,
                )
            },
            expected,
            "sample {index}"
        );
        let chunks = [
            residuals.chunk.size,
            selected_validity.chunk.size,
            fraction.chunk.size,
        ];
        let sequences = [
            residuals.header.seq,
            selected_validity.header.seq,
            fraction.header.seq,
        ];
        if expected == 0 {
            assert_eq!(chunks, [8, 2, 4]);
            assert_eq!(sequences, [difference.header.seq; 3]);
        } else {
            assert_eq!(chunks, [0; 3]);
            assert_eq!(sequences, [0; 3]);
        }
    }
    assert_eq!(&*residuals.payload, &[0.5, 0.]);
    assert_eq!(&*selected_validity.payload, &[1, 0]);
    assert_eq!(&*fraction.payload, &[0.5]);
}

#[test]
fn missing_produced_record_does_not_consume_the_exposure() {
    let owned = AlgorithmDescriptor::new::<ChoppedDetectorDifferenceF32>().unwrap();
    let descriptor = owned.as_abi();
    let instance = Instance::new(
        descriptor,
        c"{\"image_size\":[1,2],\"input_schema\":\"pipewireao/test-detector-f32/1\"}",
    )
    .unwrap();
    let formats = instance.formats::<3>();
    let produced = &[abi::META_ACQUISITION_IDENTITY, abi::META_EXPOSURE_TIMING];
    let mut input = Packet::new(vec![10.0f32, 20.0], ALL);
    let mut difference = Packet::new(vec![0.0f32; 2], produced);
    let mut status = Packet::new(vec![0u8], produced);
    let mut missing_exposure = Packet::new(vec![99u8], &[abi::META_ACQUISITION_IDENTITY]);
    let process = |input: &mut Packet<f32>,
                   difference: &mut Packet<f32>,
                   status: &mut Packet<u8>| {
        let input = input.abi(formats[0]);
        let mut outputs = [difference.abi(formats[1]), status.abi(formats[2])];
        // SAFETY: each packet owns distinct, live ABI storage for this call.
        unsafe { descriptor.process.unwrap()(instance.data, &input, 1, outputs.as_mut_ptr(), 2) }
    };

    input.acquisition(1, 101, 1);
    assert_eq!(process(&mut input, &mut difference, &mut status), 0);
    assert!(difference.payload.iter().all(|value| value.is_nan()));

    input.payload.copy_from_slice(&[13.0, 25.0]);
    input.acquisition(2, 102, 2);
    assert_eq!(
        process(&mut input, &mut difference, &mut missing_exposure),
        -abi::ENOENT
    );
    assert_eq!(difference.chunk.size, 0);
    assert_eq!(missing_exposure.chunk.size, 0);
    assert_eq!(&*missing_exposure.payload, &[99]);

    // Direct callbacks can present stale output payloads. Only their storage
    // geometry matters before publication.
    difference.identity.flags = u32::MAX;
    status.exposure.flags = u32::MAX;
    assert_eq!(process(&mut input, &mut difference, &mut status), 0);
    assert_eq!(&*difference.payload, &[3.0, 5.0]);
    assert_eq!(difference.identity.sequence, 2);
    assert_eq!(status.exposure.duration_nsec, 20);
}

struct Frames {
    image: Packet<f32>,
    valid: Packet<u8>,
    difference: Packet<f32>,
    output_valid: Packet<u8>,
    status: Packet<u8>,
}
impl Frames {
    fn new(extras: &[u32]) -> Self {
        Self {
            image: Packet::new(vec![10.0, 20.0], extras),
            valid: Packet::new(vec![1, 1], &[]),
            difference: Packet::new(vec![71.0, 71.0], ALL),
            output_valid: Packet::new(vec![1, 1], ALL),
            status: Packet::new(vec![99], ALL),
        }
    }
    fn sentinels(&mut self) {
        self.difference.payload.fill(71.0);
        self.output_valid.payload.fill(1);
        self.status.payload.fill(99);
    }
    fn process(&mut self, instance: &Instance<'_>) -> i32 {
        let formats = instance.formats::<5>();
        let inputs = [self.image.abi(formats[0]), self.valid.abi(formats[1])];
        let mut outputs = [
            self.difference.abi(formats[2]),
            self.output_valid.abi(formats[3]),
            self.status.abi(formats[4]),
        ];
        // SAFETY: all separate packet allocations and descriptor tables remain
        // live and exclusive during this synchronous callback.
        unsafe {
            instance.descriptor.process.unwrap()(
                instance.data,
                inputs.as_ptr(),
                2,
                outputs.as_mut_ptr(),
                3,
            )
        }
    }
    fn assert_unpublished(&self) {
        assert_eq!(&*self.difference.payload, &[71.0, 71.0]);
        assert_eq!(&*self.output_valid.payload, &[1, 1]);
        assert_eq!(&*self.status.payload, &[99]);
        assert_eq!(
            (
                self.difference.chunk.size,
                self.output_valid.chunk.size,
                self.status.chunk.size
            ),
            (0, 0, 0)
        );
    }
}

#[test]
fn a_rejected_native_residual_withdraws_previous_priming() {
    let owned = AlgorithmDescriptor::new::<LeakyIntegratorF32>().unwrap();
    let descriptor = owned.as_abi();
    verify_residual_priming(
        descriptor,
        c"{\"extent\":2,\"initial_state\":0.0,\"prime_on_input\":\"input\",\
          \"input_schema\":\"pipewireao/controller-residual-error-f32/1\",\
          \"output_schema\":\"pipewireao/controller-command-f32/1\"}",
        false,
        false,
    );
}

#[test]
fn a_feedback_controller_primes_only_from_its_residual() {
    let owned = AlgorithmDescriptor::new::<ClosedLoopIntegratorF32>().unwrap();
    let descriptor = owned.as_abi();
    assert!(matches!(
        Instance::new(
            descriptor,
            c"{\"state_length\":2,\"prime_on_input\":\"constraint-feedback\"}",
        ),
        Err(rc) if rc == -abi::EINVAL
    ));
    verify_residual_priming(
        descriptor,
        c"{\"state_length\":2,\"prime_on_input\":\"residual-error\"}",
        true,
        false,
    );
}

#[test]
fn a_validity_gated_controller_needs_validity_from_the_same_acquisition() {
    let owned = AlgorithmDescriptor::new::<ValidityGatedClosedLoopIntegratorF32>().unwrap();
    assert!(matches!(
        Instance::new(
            owned.as_abi(),
            c"{\"state_length\":2,\"validity_length\":1,\
              \"validity_schema\":\"pipewireao/controller-constraint-feedback-f32/1\",\
              \"prime_on_input\":\"residual-error\"}",
        ),
        Err(rc) if rc == -abi::EINVAL
    ));
    verify_residual_priming(
        owned.as_abi(),
        c"{\"state_length\":2,\"validity_length\":1,\"validity_schema\":\"test.validity/1\",\
          \"prime_on_input\":\"residual-error\"}",
        true,
        true,
    );
}

fn verify_residual_priming(
    descriptor: &abi::Descriptor,
    config: &CStr,
    has_feedback: bool,
    has_validity: bool,
) {
    let instance = Instance::new(descriptor, config).unwrap();
    let property_id = |name: &CStr| {
        for index in 0.. {
            let mut info = core::mem::MaybeUninit::<abi::PropertyInfo>::uninit();
            // SAFETY: the live instance lends a complete descriptor into writable storage.
            assert_eq!(
                unsafe {
                    descriptor.enum_prop_info.unwrap()(instance.data, index, info.as_mut_ptr())
                },
                1
            );
            let info = unsafe { info.assume_init() };
            // SAFETY: admitted property names are retained by the instance.
            if unsafe { CStr::from_ptr(info.name) } == name {
                return info.id;
            }
        }
        unreachable!()
    };
    let primed = property_id(c"closed.primed");
    // SAFETY: the live instance is inactive and has no prepared open transaction yet.
    assert_eq!(
        unsafe { descriptor.activate.unwrap()(instance.data) },
        -abi::EINVAL
    );
    let read_primed = || {
        let mut value = abi::Value::NONE;
        // SAFETY: the live instance lends exactly one value into writable storage.
        assert_eq!(
            unsafe { descriptor.get_prop.unwrap()(instance.data, primed, &mut value) },
            0
        );
        assert_eq!(value.type_, abi::TYPE_BOOL);
        unsafe { value.value.boolean != 0 }
    };
    let open = abi::Property {
        id: property_id(c"closed"),
        reserved: 0,
        value: abi::Value {
            type_: abi::TYPE_BOOL,
            reserved: 0,
            value: abi::ValueBody { boolean: 0 },
        },
    };
    let closed = abi::Property {
        value: abi::Value {
            value: abi::ValueBody { boolean: 1 },
            ..open.value
        },
        ..open
    };
    let mut prepared = core::ptr::null_mut();
    // SAFETY: assignments and the result slot are live. Each prepared token is consumed once.
    unsafe {
        let prepare = descriptor.prepare_props.unwrap();
        let unknown_type = abi::Property {
            id: property_id(c"gain"),
            value: abi::Value::NONE,
            ..open
        };
        assert_eq!(
            prepare(instance.data, &open, 1, core::ptr::null_mut()),
            -abi::EINVAL
        );
        assert_eq!(
            prepare(instance.data, core::ptr::null(), 1, &mut prepared),
            -abi::EINVAL
        );
        assert_eq!(
            prepare(instance.data, &unknown_type, 1, &mut prepared),
            -abi::EINVAL
        );
        assert!(prepared.is_null());
        assert_eq!(
            prepare(instance.data, &closed, 1, &mut prepared),
            -abi::EINVAL
        );
        assert!(prepared.is_null());
        assert_eq!(prepare(instance.data, &open, 1, &mut prepared), 0);
        descriptor.discard_props.unwrap()(instance.data, prepared);
        assert_eq!(descriptor.activate.unwrap()(instance.data), -abi::EINVAL);
        assert_eq!(prepare(instance.data, &open, 1, &mut prepared), 0);
        descriptor.commit_props.unwrap()(instance.data, prepared);
        assert_eq!(descriptor.activate.unwrap()(instance.data), 0);
    }
    let formats = if has_validity {
        instance.formats::<5>().to_vec()
    } else if has_feedback {
        instance.formats::<4>().to_vec()
    } else {
        instance.formats::<2>().to_vec()
    };
    let mut residual = Packet::new(vec![3.0f32, -2.0], ALL);
    let mut feedback = Packet::new(vec![0.0f32, 0.0], ALL);
    feedback.acquisition(1, 1, 2);
    let mut command = Packet::new(vec![0.0f32, 0.0], ALL);
    let mut state = Packet::new(vec![0.0f32, 0.0], ALL);
    let mut validity = Packet::new(vec![Bool8::new(true)], ALL);
    let mut process = |residual: &mut Packet<f32>, validity: &mut Packet<Bool8>| {
        let mut inputs = vec![residual.abi(formats[0])];
        if has_feedback {
            inputs.push(feedback.abi(formats[1]));
        }
        if has_validity {
            inputs.push(validity.abi(formats[2]));
        }
        let mut outputs = vec![command.abi(formats[inputs.len()])];
        if has_feedback {
            outputs.push(state.abi(formats[inputs.len() + 1]));
        }
        // SAFETY: each packet owns distinct, live ABI records for this synchronous call.
        unsafe {
            descriptor.process.unwrap()(
                instance.data,
                inputs.as_ptr(),
                inputs.len() as u32,
                outputs.as_mut_ptr(),
                outputs.len() as u32,
            )
        }
    };
    if has_feedback {
        let mut unmarked = Packet::new(vec![3.0f32, -2.0], &[]);
        assert_eq!(process(&mut unmarked, &mut validity), 0);
        assert!(!read_primed());
    }
    residual.acquisition(2, 1, 2);
    if has_validity {
        validity.acquisition(1, 1, 1);
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(!read_primed());
        validity.acquisition(2, 1, 2);
        validity.payload[0] = Bool8::new(false);
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(!read_primed());
        validity.payload[0] = Bool8::new(true);
    }
    assert_eq!(process(&mut residual, &mut validity), 0);
    assert!(read_primed());
    if has_validity {
        residual.acquisition(3, 2, 2);
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(!read_primed());
        validity.acquisition(3, 2, 2);
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(read_primed());
    }
    let sequence = residual.identity.sequence;
    for invalid in [0, 1, 2] {
        residual.acquisition(sequence, 3, 2);
        match invalid {
            0 => *residual.identity = abi::SpaMetaAcquisitionIdentity::default(),
            1 => *residual.exposure = abi::SpaMetaExposureTiming::default(),
            _ => residual.identity.sequence = 0,
        }
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(!read_primed());
        residual.acquisition(sequence, 4, 2);
        assert_eq!(process(&mut residual, &mut validity), 0);
        assert!(read_primed());
    }
    residual.identity.flags = u32::MAX;
    assert_eq!(process(&mut residual, &mut validity), -abi::EINVAL);
    assert!(!read_primed());
}

#[test]
fn exposure_match_rejects_invalid_layout_and_unbounded_windows_before_activation() {
    let descriptor = descriptor::<DeclaredPlugin<ExposureMatchF32>>();
    let config = serde_json::json!({
        "residual_extent": 1, "residual_schema": "test/residual/1",
        "command_extent": 1, "command_schema": "test/command/1",
        "validity_extent": 1, "validity_schema": "test/validity/1",
        "match": "acquisition", "buffer_depth": 2
    });
    for (key, value, expected) in [
        ("residual_extent", serde_json::json!(0), -abi::EINVAL),
        ("command_extent", serde_json::json!(0), -abi::EINVAL),
        ("validity_extent", serde_json::json!(0), -abi::EINVAL),
        ("match", serde_json::json!("closest"), -abi::EINVAL),
        ("match", serde_json::json!("sequence"), -abi::EINVAL),
        ("buffer_depth", serde_json::json!(usize::MAX), -abi::ENOMEM),
    ] {
        let mut invalid = config.clone();
        invalid[key] = value;
        let native = std::ffi::CString::new(invalid.to_string()).unwrap();
        assert_eq!(
            Instance::new(&descriptor, &native).err(),
            Some(expected),
            "{key}"
        );
    }
}

#[test]
fn exposure_match_retries_completion_after_an_output_rejects_the_sample() {
    let descriptor = descriptor::<DeclaredPlugin<ExposureMatchF32>>();
    let config = c"{\"residual_extent\":1,\"residual_schema\":\"test/residual/1\",\
                   \"command_extent\":1,\"command_schema\":\"test/command/1\",\
                   \"validity_extent\":1,\"validity_schema\":\"test/validity/1\",\
                   \"match\":\"acquisition\",\"buffer_depth\":2}";
    let instance = Instance::new(&descriptor, config).unwrap();
    let formats = instance.formats::<6>();
    let mut residual = Packet::new(vec![2.0f32], ALL);
    let mut command = Packet::new(vec![3.0f32], ALL);
    let mut validity = Packet::new(vec![Bool8::new(true)], ALL);
    let mut matched_residual = Packet::new(vec![0.0f32], ALL);
    let mut matched_command = Packet::new(vec![0.0f32], ALL);
    let mut matched_validity = Packet::new(vec![Bool8::new(false)], ALL);
    let mut publish = |inputs: [Option<abi::Buffer>; 3], with_header: bool| {
        let inputs = core::array::from_fn::<_, 3, _>(|i| {
            inputs[i].unwrap_or(abi::Buffer {
                buffer: core::ptr::null_mut(),
                format: formats[i],
            })
        });
        matched_validity.buffer.n_metas = if with_header {
            matched_validity._metas.len() as u32
        } else {
            0
        };
        let mut outputs = [
            matched_residual.abi(formats[3]),
            matched_command.abi(formats[4]),
            matched_validity.abi(formats[5]),
        ];
        // SAFETY: the owned input and output packets outlive the synchronous callback.
        unsafe {
            descriptor.process.unwrap()(instance.data, inputs.as_ptr(), 3, outputs.as_mut_ptr(), 3)
        }
    };
    residual.acquisition(7, 101, 2);
    command.acquisition(7, 102, 2);
    validity.acquisition(6, 103, 2);
    assert_eq!(
        publish(
            [
                Some(residual.abi(formats[0])),
                Some(command.abi(formats[1])),
                None
            ],
            true
        ),
        0
    );
    assert_eq!(
        publish([None, None, Some(validity.abi(formats[2]))], true),
        0
    );
    validity.acquisition(7, 104, 2);
    assert_eq!(
        publish([None, None, Some(validity.abi(formats[2]))], false),
        -abi::ENOENT
    );
    assert_eq!(
        publish([None, None, Some(validity.abi(formats[2]))], true),
        0
    );
    assert_eq!(matched_residual.payload[0], 2.0);
    assert_eq!(matched_command.payload[0], 3.0);
    assert_eq!(matched_validity.payload[0].get(), Some(true));
    assert_eq!(matched_validity.identity.sequence, 7);
    assert_eq!(matched_validity.header.seq, 104);
}

#[test]
fn prepared_facts_preflight_values_before_science_and_preserve_pair_history() {
    let owned = AlgorithmDescriptor::new::<CountedChopped>().unwrap();
    let instance = Instance::new(owned.as_abi(), STRICT).unwrap();
    let mut frames = Frames::new(ALL);
    *frames.image.optical = abi::SpaMetaOpticalChopping {
        flags: 1,
        classification: 2,
    };
    SCIENTIFIC_CALLS.store(0, Ordering::SeqCst);
    assert_eq!(frames.process(&instance), -abi::EINVAL);
    assert_eq!(
        SCIENTIFIC_CALLS.load(Ordering::SeqCst),
        0,
        "missing facts reached scientific processing"
    );
    frames.assert_unpublished();
    frames.image.acquisition(10, 100, 2);
    assert_eq!(frames.process(&instance), 0);
    assert_eq!(&*frames.status.payload, &[0]);
    assert_eq!(&*frames.difference.payload, &[0.0, 0.0]);
    frames.image.payload.copy_from_slice(&[3.0, 5.0]);
    frames.image.acquisition(11, 1, 1);
    assert_eq!(frames.process(&instance), 0);
    assert_eq!(&*frames.difference.payload, &[7.0, 15.0]);
    assert_eq!(&*frames.output_valid.payload, &[1, 1]);
    assert_eq!(&*frames.status.payload, &[1]);
    assert_eq!(
        frames.difference.header.seq, 1,
        "publication identity was replaced by physical identity"
    );
    for missing in [
        abi::META_ACQUISITION_IDENTITY,
        abi::META_EXPOSURE_TIMING,
        abi::META_OPTICAL_CHOPPING,
    ] {
        frames.image.payload.copy_from_slice(&[12.0, 25.0]);
        frames.image.acquisition(12, 900, 2);
        match missing {
            abi::META_ACQUISITION_IDENTITY => *frames.image.identity = Default::default(),
            abi::META_EXPOSURE_TIMING => *frames.image.exposure = Default::default(),
            _ => *frames.image.optical = Default::default(),
        }
        frames.sentinels();
        let before = SCIENTIFIC_CALLS.load(Ordering::SeqCst);
        assert_eq!(frames.process(&instance), -abi::EINVAL);
        assert_eq!(SCIENTIFIC_CALLS.load(Ordering::SeqCst), before);
        frames.assert_unpublished();
    }
    frames.image.acquisition(12, 0, 2);
    assert_eq!(frames.process(&instance), 0);
    assert_eq!(&*frames.difference.payload, &[9.0, 20.0]);
    assert_eq!(&*frames.status.payload, &[1]);

    let ordinary = AlgorithmDescriptor::new::<Chopped>().unwrap();
    let kind_only = DescriptorCopy::input_layouts(ordinary.as_abi(), |records| {
        records.retain(|r| r.type_ == abi::META_OPTICAL_CHOPPING)
    });
    let instance = Instance::new(&kind_only.descriptor, DEFAULT).unwrap();
    let mut frames = Frames::new(&[abi::META_OPTICAL_CHOPPING]);
    *frames.image.optical = abi::SpaMetaOpticalChopping {
        flags: 1,
        classification: 2,
    };
    assert_eq!(frames.process(&instance), 0);
    assert_eq!(&*frames.status.payload, &[0]);
    frames.image.header.seq = 1;
    frames.image.payload.copy_from_slice(&[3.0, 5.0]);
    frames.image.optical.classification = 1;
    assert_eq!(frames.process(&instance), 0);
    assert_eq!(&*frames.difference.payload, &[7.0, 15.0]);
}

#[test]
fn prepared_metadata_tables_are_stable_and_instance_specific() {
    let owned = AlgorithmDescriptor::new_with_metadata::<Chopped>(&[]).unwrap();
    let descriptor = owned.as_abi();
    let strict = Instance::new(descriptor, STRICT).unwrap();
    let normal = Instance::new(descriptor, DEFAULT).unwrap();
    let callback = descriptor.get_port_metadata.unwrap();
    let mut strict_ptr = core::ptr::null();
    let mut count = 0;
    // SAFETY: both owned instances and the descriptor outlive all returned tables.
    unsafe {
        assert_eq!(callback(strict.data, 0, &mut strict_ptr, &mut count), 0);
        let records = core::slice::from_raw_parts(strict_ptr, count as usize);
        for record in records {
            let expected = if record.type_ == abi::META_ELECTRICAL_TRIGGER {
                0
            } else {
                abi::META_REQUIREMENT_REQUIRED
            };
            assert_eq!(record.flags, expected);
        }
        let mut repeated = core::ptr::null();
        assert_eq!(callback(strict.data, 0, &mut repeated, &mut count), 0);
        assert_eq!(strict_ptr, repeated);
        let mut normal_ptr = core::ptr::null();
        assert_eq!(callback(normal.data, 0, &mut normal_ptr, &mut count), 0);
        assert!(
            core::slice::from_raw_parts(normal_ptr, count as usize)
                .iter()
                .all(|r| r.flags == 0)
        );
        assert_ne!(strict_ptr, normal_ptr);
        let port = &*descriptor.ports;
        assert!(
            core::slice::from_raw_parts(port.metas, port.n_metas as usize)
                .iter()
                .all(|r| r.flags == 0)
        );
        assert_eq!(
            callback(strict.data, u32::MAX, &mut normal_ptr, &mut count),
            -abi::EINVAL
        );
    }
}

#[test]
fn descriptor_rejects_duplicate_reserved_and_oversized_metadata_layouts() {
    let owned = AlgorithmDescriptor::new::<Chopped>().unwrap();
    let source = owned.as_abi();
    for modify in [
        (|records: &mut Vec<abi::SpaMetaRequirement>| records.push(records[0]))
            as fn(&mut Vec<abi::SpaMetaRequirement>),
        |records| records[0].reserved = 1,
        |records| records[0].flags = 2,
        |records| {
            records[0].type_ = abi::META_HEADER;
            records[0].size = size_of::<abi::SpaMetaHeader>() as u32;
        },
        |records| records.resize(abi::MAX_METAS, records[0]),
        |records| {
            records.push(abi::SpaMetaRequirement {
                type_: 0x777,
                size: abi::MAX_META_BYTES as u32,
                flags: 0,
                reserved: 0,
            })
        },
    ] {
        let invalid = DescriptorCopy::input_layouts(source, modify);
        assert_eq!(
            Instance::new(&invalid.descriptor, STRICT).err(),
            Some(-abi::EINVAL)
        );
    }
    assert!(Instance::new(source, STRICT).is_ok());
}

#[test]
fn malformed_frame_layout_is_rejected_before_the_frame_is_used() {
    let owned = AlgorithmDescriptor::new::<Chopped>().unwrap();
    let instance = Instance::new(owned.as_abi(), STRICT).unwrap();
    let mut frames = Frames::new(ALL);
    frames.image.acquisition(1, 1, 1);

    let count = frames.image.buffer.n_metas;
    frames.image.buffer.n_metas = abi::MAX_METAS as u32 + 1;
    assert_eq!(frames.process(&instance), -abi::ENOBUFS);
    frames.image.buffer.n_metas = count;

    let original = frames.image._metas[1].type_;
    frames.image._metas[1].type_ = abi::META_HEADER;
    frames.image._metas[1].size = size_of::<abi::SpaMetaHeader>() as u32;
    frames.image._metas[1].data = (&raw mut *frames.image.header).cast();
    assert_eq!(frames.process(&instance), -abi::EINVAL);
    frames.image._metas[1].type_ = original;
    // A new packet avoids relying on any partially modified descriptors.
    frames.image = Packet::new(vec![10.0, 20.0], ALL);
    frames.image.acquisition(1, 1, 1);
    assert_eq!(frames.process(&instance), 0);
}

#[test]
fn padded_metadata_budget_precedes_duplicate_and_overlap_checks() {
    let descriptor = AlgorithmDescriptor::new::<Chopped>().unwrap();
    let instance = Instance::new(descriptor.as_abi(), STRICT).unwrap();
    let mut frames = Frames::new(ALL);
    frames.image.acquisition(1, 1, 1);

    let mut storage = [0_u64; abi::MAX_META_BYTES / 8];
    let (last, first) = storage.split_last_mut().unwrap();
    let first = first.as_mut_ptr().cast();
    let last = (&raw mut *last).cast();
    let header_size = size_of::<abi::SpaMetaHeader>() as u32;
    let mut records = [
        abi::SpaMeta {
            type_: abi::META_HEADER,
            size: header_size,
            data: (&raw mut *frames.valid.header).cast(),
        },
        abi::SpaMeta {
            type_: 100,
            size: abi::MAX_META_BYTES as u32 - header_size - 7,
            data: first,
        },
        abi::SpaMeta {
            type_: 100,
            size: 1,
            data: first,
        },
    ];
    let process = |frames: &mut Frames, records: &mut [abi::SpaMeta]| {
        frames.valid.buffer.metas = records.as_mut_ptr();
        frames.valid.buffer.n_metas = records.len() as u32;
        frames.process(&instance)
    };

    // Padding exhausts the budget before the final record's duplicate type is checked.
    assert_eq!(process(&mut frames, &mut records), -abi::EOVERFLOW);
    records[1].size -= 1;
    records[2].data = last;
    assert_eq!(process(&mut frames, &mut records), -abi::EINVAL); // Duplicate at the exact byte limit.
    records[2].type_ = 101;
    records[2].data = first;
    assert_eq!(process(&mut frames, &mut records), -abi::EINVAL); // Distinct records overlap.

    // Failed buffer admission leaves even the output chunk untouched.
    assert_eq!(frames.difference.chunk.size, 2 * size_of::<f32>() as u64);
    assert_eq!(&*frames.difference.payload, &[71.0, 71.0]);
    records[2].data = last;
    assert_eq!(process(&mut frames, &mut records), 0);
}
