//! Drive one modal LQG controller from four scheduled sensor streams.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmInput, ArrivalStatus, DeadlinePolicy, ModalLqgDeadline, ModalLqgF32,
    ModalLqgF32Configuration, ModalLqgInput, SampleAcquisitionIdentity, SampleMetadata,
    ScheduleStatus, ScheduledExposure, ScheduledInputs,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let policy = if std::env::args().any(|argument| argument == "--predict-only") {
        DeadlinePolicy::PredictOnly
    } else {
        DeadlinePolicy::default()
    };
    let format = AlgorithmFormat::packed::<f32>(&[1], "example/sensor-scalar-f32/1")?;
    let mut owner = ScheduledInputs::new([&format; 4], 2)?;
    let controller = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 1,
        initial_coefficients: Some(vec![0.5, 0., 0., 0., 1., 0., 0.5, 0., -1., 0., 1.]),
    })?;
    let mut deadline = ModalLqgDeadline::new(controller, policy)?;
    let mut residual = [0.];
    let mut command = [0.];

    for sequence in 1..=3 {
        let logical = SampleAcquisitionIdentity::new([1; 16], 0, sequence)?;
        let sources = core::array::from_fn(|port| {
            let restarted = port == 2 && sequence == 3;
            let generation = if restarted { 9 } else { port as u64 };
            let physical = if restarted { 0 } else { 50 + sequence };
            SampleAcquisitionIdentity::new([port as u8 + 2; 16], generation, physical).unwrap()
        });
        let start = sequence * 10_000;
        let plan = ScheduledExposure {
            identity: logical,
            contributors: sources,
            close_ns: start + 1_000,
            deadline_ns: start + 3_000,
        };
        assert_eq!(owner.schedule(start, plan)?, ScheduleStatus::Scheduled);
        for (port, physical) in sources.into_iter().enumerate() {
            if sequence == 2 && port == 3 {
                continue;
            }
            let values = [port as f32 + 1.];
            let metadata =
                SampleMetadata::new(sequence, 0).with_acquisition_identity(Some(physical));
            assert_eq!(
                owner.push(
                    plan.close_ns,
                    logical,
                    port,
                    AlgorithmInput::F32(&values),
                    metadata
                )?,
                ArrivalStatus::Accepted
            );
        }

        let now = owner.next_poll_ns().expect("next scheduled timer wake");
        let decision = owner.poll(now)?.expect("the oldest exposure is due");
        let residual = &mut residual;
        let decision = deadline.process(decision, &mut command, move |matched| {
            // The example's four scalar channels are already calibrated as
            // additive contributions to one mode. The applied command is zero.
            residual[0] = matched
                .inputs
                .iter()
                .map(|input| {
                    let AlgorithmInput::F32(values) = input else {
                        unreachable!("scalar F32 port");
                    };
                    values[0]
                })
                .sum();
            (
                ModalLqgInput {
                    residual,
                    applied_command: &[0.],
                    measurement_valid: true,
                },
                [None; 3],
            )
        })?;
        println!(
            "Exposure {sequence} {:?}, command {}",
            decision.outcome, command[0]
        );
    }
    Ok(())
}
