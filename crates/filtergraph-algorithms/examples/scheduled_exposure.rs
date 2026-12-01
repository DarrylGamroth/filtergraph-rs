//! Drive a scheduled exposure owner from synthetic arrival and timer events.

use filtergraph_algorithms::{
    AlgorithmFormat, AlgorithmInput, ArrivalStatus, DeadlineOutcome, DeadlinePolicy, ModalLqgF32,
    ModalLqgF32Configuration, SampleAcquisitionIdentity, SampleMetadata, ScheduleStatus,
    ScheduledExposure, ScheduledInputs, ScheduledModalLqg, ScheduledOutcome,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let format = AlgorithmFormat::packed::<f32>(&[1], "example/scheduled-f32/1")?;
    let logical = SampleAcquisitionIdentity::new([1; 16], 0, 1)?;
    let sources =
        [2, 3, 4, 5].map(|domain| SampleAcquisitionIdentity::new([domain; 16], 0, 100).unwrap());
    let plan = ScheduledExposure {
        identity: logical,
        contributors: sources,
        close_ns: 10_000,
        deadline_ns: 18_000,
    };
    let mut owner = ScheduledInputs::new([&format; 4], 2)?;
    assert_eq!(owner.schedule(0, plan)?, ScheduleStatus::Scheduled);
    for (port, physical) in sources.into_iter().enumerate() {
        let values = [port as f32 + 1.0];
        let metadata =
            SampleMetadata::new(port as u64, 0).with_acquisition_identity(Some(physical));
        assert_eq!(
            owner.push(
                11_000,
                logical,
                port,
                AlgorithmInput::F32(&values),
                metadata
            )?,
            ArrivalStatus::Accepted
        );
    }
    let decision = owner.poll(11_000)?.expect("all four inputs arrived");
    if let ScheduledOutcome::Measured(matched) = decision.outcome {
        let sum = matched
            .inputs
            .iter()
            .map(|input| {
                let AlgorithmInput::F32(values) = input else {
                    unreachable!("all formats prepared as F32");
                };
                values[0]
            })
            .sum::<f32>();
        assert_eq!(sum, 10.0);
        println!(
            "Exposure {} used all four input ports, sum {sum}",
            decision.exposure.identity.sequence()
        );
    }

    let policy = if std::env::args().any(|argument| argument == "--predict-only") {
        DeadlinePolicy::PredictOnly
    } else {
        DeadlinePolicy::default()
    };
    let controller = ModalLqgF32::prepare(ModalLqgF32Configuration {
        mode_count: 1,
        initial_coefficients: None,
    })?;
    let mut deadline = ScheduledModalLqg::new(controller, 2, policy)?;
    let plan = ScheduledExposure::shared(logical, 10_000, 18_000);
    assert_eq!(deadline.schedule(0, plan)?, ScheduleStatus::Scheduled);
    let mut command = [2.0];
    let now_ns = deadline
        .next_poll_ns()
        .expect("timer wake for the silent exposure");
    let decision = deadline
        .poll(now_ns, &mut command)?
        .expect("the exposure expired");
    match decision.outcome {
        DeadlineOutcome::Held => println!("Hold the existing command {}", command[0]),
        DeadlineOutcome::Predicted => println!(
            "Exposure {} produced prediction {}",
            decision.exposure.identity.sequence(),
            command[0]
        ),
        DeadlineOutcome::Measured => unreachable!("no inputs were delivered"),
    }
    Ok(())
}
