//! Physical-DM command conditioning and feedback tests.

use std::sync::Arc;

use filtergraph_algorithms::{AlgorithmPlan, PdmCommandInput, PdmCommandOutput, PdmCommandPlan};

#[test]
fn requested_command_is_conditioned_and_reported_as_constraint_feedback() {
    let plan =
        PdmCommandPlan::new(Arc::from([-0.25_f32; 2]), Arc::from([0.25_f32; 2]), None).unwrap();
    let mut workspace = plan.workspace(&[0.0; 2]).unwrap();
    let mut demanded = [0.0; 2];
    let mut feedback = [0.0; 2];

    plan.process(
        PdmCommandOutput {
            demanded: &mut demanded,
            constraint_feedback: &mut feedback,
        },
        &mut workspace,
        PdmCommandInput {
            requested: &[0.45, -0.3],
        },
    )
    .unwrap();

    assert_eq!(demanded, [0.25, -0.25]);
    assert!((feedback[0] - 0.2).abs() <= f32::EPSILON);
    assert!((feedback[1] + 0.05).abs() <= f32::EPSILON);
}

#[test]
fn each_pdm_owns_independent_device_rate_state() {
    let plan = PdmCommandPlan::new(
        Arc::from([-1.0_f32]),
        Arc::from([1.0_f32]),
        Some(Arc::from([0.2_f32])),
    )
    .unwrap();
    let mut workspace = plan.workspace(&[0.0]).unwrap();
    let mut demanded = [0.0];
    let mut feedback = [0.0];

    for expected in [0.2_f32, 0.4, 0.6] {
        plan.process(
            PdmCommandOutput {
                demanded: &mut demanded,
                constraint_feedback: &mut feedback,
            },
            &mut workspace,
            PdmCommandInput { requested: &[1.0] },
        )
        .unwrap();
        assert!((workspace.current()[0] - expected).abs() <= f32::EPSILON);
        assert!((feedback[0] - (1.0 - demanded[0])).abs() <= f32::EPSILON);
    }
}

#[test]
fn a_request_equal_to_a_bound_keeps_its_zero_sign() {
    macro_rules! check {
        ($float:ty) => {{
            let plan =
                PdmCommandPlan::<$float>::new(Arc::from([0.0, -1.0]), Arc::from([1.0, -0.0]), None)
                    .unwrap();
            let mut workspace = plan.workspace(&[0.0; 2]).unwrap();
            let request = [-0.0, 0.0];
            let mut demanded = [1.0; 2];
            let mut feedback = [1.0; 2];
            plan.process(
                PdmCommandOutput {
                    demanded: &mut demanded,
                    constraint_feedback: &mut feedback,
                },
                &mut workspace,
                PdmCommandInput {
                    requested: &request,
                },
            )
            .unwrap();
            assert_eq!(
                demanded.map(<$float>::to_bits),
                request.map(<$float>::to_bits)
            );
            assert_eq!(feedback.map(<$float>::to_bits), [0; 2]);
        }};
    }
    check!(f32);
    check!(f64);
}

#[test]
fn physical_actuator_preparation_reports_initial_state_and_selected_limit_failures() {
    use filtergraph_algorithms::{
        InterActuatorStrokeLimit, InterActuatorStrokeLimitPlan, PdmCommandPlanError as Prep,
        PdmCommandPowerLimitPlan, PdmCommandWorkspaceError as State,
    };

    let plan = PdmCommandPlan::new(Arc::from([-1.0_f32; 2]), Arc::from([1.0; 2]), None).unwrap();
    for (candidate, expected, detail) in [
        (
            plan.clone()
                .with_command_power_limit(PdmCommandPowerLimitPlan::new(1, 1.0).unwrap()),
            Prep::CommandPowerLimitExtent,
            "command-power limit extent",
        ),
        (
            plan.clone().with_inter_actuator_stroke_limit(
                InterActuatorStrokeLimitPlan::new(
                    3,
                    Arc::from([InterActuatorStrokeLimit::new(0, 1, 0.25)]),
                )
                .unwrap(),
            ),
            Prep::InterActuatorStrokeLimitExtent,
            "inter-actuator stroke-limit extent",
        ),
    ] {
        let error = candidate.unwrap_err();
        assert_eq!(error, expected);
        assert!(error.to_string().contains(detail), "{error}");
    }
    let power = plan
        .clone()
        .with_command_power_limit(PdmCommandPowerLimitPlan::new(2, 0.25).unwrap())
        .unwrap();
    let stroke = plan
        .clone()
        .with_inter_actuator_stroke_limit(
            InterActuatorStrokeLimitPlan::new(
                2,
                Arc::from([InterActuatorStrokeLimit::new(0, 1, 0.25)]),
            )
            .unwrap(),
        )
        .unwrap();
    for (plan, initial, expected, detail) in [
        (
            &plan,
            &[0.0][..],
            State::InitialCurrentExtent,
            "command extent",
        ),
        (
            &plan,
            &[f32::NAN, 0.0][..],
            State::NonFiniteInitialCurrent,
            "command must be finite",
        ),
        (
            &plan,
            &[0.0, 2.0][..],
            State::InitialCurrentOutsideRange,
            "violates actuator limits",
        ),
        (
            &power,
            &[1.0, 1.0][..],
            State::InitialCurrentExceedsCommandPower,
            "exceeds the command-power limit",
        ),
        (
            &stroke,
            &[0.5, 0.0][..],
            State::InitialCurrentExceedsInterActuatorStroke,
            "exceeds an inter-actuator stroke limit",
        ),
    ] {
        let error = plan.workspace(initial).unwrap_err();
        assert_eq!(error, expected);
        assert!(error.to_string().contains(detail), "{error}");
        assert_eq!(plan.workspace(&[0.0, 0.0]).unwrap().current(), [0.0; 2]);
    }
}

#[test]
fn rejected_actuator_tick_preserves_slew_state_and_both_outputs() {
    use filtergraph_algorithms::PdmCommandError::*;
    let plan = PdmCommandPlan::new(
        Arc::from([-1.0_f32; 2]),
        Arc::from([1.0; 2]),
        Some(Arc::from([0.2; 2])),
    )
    .unwrap();
    let other = PdmCommandPlan::new(Arc::from([-1.0_f32]), Arc::from([1.0]), None).unwrap();
    let mut workspace = plan.workspace(&[0.1, -0.1]).unwrap();
    let mut wrong_workspace = other.workspace(&[0.0]).unwrap();
    let mut demanded = [19.0; 2];
    let mut feedback = [19.0; 2];
    for (input, nout, wrong, expected, detail) in [
        (&[1.0][..], 2, false, InputExtent, "input extent"),
        (&[1.0, -1.0][..], 1, false, OutputExtent, "output extent"),
        (
            &[1.0, -1.0][..],
            2,
            true,
            WorkspaceExtent,
            "workspace extent",
        ),
        (
            &[1.0, f32::NAN][..],
            2,
            false,
            NonFiniteInput,
            "input must be finite",
        ),
    ] {
        let storage = if wrong {
            &mut wrong_workspace
        } else {
            &mut workspace
        };
        let error = plan
            .process(
                PdmCommandOutput {
                    demanded: &mut demanded[..nout],
                    constraint_feedback: &mut feedback,
                },
                storage,
                PdmCommandInput { requested: input },
            )
            .unwrap_err();
        assert_eq!(error, expected);
        assert!(error.to_string().contains(detail), "{error}");
        assert_eq!((demanded, feedback), ([19.0; 2], [19.0; 2]));
        assert_eq!(workspace.current(), [0.1, -0.1]);
    }
    plan.process(
        PdmCommandOutput {
            demanded: &mut demanded,
            constraint_feedback: &mut feedback,
        },
        &mut workspace,
        PdmCommandInput {
            requested: &[1.0, -1.0],
        },
    )
    .unwrap();
    // The exact sum of these FP32 limits lies below 0.3_f32.
    let bound = 0.3_f32.next_down();
    assert_eq!(demanded, [bound, -bound]);
    assert_eq!(feedback, [1.0 - bound, bound - 1.0]);
}

#[test]
fn exact_slew_limit_applies_even_when_the_rounded_sum_reaches_the_target() {
    fn check<T: filtergraph_algorithms::MatrixElement + std::fmt::Debug + 'static>(
        one: T,
        three_quarter_ulp: T,
        next: T,
    ) {
        // No representable command lies between the initial command and its
        // exact slew bound. Both directions must retain their initial value.
        let plan = PdmCommandPlan::new(
            Arc::from([-next; 2]),
            Arc::from([next; 2]),
            Some(Arc::from([three_quarter_ulp; 2])),
        )
        .unwrap();
        let initial = [one, -one];
        let mut ws = plan.workspace(&initial).unwrap();
        let mut demanded = initial;
        let mut feedback = initial;
        plan.process(
            PdmCommandOutput {
                demanded: &mut demanded,
                constraint_feedback: &mut feedback,
            },
            &mut ws,
            PdmCommandInput {
                requested: &[next, -next],
            },
        )
        .unwrap();
        assert_eq!(demanded, initial);
        assert_eq!(ws.current(), initial);
        assert_eq!(feedback, [next - one, one - next]);
    }
    check(1.0_f32, 0.75 * f32::EPSILON, 1.0_f32.next_up());
    check(1.0_f64, 0.75 * f64::EPSILON, 1.0_f64.next_up());
}

#[cfg(target_arch = "x86_64")]
#[test]
fn slew_preserves_subnormal_commands_under_ftz_and_daz() {
    use std::{arch::asm, hint::black_box};

    use filtergraph_algorithms::{
        PdmCommandPlanError::{InvalidActuatorRange, InvalidSlewLimit},
        PdmCommandWorkspaceError::InitialCurrentOutsideRange,
    };

    fn mxcsr() -> u32 {
        let mut value = 0_u32;
        // SAFETY: STMXCSR writes four bytes into the supplied stack slot.
        unsafe { asm!("stmxcsr [{}]", in(reg) &mut value, options(nostack, preserves_flags)) };
        value
    }

    fn set_mxcsr(value: u32) {
        // SAFETY: Every caller derives value from a valid MXCSR. This changes
        // only floating-point modes on the current test thread.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &value, options(nostack, preserves_flags)) };
    }

    fn mxcsr_mask() -> u32 {
        #[repr(align(16))]
        struct Fxsave([u8; 512]);
        let mut state = Fxsave([0; 512]);
        // SAFETY: x86_64 supports FXSAVE and the destination is 16-byte aligned.
        unsafe {
            asm!("fxsave [{}]", in(reg) state.0.as_mut_ptr(), options(nostack, preserves_flags))
        };
        let mask = u32::from_le_bytes(state.0[28..32].try_into().unwrap());
        // The architectural default for an unreported mask excludes DAZ.
        if mask == 0 { 0xffbf } else { mask }
    }

    macro_rules! check {
        ($float:ty, $mode:expr) => {{
            let tiny = <$float>::from_bits(1);
            let normal = <$float>::MIN_POSITIVE;
            let largest_subnormal = normal.next_down();
            let inputs: [($float, $float, $float, $float); 19] = [
                (normal, largest_subnormal, 0.0, tiny),
                (-normal, largest_subnormal, 0.0, -tiny),
                (normal * 2.0, normal.next_up(), 0.0, largest_subnormal),
                (-normal * 2.0, normal.next_up(), 0.0, -largest_subnormal),
                (-tiny, normal.next_up(), normal, normal),
                (tiny, normal.next_up(), -normal, -normal),
                (0.0, tiny, normal, tiny),
                (-0.0, tiny, -normal, -tiny),
                (-0.0, normal, tiny, tiny),
                (-0.0, -0.0, 1.0, -0.0),
                (-tiny, 1.0, 2.0, (1.0 as $float).next_down()),
                (tiny, 1.0, -2.0, (-1.0 as $float).next_up()),
                (1.0, tiny, 2.0, 1.0),
                (-1.0, tiny, -2.0, -1.0),
                (-normal, normal, 1.0, 0.0),
                (normal, normal, -1.0, 0.0),
                (-normal, normal, -0.0, -0.0),
                (-1.0, 1.0, tiny, 0.0),
                (1.0, 1.0, -tiny, 0.0),
            ];
            let lower = Arc::from(inputs.map(|_| -2.0));
            let upper = Arc::from(inputs.map(|_| 2.0));
            let plan = PdmCommandPlan::<$float>::new(
                lower,
                upper,
                Some(Arc::from(black_box(inputs.map(|(_, limit, _, _)| limit)))),
            )
            .unwrap();
            let initial = black_box(inputs.map(|(value, _, _, _)| value));
            let requested = black_box(inputs.map(|(_, _, request, _)| request));
            let expected = inputs.map(|(_, _, _, expected)| expected.to_bits());
            let mut workspace = plan.workspace(&initial).unwrap();
            let mut demanded = inputs.map(|_| 0.0);
            let mut feedback = inputs.map(|_| 0.0);
            plan.process(
                PdmCommandOutput {
                    demanded: &mut demanded,
                    constraint_feedback: &mut feedback,
                },
                &mut workspace,
                PdmCommandInput {
                    requested: &requested,
                },
            )
            .unwrap();
            assert_eq!(demanded.map(<$float>::to_bits), expected, "{:#x}", $mode);
            assert!(workspace.current().iter().map(|x| x.to_bits()).eq(expected));

            let tiny = black_box(tiny);
            assert_eq!(
                PdmCommandPlan::<$float>::new(
                    Arc::from([tiny]),
                    Arc::from([0.0]),
                    Some(Arc::from([1.0]))
                )
                .unwrap_err(),
                InvalidActuatorRange
            );
            assert_eq!(
                PdmCommandPlan::<$float>::new(
                    Arc::from([0.0]),
                    Arc::from([1.0]),
                    Some(Arc::from([-tiny]))
                )
                .unwrap_err(),
                InvalidSlewLimit
            );
            let plan = PdmCommandPlan::<$float>::new(
                Arc::from([-tiny]),
                Arc::from([0.0]),
                Some(Arc::from([1.0])),
            )
            .unwrap();
            assert_eq!(
                plan.workspace(&[tiny]).unwrap_err(),
                InitialCurrentOutsideRange
            );

            let mut workspace = plan.workspace(&[-tiny]).unwrap();
            plan.process(
                PdmCommandOutput {
                    demanded: &mut demanded[..1],
                    constraint_feedback: &mut feedback[..1],
                },
                &mut workspace,
                PdmCommandInput { requested: &[tiny] },
            )
            .unwrap();
            assert_eq!(demanded[0].to_bits(), (0.0 as $float).to_bits());
        }};
    }

    const FTZ: u32 = 1 << 15;
    const DAZ: u32 = 1 << 6;
    let original = std::mem::DropGuard::new(mxcsr(), set_mxcsr);
    let supported = mxcsr_mask();
    for mode in [0, FTZ, DAZ, FTZ | DAZ]
        .into_iter()
        .filter(|mode| mode & !supported == 0)
    {
        set_mxcsr((*original & !(FTZ | DAZ)) | mode);
        check!(f32, mode);
        check!(f64, mode);
        assert_eq!(mxcsr() & (FTZ | DAZ), mode);
    }
}

#[test]
fn feedback_overflow_without_slew_keeps_state_and_outputs() {
    let plan =
        PdmCommandPlan::new(Arc::from([-f32::MAX]), Arc::from([-f32::MAX / 2.0]), None).unwrap();
    let mut workspace = plan.workspace(&[-f32::MAX]).unwrap();
    let mut demanded = [17.0];
    let mut feedback = [19.0];
    let result = plan.process(
        PdmCommandOutput {
            demanded: &mut demanded,
            constraint_feedback: &mut feedback,
        },
        &mut workspace,
        PdmCommandInput {
            requested: &[f32::MAX],
        },
    );
    assert_eq!(
        result,
        Err(filtergraph_algorithms::PdmCommandError::NonFiniteOutput)
    );
    assert_eq!(workspace.current(), [-f32::MAX]);
    assert_eq!((demanded, feedback), ([17.0], [19.0]));
}
