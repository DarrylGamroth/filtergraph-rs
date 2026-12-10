#![cfg(feature = "cuda")]

use filtergraph_algorithms::{
    AlgorithmPlan, NoWorkspace, ShackHartmannImagePlan, ShackHartmannOutput,
    ShackHartmannSummaryPlan,
};
use filtergraph_cuda::CudaShackHartmannImage;

fn check(graph: &mut CudaShackHartmannImage, image: &[f32], summary: bool) -> Vec<f32> {
    let n = graph.plan().measurement().len();
    let mut slopes = vec![0.; 2 * n];
    let mut flux = vec![0.; n];
    let mut valid = vec![false; n];
    let ports = ShackHartmannOutput::new(&mut slopes, &mut flux, &mut valid).unwrap();
    graph
        .plan()
        .process(ports, &mut graph.plan().workspace(), image)
        .unwrap();
    graph.upload_input(image).unwrap();
    graph.process().unwrap();
    let mut actual_slopes = vec![0.; 2 * n];
    let mut actual_flux = vec![0.; n];
    let mut actual_valid = vec![0; n];
    graph.download_slopes(&mut actual_slopes).unwrap();
    graph.download_flux(&mut actual_flux).unwrap();
    graph.download_validity(&mut actual_valid).unwrap();
    assert_eq!(
        slopes.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        actual_slopes
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>()
    );
    for (a, e) in actual_flux.iter().zip(&flux) {
        assert!(a.to_bits() == e.to_bits() || a.is_nan() && e.is_nan());
    }
    assert!(
        actual_valid
            .iter()
            .copied()
            .eq(valid.iter().copied().map(u8::from))
    );
    if summary {
        let plan = ShackHartmannSummaryPlan::new(n).unwrap();
        let mut expected = [0.; 8];
        let mut actual = [0.; 8];
        plan.process(&mut expected, &mut NoWorkspace, (&slopes, &flux, &valid))
            .unwrap();
        graph.download_summary(&mut actual).unwrap();
        for (a, e) in actual.into_iter().zip(expected) {
            assert!(a.to_bits() == e.to_bits() || a.is_nan() && e.is_nan());
        }
    }
    actual_slopes
}

#[test]
#[ignore = "requires a CUDA device"]
fn unweighted_image_preserves_float32_moments_and_live_region_geometry() {
    let plan = ShackHartmannImagePlan::from_detector_regions(
        (1, 3),
        (1, 2),
        &[(0, 0), (0, 1)],
        1.,
        0.,
        0.,
        None,
        None,
    )
    .unwrap()
    .with_pair_interleaved_coordinates(&[-4098., 0.5, 4097., 1.])
    .unwrap();
    let mut graph = CudaShackHartmannImage::with_summary(0, &plan).unwrap();
    let slopes = check(&mut graph, &[4096., 4097., 0.], true);
    // Fusing the second moment accumulation would produce 1/8193 here.
    assert_eq!(slopes[0].to_bits(), 0);
    let published = graph.slopes_device_address().unwrap();
    graph.replace_subaperture_origins(&[0, 1, 0, 0]).unwrap();
    graph.replace_coordinates(&[1., 2., -1., 0.]).unwrap();
    graph
        .replace_reference_slopes(&[0.25, 0.5, 1., 0.])
        .unwrap();
    graph.replace_thresholds(&[1., 2., 2., 1.]).unwrap();
    graph.replace_active(&[false, true]).unwrap();
    assert!(graph.replace_subaperture_origins(&[0, 9, 0, 0]).is_err());
    assert_eq!(published, graph.slopes_device_address().unwrap());
    assert_eq!(
        graph.published_plan().unwrap().regions().origins(),
        &[(0, 0), (0, 1)]
    );
    graph.reset();
    check(&mut graph, &[f32::NAN, 2., 4.], true);
    let standalone = CudaShackHartmannImage::new(0, &plan).unwrap();
    assert!(standalone.slopes_device_address().is_err());
}
