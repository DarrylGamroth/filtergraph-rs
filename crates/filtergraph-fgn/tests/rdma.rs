//! Run only with PipeWireAO's CPU test double.
#![cfg(all(feature = "rdma", target_os = "linux"))]
use filtergraph_algorithms::AlgorithmFormat;
use filtergraph_fgn::{
    abi::{SpaBuffer, SpaChunk, SpaData},
    rdma::RdmaPool,
};
use std::{os::fd::AsRawFd, ptr::null_mut};

#[test]
#[cfg(target_pointer_width = "64")]
fn undersized_device_pool_is_rejected_before_loading_the_driver() {
    let wide = AlgorithmFormat::packed::<f32>(&[1, 1 << 30], "test.vector/1").unwrap();
    let formats = std::slice::from_ref(&wide);
    let result = RdmaPool::new(formats, formats, &[u64::from(u32::MAX); 2]);
    assert!(matches!(result, Err(e) if e.kind() == std::io::ErrorKind::InvalidInput));
}

#[test]
#[ignore = "requires PipeWireAO rdma-test-driver"]
fn device_loans() {
    let host = libloading::os::unix::Library::this();
    // SAFETY: check only for the test marker. Never dereference its address.
    assert!(unsafe { host.get::<*const i32>(b"test_flushes") }.is_ok());
    check_device_loans(8);
    check_device_loans((1 << 32) + 8);
}

fn check_device_loans(bytes: u64) {
    let elements = usize::try_from(bytes / 4).unwrap();
    let format = AlgorithmFormat::packed::<f32>(&[elements], "test.vector/1").unwrap();
    let mut pool = RdmaPool::new(
        std::slice::from_ref(&format),
        std::slice::from_ref(&format),
        &[bytes + 56, bytes + 56],
    )
    .unwrap();
    let fds = [pool.export(0).unwrap(), pool.export(1).unwrap()];
    let mut chunks = [bytes, 0].map(|size| SpaChunk {
        offset: 4,
        size,
        stride: 4,
        flags: 0,
        reserved: 0,
    });
    let mut planes = chunks.each_mut().map(|chunk| SpaData {
        type_: 3,
        flags: 3,
        fd: -1,
        mapoffset: 4,
        maxsize: bytes + 52,
        data: null_mut(),
        chunk,
    });
    for (p, fd) in planes.iter_mut().zip(&fds) {
        p.fd = fd.as_raw_fd().into();
    }
    let mut buffers = planes.each_mut().map(|datas| SpaBuffer {
        n_metas: 0,
        n_datas: 1,
        metas: null_mut(),
        datas,
    });
    let loans = buffers.each_mut().map(std::ptr::from_mut);
    // SAFETY: local FD-only fixtures and their nested records live throughout
    // all calls. No peer or CUDA work is active in the CPU double.
    unsafe {
        assert!(
            pool.process(&loans, false, |_, _, _| unreachable!())
                .is_err()
        );
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.process(&loans, true, |_, _, _| panic!("injected"))
        }));
        assert!(panicked.is_err());
        assert_eq!(chunks[1].size, 0);
        assert!(!pool.process(&loans, true, |_, _, _| false).unwrap());
        assert_eq!(chunks[1].size, 0);
        assert!(
            pool.process(&loans, true, |stream, i, o| {
                assert_ne!(stream, 0);
                assert_ne!(i[0], o[0]);
                assert_eq!(i[0] % 4096, 8);
                true
            })
            .unwrap()
        );
        assert_eq!(chunks[1].size, bytes);
        drop(fds);
        pool.close().unwrap();
    }
}
