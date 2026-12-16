//! Host smoke test (mirrors `native-test/smoke_test.cpp`).
//! Uses APM stub on host — no NDK / WebRTC `.so` required.

use mic_nr_tools::run_smoke;

fn main() {
    // Engine keeps large STFT buffers; Windows default stack is too small in debug.
    let result = std::thread::Builder::new()
        .name("mic_nr_smoke".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(run_smoke)
        .expect("spawn smoke thread")
        .join()
        .expect("join smoke thread");

    match result {
        Ok(()) => println!("mic_nr smoke test ok"),
        Err(err) => {
            eprintln!("{err}");
            std::process::exit(1);
        }
    }
}
