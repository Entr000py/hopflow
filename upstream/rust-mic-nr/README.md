# rust-mic-nr

[![CI](https://github.com/Entr000py/rust-mic-nr/actions/workflows/ci.yml/badge.svg)](https://github.com/Entr000py/rust-mic-nr/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE)

Rust rewrite of the self-written dual-mic noise reduction core (`mic_nr`), kept in
**parallel** with the existing C++ path and exposing the same C ABI as
[`include/mic_nr/mic_nr.h`](include/mic_nr/mic_nr.h).

**Status**: Phase 5 dual-track verified — Rust artifacts can ship beside the C++
default. OEM builds still default to C++ until an explicit switch.

> **Who this is for**: OEM / product teams integrating a fixed 48 kHz dual-mic
> pipeline via C or JNI. **Not** a general-purpose crates.io audio framework;
> crates remain `publish = false`.

中文说明见下方；设计细节在 [`docs/`](docs/)。

## Quick start (host)

Requires a recent Rust toolchain (see [`rust-toolchain.toml`](rust-toolchain.toml)).

```bash
cargo check
cargo test
cargo run -p mic-nr-tools --bin mic_nr_smoke --release
```

Optional WAV round-trip / MAE tools (APM uses the host `stub` by default):

```bash
cargo run -p mic-nr-tools --bin mic_nr_process_wav --release -- in.wav out.wav 1 1 0 0 0.95 0 1
cargo run -p mic-nr-tools --bin mic_nr_mae --release -- cpp.wav rust.wav
```

Example (pure Rust API):

```bash
cargo run -p mic-nr-core --example process_silence
```

## Workspace

```
crates/mic-nr-core   # pure Rust algorithm
crates/mic-nr-apm    # APM facade (default: stub)
crates/mic-nr-ffi    # cdylib + staticlib, exports mic_nr_*
crates/mic-nr-jni    # optional JNI → libmic_nr.so
crates/mic-nr-tools  # host smoke / process_wav / mae
```

```mermaid
flowchart LR
  App[C_or_JNI] --> FFI[mic-nr-ffi]
  FFI --> Core[mic-nr-core]
  Core --> APM[mic-nr-apm]
  APM -->|stub host| Bypass[identity]
  APM -->|webrtc Android| Shim[apm-c-shim]
  Shim --> WebRTC[prebuilt_WebRTC_so]
```

## Android / OEM builds

Android NDK cross-builds, JNI packaging, and C++ A/B linking scripts live in the
**parent product repository** (they reference App / `jniLibs` / prebuilt WebRTC
paths that are not vendored here).

From a checkout that includes those scripts:

```powershell
.\scripts\build_rust_mic_nr_android.ps1
.\scripts\build_rust_mic_nr_android.ps1 -WithJni
```

In this standalone repo you can still cross-compile the FFI crate when NDK and
WebRTC artifacts are configured locally:

```bash
cargo ndk -t arm64-v8a build -p mic-nr-ffi --release --features webrtc
```

See [docs/06-build-android.md](docs/06-build-android.md).

## Relationship to C++

- Default OEM / App still links the C++ `libmic_nr_core.a`.
- ABI changes must update both the product `mic_nr.h` and
  [`include/mic_nr/mic_nr.h`](include/mic_nr/mic_nr.h) in this tree.
- Migration criteria: [docs/00-overview.md](docs/00-overview.md),
  [docs/05-migration.md](docs/05-migration.md).

## Documentation

| Doc | Content |
|-----|---------|
| [docs/00-overview.md](docs/00-overview.md) | Motivation, scope, success criteria |
| [docs/01-architecture.md](docs/01-architecture.md) | Crate layout and pipeline |
| [docs/02-ffi-abi.md](docs/02-ffi-abi.md) | FFI / ABI contract |
| [docs/03-module-map.md](docs/03-module-map.md) | C++ → Rust map |
| [docs/04-webrtc-apm.md](docs/04-webrtc-apm.md) | APM binding strategy |
| [docs/05-migration.md](docs/05-migration.md) | Phased migration |
| [docs/06-build-android.md](docs/06-build-android.md) | Android / OEM build |

## License

Dual-licensed under [MIT](LICENSE-MIT) OR [Apache-2.0](LICENSE-APACHE).  
Optional WebRTC Audio Processing binaries are **not** redistributed here; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

---

## 中文摘要

用 Rust 重构自研双麦降噪核心，与 C++ **并行**，对外保持 `mic_nr.h` C ABI。  
本仓可独立完成 host 构建与测试；Android OEM 脚本与 WebRTC 预编译库在父工程。  
许可：MIT OR Apache-2.0；WebRTC `.so` 再分发须遵守上游第三方声明。
