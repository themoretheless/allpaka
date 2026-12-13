// Optional Apple Silicon matrix kernels. A host with an older SDK can
// still build and run the exact NEON path. No runtime assembler is needed.
use std::{env, path::PathBuf, process::Command};

const SOURCE: &str = "src/quantmat/sme2.c";

fn main() {
    println!("cargo:rerun-if-changed={SOURCE}");
    for key in ["SDKROOT", "DEVELOPER_DIR", "MACOSX_DEPLOYMENT_TARGET"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    println!("cargo:rustc-check-cfg=cfg(allpaka_sme2)");
    if env::var("TARGET").as_deref() != Ok("aarch64-apple-darwin")
        || !env::var("HOST")
            .unwrap_or_default()
            .ends_with("-apple-darwin")
    {
        return;
    }
    if build().is_none() {
        println!("cargo:warning=SME2 unavailable in the local toolchain, using NEON");
    }
}

fn build() -> Option<()> {
    let out = PathBuf::from(env::var_os("OUT_DIR")?);
    let object = out.join("sme2.o");
    let resource = Command::new("clang")
        .arg("-print-resource-dir")
        .output()
        .ok()?;
    let path = std::str::from_utf8(&resource.stdout).ok()?.trim();
    let runtime = PathBuf::from(path).join("lib/darwin");
    if !resource.status.success() || !runtime.join("libclang_rt.osx.a").is_file() {
        return None;
    }
    let compiled = Command::new("clang")
        .args([
            "-O3",
            "-arch",
            "arm64",
            "-march=armv8.2-a+sme2",
            "-c",
            SOURCE,
            "-o",
        ])
        .arg(&object)
        .status()
        .ok()?;
    if !compiled.success() {
        return None;
    }
    let archive = Command::new("ar")
        .arg("crs")
        .arg(out.join("liballpaka_sme2.a"))
        .arg(&object)
        .status()
        .ok()?;
    if !archive.success() {
        return None;
    }
    // __arm_new("za") can invoke the compiler runtime's lazy save helper.
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-search=native={}", runtime.display());
    println!("cargo:rustc-link-lib=static=allpaka_sme2");
    println!("cargo:rustc-link-lib=static:-bundle=clang_rt.osx");
    println!("cargo:rustc-cfg=allpaka_sme2");
    Some(())
}
