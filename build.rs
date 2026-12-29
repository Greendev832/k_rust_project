use std::path::PathBuf;

fn main() {
    
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let lib_dir = manifest_dir.join("lib");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "linux" => {
            println!("cargo:rustc-link-lib=dylib=ufsecp");
            println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/lib:$ORIGIN/../../lib:$ORIGIN");
            println!("cargo:rerun-if-changed=lib/libufsecp.so");
        }
        "macos" => {
            println!("cargo:rustc-link-lib=dylib=ufsecp");
            println!("cargo:rustc-link-arg=-Wl,-rpath,@loader_path/lib");
            println!("cargo:rerun-if-changed=lib/libufsecp.dylib");
        }
        "windows" => {
            
            println!("cargo:rustc-link-lib=dylib=ufsecp");
            println!("cargo:rerun-if-changed=lib/ufsecp.lib");
            println!("cargo:rerun-if-changed=lib/ufsecp.dll");
        }
        _ => {}
    }
}