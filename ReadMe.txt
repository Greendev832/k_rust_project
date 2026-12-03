[Requirements]
Rust Install needed
Cuda Driver version 12.8 >=
OS- Win 10+

[Build] cargo build --release
copy files of lib and common-lib to target\release
copy tar_addresses.json to target\release
[Run] target\release\k_rust_project.exe


[Linux]
mkdir /lib
copy libsecf.dll or .lib or .so to /lib