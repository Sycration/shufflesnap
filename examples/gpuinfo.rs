//! Prints the GPU the engine picks (`WGPU_ADAPTER_NAME` and `WGPU_BACKEND` choose another).
fn main() {
    match shufflesnap::device_info() {
        Ok(i) => println!("{} ({}, {}), subgroups: {}", i.name, i.backend, i.driver, i.subgroups),
        Err(e) => println!("{e}"),
    }
}
