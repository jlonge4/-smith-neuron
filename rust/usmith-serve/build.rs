// Link libnrt only for the `neuron` feature. NEURON_RT_LIB_DIR overrides the
// default Neuron SDK location.
fn main() {
    println!("cargo:rerun-if-env-changed=NEURON_RT_LIB_DIR");
    if std::env::var_os("CARGO_FEATURE_NEURON").is_some() {
        let dir = std::env::var("NEURON_RT_LIB_DIR").unwrap_or_else(|_| "/opt/aws/neuron/lib".into());
        println!("cargo:rustc-link-search=native={dir}");
        println!("cargo:rustc-link-lib=dylib=nrt");
    }
}
