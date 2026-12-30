fn main() {
    println!("cargo:rerun-if-changed=../src");
    let mut b = cc::Build::new();
    b.files(["../src/encoder.c", "../src/decoder.c", "../src/speech.c", "../src/live_host.c", "../src/kernels_host.c"]).opt_level(2);
    if b.get_compiler().is_like_msvc() { b.flag("/std:c11").flag("/arch:AVX2").flag("/fp:fast"); } else { b.flag("-mavx2"); }
    b.compile("encoder");
}
