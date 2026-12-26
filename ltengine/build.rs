use static_files::resource_dir;

/// Version or git revision of llama-cpp-2 in the lock file, for benchmark reports.
fn llama_cpp_rs() -> Option<String> {
    let lock = std::fs::read_to_string("../Cargo.lock").ok()?;
    let package = lock
        .split("[[package]]")
        .find(|package| package.lines().any(|line| line == "name = \"llama-cpp-2\""))?;
    let value = |key: &str| {
        let line = package.lines().find_map(|line| line.strip_prefix(key))?;
        Some(line.trim_matches([' ', '=', '"']).to_owned())
    };
    let version = value("version")?;
    match value("source")?.split_once('#') {
        Some((_, revision)) => Some(format!("{version} ({revision})")),
        None => Some(version),
    }
}

fn main() -> std::io::Result<()> {
    println!("cargo::rerun-if-changed=../Cargo.lock");
    println!("cargo::rerun-if-changed=resources");
    println!("cargo::rerun-if-changed=build.rs");
    println!(
        "cargo::rustc-env=LLAMA_CPP_RS={}",
        llama_cpp_rs().unwrap_or_else(|| "unknown".into())
    );
    resource_dir("./resources").build()
}
