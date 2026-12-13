use semver::{BuildMetadata, Prerelease, Version, VersionReq};

fn main() {
    let mut vs: Vec<Version> = ["1.2.3", "1.2.3-alpha.1", "0.9.0", "1.10.0", "1.2.3-beta", "2.0.0+build.5", "1.2.3-alpha.10"]
        .iter()
        .map(|s| Version::parse(s).unwrap())
        .collect();
    vs.sort();
    for v in &vs {
        println!("{v} major={} pre={:?} build={:?}", v.major, v.pre.as_str(), v.build.as_str());
    }
    let req = VersionReq::parse(">=1.2.0, <2.0.0").unwrap();
    let ok: Vec<String> = vs.iter().filter(|v| req.matches(v)).map(|v| v.to_string()).collect();
    println!("{req} -> {ok:?}");
    let caret = VersionReq::parse("^0.9").unwrap();
    println!("{}", vs.iter().filter(|v| caret.matches(v)).count());
    println!("{:?}", Version::parse("1.2").map_err(|e| e.to_string()));
    println!("{:?}", Version::parse("01.2.3").map_err(|e| e.to_string()));
    let v = Version { major: 3, minor: 1, patch: 4, pre: Prerelease::new("rc.1").unwrap(), build: BuildMetadata::EMPTY };
    println!("{v} {:?}", v.cmp_precedence(&Version::new(3, 1, 4)));
}
