use url::Url;

fn main() {
    let u = Url::parse("https://user:pw@example.com:8443/a/b/../c?x=1&y=two#frag").unwrap();
    println!("{u}");
    println!("{} {:?} {:?} {:?} {} {:?} {:?}", u.scheme(), u.username(), u.password(), u.host_str(), u.path(), u.query(), u.fragment());
    println!("{:?}", u.port_or_known_default());
    for (k, v) in u.query_pairs() {
        println!("{k}={v}");
    }
    let j = u.join("../d/e?z").unwrap();
    println!("{j}");
    let mut m = Url::parse("http://h/").unwrap();
    m.query_pairs_mut().append_pair("q", "a b&c").append_pair("n", "ü");
    m.set_path("/p q");
    println!("{m}");
    println!("{:?}", Url::parse("not a url"));
    println!("{:?}", Url::parse("http://[::1]:80/").map(|u| u.to_string()));
    println!("{}", Url::parse("HTTP://EXAMPLE.org/%7Efoo").unwrap());
    println!("{}", Url::parse("https://bücher.example/").unwrap());
    let segs: Vec<_> = u.path_segments().unwrap().collect();
    println!("{:?}", segs);
}
