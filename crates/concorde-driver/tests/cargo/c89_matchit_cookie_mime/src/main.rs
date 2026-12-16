use cookie::{Cookie, CookieJar, SameSite};
use matchit::Router;
use mime::Mime;

fn main() {
    let mut router = Router::new();
    router.insert("/", "index").unwrap();
    router.insert("/api/v1/users/{id}/posts/{slug}", "post").unwrap();
    router.insert("/static/{*path}", "asset").unwrap();

    let m1 = router.at("/api/v1/users/42/posts/hello-concorde").unwrap();
    let m2 = router.at("/static/js/app.min.js").unwrap();
    let miss = router.at("/nope").is_err();
    println!(
        "route1={} id={:?} slug={:?} route2={} path={:?} miss={miss}",
        m1.value,
        m1.params.get("id"),
        m1.params.get("slug"),
        m2.value,
        m2.params.get("path")
    );

    let mut jar = CookieJar::new();
    let c = Cookie::build(("session", "abc123"))
        .path("/")
        .http_only(true)
        .same_site(SameSite::Lax)
        .build();
    jar.add(c);
    let parsed = Cookie::parse(jar.get("session").unwrap().to_string()).unwrap();
    println!("cookie={}={} http_only={:?} same_site={:?}", parsed.name(), parsed.value(), parsed.http_only(), parsed.same_site());

    let mt: Mime = "application/vnd.api+json; charset=utf-8".parse().unwrap();
    println!("mime type={} sub={} suffix={:?} charset={:?}", mt.type_(), mt.subtype(), mt.suffix(), mt.get_param(mime::CHARSET));
}
