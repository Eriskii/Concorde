use http::{header, HeaderMap, HeaderValue, Method, Request, Response, StatusCode, Uri};

fn main() {
    let raw = b"GET /index.html?q=rust&x=1 HTTP/1.1\r\nHost: example.com\r\nUser-Agent: c56\r\nAccept: */*\r\nContent-Length: 5\r\n\r\nhello";
    let mut headers = [httparse::EMPTY_HEADER; 16];
    let mut req = httparse::Request::new(&mut headers);
    let st = req.parse(raw).unwrap();
    let n = match st {
        httparse::Status::Complete(n) => n,
        httparse::Status::Partial => 0,
    };
    println!("{:?} {:?} {:?} body at {}", req.method, req.path, req.version, n);
    let mut b = Request::builder().method(req.method.unwrap()).uri(req.path.unwrap());
    for h in req.headers.iter() {
        println!("  {}: {}", h.name, String::from_utf8_lossy(h.value));
        b = b.header(h.name, h.value);
    }
    let r = b.body(raw[n..].to_vec()).unwrap();
    println!("{} {} {:?}", r.method(), r.uri(), r.headers().get(header::HOST));
    let uri: Uri = "https://user@example.org:8443/a/b?c=d#frag".parse().unwrap();
    println!("{:?} {:?} {:?} {:?} {:?}", uri.scheme_str(), uri.host(), uri.port_u16(), uri.path(), uri.query());
    let mut m = HeaderMap::new();
    m.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/plain"));
    m.append("x-multi", HeaderValue::from_static("a"));
    m.append("x-multi", HeaderValue::from_static("b"));
    let all: Vec<_> = m.get_all("x-multi").iter().map(|v| v.to_str().unwrap()).collect();
    println!("{} {:?} {}", m.len(), all, m.contains_key("content-type"));
    let resp = Response::builder().status(StatusCode::NOT_FOUND).body(()).unwrap();
    println!("{} {:?} {}", resp.status(), resp.status().canonical_reason(), resp.status().is_client_error());
    println!("{:?} {}", Method::from_bytes(b"PATCH").unwrap(), Method::POST.is_safe());
    let mut resp_headers = [httparse::EMPTY_HEADER; 4];
    let mut res = httparse::Response::new(&mut resp_headers);
    println!("{:?}", res.parse(b"HTTP/1.1 200 OK\r\nServer: x\r\n\r\n").map(|s| s.is_complete()));
    println!("{:?} {:?}", res.code, res.reason);
    println!("{:?}", httparse::Request::new(&mut [httparse::EMPTY_HEADER; 1]).parse(b"GET / HTTP/1.1\r\nHost"));
    println!("{:?}", "bad uri with spaces".parse::<Uri>().is_err());
}
