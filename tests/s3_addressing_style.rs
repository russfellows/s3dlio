//! Issue #315: AWS_S3_ADDRESSING_STYLE must reach object requests.
//!
//! The parent test runs a tiny HTTP server that records the request path and Host
//! header, then re-runs this test binary as a child process per scenario (the global
//! client is cached for the process and the environment is process-wide, so every
//! scenario needs its own process). The child talks to the server through the
//! s3dlio client builders and prints `OK` or `ERR:<message>`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::{Arc, Mutex};

const CHILD_ENV: &str = "S3DLIO_TEST_CHILD_MODE";
const BUCKET: &str = "testbucket";
const KEY: &str = "dir/key.bin";

type Seen = Arc<Mutex<Vec<(String, String, String)>>>; // (method, path, host)

fn start_server() -> (u16, Seen) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen: Seen = Arc::new(Mutex::new(Vec::new()));
    let s2 = seen.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let s3 = s2.clone();
            std::thread::spawn(move || {
                let mut w = conn.try_clone().unwrap();
                let mut r = BufReader::new(conn);
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                let mut p = line.split_whitespace();
                let method = p.next().unwrap_or("").to_string();
                let path = p.next().unwrap_or("").to_string();
                let (mut host, mut len) = (String::new(), 0usize);
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 {
                        return;
                    }
                    let h = h.trim_end().to_string();
                    if h.is_empty() {
                        break;
                    }
                    let l = h.to_lowercase();
                    if let Some(v) = l.strip_prefix("host:") {
                        host = v.trim().to_string();
                    }
                    if let Some(v) = l.strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; len];
                let _ = r.read_exact(&mut body);
                s3.lock()
                    .unwrap()
                    .push((method.clone(), path.clone(), host));
                let list = "<?xml version=\"1.0\"?><ListBucketResult><Name>b</Name><Prefix></Prefix><KeyCount>0</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated></ListBucketResult>";
                let rb = if method == "GET" && path.contains("list-type") {
                    list
                } else {
                    "x"
                };
                let status = if method == "DELETE" {
                    "204 No Content"
                } else {
                    "200 OK"
                };
                let head = method == "HEAD";
                let _ = write!(
                    w,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: \"e\"\r\nConnection: close\r\n\r\n{}",
                    rb.len(),
                    if head { "" } else { rb }
                );
            });
        }
    });
    (port, seen)
}

/// Child: build the named client and run GET, PUT, HEAD, DELETE and list.
#[test]
fn child_entry() {
    let Ok(mode) = std::env::var(CHILD_ENV) else {
        return;
    };
    let rt = tokio::runtime::Runtime::new().unwrap();
    rt.block_on(async {
        let client = if mode == "global" {
            s3dlio::s3_client::aws_s3_client_async().await
        } else {
            let ep = std::env::var("AWS_ENDPOINT_URL").unwrap();
            s3dlio::s3_client::create_s3_client_for_endpoint(&ep, None).await
        };
        let client = match client {
            Ok(c) => c,
            Err(e) => {
                println!("\nERR:{e:#}");
                return;
            }
        };
        let _ = client.get_object().bucket(BUCKET).key(KEY).send().await;
        let _ = client
            .put_object()
            .bucket(BUCKET)
            .key(KEY)
            .body(bytes::Bytes::from_static(b"hello").into())
            .send()
            .await;
        let _ = client.head_object().bucket(BUCKET).key(KEY).send().await;
        let _ = client.delete_object().bucket(BUCKET).key(KEY).send().await;
        let _ = client
            .list_objects_v2()
            .bucket(BUCKET)
            .prefix("dir/")
            .send()
            .await;
        println!("\nOK");
    });
}

/// Run one scenario in a child; returns (child stdout, recorded requests).
fn run(mode: &str, style: Option<&str>, host: &str) -> (String, Vec<(String, String, String)>) {
    let (port, seen) = start_server();
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args(["child_entry", "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_ENV, mode)
        .env("AWS_ENDPOINT_URL", format!("http://{host}:{port}"))
        .env("AWS_ACCESS_KEY_ID", "testkey")
        .env("AWS_SECRET_ACCESS_KEY", "testsecret")
        .env("AWS_REGION", "us-east-1")
        .env("S3DLIO_MAX_RETRY_ATTEMPTS", "1")
        .env_remove("AWS_ENDPOINT_URL_S3")
        .env_remove("AWS_S3_ADDRESSING_STYLE");
    if let Some(s) = style {
        cmd.env("AWS_S3_ADDRESSING_STYLE", s);
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "child failed: {stdout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let v = seen.lock().unwrap().clone();
    (stdout, v)
}

fn check(mode: &str, style: Option<&str>, virtual_expected: bool) {
    let (out, reqs) = run(mode, style, "localhost");
    assert!(
        out.lines().any(|l| l == "OK"),
        "child did not finish: {out}"
    );
    let want_host_prefix = if virtual_expected {
        format!("{BUCKET}.localhost:")
    } else {
        "localhost:".into()
    };
    for m in ["GET", "PUT", "HEAD", "DELETE"] {
        let r = reqs.iter().find(|r| r.0 == m && !r.1.contains("list-type"));
        let r = r.unwrap_or_else(|| panic!("{mode}/{style:?}: no {m} seen in {reqs:?}"));
        let want = if virtual_expected {
            format!("/{KEY}")
        } else {
            format!("/{BUCKET}/{KEY}")
        };
        assert_eq!(r.1.split('?').next().unwrap(), want, "{mode}/{style:?} {m}");
        assert!(
            r.2.starts_with(&want_host_prefix),
            "{mode}/{style:?} {m} host {}",
            r.2
        );
    }
    let l = reqs
        .iter()
        .find(|r| r.1.contains("list-type"))
        .expect("no list request");
    let lp = l.1.split('?').next().unwrap().trim_end_matches('/');
    assert_eq!(
        lp,
        if virtual_expected { "" } else { "/testbucket" },
        "{mode}/{style:?} list path {}",
        l.1
    );
    assert!(
        l.2.starts_with(&want_host_prefix),
        "{mode}/{style:?} list host {}",
        l.2
    );
}

#[test]
fn unset_is_path_style() {
    check("global", None, false);
    check("endpoint", None, false);
}

#[test]
fn explicit_path_is_path_style() {
    check("global", Some("path"), false);
    check("endpoint", Some("PATH"), false);
}

#[test]
fn virtual_is_virtual_hosted() {
    check("global", Some("virtual"), true);
    check("endpoint", Some("virtual"), true);
}

#[test]
fn auto_is_virtual_hosted_where_possible() {
    check("global", Some(" Auto "), true);
    check("endpoint", Some("auto"), true);
}

#[test]
fn virtual_with_ip_endpoint_falls_back_to_path_style() {
    for mode in ["global", "endpoint"] {
        let (out, reqs) = run(mode, Some("virtual"), "127.0.0.1");
        assert!(out.lines().any(|l| l == "OK"), "{out}");
        let g = reqs.iter().find(|r| r.0 == "HEAD").unwrap();
        assert_eq!(g.1, format!("/{BUCKET}/{KEY}"), "{mode}");
        assert!(g.2.starts_with("127.0.0.1:"), "{mode} {}", g.2);
    }
}

#[test]
fn invalid_value_is_a_clear_error() {
    for mode in ["global", "endpoint"] {
        let (out, reqs) = run(mode, Some("bogus"), "localhost");
        let e = out
            .lines()
            .find(|l| l.starts_with("ERR:"))
            .unwrap_or_else(|| panic!("no error: {out}"));
        for needle in [
            "AWS_S3_ADDRESSING_STYLE",
            "bogus",
            "path",
            "virtual",
            "auto",
        ] {
            assert!(e.contains(needle), "{mode}: error lacks {needle}: {e}");
        }
        assert!(reqs.is_empty(), "no request may be sent: {reqs:?}");
    }
}
