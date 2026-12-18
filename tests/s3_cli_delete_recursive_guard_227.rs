//! Issue #227: `delete -r` must show intent (`--force`/`-f` or a `*`) and never prompts.
//!
//! Runs the real `s3-cli` against a tiny mock S3 server that lists a fixed set of keys
//! and counts every delete it receives. Standard input is closed (null) in every run,
//! so a prompt would fail these tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

const KEYS: [&str; 5] = [
    "folder/a",
    "folder/sub/b",
    "folder2/d",
    "other/c",
    "top.txt",
];

type Deleted = Arc<Mutex<Vec<String>>>;

fn query_param(q: &str, name: &str) -> Option<String> {
    q.split('&').find_map(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        (k == name).then(|| v.replace("%2F", "/").replace("%2f", "/"))
    })
}

fn start_server() -> (u16, Deleted) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let deleted: Deleted = Arc::new(Mutex::new(Vec::new()));
    let d2 = deleted.clone();
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(conn) = conn else { continue };
            let d3 = d2.clone();
            std::thread::spawn(move || {
                let mut w = conn.try_clone().unwrap();
                let mut r = BufReader::new(conn);
                let mut line = String::new();
                if r.read_line(&mut line).unwrap_or(0) == 0 {
                    return;
                }
                let mut p = line.split_whitespace();
                let method = p.next().unwrap_or("").to_string();
                let target = p.next().unwrap_or("").to_string();
                let mut len = 0usize;
                loop {
                    let mut h = String::new();
                    if r.read_line(&mut h).unwrap_or(0) == 0 {
                        return;
                    }
                    let h = h.trim_end().to_lowercase();
                    if h.is_empty() {
                        break;
                    }
                    if let Some(v) = h.strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                }
                let mut body = vec![0u8; len];
                let _ = r.read_exact(&mut body);
                let body = String::from_utf8_lossy(&body).to_string();
                let (path, q) = target.split_once('?').unwrap_or((target.as_str(), ""));
                let resp = if method == "POST" && q.starts_with("delete") {
                    let mut out = String::from("<DeleteResult>");
                    for k in body.split("<Key>").skip(1) {
                        let k = k.split("</Key>").next().unwrap_or("");
                        d3.lock().unwrap().push(k.to_string());
                        out.push_str(&format!("<Deleted><Key>{k}</Key></Deleted>"));
                    }
                    out.push_str("</DeleteResult>");
                    out
                } else if method == "DELETE" {
                    let key = path
                        .trim_start_matches('/')
                        .split_once('/')
                        .map(|x| x.1)
                        .unwrap_or("");
                    d3.lock().unwrap().push(key.to_string());
                    String::new()
                } else if method == "GET" && q.contains("list-type") {
                    let prefix = query_param(q, "prefix").unwrap_or_default();
                    let delim = query_param(q, "delimiter");
                    let mut xml = String::from(
                        "<ListBucketResult><Name>bucket</Name><IsTruncated>false</IsTruncated>",
                    );
                    let mut common: Vec<String> = Vec::new();
                    for k in KEYS.iter().filter(|k| k.starts_with(&prefix)) {
                        let rest = &k[prefix.len()..];
                        if delim.is_some() && rest.contains('/') {
                            let cp = format!("{prefix}{}/", rest.split('/').next().unwrap());
                            if !common.contains(&cp) {
                                common.push(cp);
                            }
                        } else {
                            xml.push_str(&format!(
                                "<Contents><Key>{k}</Key><Size>1</Size></Contents>"
                            ));
                        }
                    }
                    for c in common {
                        xml.push_str(&format!(
                            "<CommonPrefixes><Prefix>{c}</Prefix></CommonPrefixes>"
                        ));
                    }
                    xml.push_str("</ListBucketResult>");
                    xml
                } else {
                    String::new()
                };
                let status = if method == "DELETE" {
                    "204 No Content"
                } else {
                    "200 OK"
                };
                let _ = write!(
                    w,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp}",
                    resp.len()
                );
            });
        }
    });
    (port, deleted)
}

struct Outcome {
    ok: bool,
    err: String,
    deleted: Vec<String>,
}

fn s3_cli(args: &[&str]) -> Outcome {
    let (port, deleted) = start_server();
    let out = Command::new(env!("CARGO_BIN_EXE_s3-cli"))
        .args(args)
        .env("AWS_ENDPOINT_URL", format!("http://127.0.0.1:{port}"))
        .env("AWS_ACCESS_KEY_ID", "k")
        .env("AWS_SECRET_ACCESS_KEY", "s")
        .env("AWS_REGION", "us-east-1")
        .env("AWS_EC2_METADATA_DISABLED", "true")
        .env("S3DLIO_MAX_RETRY_ATTEMPTS", "1")
        .env_remove("AWS_ENDPOINT_URL_S3")
        .env_remove("AWS_S3_ADDRESSING_STYLE")
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let mut d = deleted.lock().unwrap().clone();
    d.sort();
    Outcome {
        ok: out.status.success(),
        err: format!(
            "{}{}",
            String::from_utf8_lossy(&out.stderr),
            String::from_utf8_lossy(&out.stdout)
        ),
        deleted: d,
    }
}

fn refused(args: &[&str], both_forms: &[&str]) {
    let o = s3_cli(args);
    assert!(!o.ok, "{args:?} must fail; output: {}", o.err);
    assert!(
        o.deleted.is_empty(),
        "{args:?} sent deletes: {:?}",
        o.deleted
    );
    for f in both_forms {
        assert!(o.err.contains(f), "{args:?}: message lacks {f}: {}", o.err);
    }
}

fn deletes(args: &[&str], want: &[&str]) {
    let o = s3_cli(args);
    assert!(o.ok, "{args:?} failed: {}", o.err);
    assert_eq!(o.deleted, want, "{args:?}");
}

const FOLDER_TREE: [&str; 2] = ["folder/a", "folder/sub/b"];

#[test]
fn recursive_folder_without_intent_is_refused() {
    refused(
        &["delete", "-r", "s3://bucket/folder/"],
        &["--force", "'s3://bucket/folder/*'"],
    );
}

#[test]
fn recursive_bucket_root_is_refused_with_and_without_slash() {
    refused(
        &["delete", "-r", "s3://bucket/"],
        &["--force", "'s3://bucket/*'"],
    );
    refused(
        &["delete", "-r", "s3://bucket"],
        &["--force", "'s3://bucket/*'"],
    );
}

#[test]
fn recursive_with_pattern_but_no_intent_is_refused() {
    refused(
        &["delete", "-r", "-p", "a", "s3://bucket/folder/"],
        &["--force"],
    );
}

#[test]
fn force_allows_a_folder_in_every_spelling() {
    for a in [
        vec!["delete", "-r", "--force", "s3://bucket/folder/"],
        vec!["delete", "-r", "-f", "s3://bucket/folder/"],
        vec!["delete", "-rf", "s3://bucket/folder/"],
        vec!["delete", "-fr", "s3://bucket/folder/"],
    ] {
        deletes(&a, &FOLDER_TREE);
    }
}

#[test]
fn star_allows_a_folder_and_crosses_levels() {
    deletes(&["delete", "-r", "s3://bucket/folder/*"], &FOLDER_TREE);
    deletes(&["delete", "-rf", "s3://bucket/folder/*"], &FOLDER_TREE);
}

#[test]
fn bucket_root_star_and_force_delete_everything() {
    let mut all: Vec<&str> = KEYS.to_vec();
    all.sort();
    deletes(&["delete", "-r", "s3://bucket/*"], &all);
    deletes(&["delete", "-r", "--force", "s3://bucket/"], &all);
}

#[test]
fn other_glob_with_r_crosses_directory_levels() {
    deletes(
        &["delete", "-r", "s3://bucket/folder/s*"],
        &["folder/sub/b"],
    );
    deletes(
        &["delete", "-r", "s3://bucket/fol*"],
        &["folder/a", "folder/sub/b", "folder2/d"],
    );
}

#[test]
fn double_star_still_works() {
    deletes(&["delete", "-r", "s3://bucket/folder/**"], &FOLDER_TREE);
}

#[test]
fn non_recursive_star_is_one_level_and_needs_no_force() {
    // Without -r a `*` selects only the objects directly in that folder; nested ones stay.
    deletes(&["delete", "s3://bucket/folder/*"], &["folder/a"]);
    deletes(&["delete", "s3://bucket/*"], &["top.txt"]);
    deletes(&["delete", "s3://bucket/fol*"], &[]);
}

#[test]
fn non_recursive_plain_name_is_unchanged_and_f_alone_is_harmless() {
    deletes(&["delete", "s3://bucket/top.txt"], &["top.txt"]);
    deletes(&["delete", "-f", "s3://bucket/top.txt"], &["top.txt"]);
}

// ---- file:// and direct:// on a real local directory (no server involved) ----

fn local_tree(tag: &str) -> std::path::PathBuf {
    let d = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("del227-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(d.join("sub")).unwrap();
    std::fs::write(d.join("f1"), b"1").unwrap();
    std::fs::write(d.join("sub").join("g"), b"3").unwrap();
    d
}

fn run_local(args: &[&str]) -> bool {
    Command::new(env!("CARGO_BIN_EXE_s3-cli"))
        .args(args)
        .stdin(Stdio::null())
        .output()
        .unwrap()
        .status
        .success()
}

fn files_left(d: &std::path::Path) -> usize {
    [d.join("f1"), d.join("sub").join("g")]
        .iter()
        .filter(|p| p.exists())
        .count()
}

#[test]
fn local_schemes_refuse_without_intent_and_allow_force_or_star() {
    for scheme in ["file", "direct"] {
        let d = local_tree(scheme);
        let u = format!("{scheme}://{}/", d.display());
        assert!(!run_local(&["delete", "-r", &u]), "{u} must be refused");
        assert_eq!(files_left(&d), 2, "refused delete removed files");
        for args in [vec!["-rf"], vec!["-fr"], vec!["-r", "--force"]] {
            let d = local_tree(scheme);
            let u = format!("{scheme}://{}/", d.display());
            let mut a = vec!["delete"];
            a.extend(args.iter());
            a.push(&u);
            assert!(run_local(&a), "{a:?}");
            assert_eq!(files_left(&d), 0, "{a:?}");
        }
        let d = local_tree(scheme);
        let star = format!("{scheme}://{}/*", d.display());
        assert!(run_local(&["delete", "-r", &star]));
        assert_eq!(files_left(&d), 0, "/* must delete nested files too");
    }
}
