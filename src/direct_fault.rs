// src/direct_fault.rs
//
// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

//! Test seam for the O_DIRECT paths of `direct://` (#318): make an open, a read or a write of one
//! file fail with a chosen OS error, come back short, or change the file's size first. The faults
//! are keyed by path (not by thread), because most of this work runs on blocking and pool
//! threads. Buffered I/O never passes through here, so a transfer that succeeds although its
//! O_DIRECT call was made to fail has silently used buffered I/O.

use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
    Open,
    Read,
    Write,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Action {
    /// Fail with this errno.
    Fail(i32),
    /// Report at most this many bytes of a call, once: a short read or write.
    Cap(usize),
    /// The same, for every call.
    CapEvery(usize),
    /// Set the file's length, once, before the call: a file that shrinks or grows mid-transfer.
    SetLen(u64),
    /// Change nothing; record each call's buffer, length and offset.
    Watch,
}

/// One watched call.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Call {
    pub(crate) addr: usize,
    pub(crate) len: usize,
    pub(crate) offset: u64,
}

/// Which calls a fault applies to, by the file offset of the call.
#[derive(Debug, Clone, Copy)]
pub(crate) enum At {
    Any,
    /// Offsets at or past this one.
    From(u64),
}

struct Fault {
    id: usize,
    path: PathBuf,
    op: Op,
    at: At,
    action: Action,
    hits: Arc<AtomicUsize>,
    calls: Arc<Mutex<Vec<Call>>>,
}

static FAULTS: Mutex<Vec<Fault>> = Mutex::new(Vec::new());
static NEXT: AtomicUsize = AtomicUsize::new(0);

fn faults() -> std::sync::MutexGuard<'static, Vec<Fault>> {
    FAULTS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// An armed fault; it is removed when this is dropped.
pub(crate) struct Armed {
    id: usize,
    hits: Arc<AtomicUsize>,
    calls: Arc<Mutex<Vec<Call>>>,
}

impl Armed {
    /// How many calls the fault applied to.
    pub(crate) fn hits(&self) -> usize {
        self.hits.load(Ordering::SeqCst)
    }

    /// The calls an [`Action::Watch`] saw.
    pub(crate) fn calls(&self) -> Vec<Call> {
        self.calls
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }
}

impl Drop for Armed {
    fn drop(&mut self) {
        faults().retain(|f| f.id != self.id);
    }
}

pub(crate) fn arm(path: &Path, op: Op, at: At, action: Action) -> Armed {
    let id = NEXT.fetch_add(1, Ordering::SeqCst);
    let hits = Arc::new(AtomicUsize::new(0));
    let calls = Arc::new(Mutex::new(Vec::new()));
    faults().push(Fault {
        id,
        path: path.to_path_buf(),
        op,
        at,
        action,
        hits: Arc::clone(&hits),
        calls: Arc::clone(&calls),
    });
    Armed { id, hits, calls }
}

/// Before an O_DIRECT open of `path`.
pub(crate) fn on_open(path: &Path) -> io::Result<()> {
    for fault in faults().iter() {
        if let (Op::Open, Action::Fail(errno)) = (fault.op, fault.action) {
            if fault.path == path {
                fault.hits.fetch_add(1, Ordering::SeqCst);
                return Err(io::Error::from_raw_os_error(errno));
            }
        }
    }
    Ok(())
}

/// Before an O_DIRECT read or write of `len` bytes at `offset`; returns the most bytes a read
/// may report back.
pub(crate) fn on_io(
    file: &File,
    op: Op,
    offset: u64,
    addr: usize,
    len: usize,
) -> io::Result<usize> {
    let list = faults();
    if list.is_empty() {
        return Ok(len);
    }
    let md = file.metadata()?;
    let mut len = len;
    for fault in list.iter() {
        let applies = fault.op == op
            && match fault.at {
                At::Any => true,
                At::From(from) => offset >= from,
            }
            && std::fs::metadata(&fault.path)
                .is_ok_and(|m| (m.dev(), m.ino()) == (md.dev(), md.ino()));
        if !applies {
            continue;
        }
        let first = fault.hits.fetch_add(1, Ordering::SeqCst) == 0;
        match fault.action {
            Action::Fail(errno) => return Err(io::Error::from_raw_os_error(errno)),
            Action::Watch => fault
                .calls
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(Call { addr, len, offset }),
            Action::SetLen(new_len) if first => std::fs::OpenOptions::new()
                .write(true)
                .open(&fault.path)?
                .set_len(new_len)?,
            Action::Cap(cap) if first => len = len.min(cap),
            Action::CapEvery(cap) => len = len.min(cap),
            Action::Cap(_) | Action::SetLen(_) => {}
        }
    }
    Ok(len)
}
