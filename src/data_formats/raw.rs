// SPDX-License-Identifier: Apache-2.0 OR MIT
// SPDX-FileCopyrightText: 2025 Russ Fellows <russ.fellows@gmail.com>

use anyhow::Result;
use bytes::Bytes;

/// `data` as an object of its own. One copy, into a page-aligned buffer: a `Bytes` cannot keep
/// a borrowed slice alive.
pub fn build_raw(data: &[u8]) -> Result<Bytes> {
    Ok(crate::memory::page_copy(data))
}
