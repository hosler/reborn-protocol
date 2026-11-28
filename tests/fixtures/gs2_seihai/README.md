# seihai-core GS2 cross-check vectors

Source: seihai-core (squirelworks and the Seihai contributors), checkout at
`third-party/seihai-core`, commit 910416b9af0d8dd00d3151b1ef7dd371c1a4daac,
`crates/seihai-core/tests/fixtures/gs2/`. Licence: MIT OR Apache-2.0
(LICENSE-MIT / LICENSE-APACHE in that tree, copied unchanged into this
directory; Copyright (c) 2026 squirelworks and the Seihai contributors).

Each `.gs2` was written for seihai-core's tests; the `.bytecode` next to it
(`.gs2bc` upstream, renamed to our suffix) is that script compiled with the
open-source gs2-parser (upstream README: 2026-10-31 tarball; members, nested,
tiles, elemlist with commit 4fa0a26). Files are copied byte for byte.

Not added: `strings.gs2` / `strings.gs2bc` -- the source contains the
scrubbed word (`"Hello, <word>"` string literal, lines 4 and 7); see the
workspace CLAUDE.md naming policy.

Kept out of gs2_baselines/ because test_gs2_compiler.py demands byte equality
and our pinned gs2test appends one trailing 0x0a that these copies lack.
Covered by tests/test_gs2_seihai_vectors.py (decode, VM run, recompile with
that one-byte allowance; skips without gs2test).
