# Upstream SiT Source Snapshot

Reserved location for the unmodified official SiT source tree:

```text
https://github.com/willisma/SiT
```

Recommended policy:

- Put untouched upstream files under this directory.
- Do not patch upstream files in place.
- Put local adapters/wrappers in `scripts/disploss_official_sit/`.
- Record the upstream commit hash here when you vendor the source.

Current status:

```text
Upstream source not vendored in this code export.
Local scripts implement the official-style training/evaluation semantics and
produce ADM-compatible sample NPZ files.
```
