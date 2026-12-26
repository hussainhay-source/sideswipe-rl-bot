# How the data was extracted

A short record so the numbers in `physics.json` can be re-derived or audited.
The scripts live in `tools/extract/` (scratch) and `tools/ue4x.py` (the reader).

## Pipeline

```
APK  ──▶  assets/main.obb.png  (a ZIP, despite the name)
     ──▶  pakchunk0-Android_ASTC.pak   (UE4 pak v11, 24 240 entries, 2.55 GB)
     ──▶  pak_data/NNNNN.bin          (one file per entry, uasset / uexp)
     ──▶  tabel of exports + tagged properties
```

1. `tools/extract/walk_pak.py` — linear walk of the pak index; writes
   `pak/catalog.json` with `pos / size / usize / compression / blocks`.
2. `tools/extract/extract_all.py` — writes every entry to `pak_data/NNNNN.bin`.
3. `tools/extract/index_all.py` — builds `pak/exports_index.json`
   (8 892 uassets → top-level export names, size, export count) and
   `pak/assets_names.json` (per-package name tables).
4. `tools/ue4x.py` — the reader used for everything else: package summary,
   import table, the 104-byte `FObjectExport` records, and a recursive
   tagged-property parser (`parse` / `dump`).

## UE4.27 cooked package notes

* `FObjectExport` is exactly **104 bytes** when the package is unversioned:
  `ClassIndex@0, SuperIndex@4, TemplateIndex@8, OuterIndex@12, FObjectName@16,
  ObjectFlags@24, SerialSize(int64)@28, SerialOffset(int64)@36`.
* `SerialOffset` is relative to the **package start**, therefore
  `uexp_offset = SerialOffset - uasset_size`.
* The uexp file is usually `NNNNN+1`, but packages with a `_BuiltData` sibling
  break that rule (all uassets are written first, then all uexps).  Resolve by
  the required size: `max(export.offset + export.size) - uasset_size`.
* Arrays of structs carry **one** tag header for the whole array
  (`name = array name, type = StructProperty, size = total bytes`), followed by
  the raw elements.  Elements may themselves be tagged property streams
  terminated by a bare `None` FName.
* `FRichCurveKey` is 27 bytes: `InterpMode@0, TangentMode@1, TangentWeightMode@2,
  Time@3 (f32), Value@7 (f32), ArriveTangent@11, LeaveTangent@15,
  ArriveTangentWeight@19, LeaveTangentWeight@23`.
  `InterpMode 0` = `RCIM_Linear`.
* Small uexps end with the trailer `c1 83 2a 9e` preceded by zeros; it is not
  part of the export data.

## The one thing that does not parse

Every package that contains a `ULevel` / `World` export has obfuscated export
data: `Stadium_Basic_P` (7.94 MB uexp for 529 KB of exports), `Field_SCField`,
`Field_TBotMatch_*`, `Map_*`.  The head looks like FNames shifted by three
bytes (`00 00 00 8e | 00 00 00 00 | ...`) but the indices are out of range for
the package name table, and bit-shift / zlib (all wbits) / LZ4 / Oodle were all
ruled out (there is no `liboo2core.so` in the APK, so Oodle is not even
available).  The arena chains are therefore reconstructed from mesh bounds —
see `docs/PHYSICS.md` §5.

## Useful entry points

| Data | File |
|---|---|
| Gravity / timestep / surfaces | `pak_data/04458.bin` (`DefaultEngine.ini`) |
| Ball CDO + ball body | `pak_data/06054.bin`, `06055.bin` |
| Vehicle CDO + components | `pak_data/06070.bin`, `06071.bin` |
| Car polygon / suspension | `pak_data/06397.bin`, `06398.bin` |
| Merc overrides | `pak_data/06399.bin`, `06400.bin` |
| Curves | `pak_data/06401…06408.bin` |
| Collision matrix | `pak_data/05998.bin`, `05999.bin` |
| Arena mesh bounds | `pak_data/04605…04915.bin` |
| World chain builder | `pak_data/06439.bin`, `06440.bin` |
| Prefab spline body | `pak_data/06500.bin`, `06501.bin` |
| Debug/cheat exec functions | `pak_data/06056.bin`, `06057.bin` |
