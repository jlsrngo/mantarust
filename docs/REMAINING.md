# Dokumentasi Sisa Pekerjaan — Step 19 (fileio, gui, nopython, preprocessor, pwrapper, python)

Snapshot: HEAD `76737b7` (setelah `tfplugins` + `numpyconvert`), `cargo test`: **204 passed**.
Step 1–18 selesai (termasuk semua 19 file `source/plugin/*`). Dokumen ini
merinci apa yang tersisa, rencana port/stub per file upstream, dan kriteria
selesai per topik. **Belum ada item di dokumen ini yang boleh dinyatakan
selesai sebelum test perilakunya lolos.**

## Prinsip pengerjaan (berlaku untuk semua topik sisa)

Urutan sama seperti step 1–18: baca file upstream C++ → port ke modul Rust
kecil → wiring `src/lib.rs` → test perilaku dengan nilai eksak yang dihitung
manual dari rumus upstream (bukan smoke test) → `cargo test` penuh hijau →
commit kecil per topik → push. Bug upstream yang ditemukan saat porting
dipertahankan apa adanya dan didokumentasikan di doc-comment modul.

## 19A. `source/fileio/mantaio.h` + `ioutil.cpp` — fondasi I/O

Fungsi: deklarasi semua save/load (Obj/Bobj, grid Uni/Raw/Vol/Txt/Numpy,
grid 4D, partikel/pdata/mdata Uni, OpenVDB), helper `getUniFileSize`, dan
`safeGzopen` (upstream memakai zlib `gzFile`; file `.uni` terkompresi gzip).

Rencana Rust: modul `src/fileio.rs` (atau folder `src/fileio/`) berisi
header struct Uni (grid/mesh/particle), pembaca header, dan helper gzip.
Keputusan terbuka: dependensi gzip — tambahkan crate `flate2` (paling dekat
dengan zlib upstream) atau tulis jalur uncompressed-only dengan error jelas
untuk file terkompresi. Rekomendasi: `flate2` + test roundtrip byte-exact
untuk header dan payload uncompressed, plus roundtrip gzip.

Kriteria selesai: test header dibaca dari fixture tulisan tangan (bytes
disusun manual di test dari layout upstream) dan roundtrip save→load sama
persis (nilai + ukuran + tipe).

## 19B. `source/fileio/iogrids.cpp` (39 KB) — save/load grid

Format & fungsi upstream:

- **Raw**: `writeGridRaw`/`readGridRaw` untuk `Grid<int>`, `Grid<Real>`, `Grid<Vec3>` — dump biner langsung.
- **Uni**: `writeGridUni`/`readGridUni` (header + payload, gzip) untuk ketiga tipe; multi-grid `writeGridsUni`/`readGridsUni` dispatch via `PbClass` (di Rust: enum kecil `GridFileRef { Real(..), Int(..), Vec3(..) }` atau fungsi per tipe — putuskan saat implementasi, jangan trait-object PbClass).
- **Vol**: `writeGridVol`/`readGridVol` (spesialisasi `Real` plus generic int/Vec3).
- **Txt**: `writeGridTxt`/`readGridTxt` (dan varian multi `writeGridsTxt`/`readGridsTxt`).
- **Numpy**: `writeGridNumpy`/`readGridNumpy` (.npy) — reuse layout slice di `src/numpyconvert.rs`.
- **Grid4d**: `writeGrid4dUni`/`readGrid4dUni` (termasuk `readTslice`/`slice`/`fileHandle` + `readGrid4dUniCleanup`), `writeGrid4dRaw`/`readGrid4dRaw` untuk int/Real/Vec3/Vec4.

Menutup juga deferral lama: I/O di `src/grid.rs` (step 5) dan `src/grid4d.rs`
(step 7). `printGrid` (debug/gui) tetap terpisah — lihat 19F.

Kriteria selesai per format: roundtrip nilai eksak per tipe (int/Real/Vec3,
2D & 3D), ukuran/dims terbaca benar lewat `getUniFileSize`, file cacat
(dims tak cocok, file pendek) menghasilkan `Err` (bukan panic), dan untuk
Uni/4D satu fixture bytes tulisan-tangan dibaca cocok dengan layout upstream.

## 19C. `source/fileio/iomeshes.cpp` (14 KB) — save/load mesh

Fungsi: `writeObjFile`/`readObjFile` (teks), `writeBobjFile`/`readBobjFile`
(biner gzip, `UniMeshHeader`), `writeMdataUni`/`readMdataUni` untuk
`MeshDataImpl<T>`. Detail penting: konversi mdata Real↔double khusus
(`mdataConvertWrite<double>`, `mdataReadConvert<double>`) — payload di disk
bisa double/int walau `Real = f32` di memori; pertahankan konversi ini.

Menutup deferral load/save di `src/mesh.rs` (step 14).

Kriteria selesai: roundtrip Obj dan Bobj pada mesh kecil (node/segitiga/
channel/mdata) sama persis (posisi, indeks, flags, nilai mdata), append
mode `readObjFile(append=true)` benar, dan mdata double→Real terkonversi
tanpa kehilangan nilai yang representable.

## 19D. `source/fileio/ioparticles.cpp` (11 KB) — save/load partikel

Fungsi: `writeParticlesUni`/`readParticlesUni` (`BasicParticleSystem`,
header `UniPartHeader`), `writePdataUni`/`readPdataUni` untuk
`ParticleDataImpl<T>` (spesialisasi konversi double/int sama seperti
mdata). Menutup deferral save/load di `src/particle.rs` (step 15).

Kriteria selesai: roundtrip posisi + flag_status (termasuk partikel
terhapus/PDELETE dan PNEW) serta pdata Real/Vec3/int sama persis; konversi
double di disk ↔ f32 di memori terverifikasi untuk nilai uji eksak
(termasuk nilai di luar rentang f32 yang harus jenuh/terpotong mengikuti
kast C++ — dokumentasikan hasil ujinya).

## 19E. `source/fileio/iovdb.cpp` (22 KB) — OpenVDB (stub terdokumentasi)

`writeObjectsVDB`/`readObjectsVDB` dengan flag kompresi
NONE/ZIP/BLOSC dan presisi half. Ini dependensi C++ eksternal (OpenVDB)
yang tidak punya padanan sepadan di core Rust port ini.

Rencana: **stub terdokumentasi** — modul `src/fileio_vdb.rs` dengan fungsi
ber-`Result` yang selalu `Err(Error::new("OpenVDB not supported ..."))`,
test assert error tersebut, dan catatan di sini. Port penuh hanya bila
keputusan produk berubah (misalnya crate OpenVDB opsional di belakang
feature), yang di luar cakupan port core saat ini.

## 19F. `source/gui/*` (Qt/OpenGL) — stub terdokumentasi

File: `qtmain`, `mainwindow`, `glwidget`, `painter`, `meshpainter`,
`particlepainter`, `customctrl` (.h/.cpp, total ±80 KB). Ini viewer Qt
Widgets + OpenGL interaktif, bukan bagian dari solver headless.

Rencana: **tidak diporting**. Alasan: mantarust adalah library headless;
tidak ada padanan Qt/OpenGL yang faithful di Rust core. Jalur visualisasi
yang sudah ada: export gambar via `src/simpleimage.rs` (PPM/projectImg)
dan save/load fileio (19B–19D). Bila viewer diinginkan kelak: crate
terpisah (mis. egui/wgpu) di luar repo ini, mengonsumsi data yang sama.

Konsekuensi: callback GUI upstream (`FluidSolver::setGui`, `printGrid`
viewer) tetap tidak ada padanannya; `printGrid` debug bila diperlukan
masuk sebagai fungsi teks ke stdout di modul grid, terpisah dari topic ini.

## 19G. `source/nopython/*` — makro stub non-Python

File mungil: `manta.h` (mendefinisikan `KERNEL(...)`, `PYTHON(...)`,
`returns`, `alias` sebagai no-op saat Python dimatikan), `pclass.h/.cpp`
(PbClass minimal). Di Rust tidak ada lapisan Python sama sekali, jadi
secara fungsional ini **sudah terwakili** (seluruh port adalah “nopython”).

Rencana: cukup dokumentasi ini; bila multi-grid fileio (19B) butuh
dispatch per tipe, buat enum lokal di modul fileio — bukan meniru PbClass.
Tidak ada modul baru yang wajib.

## 19H. `source/preprocessor/*` — code generator build-time

File: `main.cpp`, `tokenize`, `parse`, `merge`, `codegen_kernel`,
`codegen_python`, `code.cpp/h`, `util` (total ±85 KB). Alat ini memindai
anotasi `KERNEL(...)`/`PYTHON()` di source C++ dan men-generate kode
kernel dispatch + glue Python (`pwrapper/registry.cpp` dkk).

Rencana: **tidak diporting sebagai runtime**. Di Rust kernel ditulis
langsung sebagai fungsi (pola yang sudah dipakai di seluruh port), jadi
codegen tidak dibutuhkan. Opsional di masa depan: tool audit dev-only
(mis. `xtask`) yang memindai komentar “Upstream …” untuk memeriksa
kelengkapan port — nilai gunanya rendah, bukan syarat selesai.

## 19I. `source/pwrapper/*` — binding Python (Python C-API)

File: `registry`, `pconvert`, `pclass`, `pvec3`, `numpyWrap`, `pymain`,
`manta.h`, `pythonInclude.h` (total ±80 KB). Ini registry kelas PbClass
dan konversi Python↔C++ yang membuat skrip Python mantaflow bisa jalan.

Status di kode Rust saat ini: `FluidSolver::create()` adalah stub yang
mengembalikan `Err` (`src/fluidsolver.rs`, `create_py_object_stub`),
dan wrapper Python untuk `TimingData` juga ditunda (`src/timing.rs`).

Rencana: **stub terdokumentasi dipertahankan**. Binding Python yang
faithful butuh PyO3 + crate terpisah di luar core; keputusan produk
diperlukan sebelum dikerjakan. Bila dikerjakan kelak, kriteria selesai:
skrip Python dapat membuat solver, membuat grid/partikel, memanggil satu
plugin (mis. `advectSemiLagrange`), dan menjalankan satu frame — diuji
dari Python sungguhan, bukan hanya unit test Rust.

## 19J. `source/python/defines.py` — konstanta skrip

Satu-satunya file di folder ini: konstanta (`TypeFluid=1`, `TypeObstacle=2`,
`TypeEmpty=4`, `TypeInflow=8`, `TypeOutflow=16`, `TypeStick=64`,
`TypeReserved=256`, mode integrasi `IntEuler/RK2/RK4`, preconditioner CG,
flag partikel spray/bubble/foam/tracer, compression VDB). Semuanya sudah
terwakili sebagai konstanta Rust (`grid::cell_type::*`, konstanta partikel
di `src/particle.rs`, integrator modes, `PreconditionType`).

Catatan pemetaan yang wajib diverifikasi bila binding Python dibuat:
`defines.py` tidak memuat `TypeOpen=32` (ada di Rust `TYPE_OPEN`), dan nama
preconditioner Python (`PcMIC`, `PcMGDynamic`, `PcMGStatic`) tidak 1:1
dengan enum C++ `PCNone/PCICP/PCMICP/PCMGP` yang dipakai plugin
(`preconditioner: i32`). Jangan mengekspos keduanya tanpa tabel mapping
eksplisit + test nilai.

## Daftar deferral lama yang ditutup oleh step 19

| Deferral (di kode saat ini) | Lokasi | Topik penutup |
|---|---|---|
| Grid save/load + `printGrid` | `src/grid.rs` (step 5) | 19B (printGrid teks opsional terpisah) |
| Grid4d save/load | `src/grid4d.rs` (step 7) | 19B |
| `Mesh` load/save | `src/mesh.rs` (step 14) | 19C |
| Partikel + pdata save/load | `src/particle.rs` (step 15) | 19D |
| `FluidSolver::create()` Python | `src/fluidsolver.rs` (step 12) | 19I (tetap stub) |
| Wrapper Python `TimingData` | `src/timing.rs` | 19I (tetap stub) |
| GUI viewer (Qt/OpenGL) | — | 19F (stub/tidak diporting) |

## Urutan commit kecil yang disarankan untuk step 19

1. `fileio`: fondasi `mantaio.h`/`ioutil` (header Uni + `getUniFileSize` + gzip).
2. `fileio(iogrids)`: Raw, lalu Txt, lalu Vol, lalu Uni, lalu Numpy, lalu Grid4d Uni/Raw (satu commit per format bila besar).
3. `fileio(iomeshes)`: Obj, lalu Bobj+mdata Uni.
4. `fileio(ioparticles)`: partikel Uni, lalu pdata Uni.
5. `fileio(iovdb)`: stub + test error.
6. `gui`: stub terdokumentasi (modul kecil berisi doc + konstanta bila perlu) atau cukup dokumen ini.
7. `nopython`: dokumen ini saja (tanpa kode), bila perlu satu commit docs.
8. `preprocessor`: dokumen ini saja (tanpa kode).
9. `pwrapper`: pertahankan stub `create()`; hanya naik kelas bila keputusan PyO3 diambil sebagai proyek terpisah.
10. `python`: tabel mapping konstanta di dokumen ini; implementasi mengikuti keputusan 19I.

## Keputusan terbuka (perlu keputusan sebelum implementasi terkait)

1. gzip: tambah dependensi `flate2` (disarankan) vs uncompressed-only + error.
2. Multi-grid fileio: enum dispatch lokal vs fungsi per tipe (disarankan enum/fungsi per tipe; jangan tiru `PbClass`).
3. OpenVDB: stub permanen vs feature opsional berbasis crate eksternal.
4. GUI: tanpa viewer (disarankan, headless) vs viewer Rust terpisah di luar repo.
5. Binding Python: stub permanen vs PyO3 sebagai crate/feature terpisah.