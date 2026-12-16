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

## Status step 19 — selesai

19A–19E terimplementasi sebagai commit kecil (cargo test penuh hijau di
setiap commit):

| Topik | Modul Rust | Commit |
|---|---|---|
| 19A fondasi (UniHeader dkk, getUniFileSize, safeGzopen) | src/fileio.rs | da71c62 |
| 19B Raw/Txt/Vol/Uni/Grid4d/Numpy | src/iogrids.rs | e633487, 729384f, 199d849, 9c8166e, d956dae, b998eac |
| 19C Obj/Bobj/mdata Uni | src/iomeshes.rs | 4f01276 |
| 19D partikel PB02/pdata PD01 | src/ioparticles.rs | 14e150d |
| 19E stub OpenVDB | src/fileio_vdb.rs | c6f5da5 |

Perilaku upstream yang dipertahankan apa adanya (termasuk bug-nya):

- Obj: penulisan mentransformasi posisi via (pos - gs*0.5)*dx, pembacaan
  TANPA transform invers (asimetri upstream); normal "vn" dibaca lalu
  dibuang karena upstream menyalin Node tanpa menyimpan balik. Bobj
  append = error ("append not yet implemented"), sama seperti upstream.
- readMdataUni/readPdataUni dengan ID tak dikenal: upstream diam-diam
  sukses tanpa membaca; di Rust dikembalikan Err (kriteria step 19:
  file cacat menghasilkan Err).
- Grid4d Vec4 memakai elementType 2 di Uni (sama seperti Vec3, upstream).
- Sel mdata/pdata f64 disimpan sebagai f32 di disk. Cast Rust "as"
  membulatkan ke terdekat dan menjenuhkan nilai di luar rentang f32 ke
  +/-inf (dan nilai sangat kecil ke 0) — terverifikasi di test saturasi.

Disposisi 19F–19I:

- 19F GUI: tidak diporting. mantarust tetap library headless; jalur
  visualisasi yang tersedia: export gambar via src/simpleimage.rs dan
  save/load fileio (19B–19D). Viewer masa depan = crate terpisah di luar
  repo ini.
- 19G nopython: seluruh port Rust memang nopython. Dispatch multi-grid
  di modul fileio memakai fungsi generik per tipe (trait payload lokal),
  bukan enum registry ala PbClass.
- 19H preprocessor: tidak diporting sebagai runtime; kernel ditulis
  langsung sebagai fungsi Rust di seluruh port (pola existing).
- 19I pwrapper: stub dipertahankan — FluidSolver::create() mengembalikan
  Err di src/fluidsolver.rs dan wrapper Python TimingData tetap ditunda
  di src/timing.rs. Binding Python yang faithful membutuhkan PyO3
  sebagai crate/proyek terpisah; di luar cakupan core port ini.

### 19J Tabel mapping konstanta defines.py -> Rust

| defines.py | Nilai | Rust |
|---|---|---|
| TypeFluid / FlagFluid | 1 | grid::cell_type::TYPE_FLUID |
| TypeObstacle / FlagObstacle | 2 | TYPE_OBSTACLE |
| TypeEmpty / FlagEmpty | 4 | TYPE_EMPTY |
| TypeInflow / FlagInflow | 8 | TYPE_INFLOW |
| TypeOutflow / FlagOutflow | 16 | TYPE_OUTFLOW |
| (tidak ada di defines.py) | — | TYPE_OPEN = 32 (hanya di Rust) |
| TypeStick / FlagStick | 64 | TYPE_STICK |
| TypeReserved / FlagReserved | 256 | TYPE_RESERVED |
| IntEuler | 0 | integrator::INT_EULER |
| IntRK2 | 1 | INT_RK2 |
| IntRK4 | 2 | INT_RK4 |
| PtypeSpray | 2 | particle::PSPRAY (1<<1) |
| PtypeBubble | 4 | PBUBBLE (1<<2) |
| PtypeFoam | 8 | PFOAM (1<<3) |
| PtypeTracer | 16 | PTRACER (1<<4) |
| Compression_None | 0 | fileio_vdb::COMPRESSION_NONE |
| Compression_Zip | 1 | COMPRESSION_ZIP |
| Compression_Blosc | 2 | COMPRESSION_BLOSC |
| Real = float | — | vectorbase::Real = f32 |

Peringatan preconditioner (wajib diperiksa bila binding Python dibuat):
nilai numeriknya sama, tetapi nama Python tidak 1:1 dengan enum C++ yang
dipakai plugin (field preconditioner: i32, enum Rust PreconditionType di
src/conjugategrad.rs memakai nama C++):

| defines.py | Nilai | Enum C++ pada nilai yang sama |
|---|---|---|
| PcNone | 0 | PCNone |
| PcMIC | 1 | PCICP (bukan PCMICP!) |
| PcMGDynamic | 2 | PCMICP |
| PcMGStatic | 3 | PCMGP |

Skrip Python yang meneruskan PcMIC (=1) akan memilih PCICP di C++/Rust.
Jangan mengekspos nama-nama Pc* ke API Python tanpa menerjemahkan nilai
secara eksplisit dan mengujinya.

### Keputusan terbuka — resolved

1. gzip: DIPILIH crate flate2 (dipakai semua modul fileio).
2. Multi-grid fileio: DIPILIH fungsi generik per tipe; PbClass tidak ditiru.
3. OpenVDB: DIPILIH stub permanen (19E), sampai keputusan produk berubah.
4. GUI: DIPILIH tanpa viewer di core (headless).
5. Binding Python: DIPILIH stub permanen di core; PyO3 = proyek terpisah
   bila kelak diputuskan.

## Audit perilaku vs upstream — penyamaan jalur sukses

Audit statis per fungsi terhadap upstream, dengan perbaikan berikut:

- DDF2 (readGridUni): kini melewati flag bytes (1 byte/elemen, sesuai
  gzseek upstream) dan memeriksa bytesPerElement*elements == cell size.
  Sebelumnya port tidak melakukan skip — bug port, kini terutup fixture.
- getUniFileSize: file hilang / ID tak dikenal menghasilkan info
  "0,0,0" (preset t dari pemanggil dipertahankan dan ikut ditulis bila
  > 0), persis upstream; header terpotong setelah ID valid menghasilkan
  Err (assertMsg upstream). Signature kini mengembalikan Result.
- readGridUni MNT3: cek bytesPerElement ditambahkan; MNT1: cek gridType
  persis (bukan unify), keduanya sesuai assert upstream.
- Txt: upstream writeGridTxt punya bug missing-braces — return 0
  tanpa kurung kurawal di bawah if (!ofs.good()), sehingga selalu
  gagal tanpa menulis apa pun (file dibuat kosong lalu return 0).
  Port Rust mereplikasi bug ini persis; formatter %g tetap dipakai
  jalur Obj yang memang hidup.
- Obj: nilai yang ditulis memakai format %g yang sama; reader memakai
  semantik token-stream operator>> upstream (argumen boleh lintas baris,
  sisa baris terakhir yang terpakai dibuang).
- getNpzFileSize: bug upstream (guard #if terbalik sehingga no-op pada
  build zlib default) kini direplikasi persis dan didokumentasikan di
  kode; jalur baca .npy/.npz yang bekerja tetap readGridNumpy.
- Ditambahkan yang sebelumnya belum ada: quantizeReal/quantizeGrid/
  quantizeGridVec3, printUniFileInfoString, dan stub multi-grid
  (writeGrids*/readGrids*) dengan pesan error upstream verbatim.
- Level gzip penulis disamakan dengan mode upstream "wb1"
  (Compression::fast()); safe_gzopen mem-parse digit level dari mode
  seperti gzopen.

- Reader biner meniru semantik gzread upstream: payload pendek
  mengisi sebagian buffer tujuan (termasuk sel parsial terakhir)
  dengan urutan assert yang sama (resize mdata/pdata/partikel
  terjadi sebelum assert tipe; Uni/Grid4d tanpa assert jumlah byte
  sesudah baca sehingga tetap sukses; Raw/Vol/mdata/pdata/partikel
  assert sesudah isi parsial). ID tak dikenal: mdata/pdata/
  partikel/Grid4d = sukses diam-diam tanpa perubahan; Grid3d = Err
  (errMsg upstream). Stream gzip terpotong/rusak dilaporkan lewat
  kegagalan gzclose sesudah pengisian parsial.
- Normal mesh bit-exact: bobot 1/(l0*l2) pada computeVertexNormals
  dihitung double lalu per komponen di-cast (operator* skalar
  bertemplat S2 di vectorbase.h), dan normalize memakai reciprocal
  double yang di-cast ke float (operator*= bertipe float) —
  diverifikasi bit-per-bit melawan binary upstream.

Residu yang secara prinsip tidak bisa byte-identical pada rewrite ini:

- Byte terkompresi .gz berbeda (implementasi deflate zlib vs flate2);
  isi setelah dekompresi identik.
- Field info header Uni: upstream mengisi buildInfoString (bergantung
  pada build), Rust mengisi nol. Semua reader upstream/Rust mengabaikan
  field ini selain menyalinnya mentah.
- Metadata container .npz (header direktori zip cnpy vs writer lokal);
  payload .npy di dalamnya identik.
- Penulis .npy cnpy upstream korup untuk semua tipe (descr '?104',
  payload ditulis dengan stride 104 byte/elemen melewati data —
  garbage heap yang tidak deterministik antar-run). File hasil
  tulisan Rust benar ('<f4'/'<i4') dan dapat dibaca kedua sisi;
  file hasil tulisan C++ ditolak kedua reader dengan keadaan
  target yang sama. Menyalin writer korup ini tidak bermakna
  karena outputnya sendiri tidak deterministik.
- Jalur error yang tersisa sebagai perbedaan representasi: teks
  pesan exception/assertMsg C++ (berisi file:line upstream) vs
  pesan Err Rust; kategori gagal dan keadaan objek akhir sama.

Verifikasi diferensial (dilakukan): upstream dibangun (VS2022,
Release, NOPYTHON, presisi float) dan dibandingkan melalui harness
gen/readall/readbad/info pada korpus kecil yang sama — hasil akhir
0 kegagalan: dump nilai bit-exact sama dua arah (C++ menulis, Rust
membaca, dan sebaliknya), 30 kasus file-cacat sama kategori dan
keadaan akhirnya (termasuk fill parsial dan efek resize), info
header sama, payload terdekompresi sama, Obj/Vol/Txt byte sama.
Harness diferensial tidak masuk repo (butuh library C++ upstream
untuk di-build); metodologi dan hasil diringkas di sini.
