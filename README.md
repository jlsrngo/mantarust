# mantarust

Library Rust untuk simulasi fluida yang berjalan tanpa antarmuka
grafis (headless): solver grid 2D/3D dan 4D, sistem partikel, mesh,
level set, efek-efek turunannya, dan pembacaan/penulisan semua file
hasil simulasinya.

## Isi repo

### `src/` — library

Satu file per topik. Berikut fungsinya, dikelompokkan:

**Fondasi & matematika**

- `vectorbase` — vektor 3D (`Vec3`/`Vec3i`): dot, cross, norm, clamp.
- `vector4d` — vektor 4D (`Vec4`/`Vec4i`).
- `general` — error, helper skalar (clamp, safeDivide), waktu, level debug.
- `kernel` — pola iterasi atas sel grid (rentang indeks 1D/2D/3D/4D).
- `matrixbase`, `rcmatrix` — matriks umum dan matriks sparse.
- `quaternion` — rotasi dengan quaternion.
- `randomstream` — generator angka acak MT19937.
- `integrator` — integrasi titik Euler, RK2, RK4.
- `interpol` — interpolasi nilai pada grid/MACgrid.
- `solvana` — penyelesai sistem overdetermined.
- `timing` — pencatat waktu eksekusi simulasi.

**Grid & solver**

- `grid` — `Grid<Real/int/Vec3>`, MACGrid, FlagGrid dan operasi dasarnya.
- `grid4d` — grid empat dimensi (x, y, z, t).
- `fluidsolver` — pengelola simulasi: ukuran domain, `dx`, objek terdaftar.
- `conjugategrad` — solver conjugate-gradient untuk persamaan Poisson.
- `multigrid` — preconditioner multigrid untuk solver tekanan.
- `pressure` — proyeksi tekanan agar kecepatan tak-termampatkan.
- `fastmarch` — fast marching untuk signed distance function.
- `levelset` — permukaan level set: reinit, gabung/kurang, mesh ke SDF.
- `mcubes` — tabel marching cubes untuk membuat mesh dari isosurface.
- `commonkernels` — kernel grid umum (boundary, clamp, dsb).

**Partikel**

- `particle` — sistem partikel dasar berikut channel datanya (Real/Vec3/int)
  dan statusnya (spray, bubble, foam, tracer, terhapus/PDELETE).
- `flip` — helper FLIP untuk partikel fluida.
- `apic` — advokasi APIC (affine particle-in-cell).
- `advection` — advokasi semi-Lagrange untuk grid.
- `secondaryparticles` — partikel sekunder yang lahir dari permukaan.
- `ptsplugins` — operasi/plugin tingkat titik partikel.
- `turbulencepart` — partikel turbulensi.
- `vortexpart` — partikel vortex.

**Mesh & geometri**

- `mesh` — kontainer mesh: node, segitiga, corner, channel, dan mesh-data.
- `meshplugins` — operasi dan perbaikan mesh.
- `edgecollapse` — penyederhanaan mesh dengan edge collapse.
- `shapes` — bentuk geometri dasar (box, sphere, dsb).
- `movingobs` — rintangan bergerak di dalam domain.

**Efek**

- `fire` — pembakaran bahan bakar, difusi, dan nyala api.
- `waves` — simulasi gelombang air (persamaan gelombang).
- `surfaceturbulence` — turbulensi pada permukaan fluida.
- `fluidguiding` — fluid guiding berbasis gaussian blur dan ADMM.
- `implicitdensityprojection` — proyeksi densitas implisit.
- `kepsilon` — turbulensi k-epsilon.
- `extforces` — gaya luar yang diterapkan ke fluida.
- `initplugins` — inisialisasi awal: noise, bentuk, level set awal.
- `noisefield` — wavelet noise.
- `waveletturbulence` — turbulensi wavelet pada grid.
- `vortexsheet` — vortex sheet untuk permukaan fluida tipis.
- `vortexplugins` — plugin untuk vortex sheet dan pusaran.

**Gambar & konversi array**

- `simpleimage` — baca/tulis gambar PPM dan proyeksinya ke grid.
- `numpyconvert` — menyalin antara array bertipe dan grid/pdata.
- `tfplugins` — akses buffer data fitur sebagai slice.

**File I/O**

- `fileio` — header format Uni (grid/mesh/partikel), pembaca ukuran
  file `.uni`, dan helper gzip.
- `iogrids` — simpan/baca grid: Uni, Raw, Vol, Txt, Numpy (`.npy`/`.npz`),
  termasuk Grid4d Uni/Raw dan baca per-slice.
- `iomeshes` — simpan/baca mesh Obj/Bobj dan mesh-data Uni.
- `ioparticles` — simpan/baca partikel dan particle-data Uni.
- `fileio_vdb` — stub OpenVDB: selalu error, format ini tidak
  didukung core library ini.

### Lainnya

- `docs/REMAINING.md` — catatan keputusan desain, batasan yang
  disengaja (tanpa GUI dan tanpa binding Python di core), dan
  status pengerjaan.
- `Cargo.toml` — definisi paket; satu-satunya dependensi adalah
  `flate2` untuk gzip.
- `LICENSE` — lisensi Apache-2.0.

## Build & test

```bash
cargo test
```

Membutuhkan Rust stable.

## Lisensi

Apache-2.0 — lihat [LICENSE](LICENSE).
