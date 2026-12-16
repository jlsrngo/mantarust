import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mantarust_py as mp


def main():
    g = mp.IntGrid((4, 3, 2), True)
    g.set_const(7)
    assert g.get(1, 2, 1) == 7
    assert len(g) == 24
    g.set(0, 0, 0, -3)
    assert g.get(0, 0, 0) == -3
    print("IntGrid ok")

    v = mp.VecGrid.collocated((4, 3, 2), True)
    v.set(1, 1, 1, (1.0, 2.0, 3.0))
    assert v.get(1, 1, 1) == (1.0, 2.0, 3.0)
    print("VecGrid collocated ok")

    out = tempfile.mkdtemp(prefix="mantarust_py_binding_")
    m = mp.Mesh()
    m.add_node((0.0, 0.0, 0.0))
    m.add_node((2.0, 0.0, 0.0))
    m.add_node((0.0, 2.0, 0.0))
    m.add_tri(0, 1, 2)
    assert m.num_nodes() == 3 and m.num_tris() == 1
    assert m.node_position(1) == (2.0, 0.0, 0.0)
    assert m.tri_indices(0) == (0, 1, 2)
    obj = os.path.join(out, "tri.obj")
    m.write_obj(obj, 1.0, (0, 0, 0))
    m2 = mp.Mesh()
    m2.read_obj(obj, False)
    assert m2.num_nodes() == 3 and m2.node_position(2) == (0.0, 2.0, 0.0)
    bobj = os.path.join(out, "tri.bobj")
    m.write_bobj(bobj, 0.5, (8, 8, 8))
    m3 = mp.Mesh()
    m3.read_bobj(bobj, False, 0.5, (8, 8, 8))
    assert m3.node_position(1) == (2.0, 0.0, 0.0)
    assert m3.tri_indices(0) == (0, 1, 2)
    print("Mesh obj/bobj ok")

    s = mp.FluidSolver((8, 8, 8))
    assert s.dims == (8, 8, 8)
    assert abs(s.dx - 0.125) < 1e-6
    s.step()
    assert s.time_total >= 0.0
    print("FluidSolver ok")

    size = (5, 5, 5)
    flags = mp.FlagGrid(size, True)
    flags.set_const_fluid()
    vel = mp.VecGrid(size, True)
    dens = mp.RealGrid(size, True)
    dens.set_const(1.0)
    mp.add_buoyancy(flags, dens, vel, (0.0, -1.0, 0.0), 1.0, 0.1)
    assert vel.get_centered(2, 2, 2)[1] > 0.0
    print("buoyancy ok, vel.y center=%.3f" % vel.get_centered(2, 2, 2)[1])

    size9 = (9, 9, 9)
    flags9 = mp.FlagGrid(size9, True)
    flags9.set_const_fluid()
    for k in range(9):
        for j in range(9):
            for i in range(9):
                if i in (0, 8) or j in (0, 8) or k in (0, 8):
                    flags9.set(i, j, k, 2)
    vel9 = mp.VecGrid(size9, True)
    for k in range(9):
        for j in range(9):
            for i in range(9):
                vel9.set(i, j, k, (float(i - 4), 0.0, 0.0))
    pres = mp.RealGrid(size9, True)
    mp.solve_pressure(vel9, pres, flags9)
    pmax = 0.0
    for k in range(9):
        for j in range(9):
            for i in range(9):
                pmax = max(pmax, abs(pres.get(i, j, k)))
    assert pmax > 0.0
    print("pressure ok, max|p|=%.4f" % pmax)

    noise = mp.NoiseField((32, 32, 32), True, 42)
    c1 = noise.evaluate_curl((16.0, 16.0, 16.0), 0.0, 0.03125)
    c2 = noise.evaluate_curl((16.0, 16.0, 16.0), 0.0, 0.03125)
    c3 = noise.evaluate_curl((17.0, 16.0, 16.0), 0.0, 0.03125)
    assert c1 == c2
    assert c1 != c3
    e1 = noise.evaluate((16.0, 16.0, 16.0), 0, 0.0, 0.03125)
    print("NoiseField ok, curl=%s eval=%.4f" % (c1, e1))
    g4 = mp.Grid4Real((2, 3, 2, 2))
    assert g4.dims == (2, 3, 2, 2)
    g4.set_const(1.5)
    g4.set(1, 2, 1, 1, -2.5)
    assert g4.get(1, 2, 1, 1) == -2.5
    assert len(g4) == 24
    u4 = os.path.join(out, "g4.uni")
    g4.write_uni(u4)
    g4b = mp.Grid4Real((2, 3, 2, 2))
    g4b.read_uni(u4)
    assert g4b.get(1, 2, 1, 1) == -2.5
    r4 = os.path.join(out, "g4.raw")
    g4.write_raw(r4)
    g4c = mp.Grid4Real((2, 3, 2, 2))
    g4c.read_raw(r4)
    assert g4c.get(0, 0, 0, 0) == 1.5
    sl = mp.RealGrid((2, 3, 2), True)
    mp.read_grid4d_slice(u4, 1, sl)
    assert abs(sl.get(1, 2, 1) - (-2.5)) < 1e-6
    g4i = mp.Grid4Int((2, 2, 2, 2))
    g4i.set_const(3)
    u4i = os.path.join(out, "g4i.uni")
    g4i.write_uni(u4i)
    g4i2 = mp.Grid4Int((2, 2, 2, 2))
    g4i2.read_uni(u4i)
    assert g4i2.get(1, 1, 1, 1) == 3
    g4v = mp.Grid4Vec4((2, 2, 2, 2))
    g4v.set(1, 1, 1, 1, (1.0, 2.0, 3.0, 4.0))
    assert g4v.get(1, 1, 1, 1) == (1.0, 2.0, 3.0, 4.0)
    print("Grid4d ok")
    pd = mp.PDataReal(3)
    assert len(pd) == 3 and pd.get(0) == 0.0
    pd.set(1, 2.5)
    assert pd.to_list()[1] == 2.5
    pdv = mp.PDataVec3.from_list([(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)])
    assert pdv.get(1) == (4.0, 5.0, 6.0)
    ps2 = mp.ParticleSystem()
    ps2.add_particle((2.5, 2.5, 2.5))
    ps2.register_pdata_real([9.0])
    assert ps2.num_pdata() == 1
    flags5 = mp.FlagGrid((5, 5, 5), True)
    flags5.set_const_fluid()
    vel5 = mp.VecGrid((5, 5, 5), True)
    vel5.set_const((1.0, 0.0, 0.0))
    pv = mp.PDataVec3(1)
    mp.map_mac_to_parts(flags5, vel5, ps2, pv)
    assert abs(pv.get(0)[0] - 1.0) < 1e-4, pv.get(0)
    vel_old5 = vel5.clone_grid()
    vel5.set_const((2.0, 0.0, 0.0))
    mp.flip_velocity_update(flags5, vel5, vel_old5, ps2, pv, 0.9)
    assert pv.get(0)[0] > 1.0, pv.get(0)
    vel_back = mp.VecGrid((5, 5, 5), True)
    mp.map_parts_to_mac(flags5, vel_back, vel_old5, ps2, pv)
    assert abs(vel_back.get_centered(2, 2, 2)[0]) > 0.01, vel_back.get_centered(2, 2, 2)
    print("PData+FLIP ok")
    phi = mp.RealGrid((9, 9, 9), True)
    fl9 = mp.FlagGrid((9, 9, 9), True)
    for k in range(3, 6):
        for j in range(3, 6):
            for i in range(3, 6):
                fl9.set(i, j, k, 1)
    phi.init_from_flags(fl9, False)
    assert phi.get(4, 4, 4) < 0.0
    assert phi.get(0, 0, 0) > 0.0
    phi.reinit_marching(fl9, 4.0, False, True)
    assert phi.get(4, 4, 4) < 0.0
    assert phi.get(6, 4, 4) >= 0.0
    meshl = mp.Mesh()
    mp.create_mesh_from_levelset(phi, meshl)
    assert meshl.num_nodes() > 0 and meshl.num_tris() > 0
    print("Levelset ok")
    solver1 = mp.FluidSolver((8, 8, 8))
    rg = solver1.create_real_grid()
    assert rg.dims == (8, 8, 8)
    rg.set_const(2.0)
    assert rg.get(1, 1, 1) == 2.0
    fg1 = solver1.create_flag_grid()
    fg1.set_const_fluid()
    assert fg1.get(1, 1, 1) == 1
    vg1 = solver1.create_vec_grid()
    vg1.set_const((1.0, 0.0, 0.0))
    assert abs(vg1.get_centered(4, 4, 4)[0] - 1.0) < 1e-6
    phig = solver1.create_phi_grid()
    phig.set_const(-2.0)
    assert phig.get(4, 4, 4) < 0.0
    mp.extrapolate_vel_convective_bc(fg1, vg1, vg1.clone_grid(), vg1.clone_grid(), 0.1)
    mp.apply_noise_vec3(fg1, vg1, noise, 0.5, 1.0, None, 0.0, 0.1)
    mp.vorticity_confinement(fg1, vg1, 0.05, None)
    mp.correct_velocity(vg1, pres, flags9)
    print("SolverFactory+Plugins ok")
    mp.set_wall_bcs(fg1, vg1, 1)
    mp.set_inflow_bcs(vg1, "x", (0.5, 0.0, 0.0))
    mp.apply_outflow_bc(fg1, vg1, vg1.clone_grid(), 0.1)
    force = mp.VecGrid.collocated((8, 8, 8), True)
    force.set_const((0.0, 0.0, 0.0))
    mp.add_force_field(fg1, vg1, force, False)
    fuel = mp.RealGrid((5, 5, 5), True)
    fuel.set_const(1.0)
    dens5 = mp.RealGrid((5, 5, 5), True)
    react5 = mp.RealGrid((5, 5, 5), True)
    heat5 = mp.RealGrid((5, 5, 5), True)
    heat5.set_const(1.0)
    for k in range(5):
        for j in range(5):
            for i in range(5):
                react5.set(i, j, k, 1.0)
    mp.process_burn(fuel, dens5, react5, 0.5, 0.1, 0.0, 1.0, 0.1)
    flame5 = mp.RealGrid((5, 5, 5), True)
    mp.update_flame(react5, flame5)
    mp.dissolve_smoke(flags5, dens5, 10, False)
    print("Plugins2 ok")
    try:
        vg5 = mp.RealGrid((5, 5, 5), True)
        vg5.set(2, 2, 2, 2.5)
        vg5.set(3, 2, 2, -1.25)
        vdbp = os.path.join(out, "density.vdb")
        mp.write_density_vdb(vdbp, vg5, "density", 0.5)
        back5 = mp.read_density_vdb(vdbp, (5, 5, 5))
        assert abs(back5.get(2, 2, 2) - 2.5) < 1e-5, back5.get(2, 2, 2)
        assert abs(back5.get(3, 2, 2) + 1.25) < 1e-5, back5.get(3, 2, 2)
        assert back5.get(0, 0, 0) == 0.0
        print("VDB roundtrip ok")
    except RuntimeError as ex:
        print("VDB skipped:", ex)
    rgm = mp.RealGrid((4, 4, 4), True)
    rgm.set_const(0.75)
    rgm.set(1, 2, 3, -1.5)
    rgu = os.path.join(out, "rg_methods.uni")
    rgm.write_uni(rgu)
    rgm2 = mp.RealGrid((4, 4, 4), True)
    rgm2.read_uni(rgu)
    assert abs(rgm2.get(1, 2, 3) + 1.5) < 1e-6 and abs(rgm2.get(0, 0, 0) - 0.75) < 1e-6
    rgn = os.path.join(out, "rg_methods.npy")
    rgm.write_numpy(rgn)
    rgm3 = mp.RealGrid((4, 4, 4), True)
    rgm3.read_numpy(rgn)
    assert abs(rgm3.get(1, 2, 3) + 1.5) < 1e-6
    print("RealGrid IO methods ok")
    sph = mp.sphere_levelset((9, 9, 9), (4.5, 4.5, 4.5), 2.0)
    assert sph.get(4, 4, 4) < 0.0
    assert sph.get(0, 0, 0) > 0.0
    bx = mp.box_levelset((9, 9, 9), (3.0, 3.0, 3.0), (6.0, 6.0, 6.0))
    assert bx.get(4, 4, 4) < 0.0
    assert bx.get(0, 0, 0) > 0.0
    print("Shapes levelset ok")
    tm = mp.Mesh()
    for p in [(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (0.0, 0.0, 2.0)]:
        tm.add_node(p)
    for t in [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]:
        tm.add_tri(*t)
    tm.smooth_mesh(0.1, 2, 0.01, 0.1)
    tm.subdivide_mesh(0.5, 0.1, 10.0, False)
    tm.kill_small_components(100000)
    print("MeshPlugins ok, tris now", tm.num_tris())
    ps3 = mp.ParticleSystem()
    ps3.add_particle((2.5, 2.5, 2.5))
    fl5 = mp.FlagGrid((5, 5, 5), True)
    fl5.set_const_fluid()
    vv5 = mp.VecGrid((5, 5, 5), True)
    vv5.set_const((1.0, 0.0, 0.0))
    pv3 = mp.PDataVec3(1)
    cx3, cy3, cz3 = mp.apic_map_mac_to_parts(fl5, vv5, ps3, pv3)
    assert abs(pv3.get(0)[0] - 1.0) < 1e-4, pv3.get(0)
    vv_back = mp.VecGrid((5, 5, 5), True)
    mp.apic_map_parts_to_mac(fl5, vv_back, ps3, pv3, cx3, cy3, cz3)
    assert abs(vv_back.get_centered(2, 2, 2)[0]) > 0.01, vv_back.get_centered(2, 2, 2)
    mp.euler_step_particles(ps3, pv3, 0.5)
    px = ps3.positions()[0][0]
    assert px > 2.5, ps3.positions()
    pvf = mp.PDataVec3(1)
    mp.add_force_pvel(pvf, (0.0, -2.0, 0.0), 0.1)
    assert abs(pvf.get(0)[1] + 0.2) < 1e-6, pvf.get(0)
    print("APIC+Particles ok")
    kgrid = mp.RealGrid((5, 5, 5), True)
    kgrid.set_const(0.1)
    egrid = mp.RealGrid((5, 5, 5), True)
    egrid.set_const(0.01)
    mp.kepsilon_update(fl5, vv5, kgrid, egrid, 0.1, 0.01, 0.05, False)
    kval = kgrid.get(2, 2, 2)
    assert kval == kval and kval >= 0.0, kval
    print("KEpsilon ok, k center=%.5f" % kval)
    densm = mp.RealGrid((5, 5, 5), True)
    srcm = mp.PDataReal(1)
    srcm.set(0, 1.0)
    mp.map_particle_mass(fl5, densm, ps3, srcm, 0.1, 1.0)
    dabs = max(abs(densm.get(i, j, k)) for k in range(5) for j in range(5) for i in range(5))
    assert dabs > 0.0, dabs
    print("ImplicitDensityProjection ok, max|density|=%.4f" % dabs)
    r1 = mp.RandomStream(42)
    r2 = mp.RandomStream(42)
    seq1 = [r1.rand() for _ in range(3)]
    seq2 = [r2.rand() for _ in range(3)]
    assert seq1 == seq2 and all(0.0 <= v <= 1.0 for v in seq1), seq1
    assert 0 <= r1.rand_int() < 4294967296
    print("RandomStream ok", seq1[0])
    assert mp.TypeFluid == 1 and mp.TypeObstacle == 2 and mp.TypeOpen if hasattr(mp, "TypeOpen") else mp.TypeFluid == 1
    assert mp.PcMIC == 1 and mp.PcMGDynamic == 2 and mp.IntRK4 == 2 and mp.PtypeTracer == 16
    print("Defines constants ok")
    gsize = (9, 9, 9)
    gflags = mp.FlagGrid(gsize, True)
    gflags.set_const_fluid()
    for k in range(9):
        for j in range(9):
            for i in range(9):
                if i in (0, 8) or j in (0, 8) or k in (0, 8):
                    gflags.set(i, j, k, 2)
    gvel = mp.VecGrid(gsize, True)
    gvel.set_const((1.0, 0.0, 0.0))
    gvel_t = mp.VecGrid(gsize, True)
    gvel_t.set_const((0.5, 0.0, 0.0))
    gweight = mp.RealGrid(gsize, True)
    gweight.set_const(1.0)
    gpres = mp.RealGrid(gsize, True)
    mp.fluid_guiding_precompute(1)
    mp.gaussian_blur3d(gvel, gflags, 1)
    mp.get_spiral_velocity(gflags, gvel, 0.1, True)
    mp.fluid_guiding(gvel, gvel_t, gpres, gflags, gweight, 1, 0.1, 0.1, 0.1, 0.001, 0.001, 3)
    mp.fluid_guiding_release()
    gv = gvel.get_centered(4, 4, 4)
    assert gv[0] == gv[0] and gv[1] == gv[1]
    print("FluidGuiding ok, vel center", gv)
    coarse = mp.ParticleSystem()
    surf = mp.ParticleSystem()
    for oz in (-1.5, 0.0, 1.5):
        for oy in (-1.5, 0.0, 1.5):
            for ox in (-1.5, 0.0, 1.5):
                coarse.add_particle((4.5 + ox, 4.5 + oy, 4.5 + oz))
                surf.add_particle((4.5 + ox, 4.5 + oy, 4.5 + oz))
    st = mp.SurfaceTurbulence()
    st.set_dt(0.01)
    st.step(surf, coarse)
    heights = st.wave_heights()
    assert len(heights) == len(surf.positions())
    assert all(h == h for h in heights)
    st9 = mp.SurfaceTurbulence(9)
    coarse1 = mp.ParticleSystem()
    coarse1.add_particle((1.5, 4.5, 4.5))
    surf2 = mp.ParticleSystem()
    st9.init_fines(coarse1, surf2, gflags)
    n2 = len(surf2.positions())
    assert n2 > 0, n2
    prev = mp.PDataVec3.from_list(surf2.positions())
    st9.advect_points(surf2, coarse1, prev)
    print("SurfaceTurbulence ok, heights=%d init_fines generated=%d" % (len(heights), n2))
    vp = mp.VortexParticles()
    vp.add_particle((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 1.0)
    vp.add_particle((1.0, 0.0, 0.0), (0.0, 0.0, 0.0), 1.0)
    u = vp.velocity_at((1.0, 0.0, 0.0), 1.0)
    import math as _math
    assert abs(u[1] + _math.exp(-0.5)) < 1e-5, u
    vp.advect_self(1.0, 0, 0.1)
    assert vp.positions()[1][1] < 0.0, vp.positions()
    print("VortexParticles ok")
    print("BINDING TEST PASS")


if __name__ == "__main__":
    main()
