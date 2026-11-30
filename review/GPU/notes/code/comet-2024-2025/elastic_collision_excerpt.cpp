// Source: Zhang (2024), DOI 10.2514/6.2024-3951, PDF pp.6-7, Listing 2.
// Formatting cleaned from the supplied excerpt; this is not a standalone program.
// Names, including pid_d and pids, are retained from the listing.
// Candidate-pair construction, pool type, seeds and other declarations are omitted
// in the source excerpt. The velocity update shown is for same-species collisions.

auto velocity = ptcls->template get<PTCL_VEL>();
auto pid_d = ptcls->template get<PTCL_IDS>();

auto elastic_collision = OMEGA_H_LAMBDA(const o::LO ent) {
    auto generator = random_pool.get_state();
    const o::LO np_cell = npart_per_cell[ent];
    const o::LO max_pair = int_max_pair[ent];
    const o::LO starting_index = pids_offset[ent];

    for (int i = 0; i < max_pair; i += 2) {
        const o::LO pid1 = pids[starting_index + i];
        const o::LO pid2 = pids[starting_index + i + 1];

        const o::Real vx1 = velocity(pid1, 0);
        const o::Real vy1 = velocity(pid1, 1);
        const o::Real vz1 = velocity(pid1, 2);
        const o::Real vx2 = velocity(pid2, 0);
        const o::Real vy2 = velocity(pid2, 1);
        const o::Real vz2 = velocity(pid2, 2);

        const o::Real dvx = vx1 - vx2;
        const o::Real dvy = vy1 - vy2;
        const o::Real dvz = vz1 - vz2;
        const o::Real cr_sqrd = dvx * dvx + dvy * dvy + dvz * dvz;

        // Actual sigma * relative speed for the current candidate pair.
        const o::Real sigmacr = coeff_sigmacr_local
            * pow(cr_sqrd, 0.5 - zeta_local);

        const o::Real pcoll =
            coll_corr_factor[ent] * sigmacr / sigmacr_max[ent];
        const o::LO icoll = (generator.drand(0.0, 1.0) < pcoll);

        if (icoll) {
            ntotal_collision[ent] += 1;
            if (pcoll > 1.0) nbad_collision[ent] += 1;
            if (sigmacr > sigmacr_max[ent]) sigmacr_max[ent] = sigmacr;

            // Center-of-mass velocity for same-species collisions.
            const o::Real com_vx = 0.5 * (vx1 + vx2);
            const o::Real com_vy = 0.5 * (vy1 + vy2);
            const o::Real com_vz = 0.5 * (vz1 + vz2);
            const o::Real cr = sqrt(cr_sqrd);

            // VHS collision model with hard-sphere scattering angles.
            const o::Real cosval = 2.0 * generator.drand(0.0, 1.0) - 1.0;
            const o::Real sinval = sqrt(1.0 - cosval * cosval);
            const o::Real theta = 2.0 * M_PI * generator.drand(0.0, 1.0);
            const o::Real new_crx = cr * cosval;
            const o::Real new_cry = cr * sinval * cos(theta);
            const o::Real new_crz = cr * sinval * sin(theta);

            velocity(pid1, 0) = com_vx + 0.5 * new_crx;
            velocity(pid1, 1) = com_vy + 0.5 * new_cry;
            velocity(pid1, 2) = com_vz + 0.5 * new_crz;
            velocity(pid2, 0) = com_vx - 0.5 * new_crx;
            velocity(pid2, 1) = com_vy - 0.5 * new_cry;
            velocity(pid2, 2) = com_vz - 0.5 * new_crz;
        }
    }

    random_pool.free_state(generator);
};

o::parallel_for(mesh->nelems(), elastic_collision, "elastic_collision");
