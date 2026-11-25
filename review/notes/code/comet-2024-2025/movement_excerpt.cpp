// Source: Zhang (2024), DOI 10.2514/6.2024-3951, PDF p.4, Listing 1.
// Formatting cleaned from the supplied excerpt; this is not a standalone program.
// The listing omits surrounding declarations and the full result-writeback path.

auto x_c = ptcls->get<PTCL_COORDS>();
auto v_c = ptcls->get<PTCL_VELOCITY>();

auto movement_lambda = PS_LAMBDA(const int& e,
                                const int& pid,
                                const int& mask) {
    if (mask) {
        Vector6d part_one = {
            x_c(pid, 0), x_c(pid, 1), x_c(pid, 2),
            v_c(pid, 0), v_c(pid, 1), v_c(pid, 2)
        };
        particle_movement(part_one);
    }
};

ps::parallel_for(ptcls, movement_lambda, "particle_movement_op");
