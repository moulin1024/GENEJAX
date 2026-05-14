program fortran_static_rhs_audit
    implicit none

    integer, parameter :: dp = selected_real_kind(15, 307)
    integer :: n_species, n_phi, n_points, n_active, n_compute, n_vp, n_mu
    integer :: ns_samp, nk_samp, ni_samp, nl_samp, nm_samp
    integer :: nnz_p1, nnz_p2, nnz_m1, nnz_m2
    integer :: with_em_flutter, with_bpar, with_nlin_polarization
    real(dp) :: hyp_y, hyp_xz, hyp_vp, spacing_r
    real(dp) :: rho_ref, l_ref, buf_zone_strength, buf_zone_strength_axis
    character(len=512) :: input_dir, output_dir, params_path
    integer :: argc

    integer, allocatable :: species_samp(:), phi_samp(:), compute_samp(:), vp_samp(:), mu_samp(:)
    integer, allocatable :: compute_points(:), active_points(:), compute_active_rows(:), neighbor_indices(:,:)
    integer, allocatable :: p1_row(:), p1_col(:), p2_row(:), p2_col(:), m1_row(:), m1_col(:), m2_row(:), m2_col(:)
    real(dp), allocatable :: p1_data(:), p2_data(:), m1_data(:), m2_data(:)
    real(dp), allocatable :: distribution(:,:,:,:,:), phi(:,:), apar(:,:)
    real(dp), allocatable :: vp(:), mu(:), len_p1(:), len_p2(:), len_m1(:), len_m2(:)
    real(dp), allocatable :: mass(:), charge(:), temp_scaling(:)
    real(dp), allocatable :: absB(:), curl_normb_y(:), dabsBdx(:), dabsBdy(:), dabsBdz(:)
    real(dp), allocatable :: gyx(:), gyz(:), inv_g(:), dgyzdy_over_g(:), dgyxdy_over_g(:)
    real(dp), allocatable :: dgyzdx_over_g(:), dgyxdz_over_g(:)
    integer, allocatable :: buf_zone(:)
    real(dp), allocatable :: weights_cd(:,:), weights_hyp(:,:)

    namelist /sizes/ n_species, n_phi, n_points, n_active, n_compute, n_vp, n_mu, &
                     ns_samp, nk_samp, ni_samp, nl_samp, nm_samp, &
                     nnz_p1, nnz_p2, nnz_m1, nnz_m2
    namelist /params/ hyp_y, hyp_xz, hyp_vp, spacing_r, rho_ref, l_ref, &
                       buf_zone_strength, buf_zone_strength_axis, &
                       with_em_flutter, with_bpar, with_nlin_polarization

    argc = command_argument_count()
    if (argc /= 2) error stop "usage: fortran_static_rhs_audit <input_dir> <output_dir>"
    call get_command_argument(1, input_dir)
    call get_command_argument(2, output_dir)
    params_path = trim(input_dir) // "/params.nml"

    open(unit=10, file=trim(params_path), status="old", action="read")
    read(10, nml=sizes)
    read(10, nml=params)
    close(10)
    if (with_bpar /= 0) error stop "fortran_static_rhs_audit currently requires with_bpar = 0"

    allocate(species_samp(ns_samp), phi_samp(nk_samp), compute_samp(ni_samp), vp_samp(nl_samp), mu_samp(nm_samp))
    allocate(compute_points(n_compute), active_points(n_active), compute_active_rows(n_compute), neighbor_indices(25, n_points))
    allocate(distribution(n_species, n_phi, n_points, n_vp, n_mu), phi(n_phi, n_points), apar(n_phi, n_points))
    allocate(vp(n_vp), mu(n_mu), len_p1(n_active), len_p2(n_active), len_m1(n_active), len_m2(n_active))
    allocate(mass(n_species), charge(n_species), temp_scaling(n_species))
    allocate(absB(n_points), curl_normb_y(n_points), dabsBdx(n_points), dabsBdy(n_points), dabsBdz(n_points))
    allocate(gyx(n_points), gyz(n_points), inv_g(n_points), dgyzdy_over_g(n_points), dgyxdy_over_g(n_points))
    allocate(dgyzdx_over_g(n_points), dgyxdz_over_g(n_points), buf_zone(n_points))
    allocate(weights_cd(n_active, 5), weights_hyp(n_active, 5))
    allocate(p1_row(nnz_p1), p1_col(nnz_p1), p1_data(nnz_p1))
    allocate(p2_row(nnz_p2), p2_col(nnz_p2), p2_data(nnz_p2))
    allocate(m1_row(nnz_m1), m1_col(nnz_m1), m1_data(nnz_m1))
    allocate(m2_row(nnz_m2), m2_col(nnz_m2), m2_data(nnz_m2))

    call read_int_vector(trim(input_dir)//"/species_samp.bin", species_samp)
    call read_int_vector(trim(input_dir)//"/phi_samp.bin", phi_samp)
    call read_int_vector(trim(input_dir)//"/compute_samp.bin", compute_samp)
    call read_int_vector(trim(input_dir)//"/vp_samp.bin", vp_samp)
    call read_int_vector(trim(input_dir)//"/mu_samp.bin", mu_samp)
    call read_int_vector(trim(input_dir)//"/compute_points.bin", compute_points)
    call read_int_vector(trim(input_dir)//"/active_points.bin", active_points)
    call read_int_vector(trim(input_dir)//"/compute_active_rows.bin", compute_active_rows)
    call read_int_array_2(trim(input_dir)//"/neighbor_indices.bin", neighbor_indices)
    call read_real_array_5(trim(input_dir)//"/distribution.bin", distribution)
    call read_real_array_2(trim(input_dir)//"/phi.bin", phi)
    call read_real_array_2(trim(input_dir)//"/apar.bin", apar)
    call read_real_vector(trim(input_dir)//"/vp.bin", vp)
    call read_real_vector(trim(input_dir)//"/mu.bin", mu)
    call read_real_vector(trim(input_dir)//"/mass.bin", mass)
    call read_real_vector(trim(input_dir)//"/charge.bin", charge)
    call read_real_vector(trim(input_dir)//"/temp_scaling.bin", temp_scaling)
    call read_real_vector(trim(input_dir)//"/absB.bin", absB)
    call read_real_vector(trim(input_dir)//"/curl_normb_y.bin", curl_normb_y)
    call read_real_vector(trim(input_dir)//"/dabsBdx.bin", dabsBdx)
    call read_real_vector(trim(input_dir)//"/dabsBdy.bin", dabsBdy)
    call read_real_vector(trim(input_dir)//"/dabsBdz.bin", dabsBdz)
    call read_real_vector(trim(input_dir)//"/gyx.bin", gyx)
    call read_real_vector(trim(input_dir)//"/gyz.bin", gyz)
    call read_real_vector(trim(input_dir)//"/inv_g.bin", inv_g)
    call read_real_vector(trim(input_dir)//"/dgyzdy_over_g.bin", dgyzdy_over_g)
    call read_real_vector(trim(input_dir)//"/dgyxdy_over_g.bin", dgyxdy_over_g)
    call read_real_vector(trim(input_dir)//"/dgyzdx_over_g.bin", dgyzdx_over_g)
    call read_real_vector(trim(input_dir)//"/dgyxdz_over_g.bin", dgyxdz_over_g)
    call read_int_vector(trim(input_dir)//"/buf_zone.bin", buf_zone)
    call read_real_vector(trim(input_dir)//"/len_p1.bin", len_p1)
    call read_real_vector(trim(input_dir)//"/len_p2.bin", len_p2)
    call read_real_vector(trim(input_dir)//"/len_m1.bin", len_m1)
    call read_real_vector(trim(input_dir)//"/len_m2.bin", len_m2)
    call read_bcoo("p1", nnz_p1, p1_row, p1_col, p1_data)
    call read_bcoo("p2", nnz_p2, p2_row, p2_col, p2_data)
    call read_bcoo("m1", nnz_m1, m1_row, m1_col, m1_data)
    call read_bcoo("m2", nnz_m2, m2_row, m2_col, m2_data)

    call compute_weights()
    call write_real_array_2(trim(output_dir)//"/fieldline_weights_cd_samples.bin", &
                            sample_weight_rows(weights_cd))
    call write_real_array_2(trim(output_dir)//"/fieldline_weights_hyp_samples.bin", &
                            sample_weight_rows(weights_hyp))
    call write_mapping_samples()
    call write_derivative_samples()
    call write_arakawa_samples()
    call write_rhs_samples()

contains

    subroutine read_bcoo(prefix, nnz, rows, cols, data)
        character(len=*), intent(in) :: prefix
        integer, intent(in) :: nnz
        integer, intent(out) :: rows(nnz), cols(nnz)
        real(dp), intent(out) :: data(nnz)
        call read_int_vector(trim(input_dir)//"/"//trim(prefix)//"_row.bin", rows)
        call read_int_vector(trim(input_dir)//"/"//trim(prefix)//"_col.bin", cols)
        call read_real_vector(trim(input_dir)//"/"//trim(prefix)//"_data.bin", data)
    end subroutine

    subroutine compute_weights()
        integer :: row
        real(dp) :: x(5), w1(5), w4(5)
        do row = 1, n_active
            x = (/ -len_m2(row), -len_m1(row), 0.0_dp, len_p1(row), len_p2(row) /)
            call derivative_weights(x, 1, w1)
            call derivative_weights(x, 4, w4)
            weights_cd(row, :) = w1
            weights_hyp(row, :) = hyp_y * w4
        end do
    end subroutine

    subroutine derivative_weights(x, order, weights)
        real(dp), intent(in) :: x(5)
        integer, intent(in) :: order
        real(dp), intent(out) :: weights(5)
        real(dp) :: a(5,5), b(5)
        integer :: i, j
        do i = 1, 5
            do j = 1, 5
                a(i,j) = x(j) ** real(i - 1, dp)
            end do
        end do
        b = 0.0_dp
        b(order + 1) = factorial(order)
        call solve_5x5(a, b, weights)
    end subroutine

    real(dp) function factorial(n)
        integer, intent(in) :: n
        integer :: i
        factorial = 1.0_dp
        do i = 2, n
            factorial = factorial * real(i, dp)
        end do
    end function

    subroutine solve_5x5(a, b, x)
        real(dp), intent(inout) :: a(5,5)
        real(dp), intent(inout) :: b(5)
        real(dp), intent(out) :: x(5)
        integer :: i, j, k, pivot
        real(dp) :: factor, tmp, maxv
        do k = 1, 5
            pivot = k
            maxv = abs(a(k,k))
            do i = k + 1, 5
                if (abs(a(i,k)) > maxv) then
                    maxv = abs(a(i,k))
                    pivot = i
                end if
            end do
            if (pivot /= k) then
                do j = k, 5
                    tmp = a(k,j); a(k,j) = a(pivot,j); a(pivot,j) = tmp
                end do
                tmp = b(k); b(k) = b(pivot); b(pivot) = tmp
            end if
            do i = k + 1, 5
                factor = a(i,k) / a(k,k)
                a(i,k) = 0.0_dp
                do j = k + 1, 5
                    a(i,j) = a(i,j) - factor * a(k,j)
                end do
                b(i) = b(i) - factor * b(k)
            end do
        end do
        do i = 5, 1, -1
            tmp = b(i)
            do j = i + 1, 5
                tmp = tmp - a(i,j) * x(j)
            end do
            x(i) = tmp / a(i,i)
        end do
    end subroutine

    function sample_weight_rows(values) result(out)
        real(dp), intent(in) :: values(n_active, 5)
        real(dp) :: out(ni_samp, 5)
        integer :: a, row
        do a = 1, ni_samp
            row = compute_active_rows(compute_samp(a) + 1) + 1
            out(a, :) = values(row, :)
        end do
    end function

    subroutine write_mapping_samples()
        call write_real_array_5(trim(output_dir)//"/fieldline_distribution_mapping_p_samples.bin", &
            distribution_mapping_samples(-1, nnz_p1, p1_row, p1_col, p1_data))
        call write_real_array_5(trim(output_dir)//"/fieldline_distribution_mapping_pp_samples.bin", &
            distribution_mapping_samples(-2, nnz_p2, p2_row, p2_col, p2_data))
        call write_real_array_5(trim(output_dir)//"/fieldline_distribution_mapping_m_samples.bin", &
            distribution_mapping_samples(1, nnz_m1, m1_row, m1_col, m1_data))
        call write_real_array_5(trim(output_dir)//"/fieldline_distribution_mapping_mm_samples.bin", &
            distribution_mapping_samples(2, nnz_m2, m2_row, m2_col, m2_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_phi_p_samples.bin", &
            scalar_mapping_samples(phi, -1, nnz_p1, p1_row, p1_col, p1_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_phi_pp_samples.bin", &
            scalar_mapping_samples(phi, -2, nnz_p2, p2_row, p2_col, p2_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_phi_m_samples.bin", &
            scalar_mapping_samples(phi, 1, nnz_m1, m1_row, m1_col, m1_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_phi_mm_samples.bin", &
            scalar_mapping_samples(phi, 2, nnz_m2, m2_row, m2_col, m2_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_apar_p_samples.bin", &
            scalar_mapping_samples(apar, -1, nnz_p1, p1_row, p1_col, p1_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_apar_pp_samples.bin", &
            scalar_mapping_samples(apar, -2, nnz_p2, p2_row, p2_col, p2_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_apar_m_samples.bin", &
            scalar_mapping_samples(apar, 1, nnz_m1, m1_row, m1_col, m1_data))
        call write_real_array_2(trim(output_dir)//"/fieldline_scalar_mapping_apar_mm_samples.bin", &
            scalar_mapping_samples(apar, 2, nnz_m2, m2_row, m2_col, m2_data))
    end subroutine

    function distribution_mapping_samples(shift, nnz, rows, cols, data) result(out)
        integer, intent(in) :: shift, nnz, rows(nnz), cols(nnz)
        real(dp), intent(in) :: data(nnz)
        real(dp) :: out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        integer :: a, e, s0, k0, l0, m0, active_col, point, row
        out = 0.0_dp
        do e = 1, nnz
            row = rows(e) + 1
            a = sample_compute_index(row)
            if (a == 0) cycle
            active_col = cols(e) + 1
            point = active_points(active_col) + 1
            do s0 = 1, ns_samp
                do k0 = 1, nk_samp
                    do l0 = 1, nl_samp
                        do m0 = 1, nm_samp
                            out(s0,k0,a,l0,m0) = out(s0,k0,a,l0,m0) + data(e) * &
                                distribution(species_samp(s0)+1, periodic_phi(phi_samp(k0) - shift) + 1, &
                                             point, vp_samp(l0)+1, mu_samp(m0)+1)
                        end do
                    end do
                end do
            end do
        end do
    end function

    function scalar_mapping_samples(values, shift, nnz, rows, cols, data) result(out)
        real(dp), intent(in) :: values(n_phi, n_points), data(nnz)
        integer, intent(in) :: shift, nnz, rows(nnz), cols(nnz)
        real(dp) :: out(nk_samp, ni_samp)
        integer :: a, e, k0, point, row
        out = 0.0_dp
        do e = 1, nnz
            row = rows(e) + 1
            a = sample_compute_index(row)
            if (a == 0) cycle
            point = active_points(cols(e) + 1) + 1
            do k0 = 1, nk_samp
                out(k0,a) = out(k0,a) + data(e) * values(periodic_phi(phi_samp(k0) - shift) + 1, point)
            end do
        end do
    end function

    subroutine write_derivative_samples()
        call write_real_array_5(trim(output_dir)//"/derivatives_dfdx_samples.bin", rz_samples(1, 0))
        call write_real_array_5(trim(output_dir)//"/derivatives_dfdz_samples.bin", rz_samples(0, 1))
        call write_real_array_5(trim(output_dir)//"/derivatives_dfdvp_samples.bin", vp_samples())
    end subroutine

    function rz_samples(di, dj) result(out)
        integer, intent(in) :: di, dj
        real(dp) :: out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        integer :: a, s0, k0, l0, m0, p, mm, m, pp, q
        do a = 1, ni_samp
            p = compute_points(compute_samp(a) + 1) + 1
            if (di /= 0) then
                mm = neighbor(p, -2 * di, 0)
                m = neighbor(p, -di, 0)
                q = neighbor(p, di, 0)
                pp = neighbor(p, 2 * di, 0)
            else
                mm = neighbor(p, 0, -2 * dj)
                m = neighbor(p, 0, -dj)
                q = neighbor(p, 0, dj)
                pp = neighbor(p, 0, 2 * dj)
            end if
            do s0 = 1, ns_samp; do k0 = 1, nk_samp; do l0 = 1, nl_samp; do m0 = 1, nm_samp
                out(s0,k0,a,l0,m0) = ( &
                    (-1.0_dp/12.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, pp, vp_samp(l0)+1, mu_samp(m0)+1) + &
                    ( 2.0_dp/ 3.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, q,  vp_samp(l0)+1, mu_samp(m0)+1) - &
                    ( 2.0_dp/ 3.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, m,  vp_samp(l0)+1, mu_samp(m0)+1) + &
                    ( 1.0_dp/12.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, mm, vp_samp(l0)+1, mu_samp(m0)+1)) / spacing_r
            end do; end do; end do; end do
        end do
    end function

    function vp_samples() result(out)
        real(dp) :: out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        integer :: a, s0, k0, l0, m0, p, l, lm2, lm1, lp1, lp2
        real(dp) :: prefac
        prefac = 1.0_dp / (vp(2) - vp(1))
        do a = 1, ni_samp
            p = compute_points(compute_samp(a) + 1) + 1
            do s0 = 1, ns_samp; do k0 = 1, nk_samp; do l0 = 1, nl_samp; do m0 = 1, nm_samp
                l = vp_samp(l0) + 1
                lm2 = max(1, l - 2); lm1 = max(1, l - 1); lp1 = min(n_vp, l + 1); lp2 = min(n_vp, l + 2)
                out(s0,k0,a,l0,m0) = prefac * ( &
                    (-1.0_dp/12.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, p, lp2, mu_samp(m0)+1) + &
                    ( 2.0_dp/ 3.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, p, lp1, mu_samp(m0)+1) - &
                    ( 2.0_dp/ 3.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, p, lm1, mu_samp(m0)+1) + &
                    ( 1.0_dp/12.0_dp) * distribution(species_samp(s0)+1, phi_samp(k0)+1, p, lm2, mu_samp(m0)+1))
            end do; end do; end do; end do
        end do
    end function

    subroutine write_arakawa_samples()
        real(dp) :: out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        integer :: a, s0, k0, l0, m0, p, ox, oz
        real(dp) :: zeta(-1:1,-1:1), psi(-1:1,-1:1)
        do a = 1, ni_samp
            p = compute_points(compute_samp(a) + 1) + 1
            do s0 = 1, ns_samp; do k0 = 1, nk_samp; do l0 = 1, nl_samp; do m0 = 1, nm_samp
                do ox = -1, 1; do oz = -1, 1
                    zeta(ox,oz) = phi(phi_samp(k0)+1, neighbor(p, ox, oz))
                    psi(ox,oz) = distribution(species_samp(s0)+1, phi_samp(k0)+1, neighbor(p, ox, oz), &
                                              vp_samp(l0)+1, mu_samp(m0)+1)
                end do; end do
                out(s0,k0,a,l0,m0) = arakawa_stencil(zeta, psi)
            end do; end do; end do; end do
        end do
        call write_real_array_5(trim(output_dir)//"/arakawa_phi_f_probe_samples.bin", out)
    end subroutine

    subroutine write_rhs_samples()
        real(dp) :: rhs(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        real(dp) :: pb_out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        real(dp) :: bs_out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        real(dp) :: vp_out(ns_samp, nk_samp, ni_samp, nl_samp, nm_samp)
        integer :: a, s0, k0, l0, m0
        real(dp) :: pb, bs_adv, vp_adv
        do s0 = 1, ns_samp; do k0 = 1, nk_samp; do a = 1, ni_samp; do l0 = 1, nl_samp; do m0 = 1, nm_samp
            call rhs_terms(s0, k0, a, l0, m0, pb, bs_adv, vp_adv, rhs(s0,k0,a,l0,m0))
            pb_out(s0,k0,a,l0,m0) = pb
            bs_out(s0,k0,a,l0,m0) = bs_adv
            vp_out(s0,k0,a,l0,m0) = vp_adv
        end do; end do; end do; end do; end do
        call write_real_array_5(trim(output_dir)//"/terms_pb_samples.bin", pb_out)
        call write_real_array_5(trim(output_dir)//"/terms_bs_adv_samples.bin", bs_out)
        call write_real_array_5(trim(output_dir)//"/terms_vp_adv_samples.bin", vp_out)
        call write_real_array_5(trim(output_dir)//"/rhs_distribution_samples.bin", rhs)
    end subroutine

    subroutine rhs_terms(s0, k0, a, l0, m0, pb, bs_adv, vp_adv, rhs)
        integer, intent(in) :: s0, k0, a, l0, m0
        real(dp), intent(out) :: pb, bs_adv, vp_adv, rhs
        integer :: s, k, p, l, mmu, row, active_row
        real(dp) :: dfdy, dfdx, dfdz, dfdvp, dphidx, dphidz, dphidy, dAdx, dAdy, dAdz
        real(dp) :: dH2dx, dH2dy, dH2dz, grad_H_x, grad_H_y, grad_H_z
        real(dp) :: bps, bx_adv, hyp_y_val, hyp_vp_val, hyp_xz_val, dif_xz
        real(dp) :: fmm, fm, fp, fpp, center_f
        real(dp) :: zeta(-1:1,-1:1), psi(-1:1,-1:1)
        real(dp) :: prefac_bps, prefac_orth, prefac_par, prefac_flutter_xyz, prefac_flutter_vp
        real(dp) :: prefac_arakawa, prefac_h2, buf_prefac
        integer :: ox, oz, nb

        s = species_samp(s0) + 1
        k = phi_samp(k0)
        row = compute_samp(a) + 1
        active_row = compute_active_rows(row) + 1
        p = compute_points(row) + 1
        l = vp_samp(l0) + 1
        mmu = mu_samp(m0) + 1
        center_f = distribution(s, k + 1, p, l, mmu)

        fmm = mapped_distribution_value(2, row, s, k, l, mmu, nnz_m2, m2_row, m2_col, m2_data)
        fm  = mapped_distribution_value(1, row, s, k, l, mmu, nnz_m1, m1_row, m1_col, m1_data)
        fp  = mapped_distribution_value(-1, row, s, k, l, mmu, nnz_p1, p1_row, p1_col, p1_data)
        fpp = mapped_distribution_value(-2, row, s, k, l, mmu, nnz_p2, p2_row, p2_col, p2_data)
        dfdy = weights_cd(active_row,1) * fmm + weights_cd(active_row,2) * fm + weights_cd(active_row,3) * center_f &
             + weights_cd(active_row,4) * fp + weights_cd(active_row,5) * fpp
        hyp_y_val = -(weights_hyp(active_row,1) * fmm + weights_hyp(active_row,2) * fm + weights_hyp(active_row,3) * center_f &
                    + weights_hyp(active_row,4) * fp + weights_hyp(active_row,5) * fpp)

        dphidy = scalar_y_value(phi, row, active_row, k)
        dAdy = scalar_y_value(apar, row, active_row, k)
        dH2dy = h2_y_value(row, active_row, k)
        dfdx = rz_value_distribution(1, 0, p, s, k, l, mmu)
        dfdz = rz_value_distribution(0, 1, p, s, k, l, mmu)
        dphidx = rz_value_scalar(phi, 1, 0, p, k)
        dphidz = rz_value_scalar(phi, 0, 1, p, k)
        dAdx = rz_value_scalar(apar, 1, 0, p, k)
        dAdz = rz_value_scalar(apar, 0, 1, p, k)
        dH2dx = rz_value_h2(1, 0, p, k)
        dH2dz = rz_value_h2(0, 1, p, k)
        dfdvp = vp_value_distribution(p, s, k, l, mmu)
        hyp_vp_val = hyp_vp_value(p, s, k, l, mmu)
        hyp_xz_val = hyp_xz_value(p, s, k, l, mmu)
        buf_prefac = buffer_prefac(p)
        dif_xz = buf_prefac * (distribution(s,k+1,neighbor(p,-1,0),l,mmu) - 4.0_dp * center_f &
                + distribution(s,k+1,neighbor(p,1,0),l,mmu) + distribution(s,k+1,neighbor(p,0,-1),l,mmu) &
                + distribution(s,k+1,neighbor(p,0,1),l,mmu))

        prefac_bps = sqrt(2.0_dp * mass(s) * temp_scaling(s)) * rho_ref / (charge(s) * l_ref)
        prefac_orth = rho_ref / (l_ref * charge(s))
        prefac_par = 1.0_dp / sqrt(2.0_dp * mass(s) * temp_scaling(s))
        if (with_em_flutter /= 0) then
            prefac_flutter_xyz = sqrt(2.0_dp * temp_scaling(s) / mass(s)) * charge(s)
            prefac_flutter_vp = rho_ref / l_ref / sqrt(2.0_dp * mass(s) * temp_scaling(s))
        else
            prefac_flutter_xyz = 0.0_dp
            prefac_flutter_vp = 0.0_dp
        end if
        prefac_arakawa = 1.0_dp / (12.0_dp * spacing_r**2)
        prefac_h2 = merge((rho_ref / l_ref)**2, 0.0_dp, with_nlin_polarization /= 0)

        do ox = -1, 1; do oz = -1, 1
            nb = neighbor(p, ox, oz)
            zeta(ox,oz) = charge(s) * phi(k+1, nb) - prefac_flutter_xyz * vp(l) * apar(k+1, nb) &
                         + mass(s) * h2_value(nb, k, prefac_h2)
            psi(ox,oz) = distribution(s, k+1, nb, l, mmu)
        end do; end do
        pb = prefac_arakawa * arakawa_stencil(zeta, psi)
        grad_H_x = temp_scaling(s) * mu(mmu) * dabsBdx(p) + charge(s) * dphidx + mass(s) * dH2dx
        grad_H_y = temp_scaling(s) * mu(mmu) * dabsBdy(p) + charge(s) * dphidy + mass(s) * dH2dy
        grad_H_z = temp_scaling(s) * mu(mmu) * dabsBdz(p) + charge(s) * dphidz + mass(s) * dH2dz
        pb = pb - dfdz * (-mu(mmu) * temp_scaling(s) * dabsBdx(p) + gyx(p) * (grad_H_y - prefac_flutter_xyz * vp(l) * dAdy))
        pb = pb - dfdx * ( mu(mmu) * temp_scaling(s) * dabsBdz(p) - gyz(p) * (grad_H_y - prefac_flutter_xyz * vp(l) * dAdy))
        pb = pb - dfdy * (-gyx(p) * (grad_H_z - prefac_flutter_xyz * vp(l) * dAdz) &
                         + gyz(p) * (grad_H_x - prefac_flutter_xyz * vp(l) * dAdx))
        bx_adv = pb * inv_g(p) * prefac_orth
        bs_adv = -2.0_dp * prefac_par * vp(l) * absB(p) * dfdy
        bs_adv = bs_adv + 2.0_dp * vp(l) * prefac_orth * vp(l) * &
            (-dgyzdy_over_g(p) * dfdx + (dgyzdx_over_g(p) - dgyxdz_over_g(p)) * dfdy + dgyxdy_over_g(p) * dfdz)
        bs_adv = bs_adv * temp_scaling(s)
        vp_adv = prefac_par * absB(p) * grad_H_y * dfdvp
        vp_adv = vp_adv - prefac_orth * vp(l) * &
            (-dgyzdy_over_g(p) * grad_H_x + (dgyzdx_over_g(p) - dgyxdz_over_g(p)) * grad_H_y + dgyxdy_over_g(p) * grad_H_z) * dfdvp
        vp_adv = vp_adv - prefac_flutter_vp * inv_g(p) * &
            (grad_H_x * (dAdz - gyz(p) * dAdy) + grad_H_z * (gyx(p) * dAdy - dAdx) &
             + grad_H_y * (gyz(p) * dAdx - gyx(p) * dAdz)) * dfdvp
        bps = absB(p) + prefac_bps * vp(l) * curl_normb_y(p)
        rhs = (bs_adv + bx_adv + vp_adv) / max(bps, 1.0e-300_dp) + hyp_xz_val + hyp_y_val + hyp_vp_val + dif_xz
        if (l < 3 .or. l >= n_vp - 1) rhs = 0.0_dp
    end subroutine

    real(dp) function scalar_y_value(values, row, active_row, k)
        real(dp), intent(in) :: values(n_phi, n_points)
        integer, intent(in) :: row, active_row, k
        scalar_y_value = weights_cd(active_row,1) * mapped_scalar_value(values, 2, row, k, nnz_m2, m2_row, m2_col, m2_data) &
                       + weights_cd(active_row,2) * mapped_scalar_value(values, 1, row, k, nnz_m1, m1_row, m1_col, m1_data) &
                       + weights_cd(active_row,3) * values(k+1, compute_points(row)+1) &
                       + weights_cd(active_row,4) * mapped_scalar_value(values, -1, row, k, nnz_p1, p1_row, p1_col, p1_data) &
                       + weights_cd(active_row,5) * mapped_scalar_value(values, -2, row, k, nnz_p2, p2_row, p2_col, p2_data)
    end function

    real(dp) function h2_y_value(row, active_row, k)
        integer, intent(in) :: row, active_row, k
        real(dp) :: prefac_h2
        prefac_h2 = merge((rho_ref / l_ref)**2, 0.0_dp, with_nlin_polarization /= 0)
        h2_y_value = weights_cd(active_row,1) * mapped_h2_value(2, row, k, prefac_h2, nnz_m2, m2_row, m2_col, m2_data) &
                   + weights_cd(active_row,2) * mapped_h2_value(1, row, k, prefac_h2, nnz_m1, m1_row, m1_col, m1_data) &
                   + weights_cd(active_row,3) * h2_value(compute_points(row)+1, k, prefac_h2) &
                   + weights_cd(active_row,4) * mapped_h2_value(-1, row, k, prefac_h2, nnz_p1, p1_row, p1_col, p1_data) &
                   + weights_cd(active_row,5) * mapped_h2_value(-2, row, k, prefac_h2, nnz_p2, p2_row, p2_col, p2_data)
    end function

    real(dp) function mapped_distribution_value(shift, row, s, k, l, m, nnz, rows, cols, data)
        integer, intent(in) :: shift, row, s, k, l, m, nnz, rows(nnz), cols(nnz)
        real(dp), intent(in) :: data(nnz)
        integer :: e, point
        mapped_distribution_value = 0.0_dp
        do e = 1, nnz
            if (rows(e) + 1 /= row) cycle
            point = active_points(cols(e) + 1) + 1
            mapped_distribution_value = mapped_distribution_value + data(e) * distribution(s, periodic_phi(k - shift)+1, point, l, m)
        end do
    end function

    real(dp) function mapped_scalar_value(values, shift, row, k, nnz, rows, cols, data)
        real(dp), intent(in) :: values(n_phi, n_points), data(nnz)
        integer, intent(in) :: shift, row, k, nnz, rows(nnz), cols(nnz)
        integer :: e, point
        mapped_scalar_value = 0.0_dp
        do e = 1, nnz
            if (rows(e) + 1 /= row) cycle
            point = active_points(cols(e) + 1) + 1
            mapped_scalar_value = mapped_scalar_value + data(e) * values(periodic_phi(k - shift)+1, point)
        end do
    end function

    real(dp) function mapped_h2_value(shift, row, k, prefac_h2, nnz, rows, cols, data)
        integer, intent(in) :: shift, row, k, nnz, rows(nnz), cols(nnz)
        real(dp), intent(in) :: prefac_h2, data(nnz)
        integer :: e, point
        mapped_h2_value = 0.0_dp
        do e = 1, nnz
            if (rows(e) + 1 /= row) cycle
            point = active_points(cols(e) + 1) + 1
            mapped_h2_value = mapped_h2_value + data(e) * h2_value(point, periodic_phi(k - shift), prefac_h2)
        end do
    end function

    real(dp) function h2_value(p, k, prefac_h2)
        integer, intent(in) :: p, k
        real(dp), intent(in) :: prefac_h2
        real(dp) :: dphidx, dphidz
        dphidx = 0.5_dp / spacing_r * (phi(k+1, neighbor(p,1,0)) - phi(k+1, neighbor(p,-1,0)))
        dphidz = 0.5_dp / spacing_r * (phi(k+1, neighbor(p,0,1)) - phi(k+1, neighbor(p,0,-1)))
        h2_value = -prefac_h2 * (dphidx*dphidx + dphidz*dphidz) / (2.0_dp * absB(p)**2)
    end function

    real(dp) function rz_value_scalar(values, di, dj, p, k)
        real(dp), intent(in) :: values(n_phi, n_points)
        integer, intent(in) :: di, dj, p, k
        rz_value_scalar = ((-1.0_dp/12.0_dp) * values(k+1, neighbor(p, 2*di, 2*dj)) &
                         + ( 2.0_dp/ 3.0_dp) * values(k+1, neighbor(p, di, dj)) &
                         - ( 2.0_dp/ 3.0_dp) * values(k+1, neighbor(p, -di, -dj)) &
                         + ( 1.0_dp/12.0_dp) * values(k+1, neighbor(p, -2*di, -2*dj))) / spacing_r
    end function

    real(dp) function rz_value_h2(di, dj, p, k)
        integer, intent(in) :: di, dj, p, k
        real(dp) :: prefac_h2
        prefac_h2 = merge((rho_ref / l_ref)**2, 0.0_dp, with_nlin_polarization /= 0)
        rz_value_h2 = ((-1.0_dp/12.0_dp) * h2_value(neighbor(p, 2*di, 2*dj), k, prefac_h2) &
                     + ( 2.0_dp/ 3.0_dp) * h2_value(neighbor(p, di, dj), k, prefac_h2) &
                     - ( 2.0_dp/ 3.0_dp) * h2_value(neighbor(p, -di, -dj), k, prefac_h2) &
                     + ( 1.0_dp/12.0_dp) * h2_value(neighbor(p, -2*di, -2*dj), k, prefac_h2)) / spacing_r
    end function

    real(dp) function rz_value_distribution(di, dj, p, s, k, l, m)
        integer, intent(in) :: di, dj, p, s, k, l, m
        rz_value_distribution = ((-1.0_dp/12.0_dp) * distribution(s,k+1,neighbor(p, 2*di, 2*dj),l,m) &
                               + ( 2.0_dp/ 3.0_dp) * distribution(s,k+1,neighbor(p, di, dj),l,m) &
                               - ( 2.0_dp/ 3.0_dp) * distribution(s,k+1,neighbor(p, -di, -dj),l,m) &
                               + ( 1.0_dp/12.0_dp) * distribution(s,k+1,neighbor(p, -2*di, -2*dj),l,m)) / spacing_r
    end function

    real(dp) function vp_value_distribution(p, s, k, l, m)
        integer, intent(in) :: p, s, k, l, m
        integer :: lm2, lm1, lp1, lp2
        lm2 = max(1, l - 2); lm1 = max(1, l - 1); lp1 = min(n_vp, l + 1); lp2 = min(n_vp, l + 2)
        vp_value_distribution = ((-1.0_dp/12.0_dp) * distribution(s,k+1,p,lp2,m) &
                               + ( 2.0_dp/ 3.0_dp) * distribution(s,k+1,p,lp1,m) &
                               - ( 2.0_dp/ 3.0_dp) * distribution(s,k+1,p,lm1,m) &
                               + ( 1.0_dp/12.0_dp) * distribution(s,k+1,p,lm2,m)) / (vp(2) - vp(1))
    end function

    real(dp) function hyp_vp_value(p, s, k, l, m)
        integer, intent(in) :: p, s, k, l, m
        integer :: lm2, lm1, lp1, lp2
        if (hyp_vp == 0.0_dp) then
            hyp_vp_value = 0.0_dp
            return
        end if
        lm2 = max(1, l - 2); lm1 = max(1, l - 1); lp1 = min(n_vp, l + 1); lp2 = min(n_vp, l + 2)
        hyp_vp_value = -hyp_vp * (distribution(s,k+1,p,lm2,m) - 4.0_dp*distribution(s,k+1,p,lm1,m) &
                     + 6.0_dp*distribution(s,k+1,p,l,m) - 4.0_dp*distribution(s,k+1,p,lp1,m) + distribution(s,k+1,p,lp2,m))
    end function

    real(dp) function hyp_xz_value(p, s, k, l, m)
        integer, intent(in) :: p, s, k, l, m
        if (hyp_xz == 0.0_dp) then
            hyp_xz_value = 0.0_dp
            return
        end if
        hyp_xz_value = -hyp_xz * ( &
            distribution(s,k+1,neighbor(p,-2,0),l,m) - 8.0_dp*distribution(s,k+1,neighbor(p,-1,0),l,m) &
          + 2.0_dp*distribution(s,k+1,neighbor(p,-1,1),l,m) + 20.0_dp*distribution(s,k+1,p,l,m) &
          + 2.0_dp*distribution(s,k+1,neighbor(p,1,-1),l,m) - 8.0_dp*distribution(s,k+1,neighbor(p,1,0),l,m) &
          + distribution(s,k+1,neighbor(p,2,0),l,m) + distribution(s,k+1,neighbor(p,0,-2),l,m) &
          - 8.0_dp*distribution(s,k+1,neighbor(p,0,-1),l,m) + 2.0_dp*distribution(s,k+1,neighbor(p,-1,-1),l,m) &
          + 2.0_dp*distribution(s,k+1,neighbor(p,1,1),l,m) - 8.0_dp*distribution(s,k+1,neighbor(p,0,1),l,m) &
          + distribution(s,k+1,neighbor(p,0,2),l,m))
    end function

    real(dp) function buffer_prefac(p)
        integer, intent(in) :: p
        if (buf_zone(p) == 3) then
            buffer_prefac = buf_zone_strength_axis
        elseif (buf_zone(p) > 0) then
            buffer_prefac = buf_zone_strength
        else
            buffer_prefac = 0.0_dp
        end if
    end function

    real(dp) function arakawa_stencil(zeta, psi)
        real(dp), intent(in) :: zeta(-1:1,-1:1), psi(-1:1,-1:1)
        real(dp) :: jplusplus, jpluscross, jcrossplus
        jplusplus = (zeta(1,0) - zeta(-1,0)) * (psi(0,1) - psi(0,-1)) &
                  - (zeta(0,1) - zeta(0,-1)) * (psi(1,0) - psi(-1,0))
        jpluscross = zeta( 1, 0) * (psi( 1, 1) - psi( 1,-1)) &
                   - zeta(-1, 0) * (psi(-1, 1) - psi(-1,-1)) &
                   - zeta( 0, 1) * (psi( 1, 1) - psi(-1, 1)) &
                   + zeta( 0,-1) * (psi( 1,-1) - psi(-1,-1))
        jcrossplus = zeta( 1, 1) * (psi( 0,1) - psi( 1, 0)) &
                   - zeta(-1,-1) * (psi(-1,0) - psi( 0,-1)) &
                   - zeta(-1, 1) * (psi( 0,1) - psi(-1, 0)) &
                   + zeta( 1,-1) * (psi( 1,0) - psi( 0,-1))
        arakawa_stencil = jplusplus + jpluscross + jcrossplus
    end function

    integer function periodic_phi(k0)
        integer, intent(in) :: k0
        periodic_phi = modulo(k0, n_phi)
    end function

    integer function neighbor(point, di, dj)
        integer, intent(in) :: point, di, dj
        integer :: idx
        idx = (di + 2) * 5 + (dj + 2) + 1
        neighbor = neighbor_indices(idx, point) + 1
    end function

    integer function sample_compute_index(row1)
        integer, intent(in) :: row1
        integer :: a
        sample_compute_index = 0
        do a = 1, ni_samp
            if (compute_samp(a) + 1 == row1) then
                sample_compute_index = a
                return
            end if
        end do
    end function

    subroutine read_real_vector(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:)
        open(20, file=path, access="stream", form="unformatted", status="old")
        read(20) values
        close(20)
    end subroutine

    subroutine read_int_vector(path, values)
        character(len=*), intent(in) :: path
        integer, intent(out) :: values(:)
        open(20, file=path, access="stream", form="unformatted", status="old")
        read(20) values
        close(20)
    end subroutine

    subroutine read_real_array_2(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:,:)
        open(20, file=path, access="stream", form="unformatted", status="old")
        read(20) values
        close(20)
    end subroutine

    subroutine read_int_array_2(path, values)
        character(len=*), intent(in) :: path
        integer, intent(out) :: values(:,:)
        open(20, file=path, access="stream", form="unformatted", status="old")
        read(20) values
        close(20)
    end subroutine

    subroutine read_real_array_5(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:,:,:,:,:)
        open(20, file=path, access="stream", form="unformatted", status="old")
        read(20) values
        close(20)
    end subroutine

    subroutine write_real_array_2(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:)
        open(30, file=path, access="stream", form="unformatted", status="replace")
        write(30) values
        close(30)
    end subroutine

    subroutine write_real_array_5(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:,:,:)
        open(30, file=path, access="stream", form="unformatted", status="replace")
        write(30) values
        close(30)
    end subroutine

end program
