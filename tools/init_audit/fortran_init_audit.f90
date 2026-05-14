program fortran_init_audit
    use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
    implicit none

    integer, parameter :: dp = selected_real_kind(15, 307)
    real(dp), parameter :: pi = acos(-1.0_dp)
    integer :: n_points, n_r, n_z, n_phi, n_vp, n_mu, n_species
    integer :: use_canonical_maxw
    integer :: n_eq_r, n_eq_z
    integer :: buf_zone_size, buf_zone_size_axis
    integer :: use_deterministic_noise, noise_seed
    real(dp) :: psi_lo, psi_up, absB_max
    real(dp) :: rho_ref, l_ref
    real(dp) :: length_vp, length_mu
    real(dp) :: magnetic_axis_r, axis_btor, poloidal_field_factor
    real(dp) :: noise_level
    real(dp), allocatable :: mass(:), charge(:), temp_scaling(:)
    real(dp), allocatable :: dens_rho_min(:), dens_rho_max(:), dens_amp_min(:), dens_amp_max(:)
    real(dp), allocatable :: temp_rho_min(:), temp_rho_max(:), temp_amp_min(:), temp_amp_max(:)
    real(dp), allocatable :: point_profile_rho(:), point_rho(:), point_district_real(:), point_i_real(:), point_j_real(:)
    real(dp), allocatable :: point_active(:), point_is_perturbed(:), point_r(:), point_z(:), point_lookup_flat(:)
    real(dp), allocatable :: point_absB(:), point_psi_norm(:), point_normb_tor_times_r(:)
    real(dp), allocatable :: point_curl_normb_y(:)
    real(dp), allocatable :: eq_r(:), eq_z(:), eq_psi(:), eq_psi_r(:), eq_psi_z(:)
    real(dp), allocatable :: vp(:), vpw(:), mu(:), muw(:)
    real(dp), allocatable :: vp_generated(:), vpw_generated(:), mu_generated(:), muw_generated(:)
    real(dp), allocatable :: psi_norm_generated(:), absB_generated(:), normb_tor_times_r_generated(:)
    real(dp), allocatable :: curl_normb_y_generated(:)
    real(dp), allocatable :: dabsBdx_generated(:), dabsBdy_generated(:), dabsBdz_generated(:)
    real(dp), allocatable :: normb_R_generated(:), normb_Z_generated(:), inv_g_generated(:)
    real(dp), allocatable :: dgyxdy_over_g_generated(:), dgyzdy_over_g_generated(:)
    real(dp), allocatable :: dgyxdz_over_g_generated(:), dgyzdx_over_g_generated(:)
    real(dp), allocatable :: neighbor_indices_generated(:,:), buf_zone_generated(:)
    real(dp), allocatable :: density_profile(:,:), temperature_profile(:,:)
    real(dp), allocatable :: canonical_rho(:,:,:,:)
    real(dp), allocatable :: f_before(:,:,:,:,:), f_after(:,:,:,:,:), f_after_perturbation(:,:,:,:,:)
    real(dp), allocatable :: charge_density_before(:,:,:), density_after(:,:,:), density_after_perturbation(:,:,:)
    character(len=512) :: input_dir, output_dir, params_path
    integer :: argc
    namelist /sizes/ n_points, n_r, n_z, n_phi, n_vp, n_mu, n_species
    namelist /canonical/ use_canonical_maxw, psi_lo, psi_up, absB_max
    namelist /normalization/ rho_ref, l_ref
    namelist /grid_params/ length_vp, length_mu
    namelist /geometry_params/ n_eq_r, n_eq_z, magnetic_axis_r, axis_btor, poloidal_field_factor
    namelist /static_rhs/ buf_zone_size, buf_zone_size_axis
    namelist /perturbation/ use_deterministic_noise, noise_level, noise_seed

    argc = command_argument_count()
    if (argc /= 2) then
        error stop "usage: fortran_init_audit <input_dir> <output_dir>"
    end if
    call get_command_argument(1, input_dir)
    call get_command_argument(2, output_dir)
    params_path = trim(input_dir) // "/params.nml"

    open(unit=10, file=trim(params_path), status="old", action="read")
    read(10, nml=sizes)
    read(10, nml=canonical)
    read(10, nml=normalization)
    read(10, nml=grid_params)
    read(10, nml=geometry_params)
    read(10, nml=static_rhs)
    read(10, nml=perturbation)
    close(10)

    allocate(mass(n_species), charge(n_species), temp_scaling(n_species))
    allocate(dens_rho_min(n_species), dens_rho_max(n_species), dens_amp_min(n_species), dens_amp_max(n_species))
    allocate(temp_rho_min(n_species), temp_rho_max(n_species), temp_amp_min(n_species), temp_amp_max(n_species))
    allocate(point_profile_rho(n_points), point_rho(n_points), point_district_real(n_points), point_i_real(n_points), point_j_real(n_points))
    allocate(point_active(n_points), point_is_perturbed(n_points), point_r(n_points), point_z(n_points), point_lookup_flat(n_r * n_z))
    allocate(point_absB(n_points), point_psi_norm(n_points), point_normb_tor_times_r(n_points))
    allocate(point_curl_normb_y(n_points))
    allocate(eq_r(n_eq_r), eq_z(n_eq_z), eq_psi(n_eq_r * n_eq_z), eq_psi_r(n_eq_r * n_eq_z), eq_psi_z(n_eq_r * n_eq_z))
    allocate(vp(n_vp), vpw(n_vp), mu(n_mu), muw(n_mu))
    allocate(vp_generated(n_vp), vpw_generated(n_vp), mu_generated(n_mu), muw_generated(n_mu))
    allocate(psi_norm_generated(n_points), absB_generated(n_points), normb_tor_times_r_generated(n_points))
    allocate(curl_normb_y_generated(n_points))
    allocate(dabsBdx_generated(n_points), dabsBdy_generated(n_points), dabsBdz_generated(n_points))
    allocate(normb_R_generated(n_points), normb_Z_generated(n_points), inv_g_generated(n_points))
    allocate(dgyxdy_over_g_generated(n_points), dgyzdy_over_g_generated(n_points))
    allocate(dgyxdz_over_g_generated(n_points), dgyzdx_over_g_generated(n_points))
    allocate(neighbor_indices_generated(25, n_points), buf_zone_generated(n_points))
    allocate(density_profile(n_species, n_points), temperature_profile(n_species, n_points))
    allocate(canonical_rho(n_species, n_points, n_vp, n_mu))
    allocate(f_before(n_species, n_phi, n_points, n_vp, n_mu))
    allocate(f_after(n_species, n_phi, n_points, n_vp, n_mu))
    allocate(f_after_perturbation(n_species, n_phi, n_points, n_vp, n_mu))
    allocate(charge_density_before(2, n_phi, n_points))
    allocate(density_after(n_species, n_phi, n_points))
    allocate(density_after_perturbation(n_species, n_phi, n_points))

    call read_vector(trim(input_dir)//"/mass.bin", mass)
    call read_vector(trim(input_dir)//"/charge.bin", charge)
    call read_vector(trim(input_dir)//"/temp_scaling.bin", temp_scaling)
    call read_vector(trim(input_dir)//"/dens_rho_min.bin", dens_rho_min)
    call read_vector(trim(input_dir)//"/dens_rho_max.bin", dens_rho_max)
    call read_vector(trim(input_dir)//"/dens_amp_min.bin", dens_amp_min)
    call read_vector(trim(input_dir)//"/dens_amp_max.bin", dens_amp_max)
    call read_vector(trim(input_dir)//"/temp_rho_min.bin", temp_rho_min)
    call read_vector(trim(input_dir)//"/temp_rho_max.bin", temp_rho_max)
    call read_vector(trim(input_dir)//"/temp_amp_min.bin", temp_amp_min)
    call read_vector(trim(input_dir)//"/temp_amp_max.bin", temp_amp_max)
    call read_vector(trim(input_dir)//"/point_profile_rho.bin", point_profile_rho)
    call read_vector(trim(input_dir)//"/point_rho.bin", point_rho)
    call read_vector(trim(input_dir)//"/point_district.bin", point_district_real)
    call read_vector(trim(input_dir)//"/point_i.bin", point_i_real)
    call read_vector(trim(input_dir)//"/point_j.bin", point_j_real)
    call read_vector(trim(input_dir)//"/point_active.bin", point_active)
    call read_vector(trim(input_dir)//"/point_lookup_flat.bin", point_lookup_flat)
    call read_vector(trim(input_dir)//"/point_is_perturbed.bin", point_is_perturbed)
    call read_vector(trim(input_dir)//"/point_r.bin", point_r)
    call read_vector(trim(input_dir)//"/point_z.bin", point_z)
    call read_vector(trim(input_dir)//"/point_absB.bin", point_absB)
    call read_vector(trim(input_dir)//"/point_psi_norm.bin", point_psi_norm)
    call read_vector(trim(input_dir)//"/point_normb_tor_times_r.bin", point_normb_tor_times_r)
    call read_vector(trim(input_dir)//"/point_curl_normb_y.bin", point_curl_normb_y)
    call read_vector(trim(input_dir)//"/eq_r.bin", eq_r)
    call read_vector(trim(input_dir)//"/eq_z.bin", eq_z)
    call read_vector(trim(input_dir)//"/eq_psi.bin", eq_psi)
    call read_vector(trim(input_dir)//"/vp.bin", vp)
    call read_vector(trim(input_dir)//"/vp_weights.bin", vpw)
    call read_vector(trim(input_dir)//"/mu.bin", mu)
    call read_vector(trim(input_dir)//"/mu_weights.bin", muw)

    call compute_velocity_grids()
    call compute_geometry()
    call compute_neighbor_indices()
    call compute_buffer_zone()
    call compute_profiles()
    call compute_canonical_rho()
    call compute_distribution_before_qn()
    call compute_quasineutrality()
    call compute_density_after()
    call compute_perturbation()
    call compute_density_after_perturbation()

    call write_vector(trim(output_dir)//"/vp_generated.bin", vp_generated)
    call write_vector(trim(output_dir)//"/vp_weights_generated.bin", vpw_generated)
    call write_vector(trim(output_dir)//"/mu_generated.bin", mu_generated)
    call write_vector(trim(output_dir)//"/mu_weights_generated.bin", muw_generated)
    call write_vector(trim(output_dir)//"/psi_norm_generated.bin", psi_norm_generated)
    call write_vector(trim(output_dir)//"/absB_generated.bin", absB_generated)
    call write_vector(trim(output_dir)//"/normb_tor_times_r_generated.bin", normb_tor_times_r_generated)
    call write_vector(trim(output_dir)//"/curl_normb_y_generated.bin", curl_normb_y_generated)
    call write_vector(trim(output_dir)//"/dabsBdx_generated.bin", dabsBdx_generated)
    call write_vector(trim(output_dir)//"/dabsBdy_generated.bin", dabsBdy_generated)
    call write_vector(trim(output_dir)//"/dabsBdz_generated.bin", dabsBdz_generated)
    call write_vector(trim(output_dir)//"/normb_R_generated.bin", normb_R_generated)
    call write_vector(trim(output_dir)//"/normb_Z_generated.bin", normb_Z_generated)
    call write_vector(trim(output_dir)//"/inv_g_generated.bin", inv_g_generated)
    call write_vector(trim(output_dir)//"/dgyxdy_over_g_generated.bin", dgyxdy_over_g_generated)
    call write_vector(trim(output_dir)//"/dgyzdy_over_g_generated.bin", dgyzdy_over_g_generated)
    call write_vector(trim(output_dir)//"/dgyxdz_over_g_generated.bin", dgyxdz_over_g_generated)
    call write_vector(trim(output_dir)//"/dgyzdx_over_g_generated.bin", dgyzdx_over_g_generated)
    call write_array_2(trim(output_dir)//"/neighbor_indices_generated.bin", neighbor_indices_generated)
    call write_vector(trim(output_dir)//"/buf_zone_generated.bin", buf_zone_generated)
    call write_array_2(trim(output_dir)//"/density_profile.bin", density_profile)
    call write_array_2(trim(output_dir)//"/temperature_profile.bin", temperature_profile)
    call write_array_4(trim(output_dir)//"/canonical_rho.bin", canonical_rho)
    call write_array_5(trim(output_dir)//"/distribution_before_qn.bin", f_before)
    call write_array_3(trim(output_dir)//"/charge_density_before_qn.bin", charge_density_before)
    call write_array_5(trim(output_dir)//"/distribution_after_qn.bin", f_after)
    call write_array_3_species(trim(output_dir)//"/density_after_qn.bin", density_after)
    call write_array_5(trim(output_dir)//"/distribution_after_perturbation.bin", f_after_perturbation)
    call write_array_3_species(trim(output_dir)//"/density_after_perturbation.bin", density_after_perturbation)

contains

    subroutine compute_velocity_grids()
        integer :: l
        real(dp) :: delta
        if (n_vp == 1) then
            vp_generated(1) = -length_vp
        else
            do l = 1, n_vp
                vp_generated(l) = -length_vp + 2.0_dp * length_vp * real(l - 1, dp) / real(n_vp - 1, dp)
            end do
        end if
        delta = vp_generated(2) - vp_generated(1)
        vpw_generated = 1.0_dp
        vpw_generated(1) = 17.0_dp / 48.0_dp
        vpw_generated(2) = 59.0_dp / 48.0_dp
        vpw_generated(3) = 43.0_dp / 48.0_dp
        vpw_generated(4) = 49.0_dp / 48.0_dp
        vpw_generated(n_vp - 3) = 49.0_dp / 48.0_dp
        vpw_generated(n_vp - 2) = 43.0_dp / 48.0_dp
        vpw_generated(n_vp - 1) = 59.0_dp / 48.0_dp
        vpw_generated(n_vp) = 17.0_dp / 48.0_dp
        vpw_generated = vpw_generated * delta
        call gauss_laguerre_grid(n_mu, length_mu, mu_generated, muw_generated)
    end subroutine

    subroutine gauss_laguerre_grid(n, length, points, weights)
        integer, intent(in) :: n
        real(dp), intent(in) :: length
        real(dp), intent(out) :: points(n), weights(n)
        real(dp), allocatable :: a(:,:), v(:,:), evals(:), tmpv(:)
        real(dp) :: rescale, tmp
        integer :: i, j, idx
        if (n == 1) then
            points(1) = 1.0_dp
            weights(1) = 1.0_dp
            return
        end if
        allocate(a(n,n), v(n,n), evals(n), tmpv(n))
        a = 0.0_dp
        v = 0.0_dp
        do i = 1, n
            a(i,i) = 2.0_dp * real(i, dp) - 1.0_dp
            v(i,i) = 1.0_dp
        end do
        do i = 1, n - 1
            a(i,i+1) = real(i, dp)
            a(i+1,i) = real(i, dp)
        end do
        call jacobi_symmetric(a, v, n)
        do i = 1, n
            evals(i) = a(i,i)
        end do
        do i = 1, n - 1
            idx = i
            do j = i + 1, n
                if (evals(j) < evals(idx)) idx = j
            end do
            if (idx /= i) then
                tmp = evals(i); evals(i) = evals(idx); evals(idx) = tmp
                tmpv = v(:,i); v(:,i) = v(:,idx); v(:,idx) = tmpv
            end if
        end do
        points = evals
        weights = v(1,:)**2
        weights = weights * exp(points)
        rescale = length / sum(weights)
        points = points * rescale
        weights = weights * rescale
        deallocate(a, v, evals, tmpv)
    end subroutine

    subroutine jacobi_symmetric(a, v, n)
        integer, intent(in) :: n
        real(dp), intent(inout) :: a(n,n), v(n,n)
        integer :: iter, p, q, i
        real(dp) :: max_off, app, aqq, apq, tau, t, c, s, aip, aiq, vip, viq
        do iter = 1, 20000
            max_off = 0.0_dp
            p = 1; q = 2
            do i = 1, n - 1
                if (maxval(abs(a(i,i+1:n))) > max_off) then
                    q = i + maxloc(abs(a(i,i+1:n)), dim=1)
                    p = i
                    max_off = abs(a(p,q))
                end if
            end do
            if (max_off < 1.0e-14_dp) exit
            app = a(p,p); aqq = a(q,q); apq = a(p,q)
            tau = (aqq - app) / (2.0_dp * apq)
            t = sign(1.0_dp, tau) / (abs(tau) + sqrt(1.0_dp + tau * tau))
            c = 1.0_dp / sqrt(1.0_dp + t * t)
            s = t * c
            do i = 1, n
                if (i /= p .and. i /= q) then
                    aip = a(i,p)
                    aiq = a(i,q)
                    a(i,p) = c * aip - s * aiq
                    a(p,i) = a(i,p)
                    a(i,q) = s * aip + c * aiq
                    a(q,i) = a(i,q)
                end if
                vip = v(i,p)
                viq = v(i,q)
                v(i,p) = c * vip - s * viq
                v(i,q) = s * vip + c * viq
            end do
            a(p,p) = c*c*app - 2.0_dp*s*c*apq + s*s*aqq
            a(q,q) = s*s*app + 2.0_dp*s*c*apq + c*c*aqq
            a(p,q) = 0.0_dp
            a(q,p) = 0.0_dp
        end do
    end subroutine

    subroutine compute_geometry()
        integer :: p
        real(dp) :: psi_norm_fac, br, bz, btor, abs_b
        call compute_psi_derivatives()
        psi_norm_fac = 2.0_dp * pi * magnetic_axis_r * magnetic_axis_r * axis_btor
        do p = 1, n_points
            psi_norm_generated(p) = interp_eq(eq_psi, point_r(p), point_z(p)) / psi_norm_fac
            call cyl_field(point_r(p), point_z(p), br, bz, btor, abs_b)
            absB_generated(p) = abs_b
            normb_tor_times_r_generated(p) = btor / max(abs_b, 1.0e-300_dp) * max(point_r(p), 1.0e-12_dp)
            call metric_fields_at(point_r(p), point_z(p), curl_normb_y_generated(p), dabsBdx_generated(p), &
                                  dabsBdy_generated(p), dabsBdz_generated(p), normb_R_generated(p), &
                                  normb_Z_generated(p), inv_g_generated(p), dgyxdy_over_g_generated(p), &
                                  dgyzdy_over_g_generated(p), dgyxdz_over_g_generated(p), dgyzdx_over_g_generated(p))
        end do
    end subroutine

    subroutine compute_neighbor_indices()
        integer :: p, oi, oj, di, dj, ii, jj, idx, pos
        do p = 1, n_points
            pos = 0
            do oi = 1, 5
                di = oi - 3
                ii = nint(point_i_real(p)) + di
                do oj = 1, 5
                    dj = oj - 3
                    jj = nint(point_j_real(p)) + dj
                    pos = pos + 1
                    if (ii >= 0 .and. ii < n_r .and. jj >= 0 .and. jj < n_z) then
                        idx = int(point_lookup_flat(ii * n_z + jj + 1))
                        if (idx >= 0) then
                            neighbor_indices_generated(pos,p) = real(idx, dp)
                        else
                            neighbor_indices_generated(pos,p) = real(p - 1, dp)
                        end if
                    else
                        neighbor_indices_generated(pos,p) = real(p - 1, dp)
                    end if
                end do
            end do
        end do
    end subroutine

    subroutine compute_buffer_zone()
        integer, parameter :: not_buf_zone = 0, buf_zone_boundary_in = 1, buf_zone_boundary_out = 2
        integer :: p, q, pos, i_iter, n_iter
        logical :: has_non_compute
        real(dp), allocatable :: boundary_iter(:)
        buf_zone_generated = real(not_buf_zone, dp)
        if (buf_zone_size <= 0) return
        allocate(boundary_iter(n_points))
        boundary_iter = 0.0_dp
        n_iter = ceiling(real(buf_zone_size, dp) / 2.0_dp)
        do i_iter = 1, n_iter
            do p = 1, n_points
                if (point_active(p) == 0.0_dp) cycle
                if (i_iter > 1 .and. boundary_iter(p) /= 0.0_dp) cycle
                has_non_compute = .false.
                do pos = 1, 25
                    q = nint(neighbor_indices_generated(pos,p)) + 1
                    if (q >= 1 .and. q <= n_points) then
                        if (i_iter == 1) then
                            if (point_active(q) == 0.0_dp) has_non_compute = .true.
                        else
                            if (boundary_iter(q) == real(i_iter - 1, dp)) has_non_compute = .true.
                        end if
                    end if
                end do
                if (has_non_compute) boundary_iter(p) = real(i_iter, dp)
            end do
        end do
        do p = 1, n_points
            if (boundary_iter(p) == 0.0_dp) cycle
            if ((nint(point_district_real(p)) == 813 .or. nint(point_district_real(p)) == 814) .and. point_rho(p) <= 0.5_dp) then
                buf_zone_generated(p) = real(buf_zone_boundary_in, dp)
            else
                buf_zone_generated(p) = real(buf_zone_boundary_out, dp)
            end if
        end do
        deallocate(boundary_iter)
    end subroutine

    subroutine compute_psi_derivatives()
        integer :: i, j, idx
        real(dp) :: dr, dz
        dr = eq_r(2) - eq_r(1)
        dz = eq_z(2) - eq_z(1)
        do j = 1, n_eq_z
            do i = 1, n_eq_r
                idx = flat_index(i, j)
                if (i == 1) then
                    eq_psi_r(idx) = (-3.0_dp * eq_psi(flat_index(1,j)) + 4.0_dp * eq_psi(flat_index(2,j)) - eq_psi(flat_index(3,j))) / (2.0_dp * dr)
                else if (i == n_eq_r) then
                    eq_psi_r(idx) = (3.0_dp * eq_psi(flat_index(n_eq_r,j)) - 4.0_dp * eq_psi(flat_index(n_eq_r-1,j)) + eq_psi(flat_index(n_eq_r-2,j))) / (2.0_dp * dr)
                else
                    eq_psi_r(idx) = (eq_psi(flat_index(i+1,j)) - eq_psi(flat_index(i-1,j))) / (2.0_dp * dr)
                end if
                if (j == 1) then
                    eq_psi_z(idx) = (-3.0_dp * eq_psi(flat_index(i,1)) + 4.0_dp * eq_psi(flat_index(i,2)) - eq_psi(flat_index(i,3))) / (2.0_dp * dz)
                else if (j == n_eq_z) then
                    eq_psi_z(idx) = (3.0_dp * eq_psi(flat_index(i,n_eq_z)) - 4.0_dp * eq_psi(flat_index(i,n_eq_z-1)) + eq_psi(flat_index(i,n_eq_z-2))) / (2.0_dp * dz)
                else
                    eq_psi_z(idx) = (eq_psi(flat_index(i,j+1)) - eq_psi(flat_index(i,j-1))) / (2.0_dp * dz)
                end if
            end do
        end do
    end subroutine

    pure integer function flat_index(i, j)
        integer, intent(in) :: i, j
        flat_index = (j - 1) * n_eq_r + i
    end function

    real(dp) function interp_eq(values, r, z)
        real(dp), intent(in) :: values(:), r, z
        integer :: i, j
        real(dp) :: tr, tz, dr, dz, nan
        nan = ieee_value(1.0_dp, ieee_quiet_nan)
        if (r < eq_r(1) .or. r > eq_r(n_eq_r) .or. z < eq_z(1) .or. z > eq_z(n_eq_z)) then
            interp_eq = nan
            return
        end if
        dr = eq_r(2) - eq_r(1)
        dz = eq_z(2) - eq_z(1)
        i = int(floor((r - eq_r(1)) / dr)) + 1
        j = int(floor((z - eq_z(1)) / dz)) + 1
        if (i >= n_eq_r) i = n_eq_r - 1
        if (j >= n_eq_z) j = n_eq_z - 1
        if (i < 1) i = 1
        if (j < 1) j = 1
        tr = (r - eq_r(i)) / dr
        tz = (z - eq_z(j)) / dz
        interp_eq = (1.0_dp - tr) * (1.0_dp - tz) * values(flat_index(i,j)) &
                  + tr * (1.0_dp - tz) * values(flat_index(i+1,j)) &
                  + (1.0_dp - tr) * tz * values(flat_index(i,j+1)) &
                  + tr * tz * values(flat_index(i+1,j+1))
    end function

    subroutine cyl_field(r, z, br, bz, btor, abs_b)
        real(dp), intent(in) :: r, z
        real(dp), intent(out) :: br, bz, btor, abs_b
        real(dp) :: safe_r, psi_r, psi_z
        safe_r = max(r, 1.0e-12_dp)
        psi_r = interp_eq(eq_psi_r, r, z)
        psi_z = interp_eq(eq_psi_z, r, z)
        br = -poloidal_field_factor * psi_z / (2.0_dp * pi * safe_r)
        bz = poloidal_field_factor * psi_r / (2.0_dp * pi * safe_r)
        btor = axis_btor * magnetic_axis_r / safe_r
        abs_b = sqrt(br * br + bz * bz + btor * btor)
    end subroutine

    subroutine norm_cart(xc, yc, zc, bx, by, bz_cart)
        real(dp), intent(in) :: xc, yc, zc
        real(dp), intent(out) :: bx, by, bz_cart
        real(dp) :: r, br, bz, btor, abs_b
        r = max(sqrt(xc * xc + yc * yc), 1.0e-12_dp)
        call cyl_field(r, zc, br, bz, btor, abs_b)
        bx = (xc * br - yc * btor) / (r * abs_b)
        by = (yc * br + xc * btor) / (r * abs_b)
        bz_cart = bz / abs_b
    end subroutine

    subroutine trace_rk4(r0, z0, dphi, r1, z1, ds)
        real(dp), intent(in) :: r0, z0, dphi
        real(dp), intent(out) :: r1, z1, ds
        real(dp) :: k1r, k1z, k1s, k2r, k2z, k2s, k3r, k3z, k3s, k4r, k4z, k4s
        call fieldline_rhs(r0, z0, k1r, k1z, k1s)
        call fieldline_rhs(r0 + 0.5_dp * dphi * k1r, z0 + 0.5_dp * dphi * k1z, k2r, k2z, k2s)
        call fieldline_rhs(r0 + 0.5_dp * dphi * k2r, z0 + 0.5_dp * dphi * k2z, k3r, k3z, k3s)
        call fieldline_rhs(r0 + dphi * k3r, z0 + dphi * k3z, k4r, k4z, k4s)
        r1 = r0 + dphi * (k1r + 2.0_dp * k2r + 2.0_dp * k3r + k4r) / 6.0_dp
        z1 = z0 + dphi * (k1z + 2.0_dp * k2z + 2.0_dp * k3z + k4z) / 6.0_dp
        ds = abs(dphi * (k1s + 2.0_dp * k2s + 2.0_dp * k3s + k4s) / 6.0_dp)
    end subroutine

    subroutine fieldline_rhs(r, z, dr_dphi, dz_dphi, ds_dphi)
        real(dp), intent(in) :: r, z
        real(dp), intent(out) :: dr_dphi, dz_dphi, ds_dphi
        real(dp) :: br, bz, btor, abs_b, safe_btor
        call cyl_field(r, z, br, bz, btor, abs_b)
        safe_btor = btor
        if (abs(safe_btor) <= 1.0e-300_dp) safe_btor = sign(1.0e-300_dp, btor)
        dr_dphi = r * br / safe_btor
        dz_dphi = r * bz / safe_btor
        ds_dphi = r * abs_b / abs(safe_btor)
    end subroutine

    subroutine metric_fields_at(r, z, curl, dabsBdx, dabsBdy, dabsBdz, normb_R, normb_Z, inv_g, &
                                dgyxdy_over_g, dgyzdy_over_g, dgyxdz_over_g, dgyzdx_over_g)
        real(dp), intent(in) :: r, z
        real(dp), intent(out) :: curl, dabsBdx, dabsBdy, dabsBdz, normb_R, normb_Z, inv_g
        real(dp), intent(out) :: dgyxdy_over_g, dgyzdy_over_g, dgyxdz_over_g, dgyzdx_over_g
        real(dp), parameter :: h = 1.0e-5_dp
        real(dp), parameter :: delta_phi = 2.0_dp * pi * 1.0e-6_dp
        real(dp) :: bx, by, bz_cart, g, nrb, nzb, br_tmp, bz_tmp, btor_tmp, abs_b_p, abs_b_m
        real(dp) :: bxp, byp, bzp, bxm, bym, bzm
        real(dp) :: dgyzdx, dgyxdz, dgyzdy, dgyxdy
        real(dp) :: rp, zp, dsp, rm, zm, dsm, xcp, ycp, xcm, ycm, denom
        call norm_cart(r, 0.0_dp, z, bx, by, bz_cart)
        nrb = bx
        nzb = bz_cart
        g = abs(by)
        inv_g = 1.0_dp / max(g, 1.0e-300_dp)
        normb_R = nrb
        normb_Z = nzb
        call cyl_field(r + h, z, br_tmp, bz_tmp, btor_tmp, abs_b_p)
        call cyl_field(r - h, z, br_tmp, bz_tmp, btor_tmp, abs_b_m)
        dabsBdx = (abs_b_p - abs_b_m) / (2.0_dp * h)
        call cyl_field(r, z + h, br_tmp, bz_tmp, btor_tmp, abs_b_p)
        call cyl_field(r, z - h, br_tmp, bz_tmp, btor_tmp, abs_b_m)
        dabsBdz = (abs_b_p - abs_b_m) / (2.0_dp * h)
        call norm_cart(r + h, 0.0_dp, z, bxp, byp, bzp)
        call norm_cart(r - h, 0.0_dp, z, bxm, bym, bzm)
        dgyzdx = (bzp - bzm) / (2.0_dp * h)
        call norm_cart(r, 0.0_dp, z + h, bxp, byp, bzp)
        call norm_cart(r, 0.0_dp, z - h, bxm, bym, bzm)
        dgyxdz = (bxp - bxm) / (2.0_dp * h)
        call trace_rk4(r, z, delta_phi, rp, zp, dsp)
        call trace_rk4(r, z, -delta_phi, rm, zm, dsm)
        xcp = rp * cos(delta_phi)
        ycp = rp * sin(delta_phi)
        xcm = rm * cos(-delta_phi)
        ycm = rm * sin(-delta_phi)
        denom = max(dsp + dsm, 1.0e-300_dp)
        call cyl_field(rp, zp, br_tmp, bz_tmp, btor_tmp, abs_b_p)
        call cyl_field(rm, zm, br_tmp, bz_tmp, btor_tmp, abs_b_m)
        dabsBdy = (abs_b_p - abs_b_m) / denom
        call norm_cart(xcp, ycp, zp, bxp, byp, bzp)
        call norm_cart(xcm, ycm, zm, bxm, bym, bzm)
        dgyzdy = (bzp - bzm) / denom
        dgyxdy = (bxp - bxm) / denom
        dgyxdy_over_g = dgyxdy * inv_g
        dgyzdy_over_g = dgyzdy * inv_g
        dgyxdz_over_g = dgyxdz * inv_g
        dgyzdx_over_g = dgyzdx * inv_g
        curl = (dgyzdy * nrb - dgyxdy * nzb + dgyxdz - dgyzdx) * inv_g
    end subroutine

    pure real(dp) function sine_value(rho, rho_min, rho_max, amp_min, amp_max)
        real(dp), intent(in) :: rho, rho_min, rho_max, amp_min, amp_max
        real(dp) :: c1, c2, c3, c4
        if (rho >= rho_max) then
            sine_value = amp_min
        else if (rho <= rho_min) then
            sine_value = amp_max
        else
            c4 = (amp_max + amp_min) / 2.0_dp
            c1 = amp_max - c4
            c2 = pi / (rho_max - rho_min)
            c3 = pi / 2.0_dp - c2 * rho_min
            sine_value = c1 * sin(c2 * rho + c3) + c4
        end if
    end function

    subroutine compute_profiles()
        integer :: s, p
        do s = 1, n_species
            do p = 1, n_points
                density_profile(s,p) = sine_value(point_profile_rho(p), dens_rho_min(s), dens_rho_max(s), &
                                                  dens_amp_min(s), dens_amp_max(s))
                temperature_profile(s,p) = sine_value(point_profile_rho(p), temp_rho_min(s), temp_rho_max(s), &
                                                      temp_amp_min(s), temp_amp_max(s))
            end do
        end do
    end subroutine

    subroutine compute_canonical_rho()
        integer :: s, p, l, m
        real(dp) :: prefac, energy_diff, vp_bar, psi_c, rho2
        do s = 1, n_species
            prefac = rho_ref / l_ref / charge(s) * sqrt(2.0_dp * mass(s) * temp_scaling(s))
            do p = 1, n_points
                do l = 1, n_vp
                    do m = 1, n_mu
                        if (use_canonical_maxw == 0) then
                            canonical_rho(s,p,l,m) = point_profile_rho(p)
                        else
                            energy_diff = vp(l)**2 + mu(m) * (point_absB(p) - absB_max)
                            if (energy_diff > 0.0_dp) then
                                vp_bar = sign(1.0_dp, vp(l)) * sqrt(energy_diff)
                            else
                                vp_bar = 0.0_dp
                            end if
                            psi_c = point_psi_norm(p) + prefac * (point_normb_tor_times_r(p) * vp(l) - vp_bar)
                            rho2 = (psi_c - psi_lo) / (psi_up - psi_lo)
                            canonical_rho(s,p,l,m) = sqrt(max(rho2, 0.0_dp))
                            if (point_profile_rho(p) == 1.0_dp) canonical_rho(s,p,l,m) = 1.0_dp
                        end if
                    end do
                end do
            end do
        end do
    end subroutine

    subroutine compute_distribution_before_qn()
        integer :: s, k, p, l, m
        real(dp) :: rho, dens, temp, norm
        do s = 1, n_species
            do k = 1, n_phi
                do p = 1, n_points
                    do l = 1, n_vp
                        do m = 1, n_mu
                            rho = canonical_rho(s,p,l,m)
                            dens = sine_value(rho, dens_rho_min(s), dens_rho_max(s), dens_amp_min(s), dens_amp_max(s))
                            temp = sine_value(rho, temp_rho_min(s), temp_rho_max(s), temp_amp_min(s), temp_amp_max(s)) &
                                 / temp_scaling(s)
                            norm = dens * (pi * temp)**(-1.5_dp)
                            f_before(s,k,p,l,m) = norm * exp(-(mu(m) * point_absB(p) + vp(l)**2) / temp)
                        end do
                    end do
                end do
            end do
        end do
    end subroutine

    subroutine compute_quasineutrality()
        integer :: s, k, p, l, m
        real(dp) :: area, ratio
        charge_density_before = 0.0_dp
        f_after = f_before
        do s = 1, n_species
            do k = 1, n_phi
                do p = 1, n_points
                    do l = 1, n_vp
                        do m = 1, n_mu
                            area = velocity_area(s, p, l, m)
                            if (charge(s) == -1.0_dp) then
                                charge_density_before(2,k,p) = charge_density_before(2,k,p) + f_before(s,k,p,l,m) * abs(charge(s)) * area
                            else
                                charge_density_before(1,k,p) = charge_density_before(1,k,p) + f_before(s,k,p,l,m) * abs(charge(s)) * area
                            end if
                        end do
                    end do
                end do
            end do
        end do
        do s = 1, n_species
            if (charge(s) /= -1.0_dp) cycle
            do k = 1, n_phi
                do p = 1, n_points
                    if (charge_density_before(2,k,p) > epsilon(1.0_dp)) then
                        ratio = charge_density_before(1,k,p) / charge_density_before(2,k,p)
                        do l = 1, n_vp
                            do m = 1, n_mu
                                f_after(s,k,p,l,m) = f_after(s,k,p,l,m) * ratio
                            end do
                        end do
                    end if
                end do
            end do
        end do
    end subroutine

    subroutine compute_density_after()
        integer :: s, k, p, l, m
        real(dp) :: area
        density_after = 0.0_dp
        do s = 1, n_species
            do k = 1, n_phi
                do p = 1, n_points
                    do l = 1, n_vp
                        do m = 1, n_mu
                            area = velocity_area(s, p, l, m)
                            density_after(s,k,p) = density_after(s,k,p) + f_after(s,k,p,l,m) * area
                        end do
                    end do
                end do
            end do
        end do
    end subroutine

    subroutine compute_perturbation()
        integer :: s, k, p, l, m
        f_after_perturbation = f_after
        if (use_deterministic_noise == 0 .or. noise_level == 0.0_dp) return
        do s = 1, n_species
            do k = 1, n_phi
                do p = 1, n_points
                    if (point_is_perturbed(p) == 0.0_dp) cycle
                    do l = 1, n_vp
                        do m = 1, n_mu
                            f_after_perturbation(s,k,p,l,m) = f_after_perturbation(s,k,p,l,m) &
                                * (1.0_dp + noise_level * deterministic_noise(s, k, p, l, m))
                        end do
                    end do
                end do
            end do
        end do
    end subroutine

    subroutine compute_density_after_perturbation()
        integer :: s, k, p, l, m
        real(dp) :: area
        density_after_perturbation = 0.0_dp
        do s = 1, n_species
            do k = 1, n_phi
                do p = 1, n_points
                    do l = 1, n_vp
                        do m = 1, n_mu
                            area = velocity_area(s, p, l, m)
                            density_after_perturbation(s,k,p) = density_after_perturbation(s,k,p) &
                                + f_after_perturbation(s,k,p,l,m) * area
                        end do
                    end do
                end do
            end do
        end do
    end subroutine

    pure real(dp) function deterministic_noise(s, k, p, l, m)
        integer, intent(in) :: s, k, p, l, m
        integer(kind=8) :: key, random_int
        key = int(noise_seed, kind=8) &
            + int(s, kind=8) * 1000003_8 &
            + int(k, kind=8) * 10007_8 &
            + int(p, kind=8) * 101_8 &
            + int(l, kind=8) * 17_8 &
            + int(m, kind=8)
        random_int = modulo(key * 1103515245_8 + 12345_8, 2147483648_8)
        deterministic_noise = real(random_int, dp) / 2147483648.0_dp
    end function

    pure real(dp) function velocity_area(s, p, l, m)
        integer, intent(in) :: s, p, l, m
        real(dp) :: prefac_bps, bps
        prefac_bps = sqrt(2.0_dp * mass(s) * temp_scaling(s)) * rho_ref / (charge(s) * l_ref)
        bps = point_absB(p) + prefac_bps * vp(l) * point_curl_normb_y(p)
        velocity_area = vpw(l) * muw(m) * bps * pi
    end function

    subroutine read_vector(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:)
        open(unit=20, file=path, access="stream", form="unformatted", status="old", action="read")
        read(20) values
        close(20)
    end subroutine

    subroutine write_scalar(unit, value)
        integer, intent(in) :: unit
        real(dp), intent(in) :: value
        write(unit) value
    end subroutine

    subroutine write_vector(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:)
        integer :: i
        open(unit=29, file=path, access="stream", form="unformatted", status="replace", action="write")
        do i = 1, size(values)
            call write_scalar(29, values(i))
        end do
        close(29)
    end subroutine

    subroutine write_array_2(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:)
        integer :: s, p
        open(unit=30, file=path, access="stream", form="unformatted", status="replace", action="write")
        do s = 1, size(values,1)
            do p = 1, size(values,2)
                call write_scalar(30, values(s,p))
            end do
        end do
        close(30)
    end subroutine

    subroutine write_array_3(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:)
        integer :: a, k, p
        open(unit=31, file=path, access="stream", form="unformatted", status="replace", action="write")
        do a = 1, size(values,1)
            do k = 1, size(values,2)
                do p = 1, size(values,3)
                    call write_scalar(31, values(a,k,p))
                end do
            end do
        end do
        close(31)
    end subroutine

    subroutine write_array_3_species(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:)
        call write_array_3(path, values)
    end subroutine

    subroutine write_array_4(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:,:)
        integer :: s, p, l, m
        open(unit=32, file=path, access="stream", form="unformatted", status="replace", action="write")
        do s = 1, size(values,1)
            do p = 1, size(values,2)
                do l = 1, size(values,3)
                    do m = 1, size(values,4)
                        call write_scalar(32, values(s,p,l,m))
                    end do
                end do
            end do
        end do
        close(32)
    end subroutine

    subroutine write_array_5(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:,:,:)
        integer :: s, k, p, l, m
        open(unit=33, file=path, access="stream", form="unformatted", status="replace", action="write")
        do s = 1, size(values,1)
            do k = 1, size(values,2)
                do p = 1, size(values,3)
                    do l = 1, size(values,4)
                        do m = 1, size(values,5)
                            call write_scalar(33, values(s,k,p,l,m))
                        end do
                    end do
                end do
            end do
        end do
        close(33)
    end subroutine

end program
