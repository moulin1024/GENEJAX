program fortran_moment_audit
    implicit none

    integer, parameter :: dp = selected_real_kind(15, 307)
    real(dp), parameter :: pi = 4.0_dp * atan(1.0_dp)

    integer :: n_species, n_phi, n_points, n_compute, n_vp, n_mu
    integer :: ns_samp, nk_samp, ni_samp
    real(dp) :: rho_ref, l_ref
    character(len=512) :: input_dir, output_dir, params_path
    integer :: argc

    integer, allocatable :: species_samp(:), phi_samp(:), compute_samp(:), compute_points(:)
    real(dp), allocatable :: distribution(:,:,:,:,:)
    real(dp), allocatable :: vp(:), vp_weights(:), mu_weights(:)
    real(dp), allocatable :: mass(:), charge(:), temp_scaling(:)
    real(dp), allocatable :: absB(:), curl_normb_y(:)

    namelist /sizes/ n_species, n_phi, n_points, n_compute, n_vp, n_mu, ns_samp, nk_samp, ni_samp
    namelist /params/ rho_ref, l_ref

    argc = command_argument_count()
    if (argc /= 2) error stop "usage: fortran_moment_audit <input_dir> <output_dir>"
    call get_command_argument(1, input_dir)
    call get_command_argument(2, output_dir)
    params_path = trim(input_dir) // "/params.nml"

    open(unit=10, file=trim(params_path), status="old", action="read")
    read(10, nml=sizes)
    read(10, nml=params)
    close(10)

    allocate(species_samp(ns_samp), phi_samp(nk_samp), compute_samp(ni_samp), compute_points(n_compute))
    allocate(distribution(n_species, n_phi, n_points, n_vp, n_mu))
    allocate(vp(n_vp), vp_weights(n_vp), mu_weights(n_mu))
    allocate(mass(n_species), charge(n_species), temp_scaling(n_species))
    allocate(absB(n_points), curl_normb_y(n_points))

    call read_int_vector(trim(input_dir)//"/species_samp.bin", species_samp)
    call read_int_vector(trim(input_dir)//"/phi_samp.bin", phi_samp)
    call read_int_vector(trim(input_dir)//"/compute_samp.bin", compute_samp)
    call read_int_vector(trim(input_dir)//"/compute_points.bin", compute_points)
    call read_real_array_5(trim(input_dir)//"/distribution.bin", distribution)
    call read_real_vector(trim(input_dir)//"/vp.bin", vp)
    call read_real_vector(trim(input_dir)//"/vp_weights.bin", vp_weights)
    call read_real_vector(trim(input_dir)//"/mu_weights.bin", mu_weights)
    call read_real_vector(trim(input_dir)//"/mass.bin", mass)
    call read_real_vector(trim(input_dir)//"/charge.bin", charge)
    call read_real_vector(trim(input_dir)//"/temp_scaling.bin", temp_scaling)
    call read_real_vector(trim(input_dir)//"/absB.bin", absB)
    call read_real_vector(trim(input_dir)//"/curl_normb_y.bin", curl_normb_y)

    call write_outputs()

contains

    subroutine write_outputs()
        real(dp) :: density(ns_samp, nk_samp, ni_samp)
        real(dp) :: charge_density(nk_samp, ni_samp)
        integer :: s0, k0, a, s, k, row, p

        do s0 = 1, ns_samp
        do k0 = 1, nk_samp
        do a = 1, ni_samp
            s = species_samp(s0) + 1
            k = phi_samp(k0) + 1
            row = compute_samp(a) + 1
            p = compute_points(row) + 1
            density(s0,k0,a) = density_at(s, k, p)
        end do
        end do
        end do

        do k0 = 1, nk_samp
        do a = 1, ni_samp
            charge_density(k0,a) = 0.0_dp
            k = phi_samp(k0) + 1
            row = compute_samp(a) + 1
            p = compute_points(row) + 1
            do s = 1, n_species
                charge_density(k0,a) = charge_density(k0,a) + charge(s) * density_at(s, k, p)
            end do
        end do
        end do

        call write_real_array_3(trim(output_dir)//"/density_samples.bin", density)
        call write_real_array_2(trim(output_dir)//"/charge_density_samples.bin", charge_density)
    end subroutine

    real(dp) function density_at(s, k, p)
        integer, intent(in) :: s, k, p
        integer :: l, m
        real(dp) :: prefac_bps, bps
        prefac_bps = sqrt(2.0_dp * mass(s) * temp_scaling(s)) * rho_ref / (charge(s) * l_ref)
        density_at = 0.0_dp
        do m = 1, n_mu
        do l = 1, n_vp
            bps = pi * vp_weights(l) * mu_weights(m) * (absB(p) + prefac_bps * vp(l) * curl_normb_y(p))
            density_at = density_at + bps * distribution(s, k, p, l, m)
        end do
        end do
    end function

    subroutine read_int_vector(path, values)
        character(len=*), intent(in) :: path
        integer, intent(out) :: values(:)
        open(unit=20, file=path, access="stream", form="unformatted", status="old", action="read")
        read(20) values
        close(20)
    end subroutine

    subroutine read_real_vector(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:)
        open(unit=21, file=path, access="stream", form="unformatted", status="old", action="read")
        read(21) values
        close(21)
    end subroutine

    subroutine read_real_array_5(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(out) :: values(:,:,:,:,:)
        open(unit=22, file=path, access="stream", form="unformatted", status="old", action="read")
        read(22) values
        close(22)
    end subroutine

    subroutine write_real_array_2(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:)
        open(unit=30, file=path, access="stream", form="unformatted", status="replace", action="write")
        write(30) values
        close(30)
    end subroutine

    subroutine write_real_array_3(path, values)
        character(len=*), intent(in) :: path
        real(dp), intent(in) :: values(:,:,:)
        open(unit=31, file=path, access="stream", form="unformatted", status="replace", action="write")
        write(31) values
        close(31)
    end subroutine

end program
