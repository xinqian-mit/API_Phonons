import numpy as np


AMU = 1.66053906660e-27
EV = 1.602176634e-19
ANGSTROM = 1.0e-10
PLANCK = 6.62607015e-34
KB = 1.380649e-23


def force_constants_to_dynamical_matrix(force_constants, masses):
    """Return the mass-normalized FC2 matrix in (rad/ps)^2.

    force_constants use eV/Angstrom^2, masses use atomic mass units, and the
    FC2 layout is (atom, atom, Cartesian, Cartesian).
    """
    force_constants = np.asarray(force_constants, dtype=float)
    masses = np.asarray(masses, dtype=float)
    if force_constants.shape != (len(masses), len(masses), 3, 3):
        raise ValueError('force_constants and masses have incompatible shapes')
    matrix = force_constants.transpose(0, 2, 1, 3).reshape(
        (3 * len(masses), 3 * len(masses)))
    dof_masses = np.repeat(masses, 3)
    conversion = (EV / ANGSTROM**2 / AMU) / 1.0e24
    return conversion * matrix / np.sqrt(
        dof_masses[:, None] * dof_masses[None, :])


def atom_indices_to_dofs(atom_indices):
    """Convert atom indices to flattened Cartesian degree-of-freedom indices."""
    atom_indices = np.asarray(atom_indices, dtype=int)
    return (3 * atom_indices[:, None] + np.arange(3)[None, :]).reshape(-1)


def dynamical_block(dynamical_matrix, row_atoms, column_atoms):
    """Extract an atom-indexed block from a Cartesian dynamical matrix."""
    row_dofs = atom_indices_to_dofs(row_atoms)
    column_dofs = atom_indices_to_dofs(column_atoms)
    return np.asarray(dynamical_matrix)[np.ix_(row_dofs, column_dofs)]


def surface_green_function(H00, H01, omega, eta=1.0e-5,
                           tolerance=1.0e-12, max_iterations=200):
    """Compute a semi-infinite lead surface Green's function by decimation.

    H00 is a principal-layer on-site block and H01 couples the surface layer
    to the next layer toward the lead interior. omega is in rad/ps.
    """
    H00 = np.asarray(H00, dtype=complex)
    H01 = np.asarray(H01, dtype=complex)
    if H00.shape[0] != H00.shape[1] or H01.shape != H00.shape:
        raise ValueError('H00 and H01 must be square matrices of equal size')

    identity = np.eye(len(H00), dtype=complex)
    z = (omega + 1j * eta)**2
    surface = H00.copy()
    bulk = H00.copy()
    alpha = H01.copy()
    beta = H01.conj().T.copy()

    for iteration in range(max_iterations):
        green = np.linalg.inv(z * identity - bulk)
        alpha_green = np.dot(alpha, green)
        beta_green = np.dot(beta, green)
        surface += np.dot(alpha_green, beta)
        bulk += np.dot(alpha_green, beta) + np.dot(beta_green, alpha)
        alpha = np.dot(alpha_green, alpha)
        beta = np.dot(beta_green, beta)
        if max(np.linalg.norm(alpha), np.linalg.norm(beta)) < tolerance:
            break
    else:
        raise RuntimeError('surface Green function decimation did not converge')

    return np.linalg.inv(z * identity - surface), iteration + 1


def lead_self_energy(H00, H01, coupling, omega, eta=1.0e-5,
                     tolerance=1.0e-12, max_iterations=200):
    """Return lead self-energy and broadening for a device-lead coupling."""
    surface_green, iterations = surface_green_function(
        H00, H01, omega, eta=eta, tolerance=tolerance,
        max_iterations=max_iterations)
    coupling = np.asarray(coupling, dtype=complex)
    self_energy = np.dot(coupling, np.dot(surface_green, coupling.conj().T))
    broadening = 1j * (self_energy - self_energy.conj().T)
    return self_energy, broadening, iterations


def phonon_transmission(omega, device, left_onsite, left_coupling,
                        device_left_coupling, right_onsite, right_coupling,
                        device_right_coupling, eta=1.0e-5,
                        tolerance=1.0e-12, max_iterations=200):
    """Compute coherent phonon transmission using the Caroli formula."""
    device = np.asarray(device, dtype=complex)
    sigma_left, gamma_left, left_iterations = lead_self_energy(
        left_onsite, left_coupling, device_left_coupling, omega, eta,
        tolerance, max_iterations)
    sigma_right, gamma_right, right_iterations = lead_self_energy(
        right_onsite, right_coupling, device_right_coupling, omega, eta,
        tolerance, max_iterations)
    identity = np.eye(len(device), dtype=complex)
    z = (omega + 1j * eta)**2
    green = np.linalg.inv(z * identity - device - sigma_left - sigma_right)
    transmission = np.trace(
        np.dot(gamma_left, np.dot(green, np.dot(
            gamma_right, green.conj().T)))).real
    if transmission < 0.0 and abs(transmission) < 1.0e-10:
        transmission = 0.0
    return transmission, green, left_iterations, right_iterations


def transmission_spectrum(frequencies_thz, device, left_onsite,
                          left_coupling, device_left_coupling, right_onsite,
                          right_coupling, device_right_coupling, **kwargs):
    """Compute AGF transmission on a frequency grid in THz."""
    frequencies_thz = np.asarray(frequencies_thz, dtype=float)
    transmission = np.zeros_like(frequencies_thz)
    iterations = np.zeros((len(frequencies_thz), 2), dtype=int)
    for index, frequency in enumerate(frequencies_thz):
        omega = 2.0 * np.pi * frequency
        result = phonon_transmission(
            omega, device, left_onsite, left_coupling,
            device_left_coupling, right_onsite, right_coupling,
            device_right_coupling, **kwargs)
        transmission[index] = result[0]
        iterations[index] = result[2:]
    return transmission, iterations


def ballistic_channel_count(omega, onsite, coupling, eta=1.0e-5,
                            tolerance=1.0e-12, max_iterations=200):
    """Return the ballistic transmission, i.e. open-channel count, of a lead.

    A single pristine principal layer is connected to identical semi-infinite
    copies on both sides. With small eta its Caroli transmission approaches
    the integer number of propagating lead channels at omega.
    """
    coupling = np.asarray(coupling, dtype=complex)
    transmission, unused, unused_left, unused_right = phonon_transmission(
        omega, onsite, onsite, coupling.conj().T, coupling.conj().T,
        onsite, coupling, coupling, eta=eta, tolerance=tolerance,
        max_iterations=max_iterations)
    return transmission


def transmission_probability(transmission, left_channels, right_channels,
                             channel_tolerance=1.0e-8, clip=True):
    """Normalize total AGF transmission into an average 0-to-1 probability.

    The denominator is min(N_left, N_right), the maximum number of channels
    that can carry energy across the junction. Frequencies without an open
    channel are assigned zero probability.
    """
    transmission, left_channels, right_channels = np.broadcast_arrays(
        np.asarray(transmission, dtype=float),
        np.asarray(left_channels, dtype=float),
        np.asarray(right_channels, dtype=float))
    available_channels = np.minimum(left_channels, right_channels)
    probability = np.zeros_like(transmission)
    open_frequency = available_channels > channel_tolerance
    probability[open_frequency] = (
        transmission[open_frequency] / available_channels[open_frequency])
    if clip:
        probability = np.clip(probability, 0.0, 1.0)
    return probability, available_channels


def principal_layer_dispersion(onsite, coupling, reduced_qpoints):
    """Return lead phonon frequencies along the principal-layer direction.

    reduced_qpoints are in reciprocal lattice units from -0.5 to 0.5. The
    returned frequencies are in THz. Imaginary modes are negative.
    """
    onsite = np.asarray(onsite, dtype=complex)
    coupling = np.asarray(coupling, dtype=complex)
    reduced_qpoints = np.asarray(reduced_qpoints, dtype=float)
    if onsite.shape[0] != onsite.shape[1] or coupling.shape != onsite.shape:
        raise ValueError('onsite and coupling must be square matrices of equal size')
    frequencies = np.zeros((len(reduced_qpoints), len(onsite)))
    for index, qpoint in enumerate(reduced_qpoints):
        phase = np.exp(2j * np.pi * qpoint)
        dynamical_matrix = (onsite + coupling * phase +
                            coupling.conj().T * phase.conjugate())
        eigenvalues = np.linalg.eigvalsh(dynamical_matrix).real
        frequencies[index] = np.sign(eigenvalues) * np.sqrt(
            np.abs(eigenvalues)) / (2.0 * np.pi)
    return frequencies


def differential_thermal_conductance(frequencies_thz, transmission,
                                     temperature, area_a2):
    """Return dG/df in W m^-2 K^-1 THz^-1."""
    frequencies_thz = np.asarray(frequencies_thz, dtype=float)
    transmission = np.asarray(transmission, dtype=float)
    if frequencies_thz.shape != transmission.shape:
        raise ValueError('frequencies and transmission must have equal shapes')
    if temperature <= 0.0 or area_a2 <= 0.0:
        raise ValueError('temperature and area must be positive')
    frequency_hz = frequencies_thz * 1.0e12
    x = PLANCK * frequency_hz / (KB * temperature)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        dn_dT = (x / temperature) * np.exp(x) / np.expm1(x)**2
    dn_dT = np.where(x == 0.0, 0.0, dn_dT)
    area = area_a2 * ANGSTROM**2
    return PLANCK * frequency_hz * transmission * dn_dT * 1.0e12 / area


def thermal_conductance(frequencies_thz, transmission, temperature, area_a2):
    """Integrate harmonic AGF conductance and return W m^-2 K^-1."""
    differential = differential_thermal_conductance(
        frequencies_thz, transmission, temperature, area_a2)
    return np.trapz(differential, frequencies_thz)


def cumulative_thermal_conductance(frequencies_thz, transmission,
                                   temperature, area_a2):
    """Return cumulative conductance in W m^-2 K^-1 on the input grid."""
    frequencies_thz = np.asarray(frequencies_thz, dtype=float)
    differential = differential_thermal_conductance(
        frequencies_thz, transmission, temperature, area_a2)
    cumulative = np.zeros_like(differential)
    if len(cumulative) > 1:
        increments = (0.5 * (differential[1:] + differential[:-1]) *
                      np.diff(frequencies_thz))
        cumulative[1:] = np.cumsum(increments)
    return cumulative
