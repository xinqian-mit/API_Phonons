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


def force_constants_to_dynamical_block(force_constants, masses, row_atoms,
                                        column_atoms, block_size=64):
    """Mass-normalize one atom-indexed FC2 block without copying all FC2.

    This function accepts an ndarray or ``numpy.memmap`` with the usual
    (atom, atom, Cartesian, Cartesian) layout.  Rows are processed in chunks,
    so extracting a device or lead block does not construct the complete
    dynamical matrix in memory.
    """
    masses = np.asarray(masses, dtype=float)
    row_atoms = np.asarray(row_atoms, dtype=int)
    column_atoms = np.asarray(column_atoms, dtype=int)
    if force_constants.shape != (len(masses), len(masses), 3, 3):
        raise ValueError('force_constants and masses have incompatible shapes')
    if block_size < 1:
        raise ValueError('block_size must be positive')
    if (np.any(row_atoms < 0) or np.any(row_atoms >= len(masses)) or
            np.any(column_atoms < 0) or np.any(column_atoms >= len(masses))):
        raise IndexError('atom index outside force-constant array')

    conversion = (EV / ANGSTROM**2 / AMU) / 1.0e24
    result = np.empty((3 * len(row_atoms), 3 * len(column_atoms)), dtype=float)
    column_masses = np.repeat(masses[column_atoms], 3)
    for start in range(0, len(row_atoms), block_size):
        stop = min(start + block_size, len(row_atoms))
        selected_rows = row_atoms[start:stop]
        # Sequential row reads are friendly to disk-backed memmaps.  Taking
        # columns afterwards bounds the temporary to block_size x n_columns.
        values = np.asarray(force_constants[selected_rows])[:, column_atoms]
        matrix = values.transpose(0, 2, 1, 3).reshape(
            (3 * len(selected_rows), 3 * len(column_atoms)))
        row_masses = np.repeat(masses[selected_rows], 3)
        result[3 * start:3 * stop] = conversion * matrix / np.sqrt(
            row_masses[:, None] * column_masses[None, :])
    return result


def atom_indices_to_dofs(atom_indices):
    """Convert atom indices to flattened Cartesian degree-of-freedom indices."""
    atom_indices = np.asarray(atom_indices, dtype=int)
    return (3 * atom_indices[:, None] + np.arange(3)[None, :]).reshape(-1)


def dynamical_block(dynamical_matrix, row_atoms, column_atoms):
    """Extract an atom-indexed block from a Cartesian dynamical matrix."""
    row_dofs = atom_indices_to_dofs(row_atoms)
    column_dofs = atom_indices_to_dofs(column_atoms)
    return np.asarray(dynamical_matrix)[np.ix_(row_dofs, column_dofs)]


def blocked_dot(left, right, block_size=None):
    """Multiply two dense matrices in row blocks to limit temporaries."""
    left = np.asarray(left)
    right = np.asarray(right)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError('incompatible two-dimensional matrix shapes')
    if block_size is None or block_size >= left.shape[0]:
        return np.dot(left, right)
    if block_size < 1:
        raise ValueError('block_size must be positive')
    dtype = np.result_type(left.dtype, right.dtype)
    result = np.empty((left.shape[0], right.shape[1]), dtype=dtype)
    for start in range(0, left.shape[0], block_size):
        stop = min(start + block_size, left.shape[0])
        result[start:stop] = np.dot(left[start:stop], right)
    return result


def blocked_trace_product(left, right, block_size=None):
    """Return trace(left @ right) without forming the full product."""
    left = np.asarray(left)
    right = np.asarray(right)
    if (left.ndim != 2 or right.ndim != 2 or
            left.shape[1] != right.shape[0] or
            left.shape[0] != right.shape[1]):
        raise ValueError('matrix product must be square')
    if block_size is None:
        block_size = left.shape[0]
    if block_size < 1:
        raise ValueError('block_size must be positive')
    value = np.zeros((), dtype=np.result_type(left.dtype, right.dtype))
    for start in range(0, left.shape[0], block_size):
        stop = min(start + block_size, left.shape[0])
        diagonal_block = np.dot(left[start:stop], right[:, start:stop])
        value += np.trace(diagonal_block)
    return value


def surface_green_function(H00, H01, omega, eta=1.0e-5,
                           tolerance=1.0e-12, max_iterations=200,
                           block_size=None):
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
        alpha_green = blocked_dot(alpha, green, block_size)
        beta_green = blocked_dot(beta, green, block_size)
        alpha_green_beta = blocked_dot(alpha_green, beta, block_size)
        beta_green_alpha = blocked_dot(beta_green, alpha, block_size)
        surface += alpha_green_beta
        bulk += alpha_green_beta
        bulk += beta_green_alpha
        alpha = blocked_dot(alpha_green, alpha, block_size)
        beta = blocked_dot(beta_green, beta, block_size)
        if max(np.linalg.norm(alpha), np.linalg.norm(beta)) < tolerance:
            break
    else:
        raise RuntimeError('surface Green function decimation did not converge')

    return np.linalg.inv(z * identity - surface), iteration + 1


def lead_self_energy(H00, H01, coupling, omega, eta=1.0e-5,
                     tolerance=1.0e-12, max_iterations=200,
                     block_size=None):
    """Return lead self-energy and broadening for a device-lead coupling."""
    surface_green, iterations = surface_green_function(
        H00, H01, omega, eta=eta, tolerance=tolerance,
        max_iterations=max_iterations, block_size=block_size)
    coupling = np.asarray(coupling, dtype=complex)
    surface_coupling = blocked_dot(
        surface_green, coupling.conj().T, block_size)
    self_energy = blocked_dot(coupling, surface_coupling, block_size)
    broadening = 1j * (self_energy - self_energy.conj().T)
    return self_energy, broadening, iterations


def phonon_transmission(omega, device, left_onsite, left_coupling,
                        device_left_coupling, right_onsite, right_coupling,
                        device_right_coupling, eta=1.0e-5,
                        tolerance=1.0e-12, max_iterations=200,
                        block_size=None):
    """Compute coherent phonon transmission using the Caroli formula."""
    device = np.asarray(device, dtype=complex)
    sigma_left, gamma_left, left_iterations = lead_self_energy(
        left_onsite, left_coupling, device_left_coupling, omega, eta,
        tolerance, max_iterations, block_size)
    sigma_right, gamma_right, right_iterations = lead_self_energy(
        right_onsite, right_coupling, device_right_coupling, omega, eta,
        tolerance, max_iterations, block_size)
    identity = np.eye(len(device), dtype=complex)
    z = (omega + 1j * eta)**2
    green = np.linalg.inv(z * identity - device - sigma_left - sigma_right)
    gamma_right_green = blocked_dot(
        gamma_right, green.conj().T, block_size)
    green_product = blocked_dot(green, gamma_right_green, block_size)
    transmission = blocked_trace_product(
        gamma_left, green_product, block_size).real
    if transmission < 0.0 and abs(transmission) < 1.0e-10:
        transmission = 0.0
    return transmission, green, left_iterations, right_iterations


def phonon_transmission_recursive(omega, device_onsite, device_coupling,
                                  left_onsite, left_coupling,
                                  device_left_coupling, right_onsite,
                                  right_coupling, device_right_coupling,
                                  eta=1.0e-5, tolerance=1.0e-12,
                                  max_iterations=200, block_size=None):
    """Compute transmission by recursive Green functions over device layers.

    ``device_onsite`` contains one square dynamical block per layer and
    ``device_coupling[i]`` couples layer i to layer i + 1.  Only the Green
    block connecting the first and last layers is propagated.  This avoids
    constructing or inverting the full device matrix and changes the dominant
    cost from one (layers * block_size)^3 inversion to ``layers`` inversions
    of size block_size.
    """
    onsite = [np.asarray(block, dtype=complex) for block in device_onsite]
    coupling = [np.asarray(block, dtype=complex)
                for block in device_coupling]
    if not onsite:
        raise ValueError('device_onsite must contain at least one layer')
    layer_size = onsite[0].shape[0]
    if any(block.shape != (layer_size, layer_size) for block in onsite):
        raise ValueError('all device onsite blocks must have equal square shape')
    if len(coupling) != len(onsite) - 1:
        raise ValueError('one coupling block is required between adjacent layers')
    if any(block.shape != (layer_size, layer_size) for block in coupling):
        raise ValueError('device coupling blocks must match onsite blocks')

    sigma_left, gamma_left, left_iterations = lead_self_energy(
        left_onsite, left_coupling, device_left_coupling, omega, eta,
        tolerance, max_iterations, block_size)
    sigma_right, gamma_right, right_iterations = lead_self_energy(
        right_onsite, right_coupling, device_right_coupling, omega, eta,
        tolerance, max_iterations, block_size)
    if sigma_left.shape != (layer_size, layer_size):
        raise ValueError('left device-lead coupling has incompatible shape')
    if sigma_right.shape != (layer_size, layer_size):
        raise ValueError('right device-lead coupling has incompatible shape')

    identity = np.eye(layer_size, dtype=complex)
    z = (omega + 1j * eta)**2
    first_inverse = z * identity - onsite[0] - sigma_left
    if len(onsite) == 1:
        first_inverse -= sigma_right
    connected_green = np.linalg.inv(first_inverse)
    end_to_end_green = connected_green.copy()

    for layer in range(1, len(onsite)):
        forward = coupling[layer - 1]
        backward = forward.conj().T
        backward_green = blocked_dot(
            backward, connected_green, block_size)
        embedding = blocked_dot(backward_green, forward, block_size)
        inverse = z * identity - onsite[layer] - embedding
        if layer == len(onsite) - 1:
            inverse -= sigma_right
        connected_green = np.linalg.inv(inverse)
        end_to_end_green = blocked_dot(
            blocked_dot(end_to_end_green, forward, block_size),
            connected_green, block_size)

    right_product = blocked_dot(
        gamma_right, end_to_end_green.conj().T, block_size)
    propagated = blocked_dot(end_to_end_green, right_product, block_size)
    transmission = blocked_trace_product(
        gamma_left, propagated, block_size).real
    if transmission < 0.0 and abs(transmission) < 1.0e-10:
        transmission = 0.0
    return transmission, end_to_end_green, left_iterations, right_iterations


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
                            tolerance=1.0e-12, max_iterations=200,
                            block_size=None):
    """Return the ballistic transmission, i.e. open-channel count, of a lead.

    A single pristine principal layer is connected to identical semi-infinite
    copies on both sides. With small eta its Caroli transmission approaches
    the integer number of propagating lead channels at omega.
    """
    coupling = np.asarray(coupling, dtype=complex)
    transmission, unused, unused_left, unused_right = phonon_transmission(
        omega, onsite, onsite, coupling.conj().T, coupling.conj().T,
        onsite, coupling, coupling, eta=eta, tolerance=tolerance,
        max_iterations=max_iterations, block_size=block_size)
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
