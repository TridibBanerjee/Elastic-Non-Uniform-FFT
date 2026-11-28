# Run_Mountain.jl
# Dr. T. Banerjee, banerjee@iau.uni-frankfurt.de, after ems_test.jl by F. Jochum
# This script runs the PinCFlow.jl mountain-wave EMS simulation over the idealized orography, or over the Alps when called with the argument alps.

using NPZ
using Statistics
using FFTW
using PinCFlow

const x_size = 20
const y_size = 20
const z_size = 10

const h0 = 1000
const l0 = 10000
const rl = 5
const u0 = 10

alps = "alps" in ARGS

# Get the elevation data for the Alps.
if alps
    alps_data = npzread("srtm_alps/alps_aeqd_200x200.npz")
    alps_elevation = transpose(alps_data["elev_mean"])
end

# Prepare the wavenumbers and mode indices for the Alps.
if alps
    k = fftfreq(div(size(alps_elevation)[1], x_size))
    l = fftfreq(div(size(alps_elevation)[2], y_size))

    nyquist_k = iseven(length(k)) ? -0.5 : NaN
    nyquist_l = iseven(length(l)) ? -0.5 : NaN

    kg = [ki for ki in k, lj in l]
    lg = [lj for ki in k, lj in l]

    self_conjugates = Int64[]
    conjugate_pairs = Int64[]
    for index in 2:length(kg)
        ki = kg[index]
        lj = lg[index]

        if ki in (0, nyquist_k) && lj in (0, nyquist_l)
            push!(self_conjugates, index)
        elseif ki in (0, nyquist_k)
            any(
                    ki == kg[other_index] && lj == -lg[other_index] for
                    other_index in 2:length(kg)
                ) &&
                !any(
                    ki == kg[other_index] && lj == -lg[other_index] for
                    other_index in conjugate_pairs
                ) &&
                push!(conjugate_pairs, index)
        elseif lj in (0, nyquist_l)
            any(
                    ki == -kg[other_index] && lj == lg[other_index] for
                    other_index in 2:length(kg)
                ) &&
                !any(
                    ki == -kg[other_index] && lj == lg[other_index] for
                    other_index in conjugate_pairs
                ) &&
                push!(conjugate_pairs, index)
        else
            any(
                    ki == -kg[other_index] && lj == -lg[other_index] for
                    other_index in 2:length(kg)
                ) &&
                !any(
                    ki == -kg[other_index] && lj == -lg[other_index] for
                    other_index in conjugate_pairs
                ) &&
                push!(conjugate_pairs, index)
        end
    end
    indices = vcat(self_conjugates, conjugate_pairs)
    weights = [index in self_conjugates ? 1 : 2 for index in indices]
end

# Determine the number of wave modes and bins in m.
wave_modes = alps ? length(indices) : 10
m_bins = wave_modes + (wave_modes + 1) % 2

# Set the dimensions of the fine grid.
nxf = alps ? size(alps_elevation)[1] : div(x_size, 2) * rl * wave_modes
nyf = alps ? size(alps_elevation)[2] : div(y_size, 2) * rl * wave_modes

# Set the domain extents. The square length of the Alps domain is given in km.
lx = alps ? 1000 * alps_data["L"] : 200000
ly = alps ? 1000 * alps_data["L"] : 200000
lz = 10000

# Determine the spacing of the fine grid.
dxf = lx / nxf
dyf = ly / nyf

# Define the fine grid.
xf = Vector(LinRange(-(lx - dxf) / 2, (lx - dxf) / 2, nxf))
yf = Vector(LinRange(-(ly - dyf) / 2, (ly - dyf) / 2, nyf))

# Prepare the Alps data.
if alps

    # Determine the spacing of the coarse grid.
    dxc = lx / x_size
    dyc = ly / y_size

    # Define the coarse grid.
    xc = Vector(LinRange(-(lx - dxc) / 2, (lx - dxc) / 2, x_size))
    yc = Vector(LinRange(-(ly - dyc) / 2, (ly - dyc) / 2, y_size))

    # Determine the number of fine grid cells in each coarse-grid cell.
    rx = div(nxf, x_size)
    ry = div(nyf, y_size)

    # Define the fine-grid slices for each coarse-grid cell.
    ii = [((i - 1) * rx + 1):(i * rx) for i in 1:x_size]
    jj = [((j - 1) * ry + 1):(j * ry) for j in 1:y_size]

    # Multiply with a window function.
    @. alps_elevation *=
        (1 + cos(2 * pi * xf / lx)) * (1 + cos(2 * pi * yf' / ly)) / 4

    # Average the elevation data in each coarse-grid cell.
    @views alps_elevation_resolved =
        [mean(alps_elevation[i, j]) for i in ii, j in jj]

    # Deplane the elevation data.
    alps_elevation_deplaned = [
        alps_elevation[i, j] - alps_elevation_resolved[
            round(Int64, (xf[i] + (lx + dxc) / 2) / dxc),
            round(Int64, (yf[j] + (ly + dyc) / 2) / dyc),
        ] for i in 1:nxf, j in 1:nyf
    ]

    # Adjust the wavenumbers.
    @. kg *= 2 * pi / dxf
    @. lg *= 2 * pi / dyf
    kg = kg[indices]
    lg = lg[indices]

    # Calculate the spectrum in each coarse-grid cell.
    @views alps_elevation_spectrum = [
        @.($fft(alps_elevation_deplaned[i, j])[indices] / rx / ry * weights) for i in ii, j in jj
    ]

    println("Cells with trivial modes:")
    for ij in CartesianIndices(alps_elevation_spectrum)
        if length([
            mode for mode in alps_elevation_spectrum[ij] if abs(mode) == 0
        ]) != 0
            println(ij)
        end
    end
    println("")
end

function resolved_topography(x, y)
    if alps
        i = round(Int64, (x + (lx + dxc) / 2) / dxc)
        j = round(Int64, (y + (ly + dyc) / 2) / dyc)
        return alps_elevation_resolved[i, j]
    else
        if x^2 + y^2 <= (rl * l0)^2
            return h0 / 4 * (1 + cos(pi / (rl * l0) * sqrt(x^2 + y^2)))
        else
            return 0.0
        end
    end
end

function wavenumber(alpha)
    return alpha * pi / l0
end

function unresolved_topography(alpha, x, y)
    if alps
        i = round(Int64, (x + (lx + dxc) / 2) / dxc)
        j = round(Int64, (y + (ly + dyc) / 2) / dyc)
        return (kg[alpha], lg[alpha], abs(alps_elevation_spectrum[i, j][alpha]))
    else
        if x^2 + y^2 <= (rl * l0)^2
            kappa = wavenumber(alpha)
            k = kappa * cos(2 * pi * alpha / wave_modes)
            l = kappa * sin(2 * pi * alpha / wave_modes)
            hw =
                resolved_topography(x, y) / wavenumber(alpha) /
                sum(1 / wavenumber(beta) for beta in 1:wave_modes)
            return (k, l, hw)
        else
            return (0.0, 0.0, 0.0)
        end
    end
end

atmosphere = AtmosphereNamelist(;
    background = :LapseRates,
    coriolis_frequency = 0,
    initial_u = (x, y, z) -> u0,
)
domain = DomainNamelist(; x_size, y_size, z_size, lx, ly, lz)
grid = GridNamelist(; resolved_topography, unresolved_topography)
output = OutputNamelist(;
    output_file = "Banerjee_2026_Enufft_MountainWaveEms$(alps ? "Alps" : "").h5",
    output_interval = 60,
    output_variables = [:v, :launch_mode_count, :launch_power_fraction],
)
turbulence = TurbulenceNamelist(; turbulence_scheme = :NoTurbulence)
wkb = WKBNamelist(;
    elastic_mode_selection = true,
    filter_type = :BoxFilter,
    filter_order = 3,
    m_bins,
    maximum_mode_count = wave_modes,
    maximum_power_fraction = 1.0,
    minimum_mode_count = 0,
    minimum_power_fraction = 0.99,
    wave_modes,
    wkb_mode = :MultiColumn,
)

integrate(Namelists(; atmosphere, domain, grid, output, turbulence, wkb))
