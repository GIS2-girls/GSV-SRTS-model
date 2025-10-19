import numpy as np
import trimesh
import os
import pandas as pd
from sklearn.utils.extmath import randomized_svd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler

np.random.seed(43)
os.environ['TRIMESH_USE_PYTHON_HASH'] = '1'

class GSVSRTSModel:
    """GSV-SRTS model: Slope terrain canopy reflectance using stochastic radiative transfer."""

    def __init__(self, mesh_file="pine.obj"):
        # Load canopy mesh
        self.mesh = trimesh.load(mesh_file)
        # if not self.mesh.is_watertight:
        #     print("Warning: Mesh is not watertight, ray-tracing may be inaccurate.")

        # Terrain parameters
        self.theta_g = np.radians(20)  # slope angle in radians
        self.phi_g = np.radians(0)     # slope aspect (0 = north)

        # Canopy structure
        self.H = 15.0      # canopy height in meters
        self.LAI = 3.0     # leaf area index
        self.p = 0.6       # canopy density
        self.ALA = np.radians(30)  # average leaf angle

        # Leaf parameters
        self.S_L = 0.1  # leaf characteristic length (m)

        # Atmosphere
        self.S0 = 1367.0  # solar constant (W/m²)
        self.T = 0.7      # atmospheric transmittance
        self.f_dir = 0.8  # direct radiation fraction

        # Geometry
        self.theta_s_prime = np.radians(30)  # flat terrain solar zenith angle
        self.phi_s = np.radians(0)           # solar azimuth
        self.theta_v_prime = np.radians(30)  # observation zenith angle
        self.phi_v = np.radians(0)           # observation azimuth

        # Spectral bands
        self.bands = {
            'red': {'wavelength': 650, 'leaf_ssa': 0.2},
            'nir': {'wavelength': 850, 'leaf_ssa': 0.35}
        }

        # Numerical settings
        self.n_quad = 32   # quadrature points
        self.n_layers = 20 # canopy vertical layers

    def calculate_local_angles(self):
        """Calculate local solar and view angles."""
        phi_sg = self.phi_s - self.phi_g
        phi_vg = self.phi_v - self.phi_g

        cos_theta_s = (np.cos(self.theta_g) * np.cos(self.theta_s_prime) +
                       np.sin(self.theta_g) * np.sin(self.theta_s_prime) * np.cos(phi_sg))
        theta_s = np.arccos(np.clip(cos_theta_s, -1, 1))

        cos_theta_v = (np.cos(self.theta_g) * np.cos(self.theta_v_prime) +
                       np.sin(self.theta_g) * np.sin(self.theta_v_prime) * np.cos(phi_vg))
        theta_v = np.arccos(np.clip(cos_theta_v, -1, 1))

        return theta_s, theta_v, phi_sg, phi_vg

    def topographic_modulation_function(self, phi_vg):
        """Compute topographic modulation factor."""
        mu_s_prime = np.cos(self.theta_s_prime)
        mu_v_prime = np.cos(self.theta_v_prime)
        C_topo = np.sin(self.theta_g) * np.cos(phi_vg) * mu_s_prime * mu_v_prime
        return C_topo

    def corrected_extinction_coefficient(self, theta):
        """Slope-corrected extinction coefficient."""
        mu_s_prime = np.cos(self.theta_s_prime)
        mu_v_prime = np.cos(self.theta_v_prime)
        G = 0.5 * (1 + np.cos(2 * self.ALA))  # simplified G-function
        sigma_base = G * self.LAI / self.H
        sigma_prime = sigma_base * np.sqrt(max(0, mu_s_prime) * max(0, mu_v_prime))
        return sigma_prime

    def henyey_greenstein_phase_function(self, cos_theta, g=0.8):
        """Henyey-Greenstein phase function."""
        return (1 - g ** 2) / (4 * np.pi * (1 + g ** 2 - 2 * g * cos_theta) ** 1.5)

    def corrected_scattering_coefficient(self, Omega_prime, Omega, C_topo):
        """Slope-corrected scattering coefficient."""
        cos_theta_scat = (np.sin(Omega_prime[0]) * np.sin(Omega[0]) *
                          np.cos(Omega_prime[1] - Omega[1]) +
                          np.cos(Omega_prime[0]) * np.cos(Omega[0]))
        sigma_s_base = self.henyey_greenstein_phase_function(cos_theta_scat)
        sigma_s_prime = sigma_s_base * (1 + C_topo)
        return sigma_s_prime

    def pair_correlation_function(self, z, z_prime, Omega):
        """Conditional Probability Correlation Function (CPCF) using mesh rays."""
        # Sample points at (x, y) across canopy layer
        num_samples = 100
        xy_samples = np.random.uniform(-self.H, self.H, size=(num_samples, 2))
        ray_origins = np.column_stack([xy_samples, np.full(num_samples, z_prime)])
        Omega_vector = np.array([
            np.sin(Omega[0]) * np.cos(Omega[1]),
            np.sin(Omega[0]) * np.sin(Omega[1]),
            np.cos(Omega[0])
        ])
        ray_directions = np.tile(Omega_vector, (num_samples, 1))

        # Intersect rays with mesh
        locations, index_ray, index_tri = self.mesh.ray.intersects_location(ray_origins, ray_directions)

        # Fraction of rays hitting canopy
        hit_fraction = len(np.unique(index_ray)) / num_samples

        # Conditional probability that photon passes unobstructed
        K_zz = 1 - hit_fraction
        return K_zz

    def compute_boundary_conditions(self, band_type):
        """Compute boundary conditions: direct & diffuse irradiance and soil reflectance."""
        theta_s, _, _, _ = self.calculate_local_angles()
        F_dir = self.S0 * np.cos(theta_s) * self.T
        E_diff = self.compute_diffuse_irradiance_6s_model(theta_s, band_type)
        rho_soil = self.compute_gsv_soil_reflectance(band_type)
        return F_dir, E_diff, rho_soil

    def compute_diffuse_irradiance_6s_model(self, theta_s, band_type):
        """Simplified 6S model for diffuse irradiance."""
        atmospheric_conditions = {
            'red': {'rayleigh_optical_depth': 0.05, 'aerosol_optical_depth': 0.1, 'single_scattering_albedo': 0.9},
            'nir': {'rayleigh_optical_depth': 0.02, 'aerosol_optical_depth': 0.08, 'single_scattering_albedo': 0.95}
        }
        params = atmospheric_conditions[band_type]
        F_rayleigh = params['rayleigh_optical_depth'] * np.exp(-params['rayleigh_optical_depth']/np.cos(theta_s))
        F_aerosol = params['aerosol_optical_depth'] * params['single_scattering_albedo'] * \
                    np.exp(-params['aerosol_optical_depth']/np.cos(theta_s))
        E_diff = self.S0 * (F_rayleigh + F_aerosol) * 0.8
        return E_diff

    def compute_gsv_soil_reflectance(self, band_type):
        """Compute GSV soil reflectance."""
        R_dry = pd.read_csv("LUCAS.csv").values
        R_wet = pd.read_excel("湿土.xlsx").values
        R_dry = np.nan_to_num(R_dry)

        scaler = StandardScaler()
        R_dry_scaled = scaler.fit_transform(R_dry)

        U, s, Vt = randomized_svd(R_dry_scaled, n_components=min(R_dry_scaled.shape)-1, random_state=42)
        n = 5
        V_nl = Vt[:n, :]
        gsv_results = []

        for i in range(R_wet.shape[1]):
            R_wet_sample_all_bands = R_wet[:, i]
            landsat8_row_index = [390, 410, 490, 600, 810, 1530, 2070]
            R_1d = R_wet[landsat8_row_index, i].reshape(1, -1)
            V_nd = V_nl[:, :7]
            V_plus_d = np.vstack([V_nd, R_1d])
            V_plus_d_inv = np.linalg.pinv(V_plus_d)
            C_1nplus = R_1d @ V_plus_d_inv
            V_plus_l = np.vstack([V_nl, R_wet_sample_all_bands.reshape(1, -1)])
            R_1l = C_1nplus @ V_plus_l
            gsv_results.append(R_1l.flatten())

        gsv_array = np.array(gsv_results)
        if band_type == 'red':
            return gsv_array[39, 240]
        elif band_type == 'nir':
            return gsv_array[39, 450]
        else:
            return gsv_array[39, 240]

    def solve_srte_system(self, band_params):
        """Solve SRTE system (simplified with exponential attenuation)."""
        theta_s, theta_v, phi_sg, phi_vg = self.calculate_local_angles()
        C_topo = self.topographic_modulation_function(phi_vg)
        F_dir, E_diff, rho_soil = self.compute_boundary_conditions(
            'red' if band_params['wavelength'] == 650 else 'nir')

        z_layers = np.linspace(0, self.H, self.n_layers)
        I_bar = np.zeros(self.n_layers)
        U = np.zeros(self.n_layers)

        sigma_prime = self.corrected_extinction_coefficient(theta_v)
        sigma_s = band_params['leaf_ssa'] * sigma_prime

        for i, z in enumerate(z_layers):
            P_gap = np.exp(-sigma_prime * (self.H - z) / np.cos(theta_v))
            I_dir = F_dir * np.exp(-sigma_prime * z / np.cos(theta_s))
            I_diff = E_diff * np.exp(-sigma_prime * z / np.cos(theta_v))
            I_soil = rho_soil * P_gap * (I_dir + I_diff)
            I_canopy = (1 - P_gap) * (I_dir + I_diff) * band_params['leaf_ssa']
            I_bar[i] = I_soil + I_canopy
            U[i] = I_canopy / (1 - P_gap) if P_gap < 1 else 0

        return I_bar, U, z_layers

    def calculate_brf(self):
        """Compute bidirectional reflectance factor (BRF)."""
        theta_s, theta_v, phi_sg, phi_vg = self.calculate_local_angles()
        results = {}

        for band_name, band_params in self.bands.items():
            print(f"Calculating {band_name.upper()} band BRF...")

            I_bar, U, z_layers = self.solve_srte_system(band_params)
            F_dir, E_diff, rho_soil = self.compute_boundary_conditions(band_name)

            I_top = I_bar[0]
            total_irradiance = F_dir + E_diff
            brf_value = (I_top / total_irradiance) if total_irradiance > 0 else 0

            results[band_name] = {
                'brf': float(brf_value),
                'wavelength': band_params['wavelength'],
                'soil_reflectance': rho_soil,
                'I_top': I_top,
                'total_irradiance': total_irradiance
            }

            # print(f"  - Local solar zenith: {np.degrees(theta_s):.2f}°")
            # print(f"  - Local view zenith: {np.degrees(theta_v):.2f}°")
            # print(f"  - Soil reflectance: {rho_soil:.4f}")
            # print(f"  - Top-layer upward irradiance (I_top): {I_top:.6f} W/m^2")
            # print(f"  - Total incident irradiance: {total_irradiance:.4f} W/m^2")
            # print(f"  - BRF: {brf_value:.4f}")
            # print("-" * 50)

        return results


def main():
    print("=== GSV-SRTS Slope Canopy Reflectance Model ===")
    print("=" * 70)

    model = GSVSRTSModel(mesh_file="pine.obj")

    print("\nStarting BRF calculation...")
    results = model.calculate_brf()

    print("\n=== Final BRF Results ===")
    for band, data in results.items():
        print(f"{band.upper()} band:")
        print(f"  Wavelength: {data['wavelength']} nm")
        print(f"  Soil reflectance: {data['soil_reflectance']:.4f}")
        print(f"  Bidirectional Reflectance Factor (BRF): {data['brf']:.4f}")
        print()

    return results


if __name__ == "__main__":
    brf_results = main()
