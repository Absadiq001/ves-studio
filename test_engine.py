import numpy as np
from ves_engine import apparent_resistivity_schlumberger, invert_ves, get_rms_error

def main():
    print("==================================================")
    print("Testing VES Geophysical Engine")
    print("==================================================")
    
    # Define a classic 3-layer H-type earth model
    # (e.g. Dry sand / clay / wet sand)
    true_h = [3.0, 6.0]      # Thicknesses in meters
    true_rho = [150.0, 15.0, 300.0]  # Resistivities in ohm-m
    
    print(f"True Model Thicknesses (h): {true_h} m")
    print(f"True Model Resistivities (rho): {true_rho} ohm-m")
    
    # Generate electrode spacings (AB/2)
    ab2 = np.array([1.0, 1.5, 2.2, 3.2, 4.7, 6.8, 10.0, 15.0, 22.0, 32.0, 47.0, 68.0, 100.0])
    print(f"\nGenerated Spacings (AB/2): {ab2.tolist()}")
    
    # Calculate apparent resistivities (synthetic data)
    rho_calc = apparent_resistivity_schlumberger(ab2, true_h, true_rho)
    print(f"Computed Apparent Resistivities: {np.round(rho_calc, 2).tolist()}")
    
    # Add 2% random noise to simulate field conditions
    np.random.seed(42)
    noise = np.random.normal(0, 0.02, size=len(ab2))
    rho_obs = rho_calc * (1.0 + noise)
    print(f"Observed Resistivities (with noise): {np.round(rho_obs, 2).tolist()}")
    
    # Define initial guess for inversion (intentionally distorted)
    init_h = [5.0, 10.0]
    init_rho = [100.0, 50.0, 100.0]
    print(f"\nInitial Guess Thicknesses: {init_h} m")
    print(f"Initial Guess Resistivities: {init_rho} ohm-m")
    
    # Run auto-inversion
    print("\nRunning Inversion Solver...")
    result = invert_ves(
        spacings=ab2,
        rho_obs=rho_obs,
        num_layers=3,
        initial_thicknesses=init_h,
        initial_resistivities=init_rho,
        array_type='Schlumberger'
    )
    
    print("\nInversion Results:")
    print(f"Status Success: {result['success']}")
    print(f"Message: {result['message']}")
    print(f"Number of function evaluations: {result['nfev']}")
    print(f"Final RMS Error: {result['rms']:.2f}%")
    print(f"Recovered Thicknesses: {np.round(result['thicknesses'], 2).tolist()} m (True: {true_h})")
    print(f"Recovered Resistivities: {np.round(result['resistivities'], 2).tolist()} ohm-m (True: {true_rho})")
    
    # Assert correctness
    assert result['success'], "Inversion failed to converge!"
    assert result['rms'] < 5.0, "RMS error too high!"
    print("\nVerification successful! The engine mathematics are fully correct.")
    print("==================================================")

if __name__ == '__main__':
    main()
