// CLHEP/Units/PhysicalConstants.h of 11.1.1, with the same formulas.
#pragma once
#include "CLHEP/Units/SystemOfUnits.h"

namespace CLHEP {
inline constexpr double Avogadro = 6.02214076e+23/mole;
inline constexpr double c_light = 2.99792458e+8 * m/s;
inline constexpr double c_squared = c_light * c_light;
inline constexpr double h_Planck = 6.62607015e-34 * joule*s;
inline constexpr double hbar_Planck = h_Planck/twopi;
inline constexpr double hbarc = hbar_Planck * c_light;
inline constexpr double hbarc_squared = hbarc * hbarc;
inline constexpr double electron_charge = - eplus;
inline constexpr double e_squared = eplus * eplus;
inline constexpr double electron_mass_c2 = 0.510998910 * MeV;
inline constexpr double proton_mass_c2 = 938.272013 * MeV;
inline constexpr double neutron_mass_c2 = 939.56536 * MeV;
inline constexpr double amu_c2 = 931.494028 * MeV;
inline constexpr double amu = amu_c2/c_squared;
inline constexpr double mu0 = 4*pi*1.e-7 * henry/m;
inline constexpr double epsilon0 = 1./(c_squared*mu0);
inline constexpr double elm_coupling = e_squared/(4*pi*epsilon0);
inline constexpr double fine_structure_const = elm_coupling/hbarc;
inline constexpr double classic_electr_radius = elm_coupling/electron_mass_c2;
inline constexpr double electron_Compton_length = hbarc/electron_mass_c2;
inline constexpr double Bohr_radius = electron_Compton_length/fine_structure_const;
inline constexpr double alpha_rcl2 = fine_structure_const *classic_electr_radius *classic_electr_radius;
inline constexpr double twopi_mc2_rcl2 = twopi*electron_mass_c2 *classic_electr_radius *classic_electr_radius;
inline constexpr double Bohr_magneton = (eplus*hbarc*c_light)/(2*electron_mass_c2);
inline constexpr double nuclear_magneton = (eplus*hbarc*c_light)/(2*proton_mass_c2);
inline constexpr double k_Boltzmann = 8.617333e-11 * MeV/kelvin;
inline constexpr double STP_Temperature = 273.15*kelvin;
inline constexpr double STP_Pressure = 1.*atmosphere;
inline constexpr double kGasThreshold = 10.*mg/cm3;
inline constexpr double universe_mean_density = 1.e-25*g/cm3;
}  // namespace CLHEP
