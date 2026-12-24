# The Geant4 side of docs/RISK.md V977, against any Geant4 from 11.1 on:
#   cmake -S ref/neutron_slab -B <build> -DGeant4_DIR=<install>/lib/cmake/Geant4 ; cmake --build <build> --config Release
#   ref\settings\run.bat <install> <build>\Release\neutron_slab.exe ... sets the environment
cmake_minimum_required(VERSION 3.16)
project(neutron_slab)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(neutron_slab neutron_slab.cc)
target_link_libraries(neutron_slab ${Geant4_LIBRARIES})
