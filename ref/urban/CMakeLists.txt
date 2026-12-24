# Geant4 11.1.1's own e+- Urban transport mean free path, as its transport reads it
# (docs/RISK.md V80). One source file, ours; see urban_transport.cc.
cmake_minimum_required(VERSION 3.16)
project(urban_transport)

find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})

add_executable(urban_transport urban_transport.cc)
target_link_libraries(urban_transport ${Geant4_LIBRARIES})

# The angle a 14 MeV e+- leaves 1.1 mm of lead at (docs/RISK.md V922).
add_executable(exit_angle exit_angle.cc)
target_link_libraries(exit_angle ${Geant4_LIBRARIES})
