# Reproducers for docs/G4_FINDINGS.md: faults in Geant4 itself, each shown with Geant4 alone.
cmake_minimum_required(VERSION 3.16)
project(findings)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(findings findings.cc)
target_link_libraries(findings ${Geant4_LIBRARIES})
add_executable(gas gas.cc)
target_link_libraries(gas ${Geant4_LIBRARIES})
