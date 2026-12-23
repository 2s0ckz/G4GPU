# Counts from Geant4 11.1.1's own showers for the scheduler's fixed sizes - P49, docs/RISK.md V1002.
cmake_minimum_required(VERSION 3.16)
project(p49trees)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(p49trees p49trees.cc)
target_link_libraries(p49trees ${Geant4_LIBRARIES})
