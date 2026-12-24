# What Geant4 11.1.1 makes of FTFP's 0/0 (docs/RISK.md V1120). One source file, ours; see
# ftfnan.cc.
cmake_minimum_required(VERSION 3.16)
project(ftfnan)

find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})

add_executable(ftfnan ftfnan.cc)
target_link_libraries(ftfnan ${Geant4_LIBRARIES})
