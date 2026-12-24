# One hadronic interaction at a time, Geant4's side - P58, docs/RISK.md V1080. See reaction.cc.
cmake_minimum_required(VERSION 3.16)
project(reaction)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(reaction reaction.cc)
target_link_libraries(reaction ${Geant4_LIBRARIES})
