# The settings of the running QBBC, one line each (P52, docs/RISK.md V1055). Any Geant4 from 11.1 on:
#   cmake -S ref/settings -B <build> -DGeant4_DIR=<install>/lib/cmake/Geant4 ; cmake --build <build> --config Release
#   run.bat <install> <build>/Release/settings.exe a.txt ; perl compare.pl a.txt b.txt   between two versions
cmake_minimum_required(VERSION 3.16)
project(settings)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(settings settings.cc)
target_link_libraries(settings ${Geant4_LIBRARIES})
