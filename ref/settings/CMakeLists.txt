# The settings of the running QBBC, one line each (P52, docs/RISK.md V1055). Any Geant4 from 11.1 on:
#   cmake -S ref/settings -B <build> -DGeant4_DIR=<install>/lib/cmake/Geant4 ; cmake --build <build> --config Release
#   run.bat <install> <build>/Release/settings.exe a.txt ; perl compare.pl a.txt b.txt   between two versions
cmake_minimum_required(VERSION 3.16)
project(settings)
find_package(Geant4 REQUIRED)
include(${Geant4_USE_FILE})
add_executable(settings settings.cc repair2531.cc)
target_link_libraries(settings ${Geant4_LIBRARIES})

# The steps of its G4WentzelVIModel (V1056): run.bat <install> <build>/Release/msc_steps.exe wentzel_steps.csv
add_executable(msc_steps msc_steps.cc repair2531.cc)
target_link_libraries(msc_steps ${Geant4_LIBRARIES})

# dE/dx, range and the muon's radiative rates (V1057), with the tables of 11.1.1 or, with "repair", of 11.1.2
add_executable(loss_tables loss_tables.cc repair2531.cc)
target_link_libraries(loss_tables ${Geant4_LIBRARIES})
# With "share" the same program writes hadron_losses.csv: what hBrems and hPairProd are of a hadron's loss (V1058)
# With "passes" the energies where they pass 0.1%, 1% and 10% of it (V1072)
# With "lambda" lambda_between.csv: the cross sections of the discrete EM processes read between their nodes (V1061)

# What the models sample, on a given sequence of random numbers (V1063): em_sampling_rad.csv
add_executable(em_sampling em_sampling.cc repair2531.cc)
target_link_libraries(em_sampling ${Geant4_LIBRARIES})

# Whole steps of e- and e+ (V1064): lepton_steps.csv; "metals" as third argument, here and below: *_steps_metals.csv (V1071)
# With "keep" and "keep_metals" lepton_steps leaves Geant4's majorants alone: lepton_steps_kept.csv, lepton_steps_metals_kept.csv (V1065)
add_executable(lepton_steps lepton_steps.cc repair2531.cc)
target_link_libraries(lepton_steps ${Geant4_LIBRARIES})
# The same of photons: gamma_steps.csv
add_executable(gamma_steps gamma_steps.cc repair2531.cc)
target_link_libraries(gamma_steps ${Geant4_LIBRARIES})
# The same of muons, charged hadrons and ions (V1066): hadron_steps_rad.csv, its last beams and column V1068
add_executable(hadron_steps hadron_steps.cc repair2531.cc)
target_link_libraries(hadron_steps ${Geant4_LIBRARIES})
# The same of neutrons, pi0 and the neutral strange hadrons (V1076): neutral_steps.csv, neutral_steps_metals.csv
add_executable(neutral_steps neutral_steps.cc repair2531.cc)
target_link_libraries(neutral_steps ${Geant4_LIBRARIES})
# The step that stops a track and the step at rest after it (V1075): stops.csv
add_executable(stops stops.cc)
target_link_libraries(stops ${Geant4_LIBRARIES})
# Whole calls of the Binary cascade of p, n and pions (V957): bic_calls.exe <directory>, two files; run.bat takes the directory as output
add_executable(bic_calls bic_calls.cc)
target_link_libraries(bic_calls ${Geant4_LIBRARIES})
# One collision of two hadrons in the Binary cascade, and the decays of its resonances (V960, V961): nn_collisions.exe <directory>, two files
add_executable(nn_collisions nn_collisions.cc)
target_link_libraries(nn_collisions ${Geant4_LIBRARIES})
# e- of 0.3 MeV in air onto five tiles, and Geant4's safety against the true distance (V1078): air_tiles <events> <seed>
add_executable(air_tiles air_tiles.cc)
target_link_libraries(air_tiles ${Geant4_LIBRARIES})
# The spread of a pencil beam in water (V1066): pencil <particle> <MeV> <events> <seed> <depth mm>...
add_executable(pencil pencil.cc)
target_link_libraries(pencil ${Geant4_LIBRARIES})

# Whole calls of the Bertini cascade (V963): dump_bert.exe <directory>, bert_calls_*.csv
add_executable(dump_bert dump_bert.cc)
target_link_libraries(dump_bert ${Geant4_LIBRARIES})
# Whole calls of FTFP, and Geant4 against itself with the beam a few last digits off (V970): dump_ftfp.exe <directory>, ftfp_calls_*.csv
add_executable(dump_ftfp dump_ftfp.cc)
target_link_libraries(dump_ftfp ${Geant4_LIBRARIES})
# The neutron with its general process repaired, and with its three separate ones (V977): neutron_repaired.exe <directory> [separate], neutron_*.csv
add_executable(neutron_repaired neutron_repaired.cc)
target_link_libraries(neutron_repaired ${Geant4_LIBRARIES})
# The electromagnetic calls of P62's comparison of versions, unchanged (V1060): dump_em.exe <directory>, em1110_*.csv
add_executable(dump_em dump_em.cc)
target_link_libraries(dump_em ${Geant4_LIBRARIES})
# Slow kaons in Bertini (V1183): slow_kaons.exe <file>, slow_kaons.csv; with "clock" what a call costs
add_executable(slow_kaons slow_kaons.cc)
target_link_libraries(slow_kaons ${Geant4_LIBRARIES})
# Whole calls of the photon's and the leptons' models (V975): dump_emextra.exe <directory>, emextra_calls_*.csv
add_executable(dump_emextra dump_emextra.cc)
target_link_libraries(dump_emextra ${Geant4_LIBRARIES})
# Whole captures at rest, with the time of every product (V974): dump_stopping.exe <directory>, stopping_calls_*.csv
add_executable(dump_stopping dump_stopping.cc)
target_link_libraries(dump_stopping ${Geant4_LIBRARIES})
