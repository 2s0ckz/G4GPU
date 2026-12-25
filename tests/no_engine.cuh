// For a test that reads G4UImanager.hh and starts no run: that header reads the run manager and with it the engine, whose library such a test has no reason to link.
// These stand in for its three functions. Two end the program; Free does nothing, because a run manager calls it at its end and nothing was uploaded.
#pragma once
#include <cstdlib>
#include <vector>

#include "g4/G4RunManager.hh"

namespace g4gpu::host {
template <typename R, typename H>
void TransportEngine<R, H>::Upload(const g4::FlatScene&, int, int) {}
template <typename R, typename H>
RunStats TransportEngine<R, H>::BeamOn(int, PrimaryFeed<R>&, unsigned long long, std::vector<double>&, std::vector<double>&, vis::TrajectoryBuffer, EventSink*,
                                       long long) { std::abort(); }
template <typename R, typename H>
void TransportEngine<R, H>::Free() {}
template void TransportEngine<double, G4StepHook>::Free();
template void TransportEngine<double, G4StepHook>::Upload(const g4::FlatScene&, int, int);
template RunStats TransportEngine<double, G4StepHook>::BeamOn(int, PrimaryFeed<double>&, unsigned long long, std::vector<double>&, std::vector<double>&,
                                                              vis::TrajectoryBuffer, EventSink*, long long);
}  // namespace g4gpu::host
