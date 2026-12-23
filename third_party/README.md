# Third-party code

`flightsim/` is the Flightsim quadrotor simulator, copyright 2019-2021 Flightsim
Authors, distributed under the MIT license in `flightsim/LICENSE.md`. It provides the
rigid-body dynamics, the world and collision model, the simulated IMU and stereo
camera, and the loop that feeds sensor data to the filter.

Local changes: unused plotting and animation code and console output removed, NumPy
type aliases updated, and the filter equations imported from `quadnav.estimation.eskf`.
