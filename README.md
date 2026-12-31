# Paraview-scripts
random post processing scripts
hopefully they still work
- `aero_forces.py`: Calculates downforce, drag, moments, center of pressure and aero balance. 1.53 wheelbase SO CHANGE IF ITS NOT TRUE
- `center_of_pressure_line.py`: Draws the center of pressure line and total force vector through the car, and gives the center of pressure at any Z height.
- `downforce_map_xy.py`: Plots downforce, lift or drag as a flat color map on the X-Y plane.
- `downforce_surface_3d.py`: Plots downforce, lift or drag as a 3D surface above the car.
- `Lift_drag_car_updated_mirrored.py`: Draws lift and drag bins above the car, lined up with its parts, along X or Y.
- `slice_delta.py`: Plots the difference in any array between two runs on a movable slice plane.
- `slice_animation.py`: plotter of slice planes, halp i dont know how to code
- `aero_results.py`: Writes ClA, CdA, aero balance and per-part forces of a run to an `aero_results` folder, with optional front wing shear and car Cp images and Cpt, velocity and pressure slice videos. 1.53 wheelbase, change it at the top of the file if needed.
