## 2. Changing the porous medium model

In this part of the exercise, the coupled system will be extended such that the transport of components
in both domains is included and the presence of a second phase in the porous medium domain is considered.
This enables the simulation of the drying of a porous medium (however no energy balance is included yet).

Compared to first exercise ([1. Changing the interface](../interface/README.md)), we account now for the gravity effect as well as solving for the transient problem.

This part of the exercise consists of the following steps:
* [__Task A:__](#task-a-change-the-model) Replacing the 1pnc porous-medium model by a 2pnc porous-medium model.
* [__Task B:__](#task-b-add-output) Adding the output for fluxes.
* [__Task C:__](#task-c-let-it-dry-out) Enable a variable switch for a complete drying.

We start with an example in which the transport of water vapor in the gas phase is considered.
The porous medium is filled with gas, initially the mole fraction of water vapor is $`x^w_g = 0.1`$.
Above the porous medium, a dry gas flows and by diffusion, the porous medium dries out.
>__Note:__ Don't mind the compiler warning, we will deal with it in task B.


### Task A: Change the model

In the first task, the porous-medium model will be changed from a 1p2c system to a 2p2c system.
Although a 2p2c system is used, we still want to simulate the same situation as before, i.e., air with water vapor in both domains.

__Task:__
The following changes have to be made in the porous-medium model ([`models/properties.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/models/properties.hh?ref_type=heads)):
* Include the 2pnc model: include the respective headers and inherit from the new model `TwoPNC`
* Exchange the spatial parameters for the 1-phase system by those for a 2-phase system.
* Since two phases are involved now, we do not need to use the `OnePAdapter` anymore. Change the property of the `FluidSystem` such that `H2OAir` is used directly.
  Afterwards, set the `transportCompIdx` to `Indices::switchIdx` in [`porousmediumsubproblem.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/models/porousmediumsubproblem.hh?ref_type=heads).

One big difference between the 1p and 2p model is, that the primary variables for which
the problem is solved, are not fixed.
It is possible to use different formulations, e.g. with the gas pressure and the
liquid saturation as primary variables (p_g-S_l -> `p1s0`) or vice versa.

__Task:__
* Set the property
  ```c++
  template<class TypeTag>
  struct Formulation<TypeTag, TTag::PorousMedium>
  { static constexpr auto value = TwoPFormulation::p1s0; };
  ```
  in the properties file.

In contrast to the formulation, which remains the same during one simulation,
the primary variables may vary during one simulation.
In the case under investigation, we want to use the gas pressure and the liquid saturation as primary variables.
However, if only the gas phase is present, the liquid saturation is always zero.
In this case, the chosen formulation will set the given value as the mole fraction of water vapor in the gas phase.

__Task:__
* To tell the program which phases are present in which parts of the domain at the beginning of the simulation, you have to call
  ```c++
  values.setState(MY_PHASE_PRESENCE);
  ```
  in `initialAtPos()`. `MY_PHASE_PRESENCE` should be replaced 
  with the correct value for the case where only a gas-phase (second phase of the fluid system) is present. 
  > __Note:__ For finding out if a gas or liquid phase is the first or second phase of a fluidsystem (here `H2OAir`), take a look at your fluidsystem (e.g. [dumux/material/fluidsystems/h2oair.hh](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/material/fluidsystems/h2oair.hh?ref_type=heads#L75)).

  > __Hint:__ Have a look at the [indices.hh](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/porousmediumflow/2pnc/indices.hh?ref_type=heads#L22) of the `porousmedium/2pnc` model (as the used 2p2c model is a special case of the 2pnc model) to see which value to set for the gas-phase (here: second phase of our fluidsystem).

Make sure your code is compiling and running. You can have a look at the results with ParaView. How do the mass or mole fractions of water in air change over time?

### Task B: Add output

In the next step, we want to add some output to the simulation. The standard method for providing simulation output for visualization is via a `VtkWriter`. These tools take the grid geometries of each domain, as well as the solutions and write spatial output that one can view in visualization tools such as ParaView.

Although this Vtk output is very useful, some output is more suited for other forms of visualization.
One example of a data output format are `.json` files, which can flexibly handle data of different types. In our case, this is helpful as we have both temporal and spatial data.
From `.json` files, data can be visualized using many different tools.
In this exercise, data exported to a `.json` output will be plotted using the matplotlib python library.

In some cases, it can be useful to understand fluxes across the interface for further analysis. Therefore, we evaluate the distribution of the water mass fluxes across the interface in this exercise. The results will vary spatially as well as over time.

__Task:__
* Have a look at the function `evaluateInterfaceFluxes` in the porous medium problem.
  Use the facilities therein to return the values of `massCouplingCondition` from the `couplingManager`
  for each coupling `scvf`. Multiply this with the relevant face areas, extrusion factor, molar mass, and seconds per day to get the flux in the units of  [mm/d].
* Set `[Problem.ExportFluxes] = true` to export the simulation data to a `.json`-file for this exercise.
* Use the python plotting script [`plotFluxes.py`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/models/plotFluxes.py?ref_type=heads) to visualize the flux distribution across the surface at different times.
  To read-in the data stored in the file `flux_models_coupling.json`, you can execute the script by
  ```bash
  python3 plotFluxes.py --json-file=flux_models_coupling.json
  ```
  >__Note:__ This script uses `matplotlib`, a very popular python based visualization library.

Compile and run the simulation and take a look at the results.

### Task C: Let it dry out

In this exercise we want to completely dry out the porous medium. To speed up the process, we start with an initial saturation of 0.1 instead of a fully water-saturated porous medium.

__Task:__
* Change the initial condition such that the simulation is started with a two-phase system.
* Set the initial saturation to $`S_\text{l} = 0.1`$.

If one wants to simulate the complete drying of a porous medium, the standard capillary pressure-saturation
relationships have to be regularized. If no regularization is used, then the capillary pressure would
approach infinity when the liquid saturation goes to zero. This means that water can flow to the
interface from any region of the porous medium and of course this poses numerical problems.
Therefore, the capillary pressure-saturation relationship has to be regularized for low saturations.
The regularization has a strong influence on how long liquid water is present at the interface, see
[Mosthaf (2014)](http://dx.doi.org/10.18419/opus-519). The regularization of the capillary pressure-saturation relationship with using the vanGenuchten model can be found in the file [dumux/material/fluidmatrixinteractions/2p/vangenuchten.hh](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/material/fluidmatrixinteractions/2p/vangenuchten.hh?ref_type=heads#L304).

__Task:__
* See how adapting the parameter for `VanGenuchtenPcLowSweThreshold` and `VanGenuchtenPcHighSweThreshold` affects the results.

The porous-medium model can now reach a liquid saturation of zero. As already explained above,
for this case the liquid saturation cannot serve as primary variable anymore. However,
manually adapting the primary variable states and values is inconvenient.
[Class et al. (2002)](http://dx.doi.org/10.1016/S0309-1708(02)00014-3)
describe an algorithm to switch the primary variables, if phases should appear or disappear during a simulation.

Now you are able to simulate a complete drying of the porous medium. Have a look the resulting liquid saturation distribution within the porous medium (with using ParaView).
