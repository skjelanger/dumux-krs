## 3. Use a turbulence model in the free flow domain
As in the [previous exercise](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm/models?ref_type=heads), we account for the gravity effect as well as solving for the transient problem hereafter.

Several RANS (Reynolds Averaged Navier Stokes) turbulence models are implemented in DuMu<sup>x</sup>.
This part of the exercise consists of the following steps:

* [__Task A:__](#task-a-use-a-k-omega-turbulence-model) replacing the Navier-Stokes model by the [K-Omega SST (shear stress transport) turbulence model](https://www.cfd-online.com/Wiki/SST_k-omega_model) of [Menter (1994)](https://doi.org/10.2514/3.12149), which is a two-equation RANS turbulence model.
* [__Task B:__](#task-b-perform-a-grid-convergence-study) refining the grid towards the interface (convergence study).

We will work with a `1p2cni/2p2cni` coupled problem, where `ni` stands for non-isothermal. All the prepared files can be found in the subfolder [`exercise-coupling-ff-pm/turbulence`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm/turbulence?ref_type=heads).

To save computation time, we use symmetric boundary conditions at the top boundary of our free flow domain. It enables us to only compute half the domain height instead of the whole cross-section of the channel. This is archieved by replacing all previous boundary conditions at the top with
```c++
values.setAllSymmetry();
```

In addition, the grid coordinates as well as the number of cells in y-direction in the [`params.input`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/turbulence/params.input?ref_type=heads) - file were adapted accordingly.

When visualizing the results in ParaView first apply the `Reflect` filter along the `Plane` `Y Max` to obtain the full free-flow domain.

### Task A: Use a $k$-$\omega$ turbulence model

>__Note:__ This task is quite long and will therefore be devided into several smaller subtasks. Once all subtasks are finished, the code should compile without errors.

#### Subtask A.1: Exchanging Navier-Stokes model for turbulence model
For using the compositional $k$-$\omega$ turbulence model, the following header files need to be included in properties file ([`properties.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/turbulence/properties.hh?ref_type=heads)):
```c++
#include <dumux/freeflow/compositional/sstncmodel.hh>
```
and in free-flow problem file ([`freeflowsubproblem.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/turbulence/freeflowsubproblem.hh?ref_type=heads)):
```c++
#include <dumux/freeflow/turbulenceproperties.hh>
#include <dumux/freeflow/rans/twoeq/sst/problem.hh>
#include <dumux/freeflow/rans/boundarytypes.hh>
```

The includes for the NavierStokesNC model and the NavierStokesProblem are no longer needed and can be removed.

__Task:__ 
* Include the above header files and remove the Navier-Stokes model specific includes.
* Make sure your free flow problem inherits from the correct parent type:
  * Change the entry in the `FreeflowModel` definition accordingly to  a multi-component non-isothermal K-Omega SST model in the properties file,
  * Adapt the inheritance of the problem class in problem file (Use `RANSProblem<TypeTag>` rather than `NavierStokesStaggeredProblem<TypeTag>`).
* Make sure that the alias `BoundaryTypes` uses the new boundary types for the RANS model (as included by the respective header above) instead of `NavierStokesBoundaryTypes`.
  > __Hint:__ Have a look in the file `dumux/freeflow/rans/boundarytypes.hh` to find the name and template parameters of the the new boundary type class.

#### Subtask A.2: Defining location for wall boundaries
Here, the turbulent free flow is wall-bounded, meaning shear stress and turbulence in the flow develop primarily due to the walls.
The porous medium (lower boundary of the free-flow domain) acts here as a wall.
Within the free-flow problem the location of boundaries representing walls need to be defined.

__Task:__
* Set wall boundary conditions for the lower boundary of the free-flow domain with
  ```c++
    values.setWall();
  ```

#### Subtask A.3: Initializing turbulence specific properties
With the locations of the wall designated, and the problem initialized, a series of constant spatial properties,
in particular the distance to the nearest wall from each cell center, should be initialized.

In addition, there is also a non-local solution-dependent aspect of the turbulence models which is to be updated at the end of each time step.
An example of this is a stencil extended velocity gradient, and other flow properties in relation to the wall.

__Task:__
* Initialize the turbulence specific properties within the main file:
  * Initialize the constant properties using
    ```c++ 
    updateStaticWallProperties()
    ```
  * Analogously, initialize (right after the initialization of the const properties and still before the time loop) and update (within the time loop) the non-constant properties using
    ```c++
    updateDynamicWallProperties(freeflowSol)
    ```
  > __Note:__ both functions are  member functions of the free-flow problem and  can be found in `dumux/freeflow/rans/twoeq/sst/problem.hh`.

#### Subtask A.4: Setting boundary and initial conditions for turbulence variables
In addition to designating the locations of walls, additional boundary conditions and initial conditions need to be set for the two new primary variables, the turbulent kinetic energy $k$ and the  specific tubulent dissipation rate/turbulence frequency $\omega$.

__Task:__
* Set both variables ($k$ and $\omega$) on all free-flow domain boundaries to be Dirichlet, except for the right boundary, which should have outflow conditions. 
  > __Hint:__ The name of the indices for $k$ and $\omega$, that have to be used for setting the boundary conditions types, can be found in [`dumux/freeflow/rans/twoeq/indices.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/releases/3.10/dumux/freeflow/rans/twoeq/indices.hh?ref_type=heads).
* Set both variables ($k$ and $\omega$) to 0 at the lower wall within the Dirichlet function for sub-control volume faces (scvf).
  
Moreover, Dirichlet cell constraints for the dissipation or $\omega$ variable will be set for all wall adjacent cells.
This is done in the `isDirichletCell` function, as well as the `dirichlet` function already, and requires no further changes.

For the initial conditions, Reynolds number specific base conditions should be applied everywhere.
In the problem constructor, the necessary terms are calculated.

__Task:__
* Uncomment the code in the problem constructor calculating the terms for the initial conditions.
  >__Note:__ the variables `turbulentKineticEnergy_` and `dissipation_` are not yet calculated. This needs to be addressed in the next step.
* Search in the file [`dumux/freeflow/turbulenceproperties.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/releases/3.10/dumux/freeflow/turbulenceproperties.hh?ref_type=heads) for appropriate functions to calculate `turbulentKineticEnergy_` and `dissipation_`. Make sure to use the right parameters.
* Apply the `turbulentKineticEnergy_` and `dissipation_` variables to their primary variables in the initial state for all spatial locations.

#### Subtask A.5: Final steps
Before we can have a look at our results, we need to do the following steps:

__Task:__
* Make sure to include the parameter `Rans.IsFlatWallBounded` in your input file and set this parameter to `true`.
* Compile and run your new coupled problem 
* Take a look at the results in ParaView.

In addition to the standard variables and parameters, you can now analyze turbulence model specific quantities
(e.g. the turbulent viscosity $`\nu_\textrm{t}`$ or the turbulent diffusivity $`D_\textrm{t}`$) for the free flow domain.
In ParaView you may compare the magnitude of $`D`$ and $`D_\textrm{t}`$ to see where the transport is affected by turbulence.
The result for the turbulent diffusivity should look like this:

![](../../../slides/img/exercise_ffpm_turb_diffusivity.png)


### Task B: Perform a grid convergence study

We will refine the grid now in order to better resolve the processes at the coupling interface.
Since not much is happening at the upper and lower boundaries of the whole domain, we want to keep the resolution low in these areas to save some computation time.

A grid refinement towards the interface is called _grading_, as we have already seen in the [grids exercise](../exercise-grids/README.md).

__Task:__ 
* For the grid convergence study, run various simulations with the following grading parameters:
  ```c++
  * [Freeflow.Grid] Grading1 = 1.2, [PorousMedium.Grid] Grading1 = -1.2
  * [Freeflow.Grid] Grading1 = 1.3, [PorousMedium.Grid] Grading1 = -1.3
  * [Freeflow.Grid] Grading1 = 1.4, [PorousMedium.Grid] Grading1 = -1.4
  * [Freeflow.Grid] Grading1 = 1.5, [PorousMedium.Grid] Grading1 = -1.5
  * [Freeflow.Grid] Grading1 = 1.6, [PorousMedium.Grid] Grading1 = -1.6
  ```
* Compare the velocity profiles, $v_x(y)$, within ParaView. Use e.g. the tool `PlotOverLine` in ParaView to plot the velocity in $x$-direction ($v_x$) over the outlet on the right-hand side. After choosing `PlotOverLine` make sure to give the `Point 1` as the lower right coordinate, `(0.25, 0.25, 0)`, and the `Point 2` as the upper right coordinate, `(0.25, 0.5, 0)`, to define the line at the outlet. Apply this and choose to only visualize `velocity_gas(m/s)_X`. You can do this for all your refinements and plot them in the same diagram to compare.

> __Hint:__ By changing the output name of your simulation (`Problem.Name`) for each grading factor, you avoid overwriting your `.vtu` and `.pvd` files of the previous simulation runs.

> __Hint:__ Check the first lines of the terminal output to see how the grading factors change the height of your grid cells. Additionally, you can see the discretization grid in ParaView by choosing `Surface With Edges` instead of `Surface` in the toolbar.
