## 1. Changing the interface

In this part of the exercise, a simple coupled system consisting of a one-phase (1p) free flow and a one-phase flow in a porous medium is set up.
A pressure gradient is applied to the free flow domain from left to right, while at the top of the free-flow we have a non-permeable wall with no-slip boundary conditions. In the porous medium, we assume no-flow across the domain boundaries (left, bottom and right boundary). At the interface we assume a no-slip condition.
This leads to the following velocity distribution in the coupled system:

![](../../../slides/img/exercise_ffpm_original_velocity_distribution_horizontal.png)

In this exercise, we neglect the influence of gravity and only solve for the stationary problem.

You can also compile and run the test without changing anything yet and investigate the above mentioned velocity distribution with ParaView.

This exercise consists of the following tasks:
* [__Task A:__](#task-a-include-slip-condition) We will introduce the Beavers-Joseph-Saffman condition as an interface condition for the tangential momentum transfer.
* [__Task B:__](#task-b-change-the-shape-of-interface) We change the flat interface between the two domains to a wave-shaped one.

> __Note:__ From Task B onward, the module `dune-subgrid` is required which is not part of the dune core modules, it needs to be installed separately. If you installed `dumux-course` via the installscript, all necessary modules have already been installed. If not, then do the following to install it:
>* In the terminal, navigate to the parent folder of `dumux-course` (called e.g. `DUMUX`)
>* Run: 
>```bash
>python3 dumux/bin/installexternal.py dune-subgrid
>./dune-common/bin/dunecontrol bexec rm -r CMakeFiles CMakeCache.txt
>./dune-common/bin/dunecontrol --opts=./dumux/cmake.opts all
>```

### Task A: Include slip-condition

At the moment, the velocity component tangential to the interface gets a no-slip condition.
Here, we want to implement the Beavers-Joseph-Saffman slip condition at the interface, which is a special case  of the Beavers-Joseph condition

$`\frac{\partial v^\mathrm{ff}_x}{\partial y} = \frac{\alpha}{\sqrt K} (v_x^\mathrm{ff} - v_x^\mathrm{pm})\quad`$ at $`\quad y=0`$,

assuming a zero porous medium velocity, $`\quad v_x^\mathrm{pm}=0`$.
> __Note__: In DuMuX, zero porous medium velocity is assumed by default for the Beaver-Joseph condition.

__Task:__ 
* Replace the no-slip condition at the interface in the free-flow domain with a Beavers-Joseph-Saffman (BJS) boundary condition for the respective momentum balance.
    >__Hint:__ The exact name of the boundary condition can be found in [`dumux/freeflow/navierstokes/boundarytypes.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/freeflow/navierstokes/boundarytypes.hh?ref_type=heads). Make also sure to use the right equation index for setting the BJS boundary condition.

To check if the simulation behaves as expected, we can compare the velocity profile $`v_x(y)`$ with the analytical solution provided by [Beavers and Joseph (1967)](https://doi.org/10.1017/S0022112067001375).
The analytical solution is hereby added to the output in [`main.cc`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/main.cc?ref_type=heads) by
```cpp
freeflowVtkWriter.addField(freeflowProblem->getAnalyticalVelocityX(), "analyticalV_x");
```

After re-compiling and re-running the executable, we should be able to see also the analytical solution of $`v_x`$ in the free flow domain.

__Task:__ 
* Adapt the grid resolution in the input file if needed to resolve the velocity profile.
    > __Note:__ In ParaView you can e.g. use the tool `PlotOverLine` to plot the velocity in $x$-direction ($v_x$) over the y-Axis (e.g. at the outlet or the middle of the domain).

### Task B: Change the shape of interface

Now we want to include a non-flat interface between the two domains. For this, we use [dune-subgrid](https://doi.org/10.1007/s00607-009-0067-2) to construct two grids for the two domains from one common host grid. Thus, for the following tasks dune-subgrid needs to be correctly installed.
Our host grid will be YaspGrid (`Dune::YaspGrid<2, Dune::TensorProductCoordinates<double, dim> >`) and the bounds and resolution of the grid will be set in the [`params.input`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/params.input?ref_type=heads) file under the group `[Grid]`. This host grid, along with `elementSelector` functions defining some spatial cut of this domain, are passed to the grid manager to create each subdomain grid.

In the main file we will instantiate a host grid and define two helper lambda functions, `elementSelectorFreeflow` and `elementSelectorPorousMedium`, that are used to choose elements from the host grid for the respective sub grid.
Here, we want to split the domain in two halves, separated by a sinusoidal interface:
$`y_{\mathrm{interface}} = A \sin\left((x-x_0)\frac{2\pi}{L}\right) + y_0`$, 
where $A$ is the amplitude, $x_0$ is the offset in $x$-direction, $L$ is the scaling factor and $y_0$ is the baseline of the interface.

__Task:__ 
* Search for `TODO: dumux-course-task 1.B` in the main file [`interface/main.cc`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/main.cc?ref_type=heads). 
* Comment out the first code block and uncomment the second to instantiate the host grid. 
* Implement the condition for the two element selectors by using the parameters defined in the [`interface/params.input`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/params.input?ref_type=heads) file under the group `[Grid]` (make the necessary changes in the input file).
  >__Hint:__ You can get the coordinates (x and y) of an element from `element.geometry().center()`.
* Further, initialize the sub grids in the main file by passing the right arguments to the `init()` function.
  >__Hint:__ To find the needed parameters of the init function, take a look at the header file [`dumux/io/grid/gridmanager_sub.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/io/grid/gridmanager_sub.hh?ref_type=heads).
* Make sure that you include the header of the sub-grid manager ([`dumux/io/grid/gridmanager_sub.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux/-/blob/master/dumux/io/grid/gridmanager_sub.hh?ref_type=heads)) in the main file  and adapt the `Grid` property in the properties file accordingly.

The problem should now compile. However, a runtime error occurs due to the coupling conditions.
So far, we assumed a flat interface, therefore the normal momentum coupling condition

 $`[\sigma \cdot \mathbf{n}]^{FF} = p^{PM}`$

was always set for a fixed $`\mathbf{n} = (0,1)^T`$. We need to account however for the curvature of the interface.

__Task:__ 
* Use the function `directionIndex()` of the subcontrol volume face (`scvf`) to determine the normal and tangential direction of the interface.
* Change the Neumann coupling condition and the slip condition in the [`freeflowsubproblem.hh`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/freeflowsubproblem.hh?ref_type=heads) accordingly.

Recompile and rerun to check if the final result looks something like this:

![](../../../slides/img/exercise_ffpm_wave_interface.png)

__Extra task:__
Rather than enforcing a pressure difference across the domain, an inflow velocity profile could be set, e.g. a parabolic profile
$`v_x(y) = 10^{-6}\left(y-y_{\mathrm{min}}\right) \left(y_{\mathrm{max}}-y\right)`$

* What changes to the left boundary conditions in the free-flow domain would you make to introduce this?
* What conditions can be enforced on the right boundary?
