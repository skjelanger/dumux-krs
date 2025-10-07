# Exercise Coupling free flow/porous medium flow (DuMuX Course)

The aim of this exercise is to get familiar with setting up coupled free flow/porous medium flow problems.

## Problem setup

> __Note:__ The following problem setup holds for all sub-exercises 1-3.
>
The model domain consists of two non-overlapping two-dimensional subdomains.
Free flow is modeled in the upper subdomain, while the lower subdomain models flow within a porous medium.
Both single-phase flow and two-phase flow will be considered in the porous domain.

<figure>
    <center>
        <img src="../../slides/img/exercise_ffpm_setup.png" width="10%"/>
        <figcaption> <b> Fig.1 </b> - Setup of the coupled free-flow porous-medium domain.</figcaption>
    </center>
</figure>

## 0. Getting familiar with the code

* Navigate to the directory [`exercises/exercise-coupling-ff-pm`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm?ref_type=heads)

There are three sub folders (one for each sub-exercise): [`interface`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm/interface?ref_type=heads) (contains Exercise 1), [`models`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm/models?ref_type=heads) (contains Exercise 2) and [`turbulence`](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-coupling-ff-pm/turbulence?ref_type=heads()) (contains Exercise 3).

The folders are structured similarly as mentioned in previous exercises (e.g. [exercise-basic](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-basic/README.md)). The only difference is that now we introduce __one problem file for each subdomain__. Hence, we have a `freeflowsubproblem.hh` and a `porousmediumsubproblem.hh` to specify initial and boundary conditions related to the two subdomains.

In the following, we give a short overview of how the files change for a coupled free-flow porous medium problem ([properties](#properties), [main file](#main-file), [problem files](#problem-files)). Followed by [discretization and subdomain indices](#discretization-and-subdomain-indices).

### Properties:
Properties of each subdomain have to be specified in the _properties file_ (see e.g. [interface/properties.hh](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/properties.hh)). Hence, we introduce __one `TypeTag` for each subdomain__, e.g. `FreeflowOneP` and `PorousMediumFlowOneP`, to be able to distinguish properties related to the different subdomains.
```c++
// Create new type tags
namespace TTag {
struct FreeflowOneP { using InheritsFrom = std::tuple<NavierStokes, StaggeredFreeFlowModel>; };
struct PorousMediumFlowOneP { using InheritsFrom = std::tuple<OneP, CCTpfaModel>; };
} // end namespace TTag
```

The properties of the subdomains can then be specified using these `TypeTags`. For the subdomain problems this looks e.g. like this:
```c++
// Set the problem property
template<class TypeTag>
struct Problem<TypeTag, TTag::PorousMediumFlowOneP> { using type = Dumux::PorousMediumSubProblem<TypeTag>; };
template<class TypeTag>
struct Problem<TypeTag, TTag::FreeflowOneP> { using type = Dumux::FreeFlowSubProblem<TypeTag> ; };
```
Other properties are introduced similarly.
> __Reminder:__ An excercise related to the `properties.hh` file can be found in [exercise-properties](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-properties).
>

### Main file:
For the coupled setup we need to get properties (specified in `properties.hh`) related to each of the subproblems (free-flow or porous medium flow). `TypeTags` for both submodels are defined, `FreeflowTypeTag` and `PorousMediumTypeTag`. These `TypeTags` collect all of the properties associated with each subproblem.
```c++
    // Define the sub problem type tags
    using FreeflowTypeTag = Properties::TTag::FreeflowNC;
    using PorousMediumTypeTag = Properties::TTag::PorousMediumOnePNC;
```
As well, types such as __`GridManager`, `FVGridGeometry`, `Problem`,__ etc. have to be specified, intantiated and possibly initialized __for each of the submodels__.
For the `Problem`, we write e.g.
```c++
    // the problem (initial and boundary conditions)
    using FreeflowProblem = GetPropType<FreeflowTypeTag, Properties::Problem>;
    auto freeflowProblem = std::make_shared<FreeflowProblem>(freeflowFvGridGeometry, couplingManager);
    using PorousMediumProblem = GetPropType<PorousMediumTypeTag, Properties::Problem>;
    auto porousMediumProblem = std::make_shared<PorousMediumProblem>(porousMediumFvGridGeometry, couplingManager);
```

Since we use a monolithic coupling scheme, there is only __one `Assembler`__ and __one `NewtonSolver`__, which help to assemble and solve the full coupled problem.
> __Reminder:__ In the [exercise-mainfile](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-mainfile/README.md) the overall structure of a _main file_ was already introduced.
>

### Problem files:
The _problem files_ very much look like the "regular", uncoupled problem files seen in previous exercises, with the exception that they hold __a pointer to the `CouplingManager`__. E.g.
```c++
    FreeFlowSubProblem(std::shared_ptr<const FVGridGeometry> fvGridGeometry,std::shared_ptr<CouplingManager> couplingManager)
    : ParentType(fvGridGeometry, "Freeflow"),
    eps_(1e-6),
    couplingManager_(couplingManager)
    {
        //...
    }
```
This allows them to evaluate the coupling conditions and to exchange information between the coupled models.
The __coupling conditions__ are realized technically in terms of boundary conditions. For instance, in [interface/freeflowsubproblem.hh](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/blob/master/exercises/exercise-coupling-ff-pm/interface/freeflowsubproblem.hh), `CouplingNeumann` boundary conditions are set, which means that the free flow model evaluates the mass and momentum fluxes coming from the porous domain and uses these values as boundary conditions at the interface.
```c++
    BoundaryTypes boundaryTypes(const Element& element,
                                const SubControlVolumeFace& scvf) const
    {
        BoundaryTypes values;
        //...

        // coupling interface
        if(couplingManager().isCoupledEntity(CouplingManager::stokesIdx, scvf))
        {
            values.setCouplingNeumann(Indices::conti0EqIdx);
            values.setCouplingNeumann(Indices::momentumYBalanceIdx);
            values.setDirichlet(Indices::velocityXIdx); // assume no slip on interface
        }
        return values;
    }
```
> __Reminder:__ An excercise related to the `problem.hh` file can be found [excercise-basic](https://git.iws.uni-stuttgart.de/dumux-repositories/dumux-course/-/tree/master/exercises/exercise-basic).
>

### Discretization and subdomain indices:
We will use a __staggered grid__ (also called Marker-and-Cell method - MAC) to discretize the free-flow domain and a __cell-centered finite volume__ (CCFV) method for the porous medium domain. Keep in mind that the staggered grid implementation distinguishes between face variables (velocity components) and cell center variables (all other variables).
For this reason one distinguishes between `CouplingManager::stokesCellCenterIdx` and `CouplingManager::stokesFaceIdx` indices (see `main.cc`), while for the porous medium all variables can be accessed with `CouplingManager::darcyIdx`.

```c++
    // the indices
    constexpr auto freeflowCellCenterIdx = CouplingManager::stokesCellCenterIdx;
    constexpr auto freeflowFaceIdx = CouplingManager::stokesFaceIdx;
    constexpr auto porousMediumIdx = CouplingManager::darcyIdx;
```

> __Note:__ Certain checks are performed when combining different models, e.g., the fluid system has to be the same for both domains and the sub-control-volume faces at the interface have to match.
>

### Task:
Take a closer look at the above listed files before moving to the three exercises below.

## Sub-exercises

* [__Exercise 1:__ Changing the interface between the free- and the porous medium domain](./interface/README.md)
* [__Exercise 2:__ Changing the porous medium model](./models/README.md)
* [__Exercise 3:__ Introducing a turbulence model in the free flow domain](./turbulence/README.md)
