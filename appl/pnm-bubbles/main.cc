// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.
//
/*!
 * \file
 * \brief Pore-network model with discrete bubbles.
 *
 * \details Runs the two-phase continuum solve and discrete-bubble tracker in
 * a coupled time loop. It controls nonlinear and coupling retries, invasion
 * state, adaptive time stepping, CSV/VTK output, gas-balance accounting, and
 * optional steady-state detection.
 */
#include <config.h>

#include <ctime>
#include <iostream>

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/timer.hh>
#include <dune/grid/io/file/dgfparser/dgfexception.hh>
#include <dune/grid/io/file/vtk.hh>

#include <dumux/assembly/fvassembler.hh>
#include <dumux/common/initialize.hh>
#include <dumux/common/properties.hh>
#include <dumux/common/parameters.hh>
#include <dumux/common/dumuxmessage.hh>
#include <dumux/io/grid/porenetwork/gridmanager.hh>
#include <dumux/linear/istlsolvers.hh>
#include <dumux/linear/linearsolvertraits.hh>
#include <dumux/linear/linearalgebratraits.hh>
#include <dumux/porenetwork/common/pnmvtkoutputmodule.hh>
#include "newtonsolver.hh"
#include "properties.hh"

#include <dumux/discretization/extrusion.hh>
#include <dumux/porenetwork/common/boundaryflux.hh>
#include <dumux/assembly/fvlocalresidual.hh>

#include <array>
#include <cstdint>
#include <type_traits>
#include <iomanip>
#include <limits>
#include <sstream>

#include "particles.hh"
#include "porebody-logger.hh"
#include "bubble-event-logger.hh"

namespace {
// Mass-balance debug helper (only fluxes at final state)
template<class TypeTag>
void printMassBalance(const Dumux::GetPropType<TypeTag, Dumux::Properties::Problem>& problem,
                      const Dumux::GetPropType<TypeTag, Dumux::Properties::GridVariables>& gridVariables,
                      const Dumux::GetPropType<TypeTag, Dumux::Properties::SolutionVector>& x)
{
    using Dumux::GetPropType;

    using FluidSystem   = GetPropType<TypeTag, Dumux::Properties::FluidSystem>;
    using GridVariables = GetPropType<TypeTag, Dumux::Properties::GridVariables>;
    using SolutionVector= GetPropType<TypeTag, Dumux::Properties::SolutionVector>;
    using LocalResidual = Dumux::FVLocalResidual<TypeTag>;

    enum {
        wPhaseIdx = FluidSystem::phase0Idx,
        nPhaseIdx = FluidSystem::phase1Idx
    };

    const auto& mpiHelper = Dune::MPIHelper::instance();

    // Local residual *without* time loop → treated as stationary
    LocalResidual localResidual(&problem);
    Dumux::PoreNetwork::BoundaryFlux<GridVariables, LocalResidual, SolutionVector>
        bf(gridVariables, localResidual, x);

    // coord = 2 -> z direction
    auto topFlux    = bf.getFlux("max", /*coord=*/2, /*verbose=*/false);
    auto bottomFlux = bf.getFlux("min", /*coord=*/2, /*verbose=*/false);

    if (mpiHelper.rank() == 0)
    {
        std::cout << "\n==============================================\n";
        std::cout << "Top boundary non-wetting flux: "  << topFlux[nPhaseIdx] << " kg/s\n";
        std::cout << "Top boundary wetting flux: "      << topFlux[wPhaseIdx] << " kg/s\n";
        std::cout << "Bottom boundary non-wetting flux: "   << bottomFlux[nPhaseIdx] << " kg/s\n";
        std::cout << "Bottom boundary   wetting flux: "     << bottomFlux[wPhaseIdx] << " kg/s\n";
        std::cout << "==============================================\n";
    }
}

template<class TypeTag>
std::array<double, 2> topBoundaryFlux(
    const Dumux::GetPropType<TypeTag, Dumux::Properties::Problem>& problem,
    const Dumux::GetPropType<TypeTag, Dumux::Properties::GridVariables>& gridVariables,
    const Dumux::GetPropType<TypeTag, Dumux::Properties::SolutionVector>& x)
{
    using Dumux::GetPropType;

    using FluidSystem    = GetPropType<TypeTag, Dumux::Properties::FluidSystem>;
    using GridVariables  = GetPropType<TypeTag, Dumux::Properties::GridVariables>;
    using SolutionVector = GetPropType<TypeTag, Dumux::Properties::SolutionVector>;
    using LocalResidual  = Dumux::FVLocalResidual<TypeTag>;

    LocalResidual localResidual(&problem);

    Dumux::PoreNetwork::BoundaryFlux<GridVariables, LocalResidual, SolutionVector>
        bf(gridVariables, localResidual, x);

    auto topFlux = bf.getFlux("max", 2, false);

    return {
        topFlux[FluidSystem::phase0Idx],
        topFlux[FluidSystem::phase1Idx]
    };
}

template<class TypeTag, class Scalar>
void printDarcyPermeability(
    const Dumux::GetPropType<TypeTag, Dumux::Properties::Problem>& problem,
    const Dumux::GetPropType<TypeTag, Dumux::Properties::GridVariables>& gridVariables,
    const Dumux::GetPropType<TypeTag, Dumux::Properties::SolutionVector>& x,
    Scalar pressureDrop,
    Scalar sampleLength,
    Scalar crossSectionalArea,
    Scalar liquidDensity,
    Scalar liquidDynamicViscosity)
{
    using Dumux::GetPropType;

    using FluidSystem = GetPropType<TypeTag, Dumux::Properties::FluidSystem>;
    using GridVariables = GetPropType<TypeTag, Dumux::Properties::GridVariables>;
    using SolutionVector = GetPropType<TypeTag, Dumux::Properties::SolutionVector>;
    using LocalResidual = Dumux::FVLocalResidual<TypeTag>;

    LocalResidual localResidual(&problem);
    Dumux::PoreNetwork::BoundaryFlux<GridVariables, LocalResidual, SolutionVector>boundaryFlux(gridVariables, localResidual, x);

    const auto topFlux = boundaryFlux.getFlux("max", 2, false);
    const auto bottomFlux = boundaryFlux.getFlux("min", 2, false);
    const Scalar topLiquidMassFlux = topFlux[FluidSystem::phase0Idx];
    const Scalar bottomLiquidMassFlux = bottomFlux[FluidSystem::phase0Idx];

    // BoundaryFlux is outward-positive: bottom-to-top flow therefore has a
    // positive top flux and a negative bottom flux.
    const Scalar liquidVolumeRate = std::abs(topLiquidMassFlux) / liquidDensity;
    const Scalar darcyVelocity = liquidVolumeRate / crossSectionalArea;
    const Scalar permeability = liquidDynamicViscosity * darcyVelocity * sampleLength / pressureDrop;
    const Scalar fluxScale = std::max(std::abs(topLiquidMassFlux), std::abs(bottomLiquidMassFlux));
    const Scalar relativeFluxImbalance = fluxScale > 0.0
        ? std::abs(topLiquidMassFlux + bottomLiquidMassFlux) / fluxScale
        : std::numeric_limits<Scalar>::infinity();
    constexpr Scalar squareMetersPerMilliDarcy = 9.869233e-16;

    if (Dune::MPIHelper::instance().rank() == 0)
    {
        std::cout << std::setprecision(12)
                  << "\n========== DARCY PERMEABILITY ==========\n"
                  << "Flow direction:                 bottom -> top (z)\n"
                  << "Pressure drop:                  " << pressureDrop << " Pa\n"
                  << "Sample length:                  " << sampleLength << " m\n"
                  << "Cross-sectional area:           " << crossSectionalArea << " m^2\n"
                  << "Top liquid mass flux:           " << topLiquidMassFlux << " kg/s\n"
                  << "Bottom liquid mass flux:        " << bottomLiquidMassFlux << " kg/s\n"
                  << "Relative boundary-flux error:   " << relativeFluxImbalance << "\n"
                  << "Liquid volume rate:             " << liquidVolumeRate << " m^3/s\n"
                  << "Darcy velocity:                 " << darcyVelocity << " m/s\n"
                  << "Intrinsic permeability:         " << permeability << " m^2\n"
                  << "Intrinsic permeability:         " << permeability/squareMetersPerMilliDarcy << " mD\n"
                  << "Darcy law: k = mu * Q * L / (A * delta_p)\n"
                  << "========================================\n";
    }
}

struct InvasionSignature
{
    std::size_t count = 0;
    std::uint64_t hash = 1469598103934665603ull;

    bool operator!=(const InvasionSignature& other) const
    {
        return count != other.count || hash != other.hash;
    }
};

} // end anonymous namespace


int main(int argc, char** argv)
{
    using namespace Dumux;

    using TypeTag = Properties::TTag::DrainageProblem;
    using Indices = typename GetPropType<TypeTag, Properties::ModelTraits>::Indices;

    // maybe initialize MPI and/or multithreading backend
    Dumux::initialize(argc, argv);
    const auto& mpiHelper = Dune::MPIHelper::instance();

    // print dumux start message
    if (mpiHelper.rank() == 0)
        DumuxMessage::print(/*firstCall=*/true);

    ////////////////////////////////////////////////////////////
    // parse the command line arguments and input file
    ////////////////////////////////////////////////////////////

    // parse command line arguments
    Parameters::init(argc, argv);

    //////////////////////////////////////////////////////////////////////
    // try to create a grid (from the given grid file or the input file)
    /////////////////////////////////////////////////////////////////////

    using GridManager = Dumux::PoreNetwork::GridManager<3>;
    GridManager gridManager;
    gridManager.init();

    // we compute on the leaf grid view
    const auto& leafGridView = gridManager.grid().leafGridView();
    auto gridData = gridManager.getGridData();

    // create the finite volume grid geometry
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    auto gridGeometry = std::make_shared<GridGeometry>(leafGridView, *gridData);

    // the spatial parameters
    using SpatialParams = GetPropType<TypeTag, Properties::SpatialParams>;
    auto spatialParams = std::make_shared<SpatialParams>(gridGeometry);

    // the problem (boundary conditions)
    using Problem = GetPropType<TypeTag, Properties::Problem>;
    auto problem = std::make_shared<Problem>(gridGeometry, spatialParams);
    problem->resizeParticleAdvectionFluxCache(leafGridView.size(0));

    // the solution vector
    using GridView = typename GridGeometry::GridView;
    using SolutionVector = GetPropType<TypeTag, Properties::SolutionVector>;
    SolutionVector x(leafGridView.size(GridView::dimension));
    problem->applyInitialSolution(x);
    auto xOld = x;

    // the grid variables
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using GridVariables = GetPropType<TypeTag, Properties::GridVariables>;
    auto gridVariables = std::make_shared<GridVariables>(problem, gridGeometry);
    gridVariables->init(x);

    // find and store throat lengths and pore to pore distances for later use in the particle model
    std::vector<Scalar> throatLength(leafGridView.size(0), 0.0);
    std::vector<Scalar> poreToPoreDistance(leafGridView.size(0), 0.0);
    std::vector<Scalar> throatArea(leafGridView.size(0), 0.0);
    {
        const auto& curGridVolVars = gridVariables->curGridVolVars();
        const auto& gridFluxVarsCache = gridVariables->gridFluxVarsCache();

        auto fvGeometry = localView(*gridGeometry);
        auto elemVolVars = localView(curGridVolVars);
        auto elemFluxVarsCache = localView(gridFluxVarsCache);

        for (const auto& element : elements(leafGridView))
        {
            const auto throatIdx = gridGeometry->elementMapper().index(element);

            fvGeometry.bind(element);
            elemVolVars.bind(element, fvGeometry, x);
            elemFluxVarsCache.bind(element, fvGeometry, elemVolVars);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (scvf.boundary())
                    continue;

                const auto& cache = elemFluxVarsCache[scvf];

                throatLength[throatIdx] = cache.throatLength();
                poreToPoreDistance[throatIdx] = cache.poreToPoreDistance();
                throatArea[throatIdx] = scvf.area();

                if (throatLength[throatIdx] <= 0.0 || poreToPoreDistance[throatIdx] <= 0.0 || throatArea[throatIdx] <= 0.0)
                    DUNE_THROW(Dune::InvalidStateException, "Invalid throat geometry from flux cache");
                break;
            }
        }
    }

    // time loop parameters
    const auto tEnd = getParam<Scalar>("TimeLoop.TEnd");
    const auto maxDt = getParam<Scalar>("TimeLoop.MaxTimeStepSize");
    const auto minDt = getParam<Scalar>("TimeLoop.minDt");
    auto dt = getParam<Scalar>("TimeLoop.DtInitial");

    const bool calculatePermeability = getParam<bool>("Permeability.Enable", false);
    Scalar permeabilitySampleLength = 0.0;
    Scalar permeabilityCrossSectionalArea = 0.0;
    Scalar permeabilityPressureDrop = 0.0;
    Scalar permeabilityLiquidDensity = 0.0;
    Scalar permeabilityLiquidDynamicViscosity = 0.0;
    if (calculatePermeability)
    {
        permeabilitySampleLength = getParam<Scalar>("Permeability.SampleLength");
        permeabilityCrossSectionalArea = getParam<Scalar>("Permeability.CrossSectionalArea");
        permeabilityPressureDrop = getParam<Scalar>("Problem.PressureGradient");
        permeabilityLiquidDensity = getParam<Scalar>("1.Component.LiquidDensity");
        permeabilityLiquidDynamicViscosity = getParam<Scalar>("1.Component.LiquidDynamicViscosity");

        if (permeabilitySampleLength <= 0.0 || permeabilityCrossSectionalArea <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "Permeability.SampleLength and CrossSectionalArea must be positive");
        if (permeabilityPressureDrop <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "Problem.PressureGradient must be positive in permeability mode");
        if (permeabilityLiquidDensity <= 0.0 || permeabilityLiquidDynamicViscosity <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "Liquid density and dynamic viscosity must be positive in permeability mode");
        if (getParam<bool>("Problem.EnableGravity"))
            DUNE_THROW(Dune::InvalidStateException, "Problem.EnableGravity must be false for the pressure-driven permeability calculation");
        if (getParam<Scalar>("Problem.OxygenFlux") != 0.0 || getParam<bool>("Particles.ActivateParticlesAtInlet"))
            DUNE_THROW(Dune::InvalidStateException, "Permeability mode requires zero OxygenFlux and disabled particle injection");
    }

    const bool steadyStateEnable = getParam<bool>("SteadyState.Enable");
    Scalar steadyMinTime = 0.0;
    Scalar steadyBalanceWindowTime = 0.0;
    Scalar steadyFluxTolerance = 0.0;
    Scalar steadyGasVolumeTolerance = 0.0;
    Scalar steadyFullyWettingSnTolerance = 0.0;
    bool steadyStopWhenReached = false;

    if (steadyStateEnable)
    {
        steadyMinTime = getParam<Scalar>("SteadyState.MinTime");
        steadyBalanceWindowTime = getParam<Scalar>("SteadyState.BalanceWindowTime", 10.0);
        steadyFluxTolerance = getParam<Scalar>("SteadyState.FluxTolerance");
        steadyGasVolumeTolerance = getParam<Scalar>("SteadyState.GasVolumeTolerance", steadyFluxTolerance);
        steadyFullyWettingSnTolerance = getParam<Scalar>("SteadyState.FullyWettingSnTolerance", 1e-8);
        // Accept the legacy stop flag for old inputs; there is always only one window.
        steadyStopWhenReached = getParam<bool>("SteadyState.StopWhenReached",
            getParam<bool>("SteadyState.StopAfterMeasurement", true));

        if (steadyBalanceWindowTime <= 0.0)
            DUNE_THROW(Dune::InvalidStateException, "SteadyState.BalanceWindowTime must be greater than zero");
        if (steadyFluxTolerance < 0.0 || steadyGasVolumeTolerance < 0.0)
            DUNE_THROW(Dune::InvalidStateException, "Steady-state tolerances must be non-negative");
        if (steadyFullyWettingSnTolerance < 0.0 || steadyFullyWettingSnTolerance >= 1.0)
            DUNE_THROW(Dune::InvalidStateException, "SteadyState.FullyWettingSnTolerance must be in [0, 1)");
    }

    const bool debugFluxOutput = getParam<bool>("Output.DebugFluxOutput");
    const bool debugCoupling = getParam<bool>("Output.DebugCoupling");
    const bool debugDissolution = getParam<bool>("Output.DebugDissolution", debugCoupling);

    // check if we are about to restart a previously interrupted simulation
    Scalar restartTime = 0;
    if (Parameters::getTree().hasKey("Restart") || Parameters::getTree().hasKey("TimeLoop.Restart"))
        restartTime = getParam<Scalar>("TimeLoop.Restart");

    // initialize the vtk output module
    using IOFields = GetPropType<TypeTag, Properties::IOFields>;
    PoreNetwork::VtkOutputModule<GridVariables, GetPropType<TypeTag, Properties::FluxVariables>, SolutionVector> vtkWriter(*gridVariables, x, problem->name());
    IOFields::initOutputModule(vtkWriter); //! Add model specific output fields

    // assemble graviy vector and bubble storage and add them to vtk
    using GravityVector  = Dune::FieldVector<Scalar, GridView::dimensionworld>;
    std::vector<GravityVector> gravityField(gridGeometry->numDofs(), GravityVector(0.0));
    vtkWriter.addField(gravityField, "GravityField", Dumux::Vtk::FieldType::vertex);
    std::vector<Scalar> bubbleVolumeField(gridGeometry->numDofs(), 0.0);
    vtkWriter.addField(bubbleVolumeField, "bubbleVolumeInPore", Dumux::Vtk::FieldType::vertex);
    std::vector<Scalar> bubbleVolumeExceedsPoreVolumeField(gridGeometry->numDofs(), 0.0);
    vtkWriter.addField(bubbleVolumeExceedsPoreVolumeField, "bubbleVolumeExceedsPoreVolume", Dumux::Vtk::FieldType::vertex);

    for (const auto& v : vertices(leafGridView)) {
        const auto dof = gridGeometry->vertexMapper().index(v);
        const auto& xg = v.geometry().center();
        gravityField[dof] = problem->spatialParams().gravity(xg);
        bubbleVolumeField[dof] = problem->bubbleVolumeInPore(dof);
    }

    std::vector<Scalar> poreInvadedField(gridGeometry->numDofs(), 0.0);
    vtkWriter.addField(poreInvadedField, "poreInvaded", Dumux::Vtk::FieldType::vertex);

    const auto& inv = gridVariables->gridFluxVarsCache().invasionState();
    for (const auto& v : vertices(leafGridView))
    {
        const auto dof = gridGeometry->vertexMapper().index(v);

        bool invaded = false;

        for (const auto& element : elements(leafGridView))
        {
            const auto throatIdx = gridGeometry->elementMapper().index(element);

            if (problem->poreDofIdxS0(throatIdx) == dof ||
                problem->poreDofIdxS1(throatIdx) == dof)
            {
                if (inv.invaded(element))
                {
                    invaded = true;
                    break;
                }
            }
        }

        poreInvadedField[dof] = invaded ? 1.0 : 0.0;
    }

    vtkWriter.write(0.0);

    // instantiate time loop
    auto timeLoop = std::make_shared<TimeLoop<Scalar>>(restartTime, dt, tEnd);
    timeLoop->setMaxTimeStepSize(maxDt);

    // the assembler with time loop for instationary problem
    using Assembler = FVAssembler<TypeTag, DiffMethod::numeric>;
    auto assembler = std::make_shared<Assembler>(problem, gridGeometry, gridVariables, timeLoop, xOld);

    // the linear solver
    using LinearSolver = UMFPackIstlSolver<SeqLinearSolverTraits, LinearAlgebraTraitsFromAssembler<Assembler>>;
    auto linearSolver = std::make_shared<LinearSolver>();

    // the non-linear solver
    using NewtonSolver = PoreNetwork::TwoPNewtonSolverKRS<Assembler, LinearSolver>;
    NewtonSolver nonLinearSolver(assembler, linearSolver);

    // --- Particle setup ---
    // Construct particle algorithm (saving the pointer)
    auto particleAlgorithm =
        std::make_shared<ParticleAlgorithm<GridGeometry, SpatialParams, Problem>>(
            gridGeometry, spatialParams, problem
        );

    particleAlgorithm->setInvadedCallback([&](std::size_t elementIdx) -> bool
    {
        const auto& inv = gridVariables->gridFluxVarsCache().invasionState();

        const auto elem = gridGeometry->element(elementIdx);
        return inv.invaded(elem);
    });

    std::vector<std::array<std::size_t, 2>>globalDofForLocal(leafGridView.size(0));
    std::vector<Scalar>poreVolume(gridGeometry->numDofs());
    auto fvGeometry = localView(*gridGeometry);
    for (const auto& element : elements(leafGridView))
    {
        const auto throatIdx = gridGeometry->elementMapper().index(element);
        fvGeometry.bind(element);

        for (const auto& scv : scvs(fvGeometry))
        {
            globalDofForLocal[throatIdx][scv.localDofIndex()] = scv.dofIndex();
            // A pore is represented by one SCV contribution for every
            // incident throat. Sum them to recover the complete pore volume.
            poreVolume[scv.dofIndex()] += scv.volume();
        }
    }

    particleAlgorithm->setGetPoreGasInfoCallback([&](std::size_t throatIdx, std::size_t localDofIdx)
    {
        const auto dofIdx = globalDofForLocal[throatIdx][localDofIdx];
        return std::make_tuple(x[dofIdx][Indices::saturationIdx], poreVolume[dofIdx]);
    });

    // Dissolution capacity uses the accepted beginning-of-step state so it
    // remains fixed while the inner coupling iterations run.
    particleAlgorithm->setGetAcceptedPoreGasInfoCallback([&](std::size_t throatIdx, std::size_t localDofIdx)
    {
        const auto dofIdx = globalDofForLocal[throatIdx][localDofIdx];
        return std::make_tuple(xOld[dofIdx][Indices::saturationIdx], poreVolume[dofIdx]);
    });

    particleAlgorithm->setThroatLengthCallback(
        [&throatLength](std::size_t throatIdx)
        {
            return throatLength[throatIdx];
        }
    );

    particleAlgorithm->setPoreToPoreDistanceCallback(
        [&poreToPoreDistance](std::size_t throatIdx)
        {
            return poreToPoreDistance[throatIdx];
        }
    );

    particleAlgorithm->setThroatPressureDropCallback(
        [&](std::size_t throatIdx)
        {
            const auto poreS0 = problem->poreDofIdxS0(throatIdx);
            const auto poreS1 = problem->poreDofIdxS1(throatIdx);

            // Positive pressure drop drives from S0 -> S1.
            return x[poreS0][Indices::pressureIdx] - x[poreS1][Indices::pressureIdx];
        }
    );

    std::vector<Scalar> wettingFluxForParticles(leafGridView.size(0), 0.0);

    std::vector<Scalar> throatWettingFlux(leafGridView.size(0), 0.0);
    std::vector<Scalar> throatNonWettingFlux(leafGridView.size(0), 0.0);

    std::vector<Scalar> poreWettingFluxIn(gridGeometry->numDofs(), 0.0);
    std::vector<Scalar> poreWettingFluxOut(gridGeometry->numDofs(), 0.0);

    std::vector<Scalar> poreNonWettingFluxIn(gridGeometry->numDofs(), 0.0);
    std::vector<Scalar> poreNonWettingFluxOut(gridGeometry->numDofs(), 0.0);
    auto updateThroatPhaseFluxes = [&](const SolutionVector& xForFlux)
    {
        using FluxVariables = GetPropType<TypeTag, Properties::FluxVariables>;
        using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

        constexpr int wPhaseIdx = FluidSystem::phase0Idx;
        constexpr int nPhaseIdx = FluidSystem::phase1Idx;

        std::fill(throatWettingFlux.begin(), throatWettingFlux.end(), 0.0);
        std::fill(throatNonWettingFlux.begin(), throatNonWettingFlux.end(), 0.0);

        std::fill(poreWettingFluxIn.begin(), poreWettingFluxIn.end(), 0.0);
        std::fill(poreWettingFluxOut.begin(), poreWettingFluxOut.end(), 0.0);
        std::fill(poreNonWettingFluxIn.begin(), poreNonWettingFluxIn.end(), 0.0);
        std::fill(poreNonWettingFluxOut.begin(), poreNonWettingFluxOut.end(), 0.0);

        const auto& gv = gridGeometry->gridView();
        const auto& curGridVolVars = gridVariables->curGridVolVars();
        const auto& gridFluxVarsCache = gridVariables->gridFluxVarsCache();

        auto fvGeometry = localView(*gridGeometry);
        auto elemVolVars = localView(curGridVolVars);
        auto elemFluxVarsCache = localView(gridFluxVarsCache);

        auto addPoreFlux = [](Scalar qS0toS1, std::size_t poreS0, std::size_t poreS1, auto& fluxIn, auto& fluxOut)
        {
            if (qS0toS1 >= 0.0)
            {
                fluxOut[poreS0] += qS0toS1;
                fluxIn[poreS1]  += qS0toS1;
            }
            else
            {
                fluxIn[poreS0]  += -qS0toS1;
                fluxOut[poreS1] += -qS0toS1;
            }
        };

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry->elementMapper().index(element);

            fvGeometry.bind(element);
            elemVolVars.bind(element, fvGeometry, xForFlux);
            elemFluxVarsCache.bind(element, fvGeometry, elemVolVars);

            const auto localS0 = problem->localDofIdxS0(throatIdx);
            const auto localS1 = problem->localDofIdxS1(throatIdx);

            const auto poreS0 = problem->poreDofIdxS0(throatIdx);
            const auto poreS1 = problem->poreDofIdxS1(throatIdx);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (scvf.boundary())
                    continue;

                FluxVariables fluxVars;
                fluxVars.init(*problem, element, fvGeometry, elemVolVars, scvf, elemFluxVarsCache);

                // This gives volume flux [m^3/s], because advection.hh returns
                // the potential flux [N*m], and the upwinded quantity is mobility [1/(Pa*s)].
                auto wettingVolumeFluxUpwind = [](const auto& volVars)
                {
                    return volVars.mobility(wPhaseIdx);
                };

                auto nonWettingVolumeFluxUpwind = [](const auto& volVars)
                {
                    return volVars.mobility(nPhaseIdx);
                };

                const Scalar qWRaw = fluxVars.advectiveFlux(wPhaseIdx, wettingVolumeFluxUpwind);
                const Scalar qNRaw = fluxVars.advectiveFlux(nPhaseIdx, nonWettingVolumeFluxUpwind);

                const auto insideLocal  = fvGeometry.scv(scvf.insideScvIdx()).localDofIndex();
                const auto outsideLocal = fvGeometry.scv(scvf.outsideScvIdx()).localDofIndex();

                Scalar qWS0toS1 = 0.0;
                Scalar qNS0toS1 = 0.0;

                if (insideLocal == localS0 && outsideLocal == localS1)
                {
                    qWS0toS1 = qWRaw;
                    qNS0toS1 = qNRaw;
                }
                else if (insideLocal == localS1 && outsideLocal == localS0)
                {
                    qWS0toS1 = -qWRaw;
                    qNS0toS1 = -qNRaw;
                }
                else
                    DUNE_THROW(Dune::InvalidStateException, "Unexpected SCVF orientation: not between local S0 and S1");

                throatWettingFlux[throatIdx] = qWS0toS1;
                throatNonWettingFlux[throatIdx] = qNS0toS1;

                addPoreFlux(qWS0toS1, poreS0, poreS1, poreWettingFluxIn, poreWettingFluxOut);
                addPoreFlux(qNS0toS1, poreS0, poreS1, poreNonWettingFluxIn, poreNonWettingFluxOut);

                if (std::abs(qWS0toS1) > 1e-7 &&  debugFluxOutput)
                {
                    std::cout << " Flux throat " << throatIdx
                            << ": qWRaw=" << qWRaw
                            << " pS0=" << xForFlux[poreS0][Indices::pressureIdx]
                            << " pS1=" << xForFlux[poreS1][Indices::pressureIdx]
                            << " dp=" << xForFlux[poreS0][Indices::pressureIdx] - xForFlux[poreS1][Indices::pressureIdx]
                            << " viscDrop=" << problem->viscousPressureDropInThroatCached(throatIdx)
                            << " movedVol=" << problem->bubbleVolumeMovedInThroat(throatIdx)
                            << " dt=" << problem->currentDt()
                            << "\n";
                }
                break;
            }
        }
    };

    auto prepareWettingFluxForParticles = [&](const SolutionVector& xForFlux)
    {
        using FluxVariables = GetPropType<TypeTag, Properties::FluxVariables>;
        using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

        constexpr int wPhaseIdx = FluidSystem::phase0Idx;

        problem->beginParticleAdvectionFluxCollection();

        const auto& gv = gridGeometry->gridView();
        const auto& curGridVolVars = gridVariables->curGridVolVars();
        const auto& gridFluxVarsCache = gridVariables->gridFluxVarsCache();

        auto fvGeometry = localView(*gridGeometry);
        auto elemVolVars = localView(curGridVolVars);
        auto elemFluxVarsCache = localView(gridFluxVarsCache);

        for (const auto& element : elements(gv))
        {
            fvGeometry.bind(element);
            elemVolVars.bind(element, fvGeometry, xForFlux);
            elemFluxVarsCache.bind(element, fvGeometry, elemVolVars);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (scvf.boundary())
                    continue;

                FluxVariables fluxVars;
                fluxVars.init(
                    *problem,
                    element,
                    fvGeometry,
                    elemVolVars,
                    scvf,
                    elemFluxVarsCache
                );

                auto wettingVolumeFluxUpwind = [](const auto& volVars)
                {
                    return volVars.mobility(wPhaseIdx);
                };

                // Evaluation is needed because this is what populates the particle-advection wetting-flux cache.
                [[maybe_unused]] const Scalar qWRaw = fluxVars.advectiveFlux(wPhaseIdx, wettingVolumeFluxUpwind );
                break;
            }
        }

        problem->endParticleAdvectionFluxCollection();

        for (std::size_t throatIdx = 0; throatIdx < wettingFluxForParticles.size(); ++throatIdx)
        {
            wettingFluxForParticles[throatIdx]  = problem->particleAdvectionWettingFlux(throatIdx);
        }
    };

    particleAlgorithm->updateInletSourceDistribution();

    const bool particleLogging = getParam<bool>("Output.ParticleLogging");
    Dumux::Particles::PoreBodyLogger poreBodyLog("pore_body_timeseries.csv");
    Dumux::Particles::BubbleEventLogger bubblePoreEventLog("bubble_pore_events.csv");

    std::ofstream bubbleReynoldsLog;
    if (particleLogging && mpiHelper.rank() == 0)
    {
        std::ostringstream fileName;
        fileName << "bubble_reynolds_G"
                 << std::setprecision(8)
                 << std::defaultfloat
                 << getParam<Scalar>("Problem.gForce")
                 << ".csv";
        bubbleReynoldsLog.open(fileName.str());
        bubbleReynoldsLog << std::setprecision(17);
        bubbleReynoldsLog
            << "time,dt,step,bubbleId,throatIdx,s,bubbleRadius,bubbleVelocityS0ToS1,"
            << "liquidVelocityS0ToS1,relativeVelocity,reynoldsNumber\n";
    }

    std::ofstream throatFluxLog;
    if (particleLogging && mpiHelper.rank() == 0)
    {
        throatFluxLog.open("throat_flux_timeseries.csv");
        throatFluxLog << std::setprecision(17);

        throatFluxLog
            << "time,dt,step,state,"
            << "throatIdx,poreS0,poreS1,"
            << "throatLength,poreToPoreDistance,throatArea,"
            << "wettingFluxS0ToS1,nonWettingFluxS0ToS1,"
            << "wettingVelocityS0ToS1,nonWettingVelocityS0ToS1,"
            << "viscousPressureDrop,movedBubbleVolume\n";
    }

    // Accepted continuum invasion/snap-off events. Unlike the periodic flux
    // logs, this is written for every accepted timestep so short-lived
    // topology changes retain their exact event time.
    std::ofstream continuumEventLog;
    if (particleLogging && mpiHelper.rank() == 0)
    {
        continuumEventLog.open("continuum_phase_events.csv");
        continuumEventLog << std::setprecision(17);
        continuumEventLog << "time,dt,step,event,throatIdx,poreS0,poreS1\n";
    }

    std::vector<ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::BubblePoreEvent> bubbleEvents;
    particleAlgorithm->setBubblePoreEventCallback(
        [&](const auto& ev)
        {
            bubbleEvents.push_back(ev);
        }
    );

    std::ofstream gasExitLog;
    if (mpiHelper.rank() == 0)
    {
        gasExitLog.open("gas_exit_timeseries.csv");
        gasExitLog << std::setprecision(17);

        gasExitLog
            << "time,dt,step,"
            << "continuumGasExitRateTop,bubbleGasExitRateTop,totalGasExitRateTop,"
            << "continuumGasExitMassStep,bubbleGasExitMassStep,totalGasExitMassStep,"
            << "continuumGasExitedTopMassCumulative,bubbleGasExitedTopMassCumulative,totalGasExitedTopMassCumulative,"
            << "rawTopWettingFlux,rawTopNonWettingFlux\n";
    }

    const Scalar loggingTimeInterval = getParam<Scalar>("Output.LoggingTimeInterval");
    Scalar nextGasExitWriteTime = restartTime + loggingTimeInterval;

    auto writeGasExitRow =
    [&](Scalar time,
        Scalar dt,
        int step,
        Scalar rawTopWFlux,
        Scalar rawTopNFlux,
        Scalar bubbleGasExitMassStep)
    {
        // BoundaryFlux is assumed positive outward at thetop ("max" z) boundary.
        const Scalar continuumGasExitRateTop = std::max<Scalar>(0.0, rawTopNFlux );
        const Scalar continuumWaterExitRateTop = std::max<Scalar>(0.0, rawTopWFlux);

        const Scalar continuumGasExitMassStep = continuumGasExitRateTop * dt;

        const Scalar bubbleGasExitRateTop = dt > 0.0 ? bubbleGasExitMassStep / dt : 0.0;

        auto& stats = problem->gasStats();

        // Physical cumulative statistics: update every accepted timestep, independently of CSV output frequency.
        stats.continuumGasExitedTopMass += continuumGasExitMassStep;
        stats.continuumWaterExitedTopMass += continuumWaterExitRateTop * dt;

        const Scalar totalGasExitRateTop = continuumGasExitRateTop + bubbleGasExitRateTop;
        const Scalar totalGasExitMassStep = continuumGasExitMassStep + bubbleGasExitMassStep;
        const Scalar totalGasExitedTopMass = stats.continuumGasExitedTopMass + stats.bubbleGasExitedTopMass;

        // Everything below here is only file output.
        if (mpiHelper.rank() != 0)
            return;

        const Scalar eps = 1e-12 * std::max<Scalar>(1.0, std::abs(time));

        const bool writeGasExitRowNow  = loggingTimeInterval <= 0.0
            || time + eps >= nextGasExitWriteTime
            || time + eps >= tEnd;

        if (!writeGasExitRowNow)
            return;

        gasExitLog
            << std::setprecision(17)
            << time << ","
            << dt << ","
            << step << ","
            << continuumGasExitRateTop << ","
            << bubbleGasExitRateTop << ","
            << totalGasExitRateTop << ","
            << continuumGasExitMassStep << ","
            << bubbleGasExitMassStep << ","
            << totalGasExitMassStep << ","
            << stats.continuumGasExitedTopMass << ","
            << stats.bubbleGasExitedTopMass << ","
            << totalGasExitedTopMass << ","
            << rawTopWFlux << ","
            << rawTopNFlux
            << "\n";

        if (loggingTimeInterval > 0.0)
        {
            while (nextGasExitWriteTime <= time + eps)
            {
                nextGasExitWriteTime += loggingTimeInterval;
            }
        }
    };

    particleAlgorithm->setWettingThroatFluxCallback(
        [&wettingFluxForParticles](std::size_t throatIdx)
        {
            return wettingFluxForParticles[throatIdx];
        }
    );

        auto writeThroatFluxRows =
    [&](Scalar time,
        Scalar dt,
        int step,
        const std::string& state,
        const std::vector<Scalar>& qW,
        const std::vector<Scalar>& qN)
    {
        if (!particleLogging || mpiHelper.rank() != 0)
            return;

        throatFluxLog << std::setprecision(17);

        for (const auto& element : elements(leafGridView))
        {
            const auto throatIdx = gridGeometry->elementMapper().index(element);

            const auto poreS0 = problem->poreDofIdxS0(throatIdx);
            const auto poreS1 = problem->poreDofIdxS1(throatIdx);

            const Scalar area = throatArea[throatIdx];

            const Scalar uW = area > 0.0 ? qW[throatIdx] / area : 0.0;
            const Scalar uN = area > 0.0 ? qN[throatIdx] / area : 0.0;

            throatFluxLog
                << time << ","
                << dt << ","
                << step << ","
                << state << ","
                << throatIdx << ","
                << poreS0 << ","
                << poreS1 << ","
                << throatLength[throatIdx] << ","
                << poreToPoreDistance[throatIdx] << ","
                << throatArea[throatIdx] << ","
                << qW[throatIdx] << ","
                << qN[throatIdx] << ","
                << uW << ","
                << uN << ","
                << problem->viscousPressureDropInThroatCached(throatIdx) << ","
                << problem->bubbleVolumeMovedInThroat(throatIdx)
                << "\n";
        }
    };

    // Particle output
    Dumux::IO::Particles::Writer particleWriter(particleAlgorithm->cloud(), "bubbles");

    // write particle id too (optional but nice)
    particleWriter.addParticleIDs();

    // add radius as scalar point field
    using Particle = typename std::remove_cvref_t<decltype(*particleAlgorithm->cloud())>::Particle;
    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return std::cbrt((3.0 * pd.volume) / (4.0 * M_PI));
    }, "bubbleRadius");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return pd.volume;
    }, "bubbleVolume");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        return particleAlgorithm->data()[p.id()].dissolving ? 1.0 : 0.0;
    }, "bubbleDissolving");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return static_cast<double>(pd.s < 0.5
            ? problem->poreDofIdxS0(pd.elementIdx) : problem->poreDofIdxS1(pd.elementIdx));
    }, "bubbleOwningPore");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return pd.velocity;
    }, "bubbleVelocity");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return static_cast<double>(pd.elementIdx);
    }, "bubbleElementIdx");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return pd.s;
    }, "bubbleS");

    particleWriter.addParticleData([&](const Particle& p) -> double {
        const auto& pd = particleAlgorithm->data()[p.id()];
        return pd.detached ? 1.0 : 0.0;
    }, "bubbleDetached");

    particleWriter.write(0.0);

    // Write VTK/particle output only every fixed physical time interval.
    const Scalar vtkTimeInterval = getParam<Scalar>("Output.VtkTimeInterval");
    Scalar nextVtkWriteTime = restartTime + vtkTimeInterval;

    Scalar nextParticleLogWriteTime = restartTime + loggingTimeInterval;

    const int spawningStep = std::max(getParam<int>("Particles.SpawningStep", 2), 1);
    const int maxInnerCouplingIter = getParam<int>("ParticleCoupling.MaxInnerIterations", 10);
    const Scalar absPositionTol = getParam<Scalar>("ParticleCoupling.AbsolutePositionTolerance");
    const Scalar absFluxTol = getParam<Scalar>("ParticleCoupling.AbsoluteFluxTolerance");

    const Scalar couplingDtReduction = getParam<Scalar>("ParticleCoupling.TimeStepReduction", 0.5);
    const int maxCouplingDtRetries = getParam<int>("ParticleCoupling.MaxTimeStepRetries", 8);
    const int maxOuterCouplingIter = getParam<int>("ParticleCoupling.MaxOuterIterations", 10);
    const Scalar newtonDtReduction = getParam<Scalar>("Newton.RetryTimeStepReductionFactor", 0.5);
    const int maxNewtonDtRetries = getParam<int>("Newton.MaxTimeStepDivisions", 10);
    int couplingDtRetry = 0;
    int newtonDtRetry = 0;

    std::size_t exactCouplingAcceptances = 0;
    std::size_t twoBackCouplingAcceptances = 0;
    std::size_t couplingDtReductions = 0;
    // One occurrence per overfilled pore per accepted timestep.
    std::size_t poreVolumeExceedances = 0;

    auto computeInvasionSignature = [&]() -> InvasionSignature
    {
        InvasionSignature sig;

        const auto& invState = gridVariables->gridFluxVarsCache().invasionState();

        for (const auto& element : elements(leafGridView))
        {
            if (!invState.invaded(element))
                continue;

            const auto throatIdx = gridGeometry->elementMapper().index(element);

            ++sig.count;

            sig.hash ^= static_cast<std::uint64_t>(throatIdx)
                + 0x9e3779b97f4a7c15ULL
                + (sig.hash << 6)
                + (sig.hash >> 2);
        }

        return sig;
    };

    auto computePoreInvasionState = [&]()
    {
        std::vector<bool> poreInvaded(gridGeometry->numDofs(), false);
        const auto& invState = gridVariables->gridFluxVarsCache().invasionState();

        for (const auto& element : elements(leafGridView))
        {
            if (!invState.invaded(element))
                continue;

            const auto throatIdx = gridGeometry->elementMapper().index(element);
            poreInvaded[problem->poreDofIdxS0(throatIdx)] = true;
            poreInvaded[problem->poreDofIdxS1(throatIdx)] = true;
        }

        return poreInvaded;
    };

    struct GasVolumeState
    {
        Scalar continuum = 0.0;
        Scalar bubbles = 0.0;

        Scalar total() const { return continuum + bubbles; }
    };

    auto computeGasVolume = [&]()
    {
        GasVolumeState volume;

        for (std::size_t poreIdx = 0; poreIdx < gridGeometry->numDofs(); ++poreIdx)
        {
            const Scalar sn = std::clamp<Scalar>(x[poreIdx][Indices::saturationIdx], 0.0, 1.0);
            volume.continuum += sn * poreVolume[poreIdx];
            volume.bubbles += problem->bubbleVolumeInPore(poreIdx);
        }

        return volume;
    };

    using BubbleCountersType = std::remove_cvref_t<decltype(particleAlgorithm->bubbleCounters())>;
    using GasStatsType = std::remove_cvref_t<decltype(problem->gasStats())>;

struct GasBalanceResult
{
    Scalar duration = 0.0;

    Scalar producedMass = 0.0;
    Scalar exitedMass = 0.0;
    Scalar retainedMassChange = 0.0;

    Scalar sourceRate = 0.0;
    Scalar outletRate = 0.0;

    Scalar absoluteRateMismatch = 0.0;
    Scalar relativeRateMismatch = 0.0;
};

struct GasVolumeResult
{
    Scalar firstHalfMean = 0.0;
    Scalar secondHalfMean = 0.0;
    Scalar absoluteChange = 0.0;
    Scalar relativeChange = 0.0;
};

struct GasVolumeTimeSample
{
    Scalar time;
    Scalar totalVolume;
};


auto gasBalanceOverWindow =
[&](const GasStatsType& start,
    const GasStatsType& end,
    Scalar duration)
{
    GasBalanceResult result;

    result.duration = duration;

    if (duration <= 0.0)
        return result;

    // Total gas injected into the system.
    const Scalar producedStart = start.bubbleGasMassAdded + start.continuumGasMassAdded;
    const Scalar producedEnd = end.bubbleGasMassAdded + end.continuumGasMassAdded;

    // Total gas leaving through the top.
    // Bubble dissolution is NOT included here
    const Scalar exitedStart = start.bubbleGasExitedTopMass + start.continuumGasExitedTopMass;
    const Scalar exitedEnd = end.bubbleGasExitedTopMass + end.continuumGasExitedTopMass;

    result.producedMass = producedEnd - producedStart;
    result.exitedMass = exitedEnd - exitedStart;
    result.retainedMassChange = result.producedMass - result.exitedMass;
    result.sourceRate = result.producedMass / duration;
    result.outletRate = result.exitedMass / duration;
    result.absoluteRateMismatch = std::abs(result.retainedMassChange) / duration;

    // Normalize the retained-gas drift by the gas produced in the window. This
    // gives |delta M_retained|/delta M_produced and has an unambiguous meaning
    // for the reaction setup, where gas production is the only source.
    if (std::abs(result.producedMass) > static_cast<Scalar>(1e-30))
        result.relativeRateMismatch = std::abs(result.retainedMassChange) / std::abs(result.producedMass);
    else
        result.relativeRateMismatch = std::numeric_limits<Scalar>::infinity();

    return result;
};


auto gasBalanceSatisfied =
[&](const GasBalanceResult& balance)
{
    return (
        std::isfinite(balance.relativeRateMismatch)
        && balance.relativeRateMismatch
            <= steadyFluxTolerance
    );
};

// Compare time-weighted mean gas volumes in the two halves of a window.
// Trapezoidal integration makes the result independent of variable timesteps
// and avoids rejecting a steady state because of one endpoint fluctuation.
auto gasVolumeMeanChange =
[&](const std::vector<GasVolumeTimeSample>& samples)
{
    GasVolumeResult result;

    if (samples.size() < 2 || samples.back().time <= samples.front().time)
        return result;

    const Scalar windowStart = samples.front().time;
    const Scalar windowEnd = samples.back().time;
    const Scalar windowMid = 0.5 * (windowStart + windowEnd);

    const auto timeWeightedMean = [&](Scalar intervalStart, Scalar intervalEnd)
    {
        Scalar integral = 0.0;
        Scalar integratedTime = 0.0;

        for (std::size_t i = 1; i < samples.size(); ++i)
        {
            const auto& a = samples[i-1];
            const auto& b = samples[i];
            if (b.time <= intervalStart || a.time >= intervalEnd || b.time <= a.time)
                continue;

            const Scalar segmentStart = std::max(intervalStart, a.time);
            const Scalar segmentEnd = std::min(intervalEnd, b.time);
            if (segmentEnd <= segmentStart)
                continue;

            const Scalar slope = (b.totalVolume - a.totalVolume) / (b.time - a.time);
            const Scalar volumeAtStart = a.totalVolume + slope * (segmentStart - a.time);
            const Scalar volumeAtEnd = a.totalVolume + slope * (segmentEnd - a.time);
            const Scalar segmentDuration = segmentEnd - segmentStart;

            integral += 0.5 * (volumeAtStart + volumeAtEnd) * segmentDuration;
            integratedTime += segmentDuration;
        }

        return integratedTime > 0.0 ? integral / integratedTime : Scalar(0.0);
    };

    result.firstHalfMean = timeWeightedMean(windowStart, windowMid);
    result.secondHalfMean = timeWeightedMean(windowMid, windowEnd);
    result.absoluteChange = std::abs(result.secondHalfMean - result.firstHalfMean);

    const Scalar scale = std::max(std::abs(result.firstHalfMean), std::abs(result.secondHalfMean));
    result.relativeChange = scale > static_cast<Scalar>(1e-30)
        ? result.absoluteChange / scale
        : 0.0;

    return result;
};

auto gasVolumeSatisfied =
[&](const GasVolumeResult& volume)
{
    return std::isfinite(volume.relativeChange)
        && volume.relativeChange <= steadyGasVolumeTolerance;
};

    bool steadyStateReached = false;
    Scalar steadyStateTime = -1.0;
    Scalar lastInvasionTime = restartTime;
    struct SteadyBalanceSample
    {
        Scalar time;
        GasStatsType gasStats;
        GasVolumeState gasVolume;
        BubbleCountersType bubbleCounters;
        std::size_t exactAcceptances;
        std::size_t twoBackAcceptances;
        std::size_t dtReductions;
        std::size_t activeBubbles;
    };

    const auto captureSteadyBalanceSample = [&](Scalar time, const GasStatsType& stats, const GasVolumeState& volume)
    {
        return SteadyBalanceSample{time, stats, volume, particleAlgorithm->bubbleCounters(),
            exactCouplingAcceptances, twoBackCouplingAcceptances, couplingDtReductions,
            particleAlgorithm->cloud()->size(true)};
    };

    SteadyBalanceSample steadyBalanceWindowStart{};
    bool steadyBalanceWindowStarted = false;

    std::size_t invasionStateChanges = 0;

    bool stopBecauseSteadyState = false;
    Scalar steadyStopTime = -1.0;
    Scalar firstSteadyStateTime = -1.0;
    Scalar lastPrimaryPoreInvasionTime = restartTime;
    std::size_t primaryPoreInvasions = 0;

    InvasionSignature previousInvasionSignature;
    std::vector<bool> previousPoreInvaded;
    std::vector<Scalar> previousNonWettingSaturation;
    std::vector<GasVolumeTimeSample> steadyGasVolumeHistory;

    const auto resetSteadyGasVolumeHistory = [&](Scalar time, const GasVolumeState& volume)
    {
        steadyGasVolumeHistory.clear();
        steadyGasVolumeHistory.push_back({time, volume.total()});
    };

    const auto beginSteadyBalanceWindow = [&](Scalar time, const GasStatsType& stats, const GasVolumeState& volume)
    {
        // Start from an accepted state at/after MinTime. Never use an earlier
        // sample, even if this timestep straddled the burn-in boundary.
        steadyBalanceWindowStarted = time >= steadyMinTime;
        if (steadyBalanceWindowStarted)
        {
            steadyBalanceWindowStart = captureSteadyBalanceSample(time, stats, volume);
            resetSteadyGasVolumeHistory(time, volume);
        }
        else
            steadyGasVolumeHistory.clear();
    };

    if (steadyStateEnable)
    {
        previousInvasionSignature = computeInvasionSignature();
        previousPoreInvaded = computePoreInvasionState();
        previousNonWettingSaturation.resize(gridGeometry->numDofs());
        for (std::size_t poreIdx = 0; poreIdx < gridGeometry->numDofs(); ++poreIdx)
            previousNonWettingSaturation[poreIdx] = x[poreIdx][Indices::saturationIdx];

        // MinTime is a burn-in time. Do not include pre-MinTime data in the first balance window.
        beginSteadyBalanceWindow(restartTime, problem->gasStats(), computeGasVolume());
    }

    BubbleCountersType steadyCountersStart{};
    GasStatsType steadyGasStatsStart{};
    SteadyBalanceSample steadyAcceptedWindowEnd{};

    std::size_t steadyExactCouplingAcceptancesStart = 0;
    std::size_t steadyTwoBackCouplingAcceptancesStart = 0;
    std::size_t steadyCouplingDtReductionsStart = 0;
    std::size_t steadyActiveBubblesStart = 0;

    auto acceptSteadyWindow =
    [&](Scalar time,
        const InvasionSignature& signature)
    {
        steadyStateReached = true;
        steadyStateTime = steadyBalanceWindowStart.time;
        steadyAcceptedWindowEnd = captureSteadyBalanceSample(time, problem->gasStats(), computeGasVolume());

        if (firstSteadyStateTime < 0.0)
            firstSteadyStateTime = steadyStateTime;

        steadyCountersStart = steadyBalanceWindowStart.bubbleCounters;
        steadyGasStatsStart = steadyBalanceWindowStart.gasStats;
        steadyExactCouplingAcceptancesStart = steadyBalanceWindowStart.exactAcceptances;
        steadyTwoBackCouplingAcceptancesStart = steadyBalanceWindowStart.twoBackAcceptances;
        steadyCouplingDtReductionsStart = steadyBalanceWindowStart.dtReductions;
        steadyActiveBubblesStart = steadyBalanceWindowStart.activeBubbles;

        if (steadyStopWhenReached)
        {
            stopBecauseSteadyState = true;
            steadyStopTime = time;
        }

        if (debugCoupling)
        {
            std::cout << "\n========== STEADY WINDOW ACCEPTED ==========\n"
                << "Window start: " << steadyStateTime << " s\n"
                << "Window end: " << time << " s\n"
                << "Window duration: " << time - steadyStateTime << " s\n"
                << "Last primary pore invasion time: " << lastPrimaryPoreInvasionTime << " s\n"
                << "Invaded throats: " << signature.count << "\n"
                << "==============================================\n";
        }
    };

    // Reynolds counters
    const Scalar rhoL = getParam<Scalar>("1.Component.LiquidDensity");
    const Scalar muL = getParam<Scalar>("1.Component.LiquidDynamicViscosity");
    Scalar reynoldsSum = 0.0;
    Scalar reynoldsMin = 0.0;
    Scalar reynoldsMax = 0.0;
    std::size_t reynoldsCount = 0;
    
    timeLoop->start(); do
    {
        const Scalar dtStep = timeLoop->timeStepSize();
        const auto tStart = timeLoop->time();
        const auto tEndStep = tStart + dtStep;

        // Prepare the Problem for the new physical timestep.
        problem->setPrevBubbleVolume();              // prev = accepted V_n
        problem->setCurrentDt(dtStep);               // dt of this attempted step
        problem->resetBubbleSources();               // no sources yet
        problem->resetMovedBubbleVolumeInThroat();   // no bubble counterflux yet
        bubbleEvents.clear();                       // no events yet.

        // Save accepted state at the beginning of this attempted timestep.
        const auto wettingFluxForParticlesStepStart = wettingFluxForParticles;
        const auto particleCloudStepStart = particleAlgorithm->getCloud();
        const auto problemStateStepStart = problem->getBubbleState();
        const Scalar bubbleGasExitedTopMassStepStart = problemStateStepStart.gasStats.bubbleGasExitedTopMass;

        auto restoreAcceptedStepStart = [&]()
        {
            nonLinearSolver.resetInvasionState();
            x = xOld;
            wettingFluxForParticles = wettingFluxForParticlesStepStart;

            particleAlgorithm->restoreCloud(particleCloudStepStart, false);
            problem->restoreBubbleState(problemStateStepStart);
            bubbleEvents.clear();
            gridVariables->update(x);
        };

        if (timeLoop->timeStepIndex() < spawningStep)
        {
            const Scalar dtBeforeNewton = timeLoop->timeStepSize();

            nonLinearSolver.solve(x, *timeLoop);

            const Scalar dtAfterNewton = timeLoop->timeStepSize();

            if (dtAfterNewton < (1.0 - 1e-12)*dtBeforeNewton)
            {
                if (debugCoupling)
                    std::cout << "\n[Newton] reduced timestep internally: "
                        << dtBeforeNewton << " -> " << dtAfterNewton
                        << ". Restarting timestep.\n";

                restoreAcceptedStepStart();
                timeLoop->setTimeStepSize(std::max(minDt, dtAfterNewton));

                continue;
            }
            prepareWettingFluxForParticles(x);
        }
        else // fixed point coupling
        {
            using DestructiveEvents = typename ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::DestructiveEvents;
            DestructiveEvents selectedDestructiveEvents;
            bool eventCouplingConverged = false;
            bool destructiveEventMismatch = false;
            bool acceptedExactCoupling = false;
            bool acceptedTwoBackCoupling = false;
            bool newtonSolveFailed = false;

            nonLinearSolver.setAutomaticInvasionUpdates(false);

            for (int outerCouplingIter = 0; outerCouplingIter < maxOuterCouplingIter; ++outerCouplingIter)
            {
                if (debugCoupling && outerCouplingIter > 0)
                    std::cout << "\n[Outer coupling iter " << outerCouplingIter
                        << ", selected destructive events=" << selectedDestructiveEvents.size() << "]\n";

                using ParticleCloud = std::remove_cvref_t<decltype(particleCloudStepStart)>;
                ParticleCloud previousMovedCloud;
                ParticleCloud twoBackMovedCloud;
                ParticleCloud threeBackMovedCloud;

                std::vector<Scalar> previousWettingFluxForParticles;
                std::vector<Scalar> twoBackWettingFluxForParticles;
                std::vector<Scalar> threeBackWettingFluxForParticles;

                DestructiveEvents previousPredictedDestructiveEvents;

                bool havePreviousMovedCloud = false;
                bool haveTwoBackMovedCloud = false;
                bool haveThreeBackMovedCloud = false;
                bool couplingConverged = false;

                for (int couplingIter = 0; couplingIter < maxInnerCouplingIter; ++couplingIter)
                {
                    if (debugCoupling && couplingIter >= 2)
                        std::cout << "[Coupling iter " << couplingIter << "]\n";

                    // reset bubbles to their initial state (as well as their impact on the PNM)
                    particleAlgorithm->restoreCloud(particleCloudStepStart, false);
                    problem->restoreBubbleState(problemStateStepStart);
                    bubbleEvents.clear();

                    particleAlgorithm->run(dtStep, dtStep, selectedDestructiveEvents);
                    auto currentMovedCloud = particleAlgorithm->getCloud();

                    gridVariables->update(x);
                    // Retry the full coupled timestep if Newton fails, so particle movement and sources are rebuilt for the reduced timestep.
                    nonLinearSolver.setDissolutionDiagnosticPores(particleAlgorithm->dissolutionDiagnosticPores());
                    if (!nonLinearSolver.apply(x))
                    {
                        newtonSolveFailed = true;

                        if (debugCoupling)
                            std::cout << "Newton did not converge; restarting the full coupled timestep with a smaller dt.\n";

                        break; // leave coupling-iteration loop
                    }
                    gridVariables->update(x);
                    prepareWettingFluxForParticles(x);

                    bool exactParticleConverged = false;
                    if (havePreviousMovedCloud)
                    {
                        Scalar singleFluxError = 0.0;
                        for (std::size_t i = 0; i < wettingFluxForParticles.size(); ++i)
                        {
                            const Scalar newtonDiff = std::abs(wettingFluxForParticles[i] - previousWettingFluxForParticles[i]);
                            singleFluxError = std::max(singleFluxError, newtonDiff);
                        }

                        const auto err = particleAlgorithm->compareClouds(currentMovedCloud, previousMovedCloud);
                        exactParticleConverged  = err.sameActiveParticles
                            && err.sameDetachedState
                            && err.sameStuckState
                            && err.sameDissolvingState
                            && err.sameBubbleVolumes
                            && err.maxGlobalPositionError < absPositionTol
                            && singleFluxError < absFluxTol;

                        if (debugCoupling && (couplingIter >= 2 || outerCouplingIter > 0))
                            std::cout << "Convergence check:"
                                << "\n   m   vs m-1:"
                                << " sameActive=" << std::boolalpha << err.sameActiveParticles
                                << ", sameThroats=" << err.sameThroats
                                << ", sameDetached=" << err.sameDetachedState
                                << ", sameStuck=" << err.sameStuckState
                                << ", sameDissolving=" << err.sameDissolvingState
                                << ", sameVolumes=" << err.sameBubbleVolumes
                                << ", posError=" << err.maxGlobalPositionError
                                << ", velError=" << err.maxVelocityError
                                << ", singleFluxError=" << singleFluxError << ".\n";
                    }

                    bool twoBackConverged = false;
                    if (haveTwoBackMovedCloud && haveThreeBackMovedCloud && !exactParticleConverged)
                    {
                        Scalar twoBackFluxError = 0.0;
                        Scalar threeBackFluxError = 0.0;
                        for (std::size_t i = 0; i < wettingFluxForParticles.size(); ++i)
                        {
                            const Scalar twoDiff = std::abs(wettingFluxForParticles[i] - twoBackWettingFluxForParticles[i]);
                            twoBackFluxError = std::max(twoBackFluxError, twoDiff);

                            const Scalar threeDiff = std::abs(previousWettingFluxForParticles[i] - threeBackWettingFluxForParticles[i]);
                            threeBackFluxError = std::max(threeBackFluxError, threeDiff);
                        }

                        // Check m == m - 2
                        const auto currentVsTwoBackErr = particleAlgorithm->compareClouds(currentMovedCloud, twoBackMovedCloud);
                        const bool currentMatchesTwoBack  = currentVsTwoBackErr.sameActiveParticles
                            && currentVsTwoBackErr.sameDetachedState
                            && currentVsTwoBackErr.sameStuckState
                            && currentVsTwoBackErr.sameDissolvingState
                            && currentVsTwoBackErr.sameBubbleVolumes
                            && currentVsTwoBackErr.maxGlobalPositionError < absPositionTol
                            && twoBackFluxError < absFluxTol;

                        // Check m - 1 == m - 3
                        const auto previousVsThreeBackErr = particleAlgorithm->compareClouds(previousMovedCloud, threeBackMovedCloud);
                        const bool previousMatchesThreeBack  = previousVsThreeBackErr.sameActiveParticles
                            && previousVsThreeBackErr.sameDetachedState
                            && previousVsThreeBackErr.sameStuckState
                            && previousVsThreeBackErr.sameDissolvingState
                            && previousVsThreeBackErr.sameBubbleVolumes
                            && previousVsThreeBackErr.maxGlobalPositionError < absPositionTol
                            && threeBackFluxError < absFluxTol;

                        twoBackConverged = currentMatchesTwoBack && previousMatchesThreeBack;

                        if (debugCoupling && (couplingIter >= 2 || outerCouplingIter > 0))
                            std::cout << " Two-state convergence check:"
                                << "\n   m   vs m-2:"
                                << " sameActive=" << std::boolalpha << currentVsTwoBackErr.sameActiveParticles
                                << ", sameThroats=" << currentVsTwoBackErr.sameThroats
                                << ", sameDetached=" << currentVsTwoBackErr.sameDetachedState
                                << ", sameStuck=" << currentVsTwoBackErr.sameStuckState
                                << ", sameDissolving=" << currentVsTwoBackErr.sameDissolvingState
                                << ", sameVolumes=" << currentVsTwoBackErr.sameBubbleVolumes
                                << ", posError=" << currentVsTwoBackErr.maxGlobalPositionError
                                << ", velError=" << currentVsTwoBackErr.maxVelocityError
                                << ", fluxError=" << twoBackFluxError
                                << "\n   m-1 vs m-3:"
                                << " sameActive=" << previousVsThreeBackErr.sameActiveParticles
                                << ", sameThroats=" << previousVsThreeBackErr.sameThroats
                                << ", sameDetached=" << previousVsThreeBackErr.sameDetachedState
                                << ", sameStuck=" << previousVsThreeBackErr.sameStuckState
                                << ", sameDissolving=" << previousVsThreeBackErr.sameDissolvingState
                                << ", sameVolumes=" << previousVsThreeBackErr.sameBubbleVolumes
                                << ", posError=" << previousVsThreeBackErr.maxGlobalPositionError
                                << ", velError=" << previousVsThreeBackErr.maxVelocityError
                                << ", fluxError=" << threeBackFluxError
                                << ".\n";
                    }

                    bool advanceToPreferredTwoCycleEventState = false;
                    if (twoBackConverged)
                    {
                        const auto& currentPredictedDestructiveEvents = particleAlgorithm->predictedDestructiveEvents();
                        const bool previousStatePreferred  = previousPredictedDestructiveEvents.size() > currentPredictedDestructiveEvents.size()
                            || (previousPredictedDestructiveEvents.size() == currentPredictedDestructiveEvents.size()
                                && previousPredictedDestructiveEvents < currentPredictedDestructiveEvents);

                        // Prefer the state predicting more destructive events. 
                        // For equal-sized, unequal sets, the normalized event order provides a deterministic tie-break.
                        advanceToPreferredTwoCycleEventState = previousStatePreferred;

                        if (debugCoupling)
                            std::cout << " Two-cycle event state selection: current=" << currentPredictedDestructiveEvents.size()
                                << ", previous=" << previousPredictedDestructiveEvents.size()
                                << "; preferring " << (previousStatePreferred ? "previous" : "current")
                                << " state" << (previousStatePreferred ? " and advancing one state.\n" : ".\n");
                    }

                    if (exactParticleConverged || (twoBackConverged && !advanceToPreferredTwoCycleEventState))
                    {
                        if (debugCoupling && (couplingIter >= 2 || outerCouplingIter > 0))
                        {
                            if (exactParticleConverged)
                                    std::cout << " Coupling converged exact after " << couplingIter << " iterations.\n";
                            else if (twoBackConverged)
                                    std::cout << " Coupling converged two-cycle after " << couplingIter << " iterations.\n";
                        }

                        couplingConverged = true;
                        acceptedExactCoupling = exactParticleConverged;
                        acceptedTwoBackCoupling = twoBackConverged;
                        break;
                    }

                    // Shift history:
                    // previous  = m - 1
                    // twoBack   = m - 2
                                        // threeBack = m - 3
                    if (haveTwoBackMovedCloud)
                    {
                        threeBackMovedCloud = std::move(twoBackMovedCloud);
                        threeBackWettingFluxForParticles = std::move(twoBackWettingFluxForParticles);
                        haveThreeBackMovedCloud = true;
                    }

                    if (havePreviousMovedCloud)
                    {
                        twoBackMovedCloud = std::move(previousMovedCloud);
                        twoBackWettingFluxForParticles = std::move(previousWettingFluxForParticles);
                        haveTwoBackMovedCloud = true;
                    }

                    previousMovedCloud = std::move(currentMovedCloud);
                    previousWettingFluxForParticles = wettingFluxForParticles;
                    previousPredictedDestructiveEvents = particleAlgorithm->predictedDestructiveEvents();
                    havePreviousMovedCloud = true;
                }

                if (!couplingConverged)
                    break;

                const auto predictedDestructiveEvents = particleAlgorithm->predictedDestructiveEvents();
                const auto appliedDestructiveEvents = particleAlgorithm->appliedDestructiveEvents();
                DestructiveEvents updatedDestructiveEvents = predictedDestructiveEvents;
                const bool destructiveEventSelectionChanged = updatedDestructiveEvents != selectedDestructiveEvents;

                if (destructiveEventSelectionChanged)
                {
                    if (debugCoupling)
                    {
                        const auto selectedMergeCount = std::count_if(
                            selectedDestructiveEvents.begin(),
                            selectedDestructiveEvents.end(),
                            [](const auto& event)
                            {
                                return event.type == ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::DestructiveEventType::Merge;
                            }
                        );
                        const auto updatedMergeCount = std::count_if(
                            updatedDestructiveEvents.begin(),
                            updatedDestructiveEvents.end(),
                            [](const auto& event)
                            {
                                return event.type == ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::DestructiveEventType::Merge;
                            }
                        );

                        std::cout << " Destructive event selection changed: "
                            << selectedDestructiveEvents.size() << " -> " << updatedDestructiveEvents.size()
                            << " events, merge events " << selectedMergeCount << " -> " << updatedMergeCount
                            << "; replaying the full fixed point.\n";


                        const auto printEvents = [&](const char* label, const auto& events)
                        {
                            std::cout << "  " << label << ":\n";

                            for (const auto& event : events)
                            {
                                std::cout << ParticleAlgorithm<GridGeometry, SpatialParams, Problem >::destructiveEventName(event.type);
                                if (event.type == ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::DestructiveEventType::Dissolve)
                                    std::cout << " reason="
                                        << ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::dissolutionReasonName(event.dissolutionReason);
                                std::cout << " bubble=" << event.bubbleId
                                    << " otherBubble=" << event.otherBubbleId
                                    << " throat=" << event.throatIdx
                                    << " localDof=" << event.localDofIdx
                                    << " otherThroat=" << event.otherThroatIdx
                                    << " sharedPore=" << event.sharedPoreIdx << "\n";
                            }
                        };

                    printEvents("selected", selectedDestructiveEvents);
                    printEvents("predicted", updatedDestructiveEvents);
                    }

                    selectedDestructiveEvents = std::move(updatedDestructiveEvents);
                    continue;
                }

                
                // this branch is (believed) un-reachable when DissolveStuckBubbles=true. 
                // it is not proven, but has not yet been observed in practice for 114 simulations.
                // I suggest to keep this check here, but with a throw to catch if this ever happens.
                if (!ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::destructiveEventsResolved(
                        selectedDestructiveEvents,
                        appliedDestructiveEvents
                    ))
                {
                    destructiveEventMismatch = true;

                    if (debugCoupling)
                    {
                        std::cout << " Not all selected destructive events were resolved.\n";

                        const auto printEvents = [&](const char* label, const auto& events)
                        {
                            std::cout << "  " << label << ":\n";
                            for (const auto& event : events)
                            {
                                std::cout << "   " << ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::destructiveEventName(event.type);
                                if (event.type == ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::DestructiveEventType::Dissolve)
                                    std::cout << " reason=" << ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::dissolutionReasonName(event.dissolutionReason);
                                std::cout << " bubbles=(" << event.bubbleId << "," << event.otherBubbleId << ")"
                                    << " throat=" << event.throatIdx
                                    << " localDof=" << event.localDofIdx << "\n";
                            }
                        };

                        printEvents("selected", selectedDestructiveEvents);
                        printEvents("applied", appliedDestructiveEvents);
                        printEvents("predicted", predictedDestructiveEvents);
                    }
                    throw std::runtime_error("Destructive event mismatch detected. Please inform the developers :) You can remove the throw in main.cc (uncomment it and let it reach the break) and rebuild the code if you want to bypass this check.");
                    break;
                }

                const bool invasionChanged = nonLinearSolver.updateInvasionState(x);
                if (invasionChanged)
                {
                    if (debugCoupling)
                        std::cout << " Invasion state changed after event agreement; replaying the full fixed point.\n";
                    continue;
                }

                nonLinearSolver.advanceInvasionState();
                exactCouplingAcceptances += acceptedExactCoupling;
                twoBackCouplingAcceptances += acceptedTwoBackCoupling;
                eventCouplingConverged = true;
                break;
            }

            // Newton or particle/event coupling failure -> reduce the timestep
            // and retry the complete coupled step. Keep the retry budgets
            // separate: ParticleCoupling.MaxTimeStepRetries controls fixed-point
            // failures, while Newton.MaxTimeStepDivisions retains its usual
            // meaning for nonlinear-solver failures.
            if (!eventCouplingConverged && timeLoop->timeStepIndex() >= spawningStep)
            {
                const Scalar dtReduction = newtonSolveFailed ? newtonDtReduction : couplingDtReduction;
                const int maxDtRetries = newtonSolveFailed ? maxNewtonDtRetries : maxCouplingDtRetries;
                int& dtRetry = newtonSolveFailed ? newtonDtRetry : couplingDtRetry;
                const Scalar reducedDt = std::max(minDt, dtReduction * dtStep);

                if (destructiveEventMismatch)
                    std::cout << "\n WARNING: destructive event predictions changed during outer coupling\n";
                else if (debugCoupling)
                    std::cout << (newtonSolveFailed ? "Newton solve" : "Particle/event coupling") << " did not converge. "
                        << "Reducing dt: " << dtStep << " -> " << reducedDt
                        << ", minDt=" << minDt
                        << " (retry " << dtRetry << "/" << maxDtRetries << ")\n";

                if (reducedDt >= dtStep || dtRetry >= maxDtRetries)
                {
                    if (newtonSolveFailed)
                        std::cout << nonLinearSolver.lastFailureDiagnostic() << std::flush;
                    std::ostringstream failure;
                    failure << std::setprecision(17)
                        << (newtonSolveFailed ? "Newton solve" : "Particle/event coupling")
                        << " did not converge - could not reduce timestep further."
                        << " Step=" << timeLoop->timeStepIndex() + 1 << ", time=" << tStart
                        << " s, attemptedDt=" << dtStep << " s, minDt=" << minDt
                        << " s, retries=" << dtRetry << '/' << maxDtRetries;
                    throw std::runtime_error(failure.str());
                }

                ++dtRetry;
                ++couplingDtReductions;

                // Retry the same physical time with a smaller timestep.
                restoreAcceptedStepStart();
                timeLoop->setTimeStepSize(reducedDt);
                nonLinearSolver.setAutomaticInvasionUpdates(true);
                continue;
            }

            nonLinearSolver.setAutomaticInvasionUpdates(true);
        }

        // timestep accepted
        couplingDtRetry = 0;
        newtonDtRetry = 0;
        particleAlgorithm->printDissolutionDiagnostics(tEndStep);

        // Refresh the volume fields every accepted timestep, independently of
        // logging and VTK intervals. Sum SCV contributions in one network pass.
        std::fill(bubbleVolumeField.begin(), bubbleVolumeField.end(), Scalar(0.0));
        {
            auto volumeGeometry = localView(*gridGeometry);
            for (const auto& element : elements(leafGridView))
            {
                const auto throatIdx = gridGeometry->elementMapper().index(element);
                volumeGeometry.bind(element);
                for (const auto& scv : scvs(volumeGeometry))
                    bubbleVolumeField[scv.dofIndex()] += problem->bubbleVolumeInSCV(throatIdx, scv.localDofIndex());
            }
        }

        for (std::size_t dof = 0; dof < bubbleVolumeField.size(); ++dof)
        {
            bubbleVolumeExceedsPoreVolumeField[dof] = bubbleVolumeField[dof] > poreVolume[dof] ? 1.0 : 0.0;
            if (bubbleVolumeExceedsPoreVolumeField[dof])
            {
                ++poreVolumeExceedances;
                if (mpiHelper.rank() == 0)
                {
                    // Match the SCV ownership used for volume accounting,
                    // including detached bubbles within this pore's half-throats.
                    // Only scan particles when a warning is actually emitted.
                    std::size_t bubbleCount = 0;
                    std::ostringstream bubbleDetails;
                    particleAlgorithm->cloud()->forEachActiveParticle([&](const auto& particle)
                    {
                        const auto& pd = particleAlgorithm->data()[particle.id()];
                        const auto ownerPore = pd.s < 0.5
                            ? problem->poreDofIdxS0(pd.elementIdx) : problem->poreDofIdxS1(pd.elementIdx);
                        if (ownerPore != dof)
                            return;

                        if (bubbleCount > 0)
                            bubbleDetails << ", ";
                        ++bubbleCount;
                        bubbleDetails << "{id=" << particle.id() << ", throat=" << pd.elementIdx
                            << ", volume=" << pd.volume << " m^3, equivalentRadius="
                            << particleAlgorithm->bubbleRadius(pd) << " m, dissolving=" << pd.dissolving << "}";
                    });

                    if (debugDissolution)
                        std::cout << "WARNING: bubbleVolumeExceedsPoreVolume after accepted timestep "
                            << timeLoop->timeStepIndex() + 1 << ", time=" << tEndStep
                            << " s, pore=" << dof << ", bubbleVolume=" << bubbleVolumeField[dof]
                            << " m^3, poreVolume=" << poreVolume[dof]
                            << " m^3, excess=" << bubbleVolumeField[dof] - poreVolume[dof]
                            << " m^3, cumulativeCount=" << poreVolumeExceedances
                            << ", bubbleCount=" << bubbleCount << ", bubbles=[" << bubbleDetails.str()
                            << "]\n" << std::flush;
                }
            }
        }

        // source() may be evaluated many times during Newton assembly. Account
        // for the ordinary continuum source exactly once, after step acceptance.
        problem->recordAcceptedOrdinaryContinuumSource();

        // advance to next timestep
        xOld = x;
        gridVariables->advanceTimeStep();

        if (particleLogging)
        {
            particleAlgorithm->cloud()->forEachActiveParticle(
                [&](const auto& particle)
                {
                    const auto& pd = particleAlgorithm->data()[particle.id()];

                    // Restrict the statistic to mobile bubbles inside throats.
                    if (!pd.detached || pd.stuck || pd.dissolving)
                        return;

                    const auto throatIdx = pd.elementIdx;
                    const Scalar liquidVelocity = wettingFluxForParticles[throatIdx] / throatArea[throatIdx];
                    const Scalar bubbleRadius = particleAlgorithm->bubbleRadius(pd);
                    const Scalar relativeVelocity = std::abs(pd.velocity - liquidVelocity);
                    const Scalar bubbleReynolds = rhoL * relativeVelocity * (2.0*bubbleRadius) / muL;

                    if (mpiHelper.rank() == 0)
                    {
                        bubbleReynoldsLog
                            << tEndStep << ","
                            << dtStep << ","
                            << timeLoop->timeStepIndex() << ","
                            << particle.id() << ","
                            << throatIdx << ","
                            << pd.s << ","
                            << bubbleRadius << ","
                            << pd.velocity << ","
                            << liquidVelocity << ","
                            << relativeVelocity << ","
                            << bubbleReynolds << "\n";
                    }

                    reynoldsSum += bubbleReynolds;
                    ++reynoldsCount;
                    if (bubbleReynolds < reynoldsMin || reynoldsCount == 1)
                        reynoldsMin = bubbleReynolds;
                    if (bubbleReynolds > reynoldsMax || reynoldsCount == 1)
                        reynoldsMax = bubbleReynolds;
                }
            );
        }

        // compute bubble exit mass from accepted events
        const Scalar bubbleGasExitMassStep = std::max<Scalar>(
            0.0,
            problem->gasStats().bubbleGasExitedTopMass - bubbleGasExitedTopMassStepStart
        );

        const auto [topWFlux, topNFlux] = topBoundaryFlux<TypeTag>(*problem, *gridVariables, x);

        writeGasExitRow(
            tEndStep,
            dtStep,
            timeLoop->timeStepIndex(),
            topWFlux,
            topNFlux,
            bubbleGasExitMassStep
        );
        
        // Steady-state detection requires one complete window in which:
        // 1) no fully wetting, non-outlet pore becomes invaded,
        // 2) gas production and outlet mass flow approximately balance, and
        // 3) continuum plus discrete-bubble gas volume is approximately constant.
        // Snap-off is allowed. Re-invasion is also allowed when residual
        // non-wetting saturation remains in the pore.
        if (steadyStateEnable)
        {
            const auto currentInvasionSignature = computeInvasionSignature();
            const bool invasionChanged = currentInvasionSignature != previousInvasionSignature;
            const auto currentPoreInvaded = computePoreInvasionState();
            const auto currentGasStats = problem->gasStats();
            const auto currentGasVolume = computeGasVolume();

            if (!steadyStateReached && steadyBalanceWindowStarted && !steadyGasVolumeHistory.empty()
                && tEndStep > steadyGasVolumeHistory.back().time)
                steadyGasVolumeHistory.push_back({tEndStep, currentGasVolume.total()});

            // Retain all throat-level topology changes as diagnostics. They are
            // not themselves steady-state violations because snap-off is allowed.
            if (invasionChanged)
            {
                ++invasionStateChanges;
                lastInvasionTime = tEndStep;
                previousInvasionSignature = currentInvasionSignature;

                if (debugCoupling)
                    std::cout << " Invasion state changed at t=" << tEndStep
                        << " s, invaded throats=" << currentInvasionSignature.count << ".\n";
            }

            bool primaryPoreInvasionThisStep = false;
            std::size_t primaryPoreInvasionsThisStep = 0;

            for (std::size_t poreIdx = 0; poreIdx < gridGeometry->numDofs(); ++poreIdx)
            {
                const bool outletPore = gridGeometry->poreLabel(poreIdx) == 6;
                const bool newlyInvaded = !previousPoreInvaded[poreIdx] && currentPoreInvaded[poreIdx];
                const bool wasFullyWetting = previousNonWettingSaturation[poreIdx] <= steadyFullyWettingSnTolerance;

                if (!outletPore && newlyInvaded && wasFullyWetting)
                {
                    primaryPoreInvasionThisStep = true;
                    ++primaryPoreInvasionsThisStep;

                    if (debugCoupling)
                        std::cout << " Primary invasion of fully wetting pore " << poreIdx
                            << " at t=" << tEndStep
                            << " s, previous Sn=" << previousNonWettingSaturation[poreIdx] << ".\n";
                }
            }

            if (primaryPoreInvasionThisStep)
            {
                primaryPoreInvasions += primaryPoreInvasionsThisStep;
                lastPrimaryPoreInvasionTime = tEndStep;

                // Any previously accepted window is invalidated. Start a new clean
                // window from the accepted post-invasion state.
                steadyStateReached = false;
                steadyStateTime = -1.0;

                beginSteadyBalanceWindow(tEndStep, currentGasStats, currentGasVolume);
            }
            else if (!steadyStateReached)
            {
                if (!steadyBalanceWindowStarted && tEndStep >= steadyMinTime)
                {
                    beginSteadyBalanceWindow(tEndStep, currentGasStats, currentGasVolume);
                }
                else if (steadyBalanceWindowStarted && (tEndStep - steadyBalanceWindowStart.time) >= steadyBalanceWindowTime)
                {
                    const Scalar balanceWindowDuration = tEndStep - steadyBalanceWindowStart.time;
                    const auto balance = gasBalanceOverWindow(
                            steadyBalanceWindowStart.gasStats,
                            currentGasStats,
                            balanceWindowDuration
                        );
                    const auto volume = gasVolumeMeanChange(steadyGasVolumeHistory);

                    const bool flowBalanced = gasBalanceSatisfied(balance);
                    const bool volumeStable = gasVolumeSatisfied(volume);
                    const bool steadyWindowSatisfied = flowBalanced && volumeStable;

                    if (debugCoupling)
                    {
                        std::cout << "\n========== STEADY WINDOW CHECK ==========\n"
                            << "Time: " << tEndStep << " s\n"
                            << "Window start: " << steadyBalanceWindowStart.time << " s\n"
                            << "Window duration: " << balance.duration << " s\n"
                            << "Gas source mass: " << balance.producedMass << " kg\n"
                            << "Gas outlet mass: " << balance.exitedMass << " kg\n"
                            << "Retained gas change: " << balance.retainedMassChange << " kg\n"
                            << "Gas source rate: " << balance.sourceRate << " kg/s\n"
                            << "Gas outlet rate: " << balance.outletRate << " kg/s\n"
                            << "Relative retained-gas drift: " << 100.0 * balance.relativeRateMismatch << " %\n"
                            << "Flow tolerance: " << 100.0 * steadyFluxTolerance << " %\n"
                            << "First-half mean total gas volume: " << volume.firstHalfMean << " m^3\n"
                            << "Second-half mean total gas volume: " << volume.secondHalfMean << " m^3\n"
                            << "Relative change between half-window means: " << 100.0 * volume.relativeChange << " %\n"
                            << "Gas-volume tolerance: " << 100.0 * steadyGasVolumeTolerance << " %\n"
                            << "Flow balanced: " << (flowBalanced ? 1 : 0) << "\n"
                            << "Gas volume stable: " << (volumeStable ? 1 : 0) << "\n"
                            << "Steady window satisfied: " << (steadyWindowSatisfied ? 1 : 0) << "\n";
                    }

                    if (steadyWindowSatisfied)
                        acceptSteadyWindow(tEndStep, currentInvasionSignature);
                    else
                        beginSteadyBalanceWindow(tEndStep, currentGasStats, currentGasVolume);
                }
            }

            previousPoreInvaded = currentPoreInvaded;
            for (std::size_t poreIdx = 0; poreIdx < gridGeometry->numDofs(); ++poreIdx)
                previousNonWettingSaturation[poreIdx] = x[poreIdx][Indices::saturationIdx];
        }

        // logging
        if (particleLogging)
        {
            const Scalar outputTime = tEndStep;
            const Scalar eps = 1e-12 * std::max<Scalar>(1.0, std::abs(outputTime));

            const bool detailedParticleLoggingDue = loggingTimeInterval <= 0.0
                || outputTime + eps >= nextParticleLogWriteTime
                || outputTime + eps >= tEnd;

            // Expensive periodic diagnostics: histogram + all throat rows + all pore rows
            if (detailedParticleLoggingDue)
            {
                // Expensive: loops over every throat and evaluates both phases.
                updateThroatPhaseFluxes(x);
                writeThroatFluxRows(
                    outputTime,
                    dtStep,
                    timeLoop->timeStepIndex(),
                    "particle",
                    wettingFluxForParticles, // this must be the flux for particles (i.e. not including counterflux)
                    throatNonWettingFlux
                );

                // One row per pore.
                const auto bubbleCounts  = particleAlgorithm->bubbleCountInPoreBodies(
                        gridGeometry->numDofs()
                    );

                for (const auto& v : vertices(leafGridView))
                {
                    const auto poreDofIdx = gridGeometry->vertexMapper().index(v);
                    const auto& pos = v.geometry().center();

                    const Scalar z = pos[2];
                    const Scalar pW = x[poreDofIdx][Indices::pressureIdx];
                    const Scalar bubbleVolume = problem->bubbleVolumeInPore(poreDofIdx);
                    const auto sourceSummary = problem->poreMassSourceSummary(poreDofIdx);

                    poreBodyLog.writeRow(
                        outputTime,
                        dtStep,
                        timeLoop->timeStepIndex(),
                        poreDofIdx,
                        z,
                        poreWettingFluxIn[poreDofIdx],
                        poreWettingFluxOut[poreDofIdx],
                        poreNonWettingFluxIn[poreDofIdx],
                        poreNonWettingFluxOut[poreDofIdx],
                        bubbleVolume,
                        bubbleCounts[poreDofIdx],
                        pW,
                        sourceSummary.gasMassSource,
                        sourceSummary.liquidMassSource,
                        sourceSummary.bubbleInjectedGasMass
                    );
                }

                if (loggingTimeInterval > 0.0)
                {
                    while (nextParticleLogWriteTime <= outputTime + eps)
                        nextParticleLogWriteTime += loggingTimeInterval;
                }
            }

            // Events are cheap and time-sensitive: keep these every accepted timestep.
            for (const auto& ev : bubbleEvents)
            {
                bubblePoreEventLog.writeRow(
                    outputTime,
                    ev.dt,
                    timeLoop->timeStepIndex(),
                    ev
                );
            }
        }
                    
        // advance the time loop to the next step
        timeLoop->advanceTimeStep();

        // set new dt as suggested by newton solver
        const Scalar suggestedDt = nonLinearSolver.suggestTimeStepSize(timeLoop->timeStepSize());
        timeLoop->setTimeStepSize(std::min(maxDt, std::max(suggestedDt, minDt)));

        // report statistics of this time step
        if (debugCoupling)
        {
            std::cout << " Particles active=" << particleAlgorithm->cloud()->size(true) << ".\n";
            timeLoop->reportTimeStep();  
        }

        // write VTK output only every fixed physical output interval
        {
            const auto outputTime = timeLoop->time();
            const Scalar eps = 1e-12 * std::max<Scalar>(1.0, std::abs(outputTime));

            const bool vtkOutputDue  = vtkTimeInterval > 0.0
                && (outputTime + eps >= nextVtkWriteTime
                    || timeLoop->finished() // always write final state
                    || stopBecauseSteadyState // steady stop is also a final state
                );

            if (vtkOutputDue)
            {
                const auto& inv = gridVariables->gridFluxVarsCache().invasionState();

                for (std::size_t dof = 0; dof < bubbleVolumeField.size(); ++dof)
                {
                    poreInvadedField[dof] = 0.0;
                }

                for (const auto& element : elements(leafGridView))
                {
                    const auto throatIdx = gridGeometry->elementMapper().index(element);

                    if (inv.invaded(element))
                    {
                        poreInvadedField[problem->poreDofIdxS0(throatIdx)] = 1.0;
                        poreInvadedField[problem->poreDofIdxS1(throatIdx)] = 1.0;
                    }
                }

                vtkWriter.write(outputTime);
                particleWriter.write(outputTime);

                while (nextVtkWriteTime <= outputTime + eps)
                    nextVtkWriteTime += vtkTimeInterval;
            }
        }

        if (stopBecauseSteadyState)
            break;

    } while (!timeLoop->finished());

    std::cout << "\n========== PARTICLE COUPLING COUNTERS ==========\n";
    std::cout << "Exact fixed-point acceptances:   " << exactCouplingAcceptances << "\n";
    std::cout << "Two-back/two-cycle acceptances:  " << twoBackCouplingAcceptances << "\n";
    std::cout << "Coupling timestep reductions:    " << couplingDtReductions << "\n";
    std::cout << "===============================================\n";

    // check that the masses are balanced.
    printMassBalance<TypeTag>(*problem, *gridVariables, x);

    if (calculatePermeability)
    {
        printDarcyPermeability<TypeTag>(
            *problem,
            *gridVariables,
            x,
            permeabilityPressureDrop,
            permeabilitySampleLength,
            permeabilityCrossSectionalArea,
            permeabilityLiquidDensity,
            permeabilityLiquidDynamicViscosity
        );
    }

    // Check total number of particles
    const auto& c = particleAlgorithm->bubbleCounters();

    std::cout << "\n========== BUBBLE COUNTERS ==========\n";
    std::cout << "Bubbles created:              " << c.created << "\n";
    std::cout << "Bubbles merged:               " << c.merged << "\n";
    std::cout << "Bubbles dissolvedInvaded:     " << c.dissolvedInvaded << "\n";
    std::cout << "Bubbles dissolvedStuck:       " << c.dissolvedStuck << "\n";
    std::cout << "Bubbles stuck:                " << c.stuck << "\n";
    std::cout << "Bubbles dissolvedTooBig:      " << c.dissolvedTooBig << "\n";
    std::cout << "Bubbles predictedTooLong:     " << c.predictedDissolveTooLong << "\n";
    std::cout << "Pore-volume exceedances:       " << poreVolumeExceedances << "\n";
    std::cout << "Bubbles stuckInlet:           " << c.stuckInlet << "\n";
    std::cout << "Bubbles exited:               " << c.exited << "\n";
    std::cout << "Bubbles active final: " << particleAlgorithm->cloud()->size(true) << "\n";
    std::cout << "Multi-throat jumping bubbles: " << c.multipleThroatJumps << "\n";
    std::cout << "=====================================\n";

    if (particleLogging)
    {
        std::cout << "\n========== REYNOLDS ==========\n";
        if (reynoldsCount > 0)
        {
            std::cout << "Mean bubble Reynolds number: " << reynoldsSum/reynoldsCount << "\n";
            std::cout << "Min bubble Reynolds number: " << reynoldsMin << "\n";
            std::cout << "Max bubble Reynolds number: " << reynoldsMax << "\n";
        }
        else
            std::cout << "Mean bubble Reynolds number: nan\n";
        std::cout << "=====================================\n";
    }

    const auto& s = problem->gasStats();
    const auto finalGasVolume = computeGasVolume();

    std::cout << "\n========== GAS STATISTICS ==========\n";
    std::cout << "Gas produced total:              " << s.bubbleGasMassAdded + s.continuumGasMassAdded << " kg\n";
    std::cout << "Gas produced as bubbles:         " << s.bubbleGasMassAdded << " kg\n";
    std::cout << "Gas produced into continuum:     " << s.continuumGasMassAdded << " kg\n";
    std::cout << "Bubble gas dissolved internally: " << s.dissolvedBubbleGasMass << " kg\n";
    std::cout << "Bubble gas exited top:           " << s.bubbleGasExitedTopMass << " kg\n";
    std::cout << "Continuum gas exited top:        " << s.continuumGasExitedTopMass << " kg\n";
    std::cout << "Continuum water exited top:      " << s.continuumWaterExitedTopMass << " kg\n";
    std::cout << "Total gas exited top:            " << s.bubbleGasExitedTopMass + s.continuumGasExitedTopMass << " kg\n";
    std::cout << "Gas still in active bubbles:     " << s.bubbleGasMassAdded - s.bubbleGasExitedTopMass - s.dissolvedBubbleGasMass << " kg\n";
    std::cout << "Continuum gas volume final:      " << finalGasVolume.continuum << " m^3\n";
    std::cout << "Discrete bubble volume final:    " << finalGasVolume.bubbles << " m^3\n";
    std::cout << "Total gas volume final:          " << finalGasVolume.total() << " m^3\n";

    std::cout << "====================================\n";

    if (steadyStateEnable)
    {
        std::cout << "\n========== STEADY STATE STATISTICS ==========\n";
        std::cout << "Steady state reached: " << (steadyStateReached ? 1 : 0) << "\n";
        // Retain the output label used by existing campaign parsers and plots.
        std::cout << "Steady measurement valid: " << (steadyStateReached ? 1 : 0) << "\n";
        std::cout << "Steady state time: " << steadyStateTime << " s\n";
        std::cout << "Final simulation time: " << timeLoop->time() << " s\n";
        std::cout << "First steady state time: " << firstSteadyStateTime << " s\n";
        std::cout << "Last invasion time: " << lastInvasionTime << " s\n";
        std::cout << "Invasion state changes: " << invasionStateChanges << "\n";
        std::cout << "Last primary pore invasion time: " << lastPrimaryPoreInvasionTime << " s\n";
        std::cout << "Primary pore invasions: " << primaryPoreInvasions << "\n";
        std::cout << "Steady stop triggered: " << (stopBecauseSteadyState ? 1 : 0) << "\n";
        std::cout << "Steady stop time: " << steadyStopTime << " s\n";

        if (steadyStateReached)
        {
            // Statistics always describe the accepted window, even if the user
            // elects to continue running after steady state is detected.
            const Scalar finalStatisticsTime = steadyAcceptedWindowEnd.time;
            const Scalar steadyDuration = std::max<Scalar>(0.0, finalStatisticsTime - steadyStateTime);

            const auto& cFinal = steadyAcceptedWindowEnd.bubbleCounters;
            const auto& sFinal = steadyAcceptedWindowEnd.gasStats;

            const auto steadyCreated = cFinal.created - steadyCountersStart.created;
            const auto steadyMerged = cFinal.merged - steadyCountersStart.merged;
            const auto steadyDissolvedInvaded = cFinal.dissolvedInvaded - steadyCountersStart.dissolvedInvaded;
            const auto steadyDissolvedStuck = cFinal.dissolvedStuck - steadyCountersStart.dissolvedStuck;
            const auto steadyDissolvedTooBig = cFinal.dissolvedTooBig - steadyCountersStart.dissolvedTooBig;
            const auto steadyPredictedTooLong = cFinal.predictedDissolveTooLong - steadyCountersStart.predictedDissolveTooLong;
            const auto steadyDissolvedTotal = steadyDissolvedInvaded + steadyDissolvedStuck + steadyDissolvedTooBig;
            const auto steadyStuck = cFinal.stuck - steadyCountersStart.stuck;
            const auto steadyStuckInlet = cFinal.stuckInlet - steadyCountersStart.stuckInlet;
            const auto steadyExited = cFinal.exited - steadyCountersStart.exited;
            const auto steadyMultiThroatJumps = cFinal.multipleThroatJumps - steadyCountersStart.multipleThroatJumps;
            const auto steadyExactAcceptances = steadyAcceptedWindowEnd.exactAcceptances - steadyExactCouplingAcceptancesStart;
            const auto steadyTwoBackAcceptances = steadyAcceptedWindowEnd.twoBackAcceptances - steadyTwoBackCouplingAcceptancesStart;
            const auto steadyDtReductions = steadyAcceptedWindowEnd.dtReductions - steadyCouplingDtReductionsStart;
            const Scalar steadyBubbleGasProduced = sFinal.bubbleGasMassAdded - steadyGasStatsStart.bubbleGasMassAdded;
            const Scalar steadyContinuumGasProduced = sFinal.continuumGasMassAdded - steadyGasStatsStart.continuumGasMassAdded;
            const Scalar steadyGasProducedTotal = steadyBubbleGasProduced + steadyContinuumGasProduced;
            const Scalar steadyDissolvedBubbleGas = sFinal.dissolvedBubbleGasMass - steadyGasStatsStart.dissolvedBubbleGasMass;
            const Scalar steadyBubbleGasExitedTop = sFinal.bubbleGasExitedTopMass - steadyGasStatsStart.bubbleGasExitedTopMass;
            const Scalar steadyContinuumGasExitedTop = sFinal.continuumGasExitedTopMass - steadyGasStatsStart.continuumGasExitedTopMass;
            const Scalar steadyContinuumWaterExitedTop = sFinal.continuumWaterExitedTopMass - steadyGasStatsStart.continuumWaterExitedTopMass;
            const Scalar steadyTotalGasExitedTop = steadyBubbleGasExitedTop + steadyContinuumGasExitedTop;

            std::cout << "Steady measurement duration: " << steadyDuration << " s\n";

            std::cout << "Steady exact fixed-point acceptances: " << steadyExactAcceptances << "\n";
            std::cout << "Steady two-back/two-cycle acceptances: " << steadyTwoBackAcceptances << "\n";
            std::cout << "Steady coupling timestep reductions: " << steadyDtReductions << "\n";

            std::cout << "Steady bubbles created: " << steadyCreated << "\n";
            std::cout << "Steady bubbles merged: " << steadyMerged << "\n";
            std::cout << "Steady bubbles dissolvedInvaded: " << steadyDissolvedInvaded << "\n";
            std::cout << "Steady bubbles dissolvedStuck: " << steadyDissolvedStuck << "\n";
            std::cout << "Steady bubbles dissolvedTooBig: " << steadyDissolvedTooBig << "\n";
            std::cout << "Steady bubbles predictedTooLong: " << steadyPredictedTooLong << "\n";
            std::cout << "Steady bubbles dissolved total: " << steadyDissolvedTotal << "\n";
            std::cout << "Steady bubbles stuck: " << steadyStuck << "\n";
            std::cout << "Steady bubbles stuckInlet: " << steadyStuckInlet << "\n";
            std::cout << "Steady bubbles exited: " << steadyExited << "\n";
            std::cout << "Steady bubbles active final: " << steadyAcceptedWindowEnd.activeBubbles << "\n";
            std::cout << "Steady bubbles active at start: " << steadyActiveBubblesStart << "\n";
            std::cout << "Steady multi-throat jumping bubbles: " << steadyMultiThroatJumps << "\n";

            if (steadyDuration > 0.0)
            {
                std::cout << "Steady bubbles created rate: " << steadyCreated / steadyDuration << " 1/s\n";
                std::cout << "Steady bubbles exited rate: " << steadyExited / steadyDuration << " 1/s\n";
                std::cout << "Steady bubbles dissolved rate: " << steadyDissolvedTotal / steadyDuration << " 1/s\n";
            }

            std::cout << "Steady gas produced total: " << steadyGasProducedTotal << " kg\n";
            std::cout << "Steady gas produced as bubbles: " << steadyBubbleGasProduced << " kg\n";
            std::cout << "Steady gas produced into continuum: " << steadyContinuumGasProduced << " kg\n";
            std::cout << "Steady bubble gas dissolved internally: " << steadyDissolvedBubbleGas << " kg\n";
            std::cout << "Steady bubble gas exited top: " << steadyBubbleGasExitedTop << " kg\n";
            std::cout << "Steady continuum gas exited top: " << steadyContinuumGasExitedTop << " kg\n";
            std::cout << "Steady continuum water exited top: " << steadyContinuumWaterExitedTop << " kg\n";
            std::cout << "Steady total gas exited top: " << steadyTotalGasExitedTop << " kg\n";

            if (steadyDuration > 0.0)
            {
                std::cout << "Steady gas produced rate: " << steadyGasProducedTotal / steadyDuration << " kg/s\n";
                std::cout << "Steady total gas exited top rate: " << steadyTotalGasExitedTop / steadyDuration << " kg/s\n";
                std::cout << "Steady bubble gas exited top rate: " << steadyBubbleGasExitedTop / steadyDuration << " kg/s\n";
                std::cout << "Steady continuum gas exited top rate: " << steadyContinuumGasExitedTop / steadyDuration << " kg/s\n";
            }
        }

        std::cout << "=============================================\n";
    }
    ////////////////////////////////////////////////////////////
    // finalize, print dumux message to say goodbye
    ////////////////////////////////////////////////////////////
    timeLoop->finalize(leafGridView.comm());

    // print dumux end message
    if (mpiHelper.rank() == 0)
    {
        Parameters::print();
        DumuxMessage::print(/*firstCall=*/false);
    }
}
