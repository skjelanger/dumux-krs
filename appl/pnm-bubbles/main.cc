// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
/*!
 * \file
 *
 * \brief Test for the two-phase pore-network model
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
#include <dumux/porenetwork/2p/newtonsolver.hh>

#include "properties.hh"

#include <dumux/discretization/extrusion.hh>
#include <dumux/porenetwork/common/boundaryflux.hh>
#include <dumux/assembly/fvlocalresidual.hh>

#include "particles.hh"
#include "bubble-logger.hh"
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

                if (throatLength[throatIdx] <= 0.0 || poreToPoreDistance[throatIdx] <= 0.0)
                    DUNE_THROW(Dune::InvalidStateException, "Invalid throat geometry from flux cache");
                break;
            }
        }
    }

    // get some time loop parameters
    const auto tEnd = getParam<Scalar>("TimeLoop.TEnd");
    const auto maxDt = getParam<Scalar>("TimeLoop.MaxTimeStepSize");
    const auto minDt = getParam<Scalar>("TimeLoop.minDt");
    auto dt = getParam<Scalar>("TimeLoop.DtInitial");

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
    using NewtonSolver = PoreNetwork::TwoPNewtonSolver<Assembler, LinearSolver>;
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

    particleAlgorithm->setGetPorePressureCallback([&](std::size_t poreDofIdx)
    {
        // assumes primary variable pressureIdx corresponds to wetting pressure
        const double pw = x[poreDofIdx][Indices::pressureIdx];
        return std::make_pair(pw, 0.0);
    });

    particleAlgorithm->setGetPoreGasInfoCallback([&](std::size_t elementIdx, std::size_t localDofIdx)
    {
        const auto& element = gridGeometry->element(elementIdx);
        auto fvGeometry = localView(*gridGeometry);
        fvGeometry.bind(element);

        for (const auto& scv : scvs(fvGeometry))
        {
            if (scv.localDofIndex() == localDofIdx)
            {
                const auto dofIdx = scv.dofIndex();
                const double sn = x[dofIdx][Indices::saturationIdx];
                const double Vp = scv.volume();
                return std::make_tuple(sn, Vp);
            }
        }

        DUNE_THROW(Dune::InvalidStateException, "Local SCV not found in setGetPoreGasInfoCallback");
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

    std::vector<Scalar> throatWettingFlux(leafGridView.size(0), 0.0);
    std::vector<Scalar> throatNonWettingFlux(leafGridView.size(0), 0.0);

    std::vector<Scalar> poreWettingFluxIn(gridGeometry->numDofs(), 0.0);
    std::vector<Scalar> poreWettingFluxOut(gridGeometry->numDofs(), 0.0);

    std::vector<Scalar> poreNonWettingFluxIn(gridGeometry->numDofs(), 0.0);
    std::vector<Scalar> poreNonWettingFluxOut(gridGeometry->numDofs(), 0.0);
    auto updateThroatPhaseFluxes = [&]()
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

        for (const auto& element : elements(gv))
        {
            const auto throatIdx = gridGeometry->elementMapper().index(element);

            fvGeometry.bind(element);
            elemVolVars.bind(element, fvGeometry, x);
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

                auto wUpwindTerm = [wPhaseIdx](const auto& volVars)
                {
                    return volVars.mobility(wPhaseIdx);
                };

                auto nUpwindTerm = [nPhaseIdx](const auto& volVars)
                {
                    return volVars.mobility(nPhaseIdx);
                };

                const Scalar qWRaw = fluxVars.advectiveFlux(wPhaseIdx, wUpwindTerm);
                const Scalar qNRaw = fluxVars.advectiveFlux(nPhaseIdx, nUpwindTerm);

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
                {
                    DUNE_THROW(Dune::InvalidStateException,
                        "Unexpected SCVF orientation: not between local S0 and S1");
                }

                throatWettingFlux[throatIdx] = qWS0toS1;
                throatNonWettingFlux[throatIdx] = qNS0toS1;

                auto addPoreFlux = [](Scalar qS0toS1,
                                    std::size_t poreS0,
                                    std::size_t poreS1,
                                    auto& fluxIn,
                                    auto& fluxOut)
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

                addPoreFlux(qWS0toS1, poreS0, poreS1, poreWettingFluxIn, poreWettingFluxOut);
                addPoreFlux(qNS0toS1, poreS0, poreS1, poreNonWettingFluxIn, poreNonWettingFluxOut);

                break;
            }
        }
    };

    particleAlgorithm->updateInletSourceDistribution();

    // create logger
    Dumux::Particles::BubbleHistogramLogger bubbleLog(
        "bubble_hist.csv",
        40,          // bins
        1e-6,        // rMin
        200e-6,      // rMax
        true,        // log bins
        true         // quantiles
    );
    
    const bool particleLogging = getParam<bool>("Particles.Logging");
    Dumux::Particles::PoreBodyLogger poreBodyLog("pore_body_timeseries.csv");
    Dumux::Particles::BubbleEventLogger bubblePoreEventLog("bubble_pore_events.csv");

    std::vector<ParticleAlgorithm<GridGeometry, SpatialParams, Problem>::BubblePoreEvent> bubbleEvents;
    particleAlgorithm->setBubblePoreEventCallback(
        [&](const auto& ev)
        {
            bubbleEvents.push_back(ev);
        }
    );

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
        const auto& pd = particleAlgorithm->data()[p.id()];
        return pd.velocity;
    }, "bubbleVelocity");

    particleWriter.write(0.0);

    // TODO:SET TIMELOOP POIONTER TO PROBLEM
    const int spawningStep = std::max(getParam<int>("Particles.SpawningStep", 2), 1);

    const Scalar omega = getParam<Scalar>("ParticleCoupling.Relaxation");
    const int maxCouplingIter = getParam<int>("ParticleCoupling.MaxIterations");
    const bool useFixedPointCoupling = maxCouplingIter > 0;
    const Scalar relVelocityTol = getParam<Scalar>("ParticleCoupling.RelativeVelocityTolerance", 1e-3);
    const Scalar relPositionTol = getParam<Scalar>("ParticleCoupling.RelativePositionTolerance", 1e-3);
    const Scalar absPositionTol = getParam<Scalar>("ParticleCoupling.AbsolutePositionTolerance");
    const Scalar absVelocityTol = getParam<Scalar>("ParticleCoupling.AbsoluteVelocityTolerance");

    SolutionVector xCoupling = x;

    // time loop
    timeLoop->start(); do
    {
        // time at beginning of this PDE step
        const Scalar dtStep = timeLoop->timeStepSize();
        const auto tStart = timeLoop->time();
        const auto tEnd   = tStart + dtStep;        

        const bool particlesActiveThisStep = timeLoop->timeStepIndex() >= spawningStep;

        if (!useFixedPointCoupling)
        {
            xCoupling = x;
            gridVariables->update(x);

            problem->setCurrentDt(dtStep);
            problem->setPrevBubbleVolume();

            std::cout << "Running particle coupling without fixed-point iteration.\n";
            problem->resetBubbleSources();
            problem->resetMovedBubbleVolumeInThroat();

            bubbleEvents.clear();

            updateThroatPhaseFluxes();

            const Scalar minParticleDt = getParam<Scalar>("Particles.MinDtParticles");
            int nSub = std::max(1, static_cast<int>(std::ceil(dtStep / minParticleDt)));

            auto timeLoopParticles = std::make_shared<TimeLoop<double>>(tStart, nSub, tEnd);
            timeLoopParticles->start();

            while (!timeLoopParticles->finished() && particlesActiveThisStep)
            {
                particleAlgorithm->run(timeLoopParticles->timeStepSize(), dtStep);
                timeLoopParticles->advanceTimeStep();
            }

            timeLoopParticles->finalize();

            nonLinearSolver.solve(x, *timeLoop);
        }
        else // fixed point coupling
        {
            xCoupling = x;

            auto initialParticleCloud = particleAlgorithm->getCloud();
            auto initialProblemState = problem->getBubbleState();

            decltype(initialParticleCloud) previousMovedCloud;
            bool havePreviousMovedCloud = false;
            bool couplingConverged = false;
            Scalar previousPositionError = std::numeric_limits<Scalar>::max();
            Scalar previousVelocityError = std::numeric_limits<Scalar>::max();
            bool havePreviousErrors = false;

            for (int couplingIter = 0; couplingIter < maxCouplingIter; ++couplingIter)
            {
                std::cout << "\n[Coupling iter " << couplingIter << "] \n";
                x = xCoupling;
                gridVariables->update(x);

                // Always restore to beginning-of-timestep cloud
                particleAlgorithm->restoreCloud(initialParticleCloud);
                problem->restoreBubbleState(initialProblemState);

                problem->setCurrentDt(dtStep);
                problem->setPrevBubbleVolume();

                std::cout << "Resetting bubble sources and moved volumes for next bubble-tracker iteration.\n";
                problem->resetBubbleSources();
                problem->resetMovedBubbleVolumeInThroat();

                bubbleEvents.clear();

                updateThroatPhaseFluxes();

                const Scalar minParticleDt = getParam<Scalar>("Particles.MinDtParticles");
                int nSub = std::max(1, static_cast<int>(std::ceil(dtStep / minParticleDt)));

                auto timeLoopParticles = std::make_shared<TimeLoop<double>>(tStart, nSub, tEnd);
                timeLoopParticles->start();
                while (!timeLoopParticles->finished() && timeLoop->timeStepIndex() >= spawningStep)
                {
                    particleAlgorithm->run(timeLoopParticles->timeStepSize(), dtStep);
                    timeLoopParticles->advanceTimeStep();
                }

                timeLoopParticles->finalize();

                auto currentMovedCloud = particleAlgorithm->getCloud();

                if (particlesActiveThisStep && havePreviousMovedCloud)
                {

                    const auto err = particleAlgorithm->compareClouds(currentMovedCloud, previousMovedCloud);

                    const Scalar positionError = err.maxGlobalPositionError;
                    const Scalar velocityError = err.maxVelocityError;

                    const Scalar relPositionErrorChange =
                        std::abs(positionError - previousPositionError)
                        / std::max({std::abs(positionError), std::abs(previousPositionError), Scalar(1e-30)});

                    const Scalar relVelocityErrorChange =
                        std::abs(velocityError - previousVelocityError)
                        / std::max({std::abs(velocityError), std::abs(previousVelocityError), Scalar(1e-30)});

                    std::cout << " sameActiveParticles: " << err.sameActiveParticles
                            << ", global position error: " << positionError
                            << ", velocity error: " << velocityError
                            << ", relative position error change: " << relPositionErrorChange
                            << ", relative velocity error change: " << relVelocityErrorChange << "\n";

                    const bool absoluteConverged =
                        positionError < absPositionTol &&
                        velocityError < absVelocityTol;

                    const bool stagnated =
                        havePreviousErrors &&
                        relPositionErrorChange < relPositionTol &&
                        relVelocityErrorChange < relVelocityTol;

                    if (err.sameActiveParticles && (absoluteConverged || stagnated))
                    {
                        std::cout << " Coupling converged after " << couplingIter << " iterations.\n";
                        couplingConverged = true;
                        break;
                    }

                    previousPositionError = positionError;
                    previousVelocityError = velocityError;
                    havePreviousErrors = true;
                }

                if (!particlesActiveThisStep)
                {
                    couplingConverged = true;
                    nonLinearSolver.solve(x, *timeLoop);
                    xCoupling = x;
                    break;
                }

                nonLinearSolver.solve(x, *timeLoop);

                // add relaxation to coupling update to improve stability.
                if (omega < 1.0 && omega > 0.0)
                {
                    for (std::size_t dofIdx = 0; dofIdx < x.size(); ++dofIdx)
                    {
                        for (int eqIdx = 0; eqIdx < x[dofIdx].size(); ++eqIdx)
                            xCoupling[dofIdx][eqIdx] =
                                (1.0 - omega)*xCoupling[dofIdx][eqIdx] + omega*x[dofIdx][eqIdx];
                    }
                } 
                else if (omega == 1.0)
                    xCoupling = x;
                else
                    DUNE_THROW(Dune::InvalidStateException, "Invalid relaxation factor omega: " + std::to_string(omega));

                previousMovedCloud = currentMovedCloud;
                havePreviousMovedCloud = true;
            }

            // TODO: possibly adjust timestepping here?
            if (!couplingConverged && timeLoop->timeStepIndex() >= spawningStep)
            {
                std::cout << "\n WARNING: particle coupling did not converge after " << maxCouplingIter << " iterations\n";
                throw std::runtime_error("Particle coupling did not converge");
            }

            // this final solve might be redundant if we already solved in the last iteration.
            if (couplingConverged && particlesActiveThisStep)
            {
                x = xCoupling;
                gridVariables->update(x);
                nonLinearSolver.solve(x, *timeLoop);
            }
        }

        // advance to next timestep
        xOld = x;
        gridVariables->advanceTimeStep();

        // logging
        if (particleLogging)
        {
            // log bubble events
            for (const auto& ev : bubbleEvents)
            {
                bubblePoreEventLog.writeRow(
                    tEnd, // or stored particle time if you include it in event
                    ev.dt,
                    timeLoop->timeStepIndex(),
                    ev
                );
            }

            // log pore body data
            updateThroatPhaseFluxes();
            const auto bubbleCounts = particleAlgorithm->bubbleCountInPoreBodies(gridGeometry->numDofs());
            for (const auto& v : vertices(leafGridView))
            {
                const auto poreDofIdx = gridGeometry->vertexMapper().index(v);
                const auto& pos = v.geometry().center();

                const Scalar z = pos[2];
                const Scalar pW = x[poreDofIdx][Indices::pressureIdx];
                const Scalar bubbleVolume = problem->bubbleVolumeInPore(poreDofIdx);
                const auto sourceSummary = problem->poreMassSourceSummary(poreDofIdx);
                poreBodyLog.writeRow(
                    tEnd,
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
        }
                    
        // advance the time loop to the next step
        timeLoop->advanceTimeStep();

        // set new dt as suggested by newton solver
        const Scalar suggestedDt = nonLinearSolver.suggestTimeStepSize(timeLoop->timeStepSize());
        timeLoop->setTimeStepSize(std::min(maxDt, std::max(suggestedDt, minDt)));

        // report statistics of this time step
        std::cout << " Particles active=" << particleAlgorithm->cloud()->size(true)
            << ", total="  << particleAlgorithm->cloud()->size(false) << "\n";
        timeLoop->reportTimeStep();  

        // report fluxes at the top boundary
        const auto [topWFlux, topNFlux] = topBoundaryFlux<TypeTag>(*problem, *gridVariables, x);
        problem->gasStats().continuumGasExitedTopMass += topNFlux * dtStep;
        problem->gasStats().continuumWaterExitedTopMass += topWFlux * dtStep;

        // write vtk output
        if (problem->shouldWriteOutput(timeLoop->timeStepIndex(), *gridVariables))
        {
            const auto& inv = gridVariables->gridFluxVarsCache().invasionState();

            for (std::size_t dof = 0; dof < bubbleVolumeField.size(); ++dof)
            {
                bubbleVolumeField[dof] = problem->bubbleVolumeInPore(dof);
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

            const auto outputTime = timeLoop->time();
            vtkWriter.write(outputTime);
            particleWriter.write(outputTime);
            bubbleLog.write(outputTime, *particleAlgorithm);
        }

    } while (!timeLoop->finished());

    // check that the masses are balanced.
    printMassBalance<TypeTag>(*problem, *gridVariables, x);

    // Check total number of particles
    const auto& c = particleAlgorithm->bubbleCounters();

    std::cout << "\n========== BUBBLE COUNTERS ==========\n";
    std::cout << "Bubbles created:              " << c.created << "\n";
    std::cout << "Bubbles merged:               " << c.merged << "\n";
    std::cout << "Bubbles dissolvedInvaded:     " << c.dissolvedInvaded << "\n";
    std::cout << "Bubbles stuck:                " << c.stuck << "\n";
    std::cout << "Bubbles dissolvedTooBig:      " << c.dissolvedTooBig << "\n";
    std::cout << "Bubbles stuckInlet:           " << c.stuckInlet << "\n";

    std::cout << "Bubbles exited:               " << c.exited << "\n";
    std::cout << "Multi-throat jumping bubbles: " << c.multipleThroatJumps << "\n";
    std::cout << "=====================================\n";

    const auto& s = problem->gasStats();

    std::cout << "\n========== GAS STATISTICS ==========\n";
    std::cout << "Gas produced total:              " << s.bubbleGasMassAdded + s.continuumGasMassAdded << " kg\n";
    std::cout << "Gas produced as bubbles:         " << s.bubbleGasMassAdded << " kg\n";
    std::cout << "Gas produced into continuum:     " << s.continuumGasMassAdded << " kg\n";

    std::cout << "Bubble gas dissolved internally: " << s.dissolvedBubbleGasMass << " kg\n";

    std::cout << "Bubble gas exited top:           " << s.bubbleGasExitedTopMass << " kg\n";
    std::cout << "Continuum gas exited top:        " << s.continuumGasExitedTopMass << " kg\n";
    std::cout << "Continuum water exited top:      " << s.continuumWaterExitedTopMass << " kg\n";

    std::cout << "Total gas exited top:            " << s.bubbleGasExitedTopMass + s.continuumGasExitedTopMass << " kg\n";

    std::cout << "Gas still in active bubbles:     "
            << s.bubbleGasMassAdded
                - s.bubbleGasExitedTopMass
                - s.dissolvedBubbleGasMass
            << " kg\n";

    std::cout << "====================================\n";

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
