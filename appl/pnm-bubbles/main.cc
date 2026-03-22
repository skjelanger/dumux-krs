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
    using GridVariables = GetPropType<TypeTag, Properties::GridVariables>;
    auto gridVariables = std::make_shared<GridVariables>(problem, gridGeometry);
    gridVariables->init(x);

    // get some time loop parameters
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    const auto tEnd = getParam<Scalar>("TimeLoop.TEnd");
    const auto maxDt = getParam<Scalar>("TimeLoop.MaxTimeStepSize");
    auto dt = getParam<Scalar>("TimeLoop.DtInitial");

    // check if we are about to restart a previously interrupted simulation
    Scalar restartTime = 0;
    if (Parameters::getTree().hasKey("Restart") || Parameters::getTree().hasKey("TimeLoop.Restart"))
        restartTime = getParam<Scalar>("TimeLoop.Restart");

    // initialize the vtk output module
    using IOFields = GetPropType<TypeTag, Properties::IOFields>;
    PoreNetwork::VtkOutputModule<GridVariables, GetPropType<TypeTag, Properties::FluxVariables>, SolutionVector> vtkWriter(*gridVariables, x, problem->name());
    IOFields::initOutputModule(vtkWriter); //! Add model specific output fields

    // assemble graviy vector and add it to the vtk
    using GravityVector  = Dune::FieldVector<Scalar, GridView::dimensionworld>;
    std::vector<GravityVector> gravityField(gridGeometry->numDofs(), GravityVector(0.0));
    vtkWriter.addField(gravityField, "GravityField");

    for (const auto& v : vertices(leafGridView)) {
        const auto dof = gridGeometry->vertexMapper().index(v);
        const auto& xg = v.geometry().center();
        gravityField[dof] = problem->spatialParams().gravity(xg);
    }

    // add bubble storage to the vtk
    std::vector<Scalar> bubbleVolumeField(gridGeometry->numDofs(), 0.0);
    vtkWriter.addField(bubbleVolumeField, "bubbleVolumeInPore");

    for (const auto& v : vertices(leafGridView)) {
        const auto dof = gridGeometry->vertexMapper().index(v);
        const auto& xg = v.geometry().center();
        gravityField[dof] = problem->spatialParams().gravity(xg);
        bubbleVolumeField[dof] = problem->bubbleVolumeInPore(dof);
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

    // --- Particle setup --------------------------------------------------
    // Define the particle algorithm's GlobalPosition type
    using GlobalPosition = Dune::FieldVector<double, GridView::dimensionworld>;

    // Gravity callback (must match ParticleAlgorithm::GravityFunction)
    auto gravityFun = [&](const GlobalPosition& x)
    {
        return problem->spatialParams().gravity(x);
    };

    // Construct particle algorithm (saving the pointer)
    auto particleAlgorithm =
        std::make_shared<ParticleAlgorithm<GridGeometry, SpatialParams>>(
            gridGeometry, spatialParams, gravityFun,
            problem->rankedThroatsOfPore(),
            problem->rankedAlignOfPore()
        );

    particleAlgorithm->setInvadedCallback([&](std::size_t elementIdx) -> bool
    {
        const auto& inv = gridVariables->gridFluxVarsCache().invasionState();

        const auto elem = gridGeometry->element(elementIdx);
        return inv.invaded(elem);
    });

    particleAlgorithm->setAddGasMassCallback([&](std::size_t elementIdx, std::size_t localDofIdx, double mGasKg)
    {
        problem->addGasMass(elementIdx, localDofIdx, mGasKg);
    });

    particleAlgorithm->setAddLiquidMassCallback([&](std::size_t elementIdx, std::size_t localDofIdx, double mLiqKg)
    {
        problem->addLiquidMass(elementIdx, localDofIdx, mLiqKg);
    });

    particleAlgorithm->setAddBubbleVolumeCallback( [&](std::size_t elementIdx, std::size_t localDofIdx, double volume)
    { 
        problem->addBubbleVolume(elementIdx, localDofIdx, volume); 
    });

    particleAlgorithm->setRemoveBubbleVolumeCallback( [&](std::size_t elementIdx, std::size_t localDofIdx, double volume)
    { 
        problem->removeBubbleVolume(elementIdx, localDofIdx, volume); } 
    );
    
    particleAlgorithm->setMoveBubbleVolumeCallback([&](std::size_t elementIdx, std::size_t fromLocalDofIdx, std::size_t toLocalDofIdx, double volume)
    {
        problem->moveBubbleVolume(elementIdx, fromLocalDofIdx, toLocalDofIdx, volume);
    });

    problem->setMaxBubbleRadiusInThroatCallback(
        [pa = particleAlgorithm](std::size_t throatIdx)
        {
            return pa->maxBubbleRadiusInThroat(throatIdx);
        }
    );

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

    std::vector<Scalar> throatWettingFlux(leafGridView.size(0), 0.0);    
    auto updateThroatWettingFlux = [&]()
    {
        using FluxVariables = GetPropType<TypeTag, Properties::FluxVariables>;
        using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;

        constexpr int wPhaseIdx = FluidSystem::phase0Idx;

        std::fill(throatWettingFlux.begin(), throatWettingFlux.end(), 0.0);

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

            const auto localS0 = particleAlgorithm->localDofIdxS0(throatIdx);
            const auto localS1 = particleAlgorithm->localDofIdxS1(throatIdx);

            for (const auto& scvf : scvfs(fvGeometry))
            {
                if (scvf.boundary())
                    continue;

                FluxVariables fluxVars;
                fluxVars.init(*problem, element, fvGeometry, elemVolVars, scvf, elemFluxVarsCache);

                auto upwindTerm = [wPhaseIdx](const auto& volVars)
                {
                    return volVars.mobility(wPhaseIdx);
                };

                const Scalar qRaw = fluxVars.advectiveFlux(wPhaseIdx, upwindTerm);

                const auto insideLocal  = fvGeometry.scv(scvf.insideScvIdx()).localDofIndex();
                const auto outsideLocal = fvGeometry.scv(scvf.outsideScvIdx()).localDofIndex();

                Scalar qS0toS1 = 0.0;

                if (insideLocal == localS0 && outsideLocal == localS1)
                    qS0toS1 = qRaw;
                else if (insideLocal == localS1 && outsideLocal == localS0)
                    qS0toS1 = -qRaw;
                else
                    DUNE_THROW(Dune::InvalidStateException,
                        "Unexpected SCVF orientation: not between local S0 and S1");

                throatWettingFlux[throatIdx] = qS0toS1;
                break;
            }
        }
    };

    particleAlgorithm->setGetThroatWaterFluxCallback(
        [&](std::size_t throatIdx) -> double
        {
            const Scalar wettingFlux = throatWettingFlux.at(throatIdx);
            // const Scalar bubbleFlux = problem->bubbleFluxInThroat(throatIdx);
            // if (bubbleFlux > 1e-13)
            //     std::cout << "Wetting flux: " << wettingFlux << ", bubbleFlux " << bubbleFlux << ".\n";
            return wettingFlux;
        }
    );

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

    // Particle output
    Dumux::IO::Particles::Writer particleWriter(particleAlgorithm->cloud(), "bubbles");

    // write particle id too (optional but nice)
    particleWriter.addParticleIDs();
    particleWriter.write(0.0);

    // add radius as scalar point field
    using Particle = typename std::remove_cvref_t<decltype(*particleAlgorithm->cloud())>::Particle;
    particleWriter.addParticleData([&](const Particle& p) -> double {
        return particleAlgorithm->data()[p.id()].radius; }, "bubbleRadius");

    // time loop
    timeLoop->start(); do
    {
        // time at beginning of this PDE step
        const Scalar dtStep = timeLoop->timeStepSize();
        const auto tStart = timeLoop->time();
        const auto tEnd   = tStart + dtStep;        
        
        // Set current timestep so that bubble gas sources can calculate injectionr ate
        problem->setCurrentDt(timeLoop->timeStepSize());  // dt used for THIS solve

        // reset bubble settings
        problem->resetBubbleSources();
        problem->setPrevBubbleVolume();
        updateThroatWettingFlux();

        // Move particles with substepping over the PDE step
        const Scalar minParticleDt = getParam<Scalar>("Particles.MinDtParticles", 1e-5);
        int nSub = std::max(1, static_cast<int>(std::ceil(dtStep / minParticleDt)));
        auto timeLoopParticles = std::make_shared<TimeLoop<double>>(tStart, nSub, tEnd);

        timeLoopParticles->start();
        while (!timeLoopParticles->finished())
        {
            particleAlgorithm->run(timeLoopParticles->timeStepSize());
            std::cout << "Number of particles: " << particleAlgorithm->cloud()->size() << "\n\n";
            timeLoopParticles->advanceTimeStep();

            //particleWriter.write(timeLoopParticles->time());
            //timeLoopParticles->reportTimeStep();
        }
        timeLoopParticles->finalize();

        // solving the system
        nonLinearSolver.solve(x, *timeLoop);

        // make the new solution the old solution
        xOld = x;
        gridVariables->advanceTimeStep();
                    
        // advance the time loop to the next step
        timeLoop->advanceTimeStep();

        // set new dt as suggested by newton solver
        const Scalar minDt = getParam<Scalar>("TimeLoop.minDt", 1e-3);
        timeLoop->setTimeStepSize(std::min(nonLinearSolver.suggestTimeStepSize(timeLoop->timeStepSize()), minDt));

        // report statistics of this time step
        std::cout << " Particles active=" << particleAlgorithm->cloud()->size(true)
            << ", total="  << particleAlgorithm->cloud()->size(false) << "\n";
        timeLoop->reportTimeStep();

        // write vtk output
        if(problem->shouldWriteOutput(timeLoop->timeStepIndex(), *gridVariables))
        {
            for (std::size_t dof = 0; dof < bubbleVolumeField.size(); ++dof)
                bubbleVolumeField[dof] = problem->bubbleVolumeInPore(dof);

            const auto outputTime = timeLoop->time();
            vtkWriter.write(outputTime);
            particleWriter.write(outputTime);
            bubbleLog.write(outputTime, *particleAlgorithm);
        }

    } while (!timeLoop->finished());

    // check that the masses are balanced.
    printMassBalance<TypeTag>(*problem, *gridVariables, x);

    // Check total number of particles
    std::cout << "\nTotal particles created: " << particleAlgorithm->bubbleCounter() << ".\n";
    std::cout << "Total multi-throat jumping particles: " << particleAlgorithm->multipleThroatJumpCounter() << ".\n\n";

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
