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

    // reset bubble settings
    problem->resetBubbleGasSources();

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

    particleAlgorithm->setInvadedCallback([&](std::size_t eIdx) -> bool
    {
        const auto& inv = gridVariables->gridFluxVarsCache().invasionState();

        const auto elem = gridGeometry->element(eIdx);
        return inv.invaded(elem);
    });

    particleAlgorithm->setDissolveCallback([&](std::size_t poreDofIdx, double mGasKg)
    {
        problem->addBubbleGasMass(poreDofIdx, mGasKg);
    });


    particleAlgorithm->setAddBubbleVolumeCallback( [&](std::size_t pore, double V)
    { 
        problem->addBubbleVolume(pore, V); 
    });

    particleAlgorithm->setRemoveBubbleVolumeCallback( [&](std::size_t pore, double V)
    { 
        problem->removeBubbleVolume(pore, V); } 
    );
    
    particleAlgorithm->setMoveBubbleVolumeCallback([&](std::size_t fromPore, std::size_t toPore, double volume)
    {
        problem->moveBubbleVolume(fromPore, toPore, volume);
    });

    problem->setMaxBubbleRadiusInThroatCallback(
        [pa = particleAlgorithm](std::size_t throatIdx)
        {
            // false = center-based rule (your described s>R/L and s<1-R/L)
            // true  = include bubble radius margin (often more physical)
            return pa->maxBubbleRadiusInThroat(throatIdx, /*useBubbleRadiusMargin=*/false);
        }
    );

    particleAlgorithm->setGetPorePressureCallback([&](std::size_t poreDofIdx)
    {
        // assumes primary variable pressureIdx corresponds to wetting pressure
        const double pw = x[poreDofIdx][Indices::pressureIdx];
        return std::make_pair(pw, 0.0);
    });

    // pore volume function
    std::vector<Scalar> poreVolume(gridGeometry->numDofs(), 0.0);
    auto fvGeometry = localView(*gridGeometry);
    for (const auto& element : elements(leafGridView))
    {
        fvGeometry.bind(element);
        for (const auto& scv : scvs(fvGeometry))
            poreVolume[scv.dofIndex()] += scv.volume();
    }

    particleAlgorithm->setGetPoreGasInfoCallback([&](std::size_t poreDofIdx)
    {
        const double sn = x[poreDofIdx][Indices::saturationIdx];
        const double Vp = poreVolume[poreDofIdx];
        return std::make_tuple(sn, Vp);
    });
    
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

    // add radius as scalar point field
    using Particle = typename std::remove_cvref_t<decltype(*particleAlgorithm->cloud())>::Particle;
    particleWriter.addParticleData([&](const Particle& p) -> double {
        return particleAlgorithm->data()[p.id()].radius; }, "bubbleRadius");

    // time loop
    timeLoop->start(); do
    {
        // time at beginning of this PDE step
        const auto tStartParticles = timeLoop->time();
        
        // Set current timestep so that bubble gas sources can calculate injectionr ate
        problem->setCurrentDt(timeLoop->timeStepSize());  // dt used for THIS solve

        // try solving the non-linear system
        nonLinearSolver.solve(x, *timeLoop);

        // reset bubble settings
        problem->resetBubbleGasSources();

        // make the new solution the old solution
        xOld = x;
        gridVariables->advanceTimeStep();
                    
        // advance the time loop to the next step
        timeLoop->advanceTimeStep();

        // write vtk output and refresh gravity field
        if(problem->shouldWriteOutput(timeLoop->timeStepIndex(), *gridVariables))
        {
            vtkWriter.write(timeLoop->time());
            bubbleLog.write(timeLoop->time(), *particleAlgorithm);
        }

        // set new dt as suggested by newton solver
        const Scalar minDt = getParam<Scalar>("TimeLoop.minDt", 1e-3);
        timeLoop->setTimeStepSize(std::min(nonLinearSolver.suggestTimeStepSize(timeLoop->timeStepSize()), minDt));

        const auto tEndParticles = timeLoop->time();
        const Scalar minParticleDt = getParam<Scalar>("Problem.MinDtParticles", 2e-5);

        if (minParticleDt <= 0.0)
        {
            const Scalar dtParticles = timeLoop->time() - tStartParticles;
            particleAlgorithm->run(dtParticles);
            particleWriter.write(timeLoop->time());
        }
        else 
        {
            // Move particles with substepping over the PDE step
            const auto dtParticles = (tEndParticles-tStartParticles);

            int nSub = std::max(1, static_cast<int>(std::ceil(dtParticles / minParticleDt)));
            auto timeLoopParticles = std::make_shared<TimeLoop<double>>(tStartParticles, nSub, tEndParticles);

            timeLoopParticles->start();
            while (!timeLoopParticles->finished())
            {
                particleAlgorithm->run(timeLoopParticles->timeStepSize());
                std::cout << "Number of particles: " << particleAlgorithm->cloud()->size() << std::endl;
                timeLoopParticles->advanceTimeStep();

                particleWriter.write(timeLoopParticles->time());
                //timeLoopParticles->reportTimeStep();
            }
            timeLoopParticles->finalize();

            // report statistics of this time step
            std::cout << " Particles active=" << particleAlgorithm->cloud()->size(true)
                << ", total="  << particleAlgorithm->cloud()->size(false) << "\n";
            timeLoop->reportTimeStep();
        }


    } while (!timeLoop->finished());

    // check that the masses are balanced.
    printMassBalance<TypeTag>(*problem, *gridVariables, x);

    // Check total number of particles
    std::cout << "\nTotal particles created: " << particleAlgorithm->bubbleCounter() << ".\n";
    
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
