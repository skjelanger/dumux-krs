// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-License-Identifier: GPL-3.0-or-later
//
#include <config.h>

#include <iostream>
#include <random>

#include <dune/common/parallel/mpihelper.hh>
#include <dune/common/timer.hh>
#include <dune/common/version.hh>

#include <dumux/common/initialize.hh>
#include <dumux/common/dumuxmessage.hh>
#include <dumux/common/parameters.hh>
#include <dumux/common/properties.hh>

#include <dumux/io/vtkoutputmodule.hh>
#include <dumux/io/grid/gridmanager_ug.hh>

#include <dumux/linear/istlsolvers.hh>
#include <dumux/linear/stokes_solver.hh>

#include <dumux/multidomain/fvassembler.hh>
#include <dumux/multidomain/traits.hh>
#include <dumux/multidomain/newtonsolver.hh>

#include <dumux/freeflow/navierstokes/velocityoutput.hh>

#include "properties.hh"

template<class Vector, class MomGG, class MassGG, class MomP, class MomIdx, class MassIdx>
auto dirichletDofs(std::shared_ptr<MomGG> momentumGridGeometry,
                   std::shared_ptr<MassGG> massGridGeometry,
                   std::shared_ptr<MomP> momentumProblem,
                   MomIdx momentumIdx, MassIdx massIdx)
{
    Vector dirichletDofs;
    dirichletDofs[momentumIdx].resize(momentumGridGeometry->numDofs());
    dirichletDofs[massIdx].resize(massGridGeometry->numDofs());
    dirichletDofs = 0.0;

    auto fvGeometry = localView(*momentumGridGeometry);
    for (const auto& element : elements(momentumGridGeometry->gridView()))
    {
        fvGeometry.bind(element);
        for (const auto& scv : scvs(fvGeometry))
        {
            if (momentumGridGeometry->dofOnBoundary(scv.dofIndex()))
            {
                const auto bcTypes = momentumProblem->boundaryTypes(element, scv);
                for (int i = 0; i < bcTypes.size(); ++i)
                    if (bcTypes.isDirichlet(i))
                        dirichletDofs[momentumIdx][scv.dofIndex()][i] = 1.0;
            }
        }
    }

    return dirichletDofs;
}

template<class MomentumGridGeometry,
         class MomentumGridVariables,
         class MomentumProblem,
         class MomentumSolutionVector>
double
computeForces(const std::shared_ptr<MomentumGridGeometry>& gg,
              const std::shared_ptr<MomentumGridVariables>& gv,
              const std::shared_ptr<MomentumProblem>& problem,
              const MomentumSolutionVector& xMomentum)
{
    using Scalar = double;
    using VelocityVector = Dune::FieldVector<
        Scalar,
        MomentumGridGeometry::GridView::dimensionworld
    >;

    VelocityVector traction(0.0); // accumulate full vector traction

    auto fvGeometry      = localView(*gg);
    auto volVarsLV       = localView(gv->curGridVolVars());
    auto fluxVarsCacheLV = localView(gv->gridFluxVarsCache());

    // -----------------------------
    // integrate traction over bubble
    // -----------------------------
    for (const auto& element : elements(gg->gridView()))
    {
        fvGeometry.bind(element);
        volVarsLV.bind(element, fvGeometry, xMomentum);
        fluxVarsCacheLV.bind(element, fvGeometry, volVarsLV);

        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (!scvf.boundary())
                continue;

            const auto& xFace = scvf.ipGlobal();
            if (!problem->isBubble(xFace))
                continue;

            auto sigmaN = problem->bubbleTraction(
                element, fvGeometry, volVarsLV, fluxVarsCacheLV, scvf
            );

            const Scalar A = scvf.area();
            traction.axpy(A, sigmaN);  // traction += A * sigmaN
        }
    }

    // -----------------------------
    // buoyancy, drag, drag coeff
    // -----------------------------
    const Scalar vb = problem->wallVelocity();
    const Scalar rb = problem->bubbleRadius();
    const Scalar rhoL = problem->liquidDensity();
    const Scalar rhoG = problem->gasDensity();
    const Scalar deltaRho = std::abs(rhoL - rhoG);
    const Scalar g = problem->gravityAcceleration();
    const Scalar V = (4.0/3.0) * M_PI * rb*rb*rb;

    const Scalar buoyancyForce = -deltaRho * V * g;
    const Scalar dragForce = traction[2] - buoyancyForce; // z-component
    const Scalar dragCoeff = dragForce / vb;

    std::cout << "\n" << "Traction X " << traction[0]
              << ", Y " << traction[1]
              << ", Z " << traction[2] << "\n"
              << "Buoyancy: "     << buoyancyForce
              << ", Drag: "         << dragForce
              << ", difference: " << std::abs(dragForce)-std::abs(buoyancyForce) << "\n"
              << "DragCoeff: "    << dragCoeff     << "\n";

    // new wall velocity such that drag + buoyancy ≈ 0
    const Scalar wallVelocity = -buoyancyForce / dragCoeff;
    std::cout << "Wall velocity: " << wallVelocity << "\n";

    return wallVelocity;
}


int main(int argc, char** argv)
{
    using namespace Dumux;

    // define the type tag for this problem
    using MomentumTypeTag = Properties::TTag::TYPETAG_MOMENTUM;
    using MassTypeTag = Properties::TTag::TYPETAG_MASS;

    // initialize MPI, finalize is done automatically on exit
    initialize(argc, argv);
    const auto& mpiHelper = Dune::MPIHelper::instance();

    Dune::Timer timer;

    // print dumux start message
    if (mpiHelper.rank() == 0)
        DumuxMessage::print(/*firstCall=*/true);

    // parse command line arguments and input file
    Parameters::init(argc, argv);

    // create a grid
    using Grid = GetPropType<MassTypeTag, Properties::Grid>;
    Dumux::GridManager<Grid> gridManager;
    gridManager.init();

    ////////////////////////////////////////////////////////////
    // run instationary non-linear problem on this grid
    ////////////////////////////////////////////////////////////

    // we compute on the leaf grid view
    const auto& leafGridView = gridManager.grid().leafGridView();
    std::cout << "Grid overlap size: " << leafGridView.overlapSize(0) << std::endl;
    std::cout << "Grid ghost size: " << leafGridView.ghostSize(0) << std::endl;

    // create the finite volume grid geometry
    using MomentumGridGeometry = GetPropType<MomentumTypeTag, Properties::GridGeometry>;
    auto momentumGridGeometry = std::make_shared<MomentumGridGeometry>(leafGridView);
    using MassGridGeometry = GetPropType<MassTypeTag, Properties::GridGeometry>;
    auto massGridGeometry = std::make_shared<MassGridGeometry>(leafGridView);

    // the coupling manager
    using CouplingManager = GetPropType<MomentumTypeTag, Properties::CouplingManager>;
    auto couplingManager = std::make_shared<CouplingManager>();

    // the problems (boundary conditions)
    using MomentumProblem = GetPropType<MomentumTypeTag, Properties::Problem>;
    auto momentumProblem = std::make_shared<MomentumProblem>(momentumGridGeometry, couplingManager);
    using MassProblem = GetPropType<MassTypeTag, Properties::Problem>;
    auto massProblem = std::make_shared<MassProblem>(massGridGeometry, couplingManager);

    // the solution vector
    constexpr auto momentumIdx = CouplingManager::freeFlowMomentumIndex;
    constexpr auto massIdx = CouplingManager::freeFlowMassIndex;
    using Traits = MultiDomainTraits<MomentumTypeTag, MassTypeTag>;
    using SolutionVector = typename Traits::SolutionVector;
    SolutionVector x;
    x[momentumIdx].resize(momentumGridGeometry->numDofs());
    x[massIdx].resize(massGridGeometry->numDofs());
    std::cout << "Total number of dofs on rank " << mpiHelper.rank() << ": "
        << massGridGeometry->numDofs() + momentumGridGeometry->numDofs()*MomentumGridGeometry::GridView::dimension
        << std::endl;

    // the grid variables
    using MomentumGridVariables = GetPropType<MomentumTypeTag, Properties::GridVariables>;
    auto momentumGridVariables = std::make_shared<MomentumGridVariables>(momentumProblem, momentumGridGeometry);
    using MassGridVariables = GetPropType<MassTypeTag, Properties::GridVariables>;
    auto massGridVariables = std::make_shared<MassGridVariables>(massProblem, massGridGeometry);

    // compute coupling stencil and afterwards initialize grid variables (need coupling information)
    couplingManager->init(momentumProblem, massProblem, std::make_tuple(momentumGridVariables, massGridVariables), x);
    massGridVariables->init(x[massIdx]);
    momentumGridVariables->init(x[momentumIdx]);

    using Assembler = MultiDomainFVAssembler<Traits, CouplingManager, DiffMethod::numeric>;
    auto assembler = std::make_shared<Assembler>(std::make_tuple(momentumProblem, massProblem),
                                                 std::make_tuple(momentumGridGeometry, massGridGeometry),
                                                 std::make_tuple(momentumGridVariables, massGridVariables),
                                                 couplingManager);

    // initialize the vtk output module
    constexpr bool isDiamond = MassGridGeometry::discMethod == DiscretizationMethods::fcdiamond;
    const auto mode = isDiamond ? Dune::VTK::nonconforming : Dune::VTK::conforming;
    using IOFields = GetPropType<MassTypeTag, Properties::IOFields>;
    VtkOutputModule vtkWriter(*massGridVariables, x[massIdx], massProblem->name(), "", mode);
    IOFields::initOutputModule(vtkWriter); // Add model specific output fields
    vtkWriter.addVelocityOutput(std::make_shared<NavierStokesVelocityOutput<MassGridVariables>>());
    vtkWriter.write(0.0);

    // the linearize and solve
    std::cout << "\n===== FIRST ITERATION =====\n"; 
    auto const wallVelocity1 = momentumProblem->wallVelocity();

    if (getParam<bool>("LinearSolver.UseIterativeSolver", false))
    {
        using Matrix = typename Assembler::JacobianMatrix;
        using Vector = typename Assembler::ResidualType;
        using LinearSolver = StokesSolver<Matrix, Vector, MomentumGridGeometry, MassGridGeometry>;
        auto dDofs = dirichletDofs<Vector>(momentumGridGeometry, massGridGeometry, momentumProblem, momentumIdx, massIdx);
        auto linearSolver = std::make_shared<LinearSolver>(momentumGridGeometry, massGridGeometry, dDofs);
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }
    else
    {
        using LinearSolver = UMFPackIstlSolver<SeqLinearSolverTraits, LinearAlgebraTraitsFromAssembler<Assembler>>;
        auto linearSolver = std::make_shared<LinearSolver>();
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }

    // write vtk output
    vtkWriter.write(1.0);

    // update coupling manager for output
    couplingManager->updateSolution(x);

    // calculate drag force again and set new wall velocity
    auto wallVelocity2 = computeForces(momentumGridGeometry,
                  momentumGridVariables,
                  momentumProblem,
                  x[momentumIdx]);

    momentumProblem->setWallVelocity(wallVelocity2);

    // Solve system again but with new velocity,
    std::cout << "\n===== SECOND ITERATION =====\n"; 
    if (getParam<bool>("LinearSolver.UseIterativeSolver", false))
    {
        using Matrix = typename Assembler::JacobianMatrix;
        using Vector = typename Assembler::ResidualType;
        using LinearSolver = StokesSolver<Matrix, Vector, MomentumGridGeometry, MassGridGeometry>;
        auto dDofs = dirichletDofs<Vector>(momentumGridGeometry, massGridGeometry, momentumProblem, momentumIdx, massIdx);
        auto linearSolver = std::make_shared<LinearSolver>(momentumGridGeometry, massGridGeometry, dDofs);
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }
    else
    {
        using LinearSolver = UMFPackIstlSolver<SeqLinearSolverTraits, LinearAlgebraTraitsFromAssembler<Assembler>>;
        auto linearSolver = std::make_shared<LinearSolver>();
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }

    vtkWriter.write(2.0);

    // calculate drag force again and set new wall velocity
    auto wallVelocity3 = computeForces(momentumGridGeometry,
                  momentumGridVariables,
                  momentumProblem,
                  x[momentumIdx]);

    momentumProblem->setWallVelocity(wallVelocity3);

    // Solve system again but with new velocity,
    std::cout << "\n===== THIRD ITERATION =====\n"; 
    if (getParam<bool>("LinearSolver.UseIterativeSolver", false))
    {
        using Matrix = typename Assembler::JacobianMatrix;
        using Vector = typename Assembler::ResidualType;
        using LinearSolver = StokesSolver<Matrix, Vector, MomentumGridGeometry, MassGridGeometry>;
        auto dDofs = dirichletDofs<Vector>(momentumGridGeometry, massGridGeometry, momentumProblem, momentumIdx, massIdx);
        auto linearSolver = std::make_shared<LinearSolver>(momentumGridGeometry, massGridGeometry, dDofs);
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }
    else
    {
        using LinearSolver = UMFPackIstlSolver<SeqLinearSolverTraits, LinearAlgebraTraitsFromAssembler<Assembler>>;
        auto linearSolver = std::make_shared<LinearSolver>();
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);
    }

    vtkWriter.write(3.0);

    // calculate drag force again to see that it cancels
    auto wallVelocity4 = computeForces(momentumGridGeometry,
                  momentumGridVariables,
                  momentumProblem,
                  x[momentumIdx]);

    std::cout << "\n===== SUMMARY =====" << "\n"
            << "Initial velocity: " << wallVelocity1 
            << ", first velocity: " << wallVelocity2 
            << ", second velocity: " << wallVelocity3
            << ", final velocity: " << wallVelocity4 <<  ".\n";

    // todo: calculate stokes / Hadmaard-Rybczynski velocities and compare.
    
    timer.stop();
    const auto& comm = leafGridView.comm();
    std::cout << "Simulation took " << timer.elapsed() << " seconds on "
              << comm.size() << " processes.\n"
              << "The cumulative CPU time was " << timer.elapsed()*comm.size() << " seconds.\n";

    ////////////////////////////////////////////////////////////
    // finalize, print dumux message to say goodbye 
    ////////////////////////////////////////////////////////////

    // print dumux end message
    if (mpiHelper.rank() == 0)
    {
        Parameters::print();
        DumuxMessage::print(/*firstCall=*/false);
    }

    return 0;
}
