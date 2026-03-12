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

#include <dumux/freeflow/navierstokes/momentum/velocityoutput.hh>

#include "properties.hh"

struct Residual2
{
    double traction = 0.0;
    double flux = 0.0;
};

struct Jacobian2
{
    double a11 = 0.0; // d traction / d wallVelocity
    double a12 = 0.0; // d traction / d pressureGradient
    double a21 = 0.0; // d flux     / d wallVelocity
    double a22 = 0.0; // d flux     / d pressureGradient
};

inline double safePerturbation(double x, double absEps, double relEps = 1e-6)
{
    return std::max(absEps, relEps * std::max(std::abs(x), 1.0));
}

inline std::pair<double, double> solve2x2(
    double a11, double a12,
    double a21, double a22,
    double b1,  double b2)
{
    const double det = a11*a22 - a12*a21;
    if (std::abs(det) < 1e-30)
        throw std::runtime_error("2x2 Jacobian is singular or nearly singular.");

    const double x1 = ( b1*a22 - b2*a12) / det;
    const double x2 = (-b1*a21 + b2*a11) / det;
    return {x1, x2};
}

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

template<class GridView>
double computeMeshVolume(const GridView& gv)
{
    double V_local = 0.0;

    for (const auto& e : elements(gv))
        V_local += e.geometry().volume();  // element volume in world units

    return gv.comm().sum(V_local); // MPI sum
}

template<class MomentumGridGeometry,
         class MomentumGridVariables,
         class MomentumProblem,
         class MomentumSolutionVector>
std::tuple<double, double, double> // tractionZ, dragForce, buoyancyForce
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

    VelocityVector traction(0.0);

    auto fvGeometry      = localView(*gg);
    auto volVarsLV       = localView(gv->curGridVolVars());
    auto fluxVarsCacheLV = localView(gv->gridFluxVarsCache());

    for (const auto& element : elements(gg->gridView()))
    {
        fvGeometry.bind(element);
        volVarsLV.bind(element, fvGeometry, xMomentum);
        fluxVarsCacheLV.bind(element, fvGeometry, volVarsLV);

        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (!scvf.boundary())
                continue;

            const auto& globalPos = scvf.ipGlobal();
            if (!problem->isBubble(globalPos))
                continue;

            auto sigmaN = problem->bubbleTraction(
                element, fvGeometry, volVarsLV, fluxVarsCacheLV, scvf
            );

            const Scalar A = scvf.area();
            traction.axpy(A, sigmaN);
        }
    }

    const Scalar rb  = problem->bubbleRadius();
    const Scalar rhoL = problem->liquidDensity();
    const Scalar rhoG = problem->gasDensity();
    const Scalar deltaRho = std::abs(rhoL - rhoG);
    const Scalar g   = problem->gravityAcceleration();
    const auto V_quarter   = (4.0/3.0) * M_PI * rb*rb*rb;

    const int scale = problem->isQuarterized() ? 4 : 1;
    auto V_full = scale * V_quarter; // scaling if quarterized.

    const Scalar buoyancyForce = -deltaRho * V_full * g; // constant in u
    const Scalar dragForce = traction[2] - buoyancyForce;

    std::cout << "\nTraction X " << traction[0]
              << ", Y " << traction[1]
              << ", Z " << traction[2] << "\n"
              << "Buoyancy: "     << buoyancyForce
              << ", Drag: "       << dragForce
              << ", difference: " << std::abs(dragForce)-std::abs(buoyancyForce) << "\n"
              << "Volume quarter: " << V_quarter << ", full: " << V_full << "\n";

    return {traction[2], dragForce, buoyancyForce};
}

template<class MomentumGridGeometry,
         class MomentumGridVariables,
         class MomentumProblem,
         class MomentumSolutionVector>
std::pair<double,double>  // {u_avg, Q}
computeVolumetricFluxLabFrameAtInlet(
    const std::shared_ptr<MomentumGridGeometry>& gg,
    const std::shared_ptr<MomentumGridVariables>& gv,
    const std::shared_ptr<MomentumProblem>& problem,
    const MomentumSolutionVector& xMomentum,
    const double wallVelocity
)
{
    static constexpr int dim = MomentumGridGeometry::GridView::dimension;
    static constexpr int dimWorld = MomentumGridGeometry::GridView::dimensionworld;
    using VelocityVector = Dune::FieldVector<double, dimWorld>;

    double Q_local = 0.0;
    double A_local = 0.0;
    double umax = 0.0;

    auto fvGeometry = localView(*gg);
    auto volVarsLV  = localView(gv->curGridVolVars());

    for (const auto& element : elements(gg->gridView()))
    {
        fvGeometry.bind(element);
        volVarsLV.bind(element, fvGeometry, xMomentum);

        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (!scvf.boundary())
                continue;

            const auto& xFace = scvf.ipGlobal();
            if (!problem->isBottom(xFace))
                continue;

            const auto n = scvf.unitOuterNormal();
            const double A = scvf.area();

            const auto& scv = fvGeometry.scv(scvf.insideScvIdx());
            const auto& volVars = volVarsLV[scv];

            VelocityVector u(0.0);
            for (int d = 0; d < dim; ++d)
                u[d] = volVars.velocity(d);

            // bubble-frame -> lab-frame
            u[2] -= wallVelocity;

            Q_local += (u * n) * A;
            A_local += A;
            umax = std::max(umax, u.two_norm());
        }
    }

    const auto& comm = gg->gridView().comm();
    const double Q_quarter = -comm.sum(Q_local); //flip the sign of the flux, due to the direction of the normal vector.
    const double A_quarter = comm.sum(A_local);

    const int scale = problem->isQuarterized() ? 4 : 1;

    const double Q_full = scale * Q_quarter;
    const double A_full = scale * A_quarter;

    const double u_avg_full = (A_full > 0.0) ? (Q_full / A_full) : 0.0;

    if (comm.rank() == 0)
    {
        std::cout << "\n[Inlet flux diagnostics]\n"
                  << "  Integrated area (quarter): " << A_quarter << " m^2\n"
                  << "  Integrated area (full):    " << A_full    << " m^2\n"
                  << "  Volumetric flux (quarter): " << Q_quarter << " m^3/s\n"
                  << "  Volumetric flux (full):    " << Q_full    << " m^3/s\n"
                  << "  Average inlet velocity:    " << u_avg_full << " m/s\n"
                  << "  Max inlet speed |u|:       " << umax  << " m/s\n";
    }

    return {u_avg_full, Q_full};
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

    // Element-wise boundary label:
    // 0 = interior
    // 1 = wall
    // 2 = symmetry plane
    // 3 = bottom (inlet)
    // 4 = top (outlet)
    // 5 = bubble surface
    std::vector<int> bcId(leafGridView.size(0), 0);

    auto fvGeometry = localView(*momentumGridGeometry);
    for (const auto& element : elements(leafGridView))
    {
        const auto eIdx = massGridGeometry->elementMapper().index(element);

        int label = 0;

        fvGeometry.bind(element);

        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (!scvf.boundary())
                continue;

            const auto& p = scvf.ipGlobal();

            const bool wall = momentumProblem->isWall(p);
            const bool sym  = momentumProblem->isSymmetryPlane(p);
            const bool bot  = momentumProblem->isBottom(p);
            const bool top  = momentumProblem->isTop(p);
            const bool bub  = momentumProblem->isBubble(p);

            if (bub)    label = 5;
            if (bot)    label = 3;
            if (top)    label = 4;
            if (wall)   label = 1;
            if (sym)    label = 2;
        }

        bcId[eIdx]   = label;
    }

    // Add as cell data (element data)
    vtkWriter.addField(bcId,   "bc_id");

    auto solveSystem = [&](double timeTag)
    {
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

        vtkWriter.write(timeTag);
        couplingManager->updateSolution(x);
    };

    // write initial field (u=0 etc.)
    vtkWriter.write(0.0);

    std::cout << "\n===== ITERATIVE COUPLING START =====\n";

    auto solveAndEvaluate = [&](double trialWallVelocity,
                                 double trialPressureGradient,
                                 double timeTag)
    {
        momentumProblem->setWallVelocity(trialWallVelocity);
        momentumProblem->setPressureGradient(trialPressureGradient);

        solveSystem(timeTag);

        auto [traction, drag, buoyancy] =
            computeForces(momentumGridGeometry,
                          momentumGridVariables,
                          momentumProblem,
                          x[momentumIdx]);

        auto [avgWaterVelocity, flux] =
            computeVolumetricFluxLabFrameAtInlet(
                momentumGridGeometry,
                momentumGridVariables,
                momentumProblem,
                x[momentumIdx],
                trialWallVelocity
            );

        return std::tuple<Residual2, double, double, double>{
            Residual2{traction, flux},
            drag,
            buoyancy,
            avgWaterVelocity
        };
    };

    // problem settings
    const auto bubbleRadius = getParam<double>("Problem.BubbleRadius");
    double wallVelocity = momentumProblem->wallVelocity();
    double newWallVelocity = wallVelocity;
    const auto hadamardVelocity = momentumProblem->hadamardVelocity();
    double viscosity = getParam<double>("Component.LiquidDynamicViscosity");
    double gForce = getParam<double>("Problem.gForce");
    std::cout << "Initial wall velocity (Hadamard-Rybczynski): " << wallVelocity << "\n";

    // initializing values
    double buoyancyFinal = 0.0;
    double dragFinal = 0.0;

    // calculate bubble volume (if radius is bigger than half the domain length)
    // TODO: ADD GUARD AGAINST QUARTER DOMAINS
    std::cout << "Bubble radius: " << bubbleRadius << ".\n";
    const auto vMesh = computeMeshVolume(leafGridView);
    const auto domainVolume =  momentumProblem->domainLengthZ() * momentumProblem->domainArea();
    const auto expectedBubbleVolume =  (4.0/3.0) * 3.141592 * bubbleRadius*bubbleRadius*bubbleRadius;
    std::cout << "Mesh volume (sum of elements) = " << vMesh << " m^3\n"
                << " expected bubble volume: " <<expectedBubbleVolume <<
                "\nCalculated bubble volume: " << domainVolume - vMesh << "\n";

    if (std::abs(domainVolume - expectedBubbleVolume) > 1e-12)
        std::cout << "WARNING: Large analytical/calculated bubble volume discrepancy.\n";

    // check driving potential
    const double initialDrivingPressure = momentumProblem->drivingPressure();
    double drivingPressure = initialDrivingPressure;
    const bool convergeFlux = (drivingPressure == 0.0) ? true: false;
    double pressureGradient = momentumProblem->pressureGradient();
    double newPressureGradient = pressureGradient;
    double flux = 0.0;
    double avg_water_velocity = 0.0;
    double conductance = 0.0;

    // solver settings
    const int maxIter = getParam<int>("Problem.MaxBalancingIterations", 10);
    int iterations = 0;
    double ratio = 100.0;

    const double tractionTol = 1e-15;
    const double fluxTol = 1e-8;

    const double fdWallAbs = 1e-9;
    const double fdPressAbs = 1e-3;

    const double newtonDamping = getParam<double>("Problem.CoupledUpdateDamping", 1.0);

    for (int it = 0; it < maxIter; ++it)
    {
        std::cout << "\n===== ITERATION " << (it+1) << " =====\n";
        iterations += 1;

        // 1) Evaluate residuals at current iterate
        auto [F0, drag, buoyancy, avgWaterVelocity] = solveAndEvaluate(wallVelocity, pressureGradient, /*timeTag=*/it+1);

        const double traction = F0.traction;
        flux = F0.flux;
        avg_water_velocity = avgWaterVelocity;

        std::cout << "tractionZ = " << traction << "\n"
                  << "buoyancy = " << buoyancy << "\n"
                  << "drag = " << drag << "\n"
                  << "avg water velocity = " << avg_water_velocity << "\n"
                  << "flux (bottom) = " << flux << "\n";

        buoyancyFinal = buoyancy;
        dragFinal = drag;

        const bool tractionOk = std::abs(traction) <= tractionTol;
        const bool fluxOk = !convergeFlux || (std::abs(flux) <= fluxTol);

        if (tractionOk && fluxOk)
        {
            if (convergeFlux)
                std::cout << "Converged traction and flux!\n";
            else
                std::cout << "Converged traction!\n";
            if (gForce != 0.0)
                ratio = std::abs(drag) / std::max(std::abs(buoyancy), 1e-12);
            break;
        }

        std::cout << "Not yet converged. Traction: " << traction
                  << " flux: " << flux << ".\n";

        // Special case: if you do not want to couple flux when driving pressure is fixed,
        // only solve the scalar wallVelocity update.
        if (!convergeFlux)
        {
            const double dv = safePerturbation(wallVelocity, fdWallAbs);

            auto [Fv, dragV, buoyancyV, avgWaterVelocityV] = solveAndEvaluate(wallVelocity + dv, pressureGradient, /*timeTag=*/it+1 + 0.1);

            const double dTdV = (Fv.traction - traction) / dv;

            if (std::abs(dTdV) < 1e-30)
                throw std::runtime_error("d(traction)/d(wallVelocity) too small in scalar update.");

            const double deltaV = -traction / dTdV;
            newWallVelocity = wallVelocity + newtonDamping * deltaV;

            std::cout << "Scalar coupled-mode fallback:\n"
                      << "  dT/dV = " << dTdV << "\n"
                      << "  deltaV = " << deltaV << "\n"
                      << "  new wall velocity = " << newWallVelocity << "\n";

            wallVelocity = newWallVelocity;
            momentumProblem->setWallVelocity(wallVelocity);
            momentumProblem->setPressureGradient(pressureGradient);
            continue;
        }

        // 2) Build 2x2 finite-difference Jacobian
        const double dv = safePerturbation(wallVelocity, fdWallAbs);
        const double dp = safePerturbation(pressureGradient, fdPressAbs);

        auto [Fv, dragV, buoyancyV, avgWaterVelocityV] = solveAndEvaluate(wallVelocity + dv, pressureGradient, /*timeTag=*/it+1 + 0.1);
        auto [Fp, dragP, buoyancyP, avgWaterVelocityP] = solveAndEvaluate(wallVelocity, pressureGradient + dp, /*timeTag=*/it+1 + 0.2);

        Jacobian2 J;
        J.a11 = (Fv.traction - traction) / dv; // dT/dv
        J.a12 = (Fp.traction - traction) / dp; // dT/dp
        J.a21 = (Fv.flux     - flux)     / dv; // dQ/dv
        J.a22 = (Fp.flux     - flux)     / dp; // dQ/dp

        std::cout << "\n[Coupled Jacobian]\n"
                  << "  dT/dv = " << J.a11 << "\n"
                  << "  dT/dp = " << J.a12 << "\n"
                  << "  dQ/dv = " << J.a21 << "\n"
                  << "  dQ/dp = " << J.a22 << "\n";

        // 3) Newton step: J * delta = -F
        double deltaV = 0.0;
        double deltaP = 0.0;

        try
        {
            std::tie(deltaV, deltaP) = solve2x2(
                J.a11, J.a12,
                J.a21, J.a22,
                -traction, -flux
            );
        }
        catch (const std::exception& e)
        {
            std::cout << "Coupled Jacobian solve failed: " << e.what() << "\n";
            throw;
        }

        std::cout << "\n[Coupled Newton step]\n"
                  << "  delta wallVelocity     = " << deltaV << "\n"
                  << "  delta pressureGradient = " << deltaP << "\n";

        // 4) Damped update
        newWallVelocity = wallVelocity + newtonDamping * deltaV;
        newPressureGradient = pressureGradient + newtonDamping * deltaP;

        std::cout << "\nApplying damped update with omega = " << newtonDamping << "\n"
                  << "  wallVelocity:     " << wallVelocity
                  << " -> " << newWallVelocity << "\n"
                  << "  pressureGradient: " << pressureGradient
                  << " -> " << newPressureGradient << "\n";

        wallVelocity = newWallVelocity;
        pressureGradient = newPressureGradient;

        momentumProblem->setWallVelocity(wallVelocity);
        momentumProblem->setPressureGradient(pressureGradient);
    }

    drivingPressure = momentumProblem->drivingPressure();
    pressureGradient = momentumProblem->pressureGradient();
    std::cout << "\n===== SUMMARY =====\n"
            << "Bubble radius : " << bubbleRadius << " m, gravity: " << gForce << "G. Solved in " << iterations << " iterations.\n"
            << "Drag = " << dragFinal << ", buoyancy = " << buoyancyFinal << "\n"
            << "Drag / Buoyancy ratio = " << ratio << "\n"
            << "Hadamard velocity: " << hadamardVelocity << " m/s\n"
            << "Pressure correction: " << pressureGradient - initialDrivingPressure  << " Pa\n"
            << "Final wall velocity: " << wallVelocity << " m/s\n\n"
            << "Final driving pressure: " << drivingPressure << " Pa\n"
            << "Final pressure gradient: " << pressureGradient << " Pa\n\n";

    // calculate throat conductance from Q_ij = q_ij  * dP

    std::tie(avg_water_velocity, flux) = computeVolumetricFluxLabFrameAtInlet(
        momentumGridGeometry,
        momentumGridVariables,
        momentumProblem,
        x[momentumIdx],
        wallVelocity
    );

    conductance = flux / std::abs(drivingPressure);

    // calculate throat conductance from Weishaupt model (2020)
    double throatArea = momentumProblem->domainArea();
    if (momentumProblem->isQuarterized())
        throatArea *= 4.0;   // restore full width
    double throatLength = momentumProblem->domainLengthZ();
    double poiseuilleConductance = (0.5623 * throatArea * throatArea)/(16*viscosity*throatLength);

    std::cout << "Driving pressure: "<< drivingPressure << " pressureGradient=" << pressureGradient << " Pa, area: " << throatArea << " m^2.\n"
            << "Flux: " << flux << " m^3/s.\n"
            << "Calculated conductance: " << conductance << ".\n" 
            << "Analytical conductance: " << poiseuilleConductance << ".\n"
            << "Difference: " << std::abs(std::abs(poiseuilleConductance)-std::abs(conductance)) << ".\n\n";

    std::cout << "RESULT wallVelocity=" << wallVelocity
            << " bubbleVelocity=" << -wallVelocity
            << " conductance=" << conductance
            << " bubbleRadius=" << bubbleRadius
            << " gForce=" << gForce
            << " waterVelocity=" << avg_water_velocity
            << std::endl;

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
