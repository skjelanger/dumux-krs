// -*- mode: C++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*-
// vi: set et ts=4 sw=4 sts=4:
//
// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.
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
std::tuple<double, double, double>
computeForces(const std::shared_ptr<MomentumGridGeometry>& gg,
              const std::shared_ptr<MomentumGridVariables>& gv,
              const std::shared_ptr<MomentumProblem>& problem,
              const MomentumSolutionVector& xMomentum,
              const double bubbleVolume)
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

    const Scalar rhoL = problem->liquidDensity();
    const Scalar rhoG = problem->gasDensity();
    const Scalar deltaRho = rhoL - rhoG;
    const Scalar g = problem->gravityAcceleration(); // negative for downward gravity

    // Hydrostatic force exerted by the displaced liquid.
    const Scalar liquidHydrostaticForce = -rhoL * bubbleVolume * g;

    // Weight of the gas contained in the bubble.
    const Scalar gasWeightForce = rhoG * bubbleVolume * g;

    // Net Archimedean buoyancy.
    const Scalar buoyancyForce = -deltaRho * bubbleVolume * g;

    // Remove liquid hydrostatic contribution from the total liquid traction to obtain the viscous/hydrodynamic drag.
    const Scalar dragForce = traction[2] - liquidHydrostaticForce;

    // Physical force balance on the bubble: F_res = T_liquid + F_gas_weight
    // Equivalently: F_res = F_drag + F_buoyancy
    const Scalar forceResidual = traction[2] + gasWeightForce;

    std::cout << "\n[Bubble force diagnostics]\n"
            << "  Liquid traction X:       " << traction[0] << " N\n"
            << "  Liquid traction Y:       " << traction[1] << " N\n"
            << "  Liquid traction Z:       " << traction[2] << " N\n"
            << "  Liquid hydrostatic:      " << liquidHydrostaticForce << " N\n"
            << "  Gas weight:              " << gasWeightForce << " N\n"
            << "  Net buoyancy:            " << buoyancyForce << " N\n"
            << "  Viscous drag:            " << dragForce << " N\n"
            << "  Force residual:          " << forceResidual << " N\n"
            << "  Drag + buoyancy:         " << dragForce + buoyancyForce << " N\n"
            << "  Bubble volume:           " << bubbleVolume << " m^3\n";

    return {forceResidual, dragForce, buoyancyForce};
}

template<class MassGridGeometry,
         class MassProblem>
std::pair<double, double>  // {u_avg, Q}
computeVolumetricFluxLabFrameAtInlet(
    const std::shared_ptr<MassGridGeometry>& gg,
    const std::shared_ptr<MassProblem>& problem,
    const double wallVelocity)
{
    double Q_local = 0.0;
    double A_local = 0.0;
    double umax = 0.0;

    auto fvGeometry = localView(*gg);

    for (const auto& element : elements(gg->gridView()))
    {
        fvGeometry.bind(element);

        for (const auto& scvf : scvfs(fvGeometry))
        {
            if (!scvf.boundary())
                continue;

            const auto& xFace = scvf.ipGlobal();

            if (!problem->isBottom(xFace))
                continue;

            const auto n = scvf.unitOuterNormal();
            const double A = scvf.area();

            // Use exactly the face velocity used by the mass equation.
            auto u = problem->faceVelocity(element, fvGeometry, scvf);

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

    vtkWriter.addField(bcId,   "bc_id");

    auto solveSystem = [&](double timeTag, bool writeOutput)
    {
        using LinearSolver = UMFPackIstlSolver<SeqLinearSolverTraits, LinearAlgebraTraitsFromAssembler<Assembler>>;
        auto linearSolver = std::make_shared<LinearSolver>();
        using NewtonSolver = MultiDomainNewtonSolver<Assembler, LinearSolver, CouplingManager>;
        NewtonSolver nonLinearSolver(assembler, linearSolver, couplingManager);
        nonLinearSolver.solve(x);

        if (writeOutput)
            vtkWriter.write(timeTag);
        couplingManager->updateSolution(x);
    };

    // write initial field (u=0 etc.)
    vtkWriter.write(0.0);

    // compute bubble volume and area
    const double bubbleVolume = momentumProblem->bubbleVolumeMesh();
    
    // raise error if the bubble volume deviates too much from the expected value (just to guard against mistakes)
    std::cout << "Numerical volume: " << bubbleVolume 
              << ", analytical volume: " << momentumProblem->bubbleVolumeAnalytical()
              << ". Ratio: " << bubbleVolume / momentumProblem->bubbleVolumeAnalytical() << ".\n";
    if (std::abs(bubbleVolume - momentumProblem->bubbleVolumeAnalytical()) > 0.01*momentumProblem->bubbleVolumeAnalytical())
        throw std::runtime_error("Large analytical/calculated bubble volume discrepancy.");

    std::cout << "\n===== ITERATIVE COUPLING START =====\n";

    auto solveAndEvaluate = [&](double trialWallVelocity,
                                double trialPressureGradient,
                                double timeTag,
                                bool writeOutput)
    {
        momentumProblem->setWallVelocity(trialWallVelocity);
        momentumProblem->setPressureGradient(trialPressureGradient);

        solveSystem(timeTag, writeOutput);

        auto [forceResidual, drag, buoyancy] =
            computeForces(
                momentumGridGeometry,
                momentumGridVariables,
                momentumProblem,
                x[momentumIdx],
                bubbleVolume
            );

        auto [avgWaterVelocity, flux] =
            computeVolumetricFluxLabFrameAtInlet(
                massGridGeometry,
                massProblem,
                trialWallVelocity
            );

        return std::tuple<Residual2, double, double, double>{
            Residual2{forceResidual, flux},
            drag,
            buoyancy,
            avgWaterVelocity
        };
    };

    // problem settings
    const auto bubbleRadius = getParam<double>("Problem.BubbleRadius");
    double wallVelocity = momentumProblem->wallVelocity();
    double newWallVelocity = wallVelocity;
    const double gForce = getParam<double>("Problem.gForce");
    std::cout << "Initial wall velocity: " << wallVelocity << "\n";

    // initializing values
    double buoyancyFinal = 0.0;
    double dragFinal = 0.0;

    // check driving potential
    const double initialPressureGradient = momentumProblem->pressureGradient();
    const double drivingPressure = momentumProblem->drivingPressure();
    const bool convergeFlux = getParam<bool>("Problem.ConvergeFlux");
    double pressureGradient = momentumProblem->pressureGradient();
    double newPressureGradient = pressureGradient;
    double flux = 0.0;
    double traction = 0.0;
    double avg_water_velocity = 0.0;

    // solver settings
    const int maxIter = getParam<int>("Problem.MaxBalancingIterations");
    int iterations = 0;

    const double tractionTol = getParam<double>("Problem.TractionTol"); // Before run 20: 1e-15;
    const double fluxTol = getParam<double>("Problem.FluxTol"); // Before run 20: 1e-16;
    const double fdWallAbs = 1e-5;
    const double fdPressAbs = 1e-3;

    Jacobian2 J;

    bool converged = false;
    for (int it = 0; it < maxIter; ++it)
    {
        std::cout << "\n===== ITERATION " << (it+1) << " =====\n";
        iterations += 1;
        const bool rebuildJacobian = (it % 2 == 0) || (it > 4);

        // 1) Evaluate residuals at current iterate
        auto [F0, drag, buoyancy, avgWaterVelocity] = solveAndEvaluate(wallVelocity, pressureGradient, /*timeTag=*/it+1, true);

        traction = F0.traction;
        flux = F0.flux;
        avg_water_velocity = avgWaterVelocity;

        buoyancyFinal = buoyancy;
        dragFinal = drag;

        const bool tractionOk = std::abs(traction) <= tractionTol;
        const bool fluxOk = !convergeFlux || (std::abs(flux) <= fluxTol);

        if (tractionOk && fluxOk)
        {
            converged = true;
            if (convergeFlux)
                std::cout << "Converged traction and flux!\n";
            else
                std::cout << "Converged traction!\n";
            break;
        }

        std::cout << "Not yet converged. Traction: " << traction << " flux: " << flux << ".\n";

        // only solve the scalar wallVelocity update.
        if (!convergeFlux)
        {
            const double dv = safePerturbation(wallVelocity, fdWallAbs);

            auto [Fv, dragV, buoyancyV, avgWaterVelocityV] = solveAndEvaluate(wallVelocity + dv, pressureGradient, /*timeTag=*/it+1 + 0.1, false);

            const double dTdV = (Fv.traction - traction) / dv;

            if (std::abs(dTdV) < 1e-30)
                throw std::runtime_error("d(traction)/d(wallVelocity) too small in scalar update.");

            const double deltaV = -traction / dTdV;
            newWallVelocity = wallVelocity + deltaV;

            std::cout << "Converging velocity:\n"
                      << "  dT/dV = " << dTdV << "\n"
                      << "  deltaV = " << deltaV << "\n"
                      << "  new wall velocity = " << newWallVelocity << "\n";

            wallVelocity = newWallVelocity;
            momentumProblem->setWallVelocity(wallVelocity);
            momentumProblem->setPressureGradient(pressureGradient);
            continue;
        }

        // 2) Build 2x2 finite-difference Jacobian
        if (rebuildJacobian)
        {
            const double dv = safePerturbation(wallVelocity, fdWallAbs);
            const double dp = safePerturbation(pressureGradient, fdPressAbs);

            auto [Fv, dragV, buoyancyV, avgWaterVelocityV] = solveAndEvaluate(wallVelocity + dv, pressureGradient, /*timeTag=*/it+1 + 0.1, false);
            auto [Fp, dragP, buoyancyP, avgWaterVelocityP] = solveAndEvaluate(wallVelocity, pressureGradient + dp, /*timeTag=*/it+1 + 0.2, false);

            J.a11 = (Fv.traction - traction) / dv; // dT/dv
            J.a12 = (Fp.traction - traction) / dp; // dT/dp
            J.a21 = (Fv.flux     - flux)     / dv; // dQ/dv
            J.a22 = (Fp.flux     - flux)     / dp; // dQ/dp

            std::cout << "\n[Coupled Jacobian]\n"
                    << "  dT/dv = " << J.a11 << "\n"
                    << "  dT/dp = " << J.a12 << "\n"
                    << "  dQ/dv = " << J.a21 << "\n"
                    << "  dQ/dp = " << J.a22 << "\n";

            const double forceScale = momentumProblem->isQuarterized() ? 4.0 : 1.0;
            const double dFdp = forceScale * J.a12;
            const double dQdUb = -J.a21; // Ub = -wallVelocity
            const double reciprocityRatio = dQdUb / dFdp;

            std::cout << "\n[Reciprocity diagnostic]\n"
                    << "  dF/dp       = " << dFdp << " m^2\n"
                    << "  dQ/dUb      = " << dQdUb << " m^2\n"
                    << "  Q/F ratio   = " << reciprocityRatio << "\n"
                    << "  mismatch    = "
                    << 100.0*(reciprocityRatio - 1.0)
                    << " %\n";
        }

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
        newWallVelocity = wallVelocity + deltaV;
        newPressureGradient = pressureGradient + deltaP;

        std::cout << "\n[Updating] \n"
                  << "  wallVelocity:     " << wallVelocity
                  << " -> " << newWallVelocity << "\n"
                  << "  pressureGradient: " << pressureGradient
                  << " -> " << newPressureGradient << "\n";

        wallVelocity = newWallVelocity;
        pressureGradient = newPressureGradient;

        momentumProblem->setWallVelocity(wallVelocity);
        momentumProblem->setPressureGradient(pressureGradient);
    }
    
    pressureGradient = momentumProblem->pressureGradient();
    const auto initialPressureCorrection = momentumProblem->pressureCorrection();
    const auto appliedPressureCorrection = pressureGradient - initialPressureGradient;
    
    if (!converged)
    {
        std::cout << "\n===== SUMMARY =====\n"
                << "Failed to converge in " << iterations << " iterations.\n"
                << "Final traction: " << traction << "\n"
                << "Final flux: " << flux << "\n";
        return 2;
    }
    else if (converged){
        std::cout << "\n===== SUMMARY =====\n"
            << "Solved in " << iterations << " iterations.\n"
            << "Bubble radius : " << bubbleRadius << " m.\n"
            << "Gravity: " << gForce << "G.\n"
            << "Pressure gradient: " << pressureGradient << " Pa\n"
            << "Initial pressure correction: " << initialPressureCorrection << " Pa\n"
            << "Pressure correction: " << appliedPressureCorrection  << " Pa\n"
            << "Driving pressure: " << drivingPressure << " Pa\n"
            << "Drag = " << dragFinal << ", buoyancy = " << buoyancyFinal << "\n"
            << "Wall velocity: " << wallVelocity << " m/s\n"
            << "Hadamard velocity: " << momentumProblem->hadamardVelocity() << " m/s\n";
    }

    // numerically obtained conductance
    const double conductance = flux / std::max(std::abs(drivingPressure), 1e-9);

    // calculate throat conductance from Weishaupt model (2020)
    double throatArea = momentumProblem->domainArea();
    double analyticalConductance = momentumProblem->poiseuilleConductance();
    if (momentumProblem->isQuarterized())
    {
        throatArea *= 4.0;   // restore full width
        analyticalConductance *= 16.0; //compensating for using radii instead of area in the Poiseuille conductance, 2^4 = 16
    }

    std::cout << "Inlet area (full): " << throatArea << " m^2.\n"
            << "Water flux (full): " << flux << " m^3/s.\n"
            << "Average inlet water velocity: " << avg_water_velocity << " m/s\n"
            << "Calculated conductance: " << conductance << ".\n" 
            << "Analytical conductance: " << analyticalConductance << ".\n\n";

    std::cout << std::scientific << std::setprecision(5); // increase precision for the logs being read by the python code

    std::cout << "[RESULTS] \n" 
            << " wallVelocity=" << wallVelocity
            << " bubbleVelocity=" << -wallVelocity
            << " conductance=" << conductance
            << " bubbleRadius=" << bubbleRadius
            << " bubbleVolume=" << bubbleVolume
            << " gForce=" << gForce
            << " waterVelocity=" << avg_water_velocity
            << " waterFlux=" << flux
            << " waterFluxQuart=" << flux/4
            << " drivingPressure=" << drivingPressure
            << " pressureCorrection="<< appliedPressureCorrection
            << " pressureGradient="<< pressureGradient
            << " initialPressureGradient="<< initialPressureGradient
            << std::endl;

    std::cout << std::defaultfloat; // reset prescision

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
