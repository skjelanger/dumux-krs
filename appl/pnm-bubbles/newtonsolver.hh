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
 * \ingroup PNMTwoPModel
 * \copydoc Dumux::PoreNetwork::TwoPNewtonSolverKRS
 */
#ifndef DUMUX_PNM_NEWTON_SOLVER_KRS_HH
#define DUMUX_PNM_NEWTON_SOLVER_KRS_HH

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <utility>
#include <vector>

#include <dumux/nonlinear/newtonsolver.hh>
#include <dumux/porenetwork/2p/newtonconsistencychecks.hh>

namespace Dumux::PoreNetwork {

namespace Detail {

template<class Scalar>
Scalar getSaturationTolerance(const std::string& paramGroup)
{
    const auto tolerance = getParamFromGroup<Scalar>(paramGroup, "Newton.SaturationTolerance", 1e-12);
    if (!(tolerance >= 0.0))
        DUNE_THROW(Dune::InvalidStateException, "Newton.SaturationTolerance must be non-negative");
    return tolerance;
}

} // namespace Detail

// Use the same saturation tolerance for trial clipping and convergence checks.
// Stock DuMux rejects any saturation outside [0, 1], including roundoff.
template<class GridVariables, class SolutionVector>
class TwoPNewtonConsistencyChecksKRS : public TwoPNewtonConsistencyChecks<GridVariables, SolutionVector>
{
public:
    void performChecks(const GridVariables& gridVariables,
                       const SolutionVector& current,
                       const SolutionVector& previous) const
    {
        this->checkRelativeSaturationShift(gridVariables, current, previous);
        checkSaturationBounds_(gridVariables, current);
        this->checkIfCapillaryPressureIsCloseToEntryPressure(gridVariables, current);
    }

private:
    void checkSaturationBounds_(const GridVariables& gridVariables, const SolutionVector& solution) const
    {
        using Scalar = typename SolutionVector::block_type::value_type;
        using Indices = typename GridVariables::VolumeVariables::Indices;
        const auto& group = gridVariables.curGridVolVars().problem().paramGroup();
        if (!getParamFromGroup<bool>(group, "Newton.PlausibilityCheck", false))
            return;

        const auto tolerance = Detail::getSaturationTolerance<Scalar>(group);
        for (std::size_t pore = 0; pore < solution.size(); ++pore)
        {
            const auto sn = solution[pore][Indices::saturationIdx];
            if (!(sn >= -tolerance && sn <= 1.0 + tolerance))
                DUNE_THROW(NumericalProblem, "Non-wetting saturation " << sn << " at pore " << pore
                    << " is outside the permitted range [" << -tolerance << ", " << 1.0 + tolerance << "]");
        }
    }
};

/*!
 * \ingroup PNMTwoPModel
 * \brief A two-phase PNM specific Newton solver.
 *
 * This controller 'knows' what a 'physically meaningful' solution is
 * which allows the Newton method to abort quicker if the solution is
 * way out of bounds.
 *
 * In contrast to the standard TwoPNewtonSolver, automatic invasion-state
 * updates can be enabled or disabled. The invasion state can also be
 * updated, advanced, and reset explicitly.
 */
template<class Assembler, class LinearSolver,
         template<class, class> class NewtonConsistencyChecks = TwoPNewtonConsistencyChecksKRS>
class TwoPNewtonSolverKRS
: public Dumux::NewtonSolver<Assembler, LinearSolver>
{
    using ParentType = Dumux::NewtonSolver<Assembler, LinearSolver>;
    using SolutionVector = typename ParentType::SolutionVector;
    using Variables = typename ParentType::Variables;
    using ResidualVector = typename ParentType::ResidualVector;

public:
    using ParentType::ParentType;

    void newtonBegin(Variables& vars) final
    {
        saturationClipped_ = false;
        lastFailureDiagnostic_.clear();
        ParentType::newtonBegin(vars);
    }

    const std::string& lastFailureDiagnostic() const { return lastFailureDiagnostic_; }

    // Set afresh for each particle replay; this only enables diagnostic output.
    void setDissolutionDiagnosticPores(const std::vector<std::size_t>& pores)
    {
        dissolutionDiagnosticPores_ = pores;
        dissolutionDiagnosticUpdate_ = 0;
    }

    /*!
     * \brief Enable or disable automatic invasion-state updates during
     *        the Newton iteration.
     *
     * \param enable If true, the invasion state is updated automatically
     *               after each Newton update.
     */
    void setAutomaticInvasionUpdates(bool enable)
    {
        automaticInvasionUpdates_ = enable;
        switchedInLastIteration_ = false;
    }

    /*!
     * \brief Update the invasion state for the given solution.
     *
     * \param solution The current global solution vector
     *
     * \return True if an invasion-state switch was triggered
     */
    bool updateInvasionState(const SolutionVector& solution)
    {
        auto& gridVariables = this->assembler().gridVariables();
        return gridVariables.gridFluxVarsCache().invasionState().update(
            solution,
            gridVariables.curGridVolVars(),
            gridVariables.gridFluxVarsCache()
        );
    }

    /*!
     * \brief Advance the invasion state.
     */
    void advanceInvasionState()
    {
        auto& gridVariables = this->assembler().gridVariables();
        gridVariables.gridFluxVarsCache().invasionState().advance();
    }

    /*!
     * \brief Reset the invasion state.
     */
    void resetInvasionState()
    {
        auto& gridVariables = this->assembler().gridVariables();
        gridVariables.gridFluxVarsCache().invasionState().reset();
        switchedInLastIteration_ = false;
    }

    /*!
     * \brief Called after each Newton update
     *
     * \param uCurrentIter The current global solution vector
     * \param uLastIter The previous global solution vector
     */
    void newtonEndStep(SolutionVector& uCurrentIter,
                       const SolutionVector& uLastIter) final
    {
        if (saturationClipped_)
            this->endIterMsgStream_ << ", saturation clipped";

        // call the method of the base class
        ParentType::newtonEndStep(uCurrentIter, uLastIter);

        auto& gridVariables = this->assembler().gridVariables();

        if (!dissolutionDiagnosticPores_.empty())
            ++dissolutionDiagnosticUpdate_;

        if (!dissolutionDiagnosticPores_.empty() && getParam<bool>("Output.DebugDissolutionNewton", false))
        {
            using Indices = typename Assembler::GridVariables::VolumeVariables::Indices;
            constexpr auto snIdx = Indices::saturationIdx;
            using Scalar = typename SolutionVector::block_type::value_type;
            Scalar minSn = std::numeric_limits<Scalar>::max();
            Scalar maxSn = std::numeric_limits<Scalar>::lowest();
            Scalar maxDeltaSn = 0.0;
            std::size_t minPore = 0, maxPore = 0, maxDeltaPore = 0, nonFinite = 0;
            for (std::size_t i = 0; i < uCurrentIter.size(); ++i)
            {
                const Scalar sn = uCurrentIter[i][snIdx];
                if (!std::isfinite(sn))
                {
                    ++nonFinite;
                    continue;
                }
                if (sn < minSn) { minSn = sn; minPore = i; }
                if (sn > maxSn) { maxSn = sn; maxPore = i; }
                const Scalar delta = std::abs(sn - uLastIter[i][snIdx]);
                if (delta > maxDeltaSn) { maxDeltaSn = delta; maxDeltaPore = i; }
            }

            std::ostringstream diagnostic;
            diagnostic << std::setprecision(17)
                << "[DissolutionNewton] update=" << dissolutionDiagnosticUpdate_
                << " minSn=" << minSn << " minPore=" << minPore
                << " maxSn=" << maxSn << " maxPore=" << maxPore
                << " maxAbsDeltaSn=" << maxDeltaSn << " maxDeltaPore=" << maxDeltaPore
                << " nonFiniteSaturations=" << nonFinite << '\n';
            for (const auto pore : dissolutionDiagnosticPores_)
                diagnostic << "[DissolutionNewton] pore=" << pore
                    << " SnBefore=" << uLastIter[pore][snIdx]
                    << " SnAfter=" << uCurrentIter[pore][snIdx] << '\n';
            std::cout << diagnostic.str() << std::flush;
        }

        if (automaticInvasionUpdates_)
            switchedInLastIteration_ = updateInvasionState(uCurrentIter);

        // If the solution is about to be accepted, check for accuracy and trigger a retry
        // with a decreased time step size if necessary.
        if (newtonConverged())
        {
            NewtonConsistencyChecks<typename Assembler::GridVariables, SolutionVector> checks;
            checks.performChecks(gridVariables, uCurrentIter, this->assembler().prevSol());
        }
    }

    /*!
     * \brief Returns true if the current solution can be considered to
     *        be accurate enough. We enforce an additional Newton iteration if the invasion
     *        switch was triggered in the last iteration.
     */
    bool newtonConverged() const final
    {
        if (switchedInLastIteration_ || saturationClipped_)
            return false;

        return ParentType::newtonConverged();
    }

    /*!
     * \brief Called if the Newton method broke down.
     * This method is called _after_ newtonEnd() and resets the invasion state.
     */
    void newtonFail(SolutionVector& u) final
    {
        using Indices = typename Assembler::GridVariables::VolumeVariables::Indices;
        const auto& accepted = this->assembler().prevSol();
        const auto& problem = this->assembler().gridVariables().curGridVolVars().problem();
        if (u.size() != 0)
        {
            std::size_t minPore = 0, maxPore = 0, pressurePore = 0;
            for (std::size_t i = 1; i < u.size(); ++i)
            {
                if (u[i][Indices::saturationIdx] < u[minPore][Indices::saturationIdx]) minPore = i;
                if (u[i][Indices::saturationIdx] > u[maxPore][Indices::saturationIdx]) maxPore = i;
                if (std::abs(u[i][Indices::pressureIdx] - accepted[i][Indices::pressureIdx])
                    > std::abs(u[pressurePore][Indices::pressureIdx] - accepted[pressurePore][Indices::pressureIdx]))
                    pressurePore = i;
            }
            std::ostringstream diagnostic;
            diagnostic << std::setprecision(17)
                << "[NewtonFailure] dt=" << problem.currentDt() << " iterations=" << this->numSteps_
                << " minSn=" << u[minPore][Indices::saturationIdx] << " minPore=" << minPore
                << " maxSn=" << u[maxPore][Indices::saturationIdx] << " maxPore=" << maxPore << '\n';
            for (const auto pore : {minPore, maxPore, pressurePore})
            {
                const auto source = problem.poreMassSourceSummary(pore);
                diagnostic << "[NewtonFailure] pore=" << pore
                    << " acceptedSn=" << accepted[pore][Indices::saturationIdx]
                    << " trialSn=" << u[pore][Indices::saturationIdx]
                    << " acceptedPw=" << accepted[pore][Indices::pressureIdx]
                    << " trialPw=" << u[pore][Indices::pressureIdx]
                    << " bubbleVolume=" << problem.bubbleVolumeInPore(pore)
                    << " gasSourceMass=" << source.gasMassSource
                    << " liquidSourceMass=" << source.liquidMassSource << '\n';
            }
            lastFailureDiagnostic_ = diagnostic.str();
            if (getParam<bool>("Output.DebugNewtonFailure", false))
                std::cout << lastFailureDiagnostic_ << std::flush;
        }
        if (!dissolutionDiagnosticPores_.empty())
        {
            std::ostringstream diagnostic;
            diagnostic << std::setprecision(6)
                << "[DissolutionNewton] solve failed dt=" << problem.currentDt()
                << " updates=" << dissolutionDiagnosticUpdate_ << '\n';
            for (const auto pore : dissolutionDiagnosticPores_)
            {
                const auto source = problem.poreMassSourceSummary(pore);
                diagnostic << "[DissolutionNewton] pore=" << pore
                    << " acceptedSn=" << accepted[pore][Indices::saturationIdx]
                    << " trialSn=" << u[pore][Indices::saturationIdx]
                    << " bubbleVolume=" << problem.bubbleVolumeInPore(pore)
                    << " gasSourceMass=" << source.gasMassSource << '\n';
            }
            std::cout << diagnostic.str() << std::flush;
        }
        ParentType::newtonFail(u);

        if (automaticInvasionUpdates_)
        {
            auto& gridVariables = this->assembler().gridVariables();
            gridVariables.gridFluxVarsCache().invasionState().reset();
        }
    }

    /*!
     * \brief Called if the Newton method ended successfully
     * This method is called _after_ newtonEnd() and advances the invasion state.
     */
    void newtonSucceed() final
    {
        if (automaticInvasionUpdates_)
            advanceInvasionState();
    }

protected:
    void solutionChanged_(Variables& vars, const SolutionVector& trial) final
    {
        applyTrial_(vars, trial);
    }

    void lineSearchUpdate_(Variables& vars, const SolutionVector& previous,
                           const ResidualVector& delta) final
    {
        using Scalar = typename SolutionVector::block_type::value_type;
        const auto& problem = this->assembler().gridVariables().curGridVolVars().problem();
        const Scalar minLambda = getParamFromGroup<Scalar>(problem.paramGroup(), "Newton.LineSearchMinRelaxationFactor", 0.125);
        Scalar lambda = 1.0;
        while (true)
        {
            auto trial = previous;
            trial.axpy(-lambda, delta);
            applyTrial_(vars, std::move(trial));
            this->computeResidualReduction_(vars);
            if (this->reduction_ < this->lastReduction_ || lambda <= minLambda)
            {
                this->endIterMsgStream_ << ", residual reduction " << this->lastReduction_ << "->" << this->reduction_ << "@lambda=" << lambda;
                return;
            }
            lambda *= 0.5;
        }
    }

private:
    void applyTrial_(Variables& vars, SolutionVector trial)
    {
        using Scalar = typename SolutionVector::block_type::value_type;
        using Indices = typename Assembler::GridVariables::VolumeVariables::Indices;
        const auto& problem = this->assembler().gridVariables().curGridVolVars().problem();
        const auto& group = problem.paramGroup();

        saturationClipped_ = false;
        if (getParamFromGroup<bool>(group, "Newton.EnableSaturationClipping", true))
        {
            const auto tolerance = Detail::getSaturationTolerance<Scalar>(group);
            for (auto& primaryVariables : trial)
            {
                auto& sn = primaryVariables[Indices::saturationIdx];
                if (sn < -tolerance || sn > 1.0 + tolerance)
                {
                    sn = std::clamp(sn, Scalar(0.0), Scalar(1.0));
                    saturationClipped_ = true;
                }
            }
            const auto& comm = problem.gridGeometry().gridView().comm();
            if (comm.size() > 1)
                saturationClipped_ = comm.max(static_cast<int>(saturationClipped_)) != 0;
        }
        ParentType::solutionChanged_(vars, trial);
    }

    std::vector<std::size_t> dissolutionDiagnosticPores_;
    std::size_t dissolutionDiagnosticUpdate_ = 0;
    bool automaticInvasionUpdates_{true};
    bool switchedInLastIteration_{false};
    bool saturationClipped_ = false;
    std::string lastFailureDiagnostic_;
};

} // end namespace Dumux::PoreNetwork

#endif
