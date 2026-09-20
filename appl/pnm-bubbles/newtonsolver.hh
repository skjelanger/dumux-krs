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

#include <dumux/nonlinear/newtonsolver.hh>
#include <dumux/porenetwork/2p/newtonconsistencychecks.hh>

namespace Dumux::PoreNetwork {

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
         template<class, class> class NewtonConsistencyChecks = TwoPNewtonConsistencyChecks>
class TwoPNewtonSolverKRS
: public Dumux::NewtonSolver<Assembler, LinearSolver>
{
    using ParentType = Dumux::NewtonSolver<Assembler, LinearSolver>;
    using SolutionVector = typename ParentType::SolutionVector;

public:
    using ParentType::ParentType;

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
        // call the method of the base class
        ParentType::newtonEndStep(uCurrentIter, uLastIter);

        auto& gridVariables = this->assembler().gridVariables();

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
        if (switchedInLastIteration_)
            return false;

        return ParentType::newtonConverged();
    }

    /*!
     * \brief Called if the Newton method broke down.
     * This method is called _after_ newtonEnd() and resets the invasion state.
     */
    void newtonFail(SolutionVector& u) final
    {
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

private:
    bool automaticInvasionUpdates_{true};
    bool switchedInLastIteration_{false};
};

} // end namespace Dumux::PoreNetwork

#endif
