#ifndef DUMUX_PNM_NEWTON_SOLVER_KRS_HH
#define DUMUX_PNM_NEWTON_SOLVER_KRS_HH

#include <dumux/nonlinear/newtonsolver.hh>
#include <dumux/porenetwork/2p/newtonconsistencychecks.hh>

namespace Dumux::PoreNetwork {

template<class Assembler, class LinearSolver,
         template<class, class> class NewtonConsistencyChecks = TwoPNewtonConsistencyChecks>
class TwoPNewtonSolverKRS
: public Dumux::NewtonSolver<Assembler, LinearSolver>
{
    using ParentType = Dumux::NewtonSolver<Assembler, LinearSolver>;
    using SolutionVector = typename ParentType::SolutionVector;

public:
    using ParentType::ParentType;

    void setAutomaticInvasionUpdates(bool enable)
    {
        automaticInvasionUpdates_ = enable;
        switchedInLastIteration_ = false;
    }

    bool updateInvasionState(const SolutionVector& solution)
    {
        auto& gridVariables = this->assembler().gridVariables();
        return gridVariables.gridFluxVarsCache().invasionState().update(
            solution,
            gridVariables.curGridVolVars(),
            gridVariables.gridFluxVarsCache()
        );
    }

    void advanceInvasionState()
    {
        auto& gridVariables = this->assembler().gridVariables();
        gridVariables.gridFluxVarsCache().invasionState().advance();
    }

    void resetInvasionState()
    {
        auto& gridVariables = this->assembler().gridVariables();
        gridVariables.gridFluxVarsCache().invasionState().reset();
        switchedInLastIteration_ = false;
    }

    void newtonEndStep(SolutionVector& uCurrentIter,
                       const SolutionVector& uLastIter) final
    {
        ParentType::newtonEndStep(uCurrentIter, uLastIter);

        auto& gridVariables = this->assembler().gridVariables();

        if (automaticInvasionUpdates_)
            switchedInLastIteration_ = updateInvasionState(uCurrentIter);

        if (newtonConverged())
        {
            NewtonConsistencyChecks<
                typename Assembler::GridVariables,
                SolutionVector
            > checks;

            checks.performChecks(
                gridVariables,
                uCurrentIter,
                this->assembler().prevSol()
            );
        }
    }

    bool newtonConverged() const final
    {
        if (switchedInLastIteration_)
            return false;

        return ParentType::newtonConverged();
    }

    void newtonFail(SolutionVector& u) final
    {
        ParentType::newtonFail(u);

        if (automaticInvasionUpdates_)
        {
            auto& gridVariables = this->assembler().gridVariables();
            gridVariables.gridFluxVarsCache().invasionState().reset();
        }
    }

    void newtonSucceed() final
    {
        if (automaticInvasionUpdates_)
            advanceInvasionState();
    }

private:
    bool automaticInvasionUpdates_{true};
    bool switchedInLastIteration_{false};
};

} // namespace Dumux::PoreNetwork

#endif