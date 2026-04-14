#ifndef DUMUX_FLUX_PNM_ADVECTION_HH_KRS
#define DUMUX_FLUX_PNM_ADVECTION_HH_KRS

#include <array>
#include <cmath>
#include <iostream>

#include <dumux/common/parameters.hh>
#include <dumux/flux/porenetwork/advection.hh>

namespace Dumux::PoreNetwork {

template<class ScalarT, class... TransmissibilityLawTypes>
class CreepingFlowKRS
{
    using Base = CreepingFlow<ScalarT, TransmissibilityLawTypes...>;

public:
    using Scalar = ScalarT;
    using Transmissibility = typename Base::Transmissibility;

    /*!
     * \brief Returns the advective flux of a fluid phase
     *        across the given sub-control volume face (corresponding to a pore throat).
     * \note The flux is given in N*m, and can be converted
     *       into a volume flux (m^3/s) or mass flux (kg/s) by applying an upwind scheme
     *       for the mobility (1/viscosity) or the product of density and mobility, respectively.
     */
    template<class Problem, class Element, class FVElementGeometry,
             class ElementVolumeVariables, class SubControlVolumeFace, class ElemFluxVarsCache>
    static Scalar flux(const Problem& problem,
                       const Element& element,
                       const FVElementGeometry& fvGeometry,
                       const ElementVolumeVariables& elemVolVars,
                       const SubControlVolumeFace& scvf,
                       const int phaseIdx,
                       const ElemFluxVarsCache& elemFluxVarsCache)
    {
        const auto& fluxVarsCache = elemFluxVarsCache[scvf];
        const std::size_t eIdx = problem.gridGeometry().elementMapper().index(element);

        const auto& insideScv = fvGeometry.scv(scvf.insideScvIdx());
        const auto& outsideScv = fvGeometry.scv(scvf.outsideScvIdx());
        const auto& insideVolVars = elemVolVars[insideScv];
        const auto& outsideVolVars = elemVolVars[outsideScv];

        const Scalar deltaP = insideVolVars.pressure(phaseIdx) - outsideVolVars.pressure(phaseIdx);
        const Scalar transmissibility = fluxVarsCache.transmissibility(phaseIdx);

        using std::isfinite;
        assert(isfinite(transmissibility));

        // default volume flow
        Scalar volumeFlow = transmissibility * deltaP;

        // COMMENT:
        // Transmissibility is at this stage evaluated as m^3. 
        // The volume flux is thus at this stage m^3 * Pa, which is equivalent to N*m. 
        // The docstring with units at the top is thus correct.

        // bools for enabling detailed flow effects
        static const bool enableGravity = getParamFromGroup<bool>(problem.paramGroup(), "Problem.EnableGravity");
        static const bool bubbleTrackerFlux = getParamFromGroup<bool>(problem.paramGroup(), "Problem.BubbleTrackerFlux");
        static const bool bubbleInThroatFlux = getParamFromGroup<bool>(problem.paramGroup(), "Problem.BubbleInThroatFlux");
        static const bool bubbleViscousPressureCorrection = getParamFromGroup<bool>(problem.paramGroup(), "Problem.BubbleViscousPressureCorrection");

        // GRAVITY EFFECTS
        // default implementation of gravity driven flux
        if (enableGravity)
        {
            const Scalar rho = 0.5*insideVolVars.density(phaseIdx)
                                + 0.5*outsideVolVars.density(phaseIdx);
            const Scalar g = problem.spatialParams().gravity(scvf.center())
                            * scvf.unitOuterNormal();

            volumeFlow += transmissibility
                        * fluxVarsCache.poreToPoreDistance()
                        * rho * g;
        }

        // If there are no bubbles in the throat, we should return the default volumeFlow.
        // we should also always return now for the non-wetting phase.
        using FluidSystem = typename ElementVolumeVariables::VolumeVariables::FluidSystem;
        constexpr int nPhaseIdx = FluidSystem::phase1Idx;
        if (phaseIdx == nPhaseIdx)
            return volumeFlow;

        // FLUX EFFECTS
        // When a bubble volume moves from one pore to another, we need to specify the required flux to fill the void left behind
        // this should avoids the solver creating a large pressure spike in the pore to drive the flux we now specify.
        if (bubbleTrackerFlux)
        {
            // flux orientation
            const auto insideLocal  = fvGeometry.scv(scvf.insideScvIdx()).localDofIndex();
            const auto outsideLocal = fvGeometry.scv(scvf.outsideScvIdx()).localDofIndex();
            const auto s0 = problem.localDofIdxS0(eIdx);
            const auto s1 = problem.localDofIdxS1(eIdx);

            // bubble flux measurement
            const double bubbleFlux = problem.bubbleMovedVolumeInThroat(eIdx) / problem.currentDt(); // [m^3/s]
            const auto muL = insideVolVars.viscosity(phaseIdx); // wetting liquid viscosity [Pa s]
            const double liquidFlux = -bubbleFlux * muL; // liquid flux [N*m]

           if (std::abs(liquidFlux) > 1e-20)
           {
               if (insideLocal == s0 && outsideLocal == s1) // face is S0 -> S1
                    volumeFlow += -liquidFlux;
                else if (insideLocal == s1 && outsideLocal == s0) // face is S1 -> S0
                    volumeFlow -= -liquidFlux;
                std::cout << "Adjusted the flux in throat " << eIdx << ", by "<< liquidFlux << " N*m.\n";
           }
        }

        // GRAVITY EFFECTS
        // As long as there is a gravity and a bubble in a throat, viscousBubblePressureCorrection (plot a)should be applied on the deltaP
        if (bubbleViscousPressureCorrection)
        {
            const Scalar Rbub = problem.maxBubbleRadiusInThroat(eIdx);
            const Scalar A_throat = scvf.area();

            if (Rbub == 0.0)
                volumeFlow += 0.0;
            else if (!(A_throat > 0.0) || !(Rbub > 0.0))
            {
                std::cout << "A_throat: " << A_throat << ", Rbub: " << Rbub << ".\n";
                throw std::runtime_error("Bubble radius or throat area is invalid!");
            }
            else 
            {
                const Scalar Vbub  = (4.0/3.0) * M_PI * Rbub*Rbub*Rbub;
                const Scalar rr = Rbub / std::sqrt(A_throat);
                const Scalar Lbub = 3.248 - 3.567 * rr + 2.308 * rr * rr; //TODO: move parameters to params file.
                const Scalar Vchan = A_throat * Lbub;
                const Scalar phi = Vbub / Vchan;

                // TODO: implement 

                //std::cout << "Biggest bubble in throat: " << Rbub << ".\n";
                volumeFlow -= 0.0; //(deltaPCorrection * transmissibility); // THIS IS REAL! :D
            }
        }

        // TRANSMISSIBILITY
        // If there is a bubble in the throat, we need to adjust the transmissibility according to plot e.
        if (bubbleInThroatFlux)
        {
            // TODO: implement 
            volumeFlow -= 0.0;
        }

        return volumeFlow;
    }

    template<class Problem, class Element, class FVElementGeometry,
             class ElementVolumeVariables, class FluxVariablesCache>
    static Scalar calculateTransmissibility(const Problem& problem,
                                            const Element& element,
                                            const FVElementGeometry& fvGeometry,
                                            const typename FVElementGeometry::SubControlVolumeFace& scvf,
                                            const ElementVolumeVariables& elemVolVars,
                                            const FluxVariablesCache& fluxVarsCache,
                                            const int phaseIdx)
    {
        return Base::calculateTransmissibility(problem, element, fvGeometry, scvf,
                                               elemVolVars, fluxVarsCache, phaseIdx);
    }

    template<class Problem, class Element, class FVElementGeometry,
             class ElementVolumeVariables, class FluxVariablesCache>
    static std::array<Scalar, 2> calculateTransmissibilities(const Problem& problem,
                                                             const Element& element,
                                                             const FVElementGeometry& fvGeometry,
                                                             const ElementVolumeVariables& elemVolVars,
                                                             const typename FVElementGeometry::SubControlVolumeFace& scvf,
                                                             const FluxVariablesCache& fluxVarsCache)
    {
        return Base::calculateTransmissibilities(problem, element, fvGeometry, elemVolVars,
                                                 scvf, fluxVarsCache);
    }
};

} // namespace Dumux::PoreNetwork

#endif