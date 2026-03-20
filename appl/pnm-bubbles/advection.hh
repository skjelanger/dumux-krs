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

        const auto& insideScv = fvGeometry.scv(scvf.insideScvIdx());
        const auto& outsideScv = fvGeometry.scv(scvf.outsideScvIdx());
        const auto& insideVolVars = elemVolVars[insideScv];
        const auto& outsideVolVars = elemVolVars[outsideScv];

        const Scalar deltaP = insideVolVars.pressure(phaseIdx) - outsideVolVars.pressure(phaseIdx);
        const Scalar transmissibility = fluxVarsCache.transmissibility(phaseIdx);

        using std::isfinite;
        assert(isfinite(transmissibility));

        Scalar volumeFlow = transmissibility * deltaP;

        static const bool enableGravity =
            getParamFromGroup<bool>(problem.paramGroup(), "Problem.EnableGravity");
        static const bool customBubbleFlux =
            getParamFromGroup<bool>(problem.paramGroup(), "Problem.CustomBubbleFlux");

        // CORECT THE ACTUAL VOLUME FLOW
        // Scalar volumeFlow = transmissibility*deltaP + Q_bubble + bubbleCorrection

        // FLUX EFFECTS
        // When a bubble volume moves from one pore to another, we need to apply a Q_bubble correction to the flux.
        // Simultaneously we need to adjust the pressure, so as not to invoke another flux.

        // GRAVITY EFFECTS
        // As long as there is a gravity and a bubble in a throat,
        // viscousBubblePressureCorrection (plot a)should be applied on the deltaP

        // TRANSMISSIBILITY
        // If there is a bubble in the throat, we need to adjust the transmissibility according to plot e.

        if (!customBubbleFlux)
        {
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

            return volumeFlow;
        }

        const Scalar A_throat = scvf.area();
        const std::size_t throatIdx = problem.gridGeometry().elementMapper().index(element);
        const Scalar r_b = problem.maxBubbleRadiusInThroat(throatIdx);
        const Scalar Ab = M_PI * r_b*r_b;

        if (!(A_throat > 0.0) || !(r_b > 0.0))
            return volumeFlow;

        const Scalar OGflow = volumeFlow;

        const Scalar Vbub  = (4.0/3.0) * M_PI * r_b*r_b*r_b;
        const Scalar Vchan = A_throat * (2.0 * r_b);
        const Scalar phi   = Vbub / Vchan;

        static const Scalar c3 = getParamFromGroup<Scalar>(problem.paramGroup(), "BubbleFlux.c3");
        static const Scalar c5 = getParamFromGroup<Scalar>(problem.paramGroup(), "BubbleFlux.c5");

        const Scalar hindrance = Scalar(1.0) + c3*phi*phi*phi + c5*phi*phi*phi*phi*phi;
        const Scalar Q_G0 = volumeFlow * hindrance;

        Scalar Q_P0 = 0.0;
        if (enableGravity)
        {
            static const Scalar muw  = getParamFromGroup<Scalar>(problem.paramGroup(), "Component.LiquidViscosity");
            static const Scalar mun  = getParamFromGroup<Scalar>(problem.paramGroup(), "Component.GasViscosity");
            static const Scalar drho = getParamFromGroup<Scalar>(problem.paramGroup(), "Component.LiquidDensity")
                                     - getParamFromGroup<Scalar>(problem.paramGroup(), "Component.GasDensity");
            static const Scalar bVel = getParamFromGroup<Scalar>(problem.paramGroup(), "BubbleFlux.bVel");
            static const Scalar aFlux= getParamFromGroup<Scalar>(problem.paramGroup(), "BubbleFlux.aFlux");

            const Scalar gProj = problem.spatialParams().gravity(scvf.center()) * scvf.unitOuterNormal();
            const Scalar factor = (muw + mun) / (2.0*muw + 3.0*mun);
            const Scalar uHR = (2.0/3.0) * (r_b*r_b) * gProj * (drho/muw) * factor;
            Q_P0 = aFlux * Ab * std::pow((1-phi), bVel) * uHR;
        }

        volumeFlow = Q_G0 + Q_P0;

        std::cout << "Biggest bubble in throat: " << r_b
                  << ", original flux: " << OGflow
                  << ", new flow: " << volumeFlow << ".\n";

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