// SPDX-FileCopyrightText: Copyright © DuMux Project contributors, see AUTHORS.md in root folder
// SPDX-FileCopyrightText: 2025-2026 Kristoffer Skjelanger
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Modified for dumux-krs by Kristoffer Skjelanger, 2025-2026.

/*!
 * \file
 * \brief Bubble-aware creeping-flow law for pore-network throats.
 *
 * \details Extends the DuMux pore-network advection law with the hydraulic
 * effects of discrete bubbles, including conductance reduction, viscous
 * pressure corrections, gravity, and bubble-displacement counter-fluxes.
 * The resulting wetting-phase flux is also exposed to the particle tracker.
 */
#ifndef DUMUX_HYBRID_PNM_ADVECTION_HH_KRS
#define DUMUX_HYBRID_PNM_ADVECTION_HH_KRS

#include <array>
#include <cmath>
#include <iostream>

#include <dumux/common/parameters.hh>
#include <dumux/flux/porenetwork/advection.hh>
#include "bubblemodel.hh"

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

        // determine orientation
        const auto insideLocal  = insideScv.localDofIndex();
        const auto outsideLocal = outsideScv.localDofIndex();
        const auto s0 = problem.localDofIdxS0(eIdx);
        const auto s1 = problem.localDofIdxS1(eIdx);

        Scalar orientation = 0.0;
        if (insideLocal == s0 && outsideLocal == s1)
            orientation = 1.0;   // inside -> outside is S0 -> S1
        else if (insideLocal == s1 && outsideLocal == s0)
            orientation = -1.0;  // inside -> outside is S1 -> S0
        else
            DUNE_THROW(Dune::InvalidStateException, "Invalid SCVF orientation");

        const Scalar muL = insideVolVars.viscosity(phaseIdx); // wetting liquid viscosity [Pa s]
        const Scalar deltaP = insideVolVars.pressure(phaseIdx) - outsideVolVars.pressure(phaseIdx);
        Scalar transmissibility = fluxVarsCache.transmissibility(phaseIdx);

        using std::isfinite;
        assert(isfinite(transmissibility));

        // bools for enabling detailed flow effects
        static const bool enableGravity = getParamFromGroup<bool>(problem.paramGroup(), "Problem.EnableGravity");
        static const bool transmissibilityInteraction = getParamFromGroup<bool>(problem.paramGroup(), "Advection.TransmissibilityInteraction");
        static const bool viscousPressureCorrection = getParamFromGroup<bool>(problem.paramGroup(), "Advection.ViscousPressureCorrection");
        static const bool bubbleCounterFlux = getParamFromGroup<bool>(problem.paramGroup(), "Advection.BubbleCounterFlux");

        static const Scalar phaseAvailabilitySaturation = getParamFromGroup<Scalar>(problem.paramGroup(), "Advection.PhaseAvailabilitySaturation");
        if (!(phaseAvailabilitySaturation >= 0.0 && phaseAvailabilitySaturation <= 1.0))
            DUNE_THROW(Dune::InvalidStateException, "Advection.PhaseAvailabilitySaturation must be in [0, 1]");

        using FluidSystem = typename ElementVolumeVariables::VolumeVariables::FluidSystem;
        constexpr int nPhaseIdx = FluidSystem::phase1Idx;

        const auto bubblesInThroat = problem.bubblesInThroat(eIdx);
        
        // TRANSMISSIBILITY
        // Transmissibility is at this stage evaluated as m^3. 
        // The volume flux is thus m^3 * Pa, which is equivalent to N*m. 
        // For all bubbles in the throat, the particle model has already accumulated the hydraulic excess lengths:
        // E_total = sum_i E_i, and cached c_b = L / (L + E_total)
        // The clean-throat transmissibility is therefore multiplied once by this combined conductance ratio.
        if (transmissibilityInteraction && phaseIdx != nPhaseIdx && bubblesInThroat)
        {
            transmissibility *= problem.conductanceRatioInThroatCached(eIdx);
            //std::cout << "Conductance ratio throat " << eIdx << ": " << problem.conductanceRatioInThroatCached(eIdx) << ".\n";
        }

        // DEFAULT VOLUME FLOW
        const Scalar dpFlow = transmissibility * (deltaP);

        // Default implementation of GRAVITY
        Scalar gravityFlow = 0.0;
        if (enableGravity)
        {
            const Scalar rho = 0.5*insideVolVars.density(phaseIdx) + 0.5*outsideVolVars.density(phaseIdx);
            const Scalar g = problem.spatialParams().gravity(scvf.center()) * scvf.unitOuterNormal();
            gravityFlow = transmissibility * fluxVarsCache.poreToPoreDistance() * rho * g; // units are then m^3 * m * kg/m^3 * m/s^2 = kg m^2 /s^2 = N*m
        }

        Scalar pressureGravityFlow = dpFlow + gravityFlow;

        // Limit pressure/gravity flow by the donor pore's phase availability.
        if (phaseAvailabilitySaturation != 0.0)
        {
            const Scalar donorSaturation = pressureGravityFlow >= 0.0 ? insideVolVars.saturation(phaseIdx) : outsideVolVars.saturation(phaseIdx);
            if (donorSaturation <= 0.0)
                pressureGravityFlow = 0.0;
            else if (donorSaturation < phaseAvailabilitySaturation)
                pressureGravityFlow *= donorSaturation / phaseAvailabilitySaturation;
        }

        // BUBBLE COUNTER FLUX
        // When a bubble volume moves from one pore to another, we need to specify the required flux to fill the void left behind
        Scalar counterFlow = 0.0;

        const Scalar movedBubbleVolume = problem.bubbleVolumeMovedInThroat(eIdx);
        if (bubbleCounterFlux && phaseIdx != nPhaseIdx && movedBubbleVolume != 0.0)
        {
            if (problem.currentDt() <= 1e-15)
                DUNE_THROW(Dune::InvalidStateException, "bubbleCounterFlux: currentDt is too small");

            // flux orientation
            const auto insideLocal  = fvGeometry.scv(scvf.insideScvIdx()).localDofIndex();
            const auto outsideLocal = fvGeometry.scv(scvf.outsideScvIdx()).localDofIndex();
            const auto s0 = problem.localDofIdxS0(eIdx);
            const auto s1 = problem.localDofIdxS1(eIdx);

            // bubble flux measurement
            const Scalar bubbleVolumeFlux = movedBubbleVolume / problem.currentDt(); // [m^3/s]
        
            if (insideLocal == s0 && outsideLocal == s1) // face is S0 -> S1, add flux to correct orientation
                counterFlow = -bubbleVolumeFlux * muL; // liquid counter flow should be opposite the bubble [N*m]
            else if (insideLocal == s1 && outsideLocal == s0) // face is S1 -> S0, subtract flux from "wrong" orientation.
                counterFlow = -1 *(-bubbleVolumeFlux * muL); // liquid counter flow should be opposite the bubble [N*m]
            else
                DUNE_THROW(Dune::InvalidStateException, "bubbleCounterFlux: face orientation does not match S0/S1");
        }

        // VISCOUS PRESSURE DROP
        // For each bubble in the throat, adjust the viscous pressure drop.
        Scalar viscousPressureFlow = 0.0;
        if (viscousPressureCorrection && phaseIdx != nPhaseIdx)
        {
            const Scalar viscousPressureDrop = problem.viscousPressureDropInThroatCached(eIdx);
            viscousPressureFlow = transmissibility * orientation * viscousPressureDrop;
        }

        const Scalar volumeFlow = pressureGravityFlow + counterFlow + viscousPressureFlow;

        // Store wetting volume flux for particles, only during an explicit post-solve collection pass.
        if (phaseIdx != nPhaseIdx && problem.collectParticleAdvectionFlux())
        {
            Scalar bubbleAdvectionFlow = pressureGravityFlow + viscousPressureFlow;
            const Scalar upwindMobility = bubbleAdvectionFlow >= 0.0 ? insideVolVars.mobility(phaseIdx) : outsideVolVars.mobility(phaseIdx);
            bubbleAdvectionFlow *= upwindMobility;

            // bubbleAdvectionFlow is oriented inside -> outside. Convert it to S0 -> S1.
            const Scalar bubbleAdvectionFlowS0ToS1 = orientation * bubbleAdvectionFlow;
            problem.setParticleAdvectionWettingFlux(eIdx, bubbleAdvectionFlowS0ToS1);
            // std::cout << "Collecting flow in advection.hh [Throat " << eIdx << "] "
            //             << ", regular flow: " << dpFlow * upwindMobility
            //             << ", gravity flow " << gravityFlow * upwindMobility
            //             << ", counterflux flow: " << counterFlow * upwindMobility
            //             << ", viscouspressure flow: " << viscousPressureFlow * upwindMobility
            //             << ", total flow: " << volumeFlow * upwindMobility << ".\n";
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
