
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
 * \ingroup PorousmediumflowModels
 * \brief Bubble-coupled local residual for the two-phase pore-network model.
 *
 * \details Corrects wetting-phase storage for the volume occupied by discrete
 * bubbles and assembles phase and energy fluxes through the configured
 * bubble-aware advection law.
 */
#ifndef DUMUX_HYBRID_PNM_IMMISCIBLE_LOCAL_RESIDUAL_HH_KRS
#define DUMUX_HYBRID_PNM_IMMISCIBLE_LOCAL_RESIDUAL_HH_KRS

#include <dumux/common/properties.hh>
#include <dumux/common/numeqvector.hh>
#include <dumux/discretization/defaultlocaloperator.hh>

namespace Dumux {

/*!
 * \ingroup PorousmediumflowModels
 * \brief Element-wise calculation of the residual for problems
 *        using the n-phase immiscible fully implicit models.
 */
template<class TypeTag>
class ImmiscibleLocalResidualKRS
: public DiscretizationDefaultLocalOperator<TypeTag>
{
    using ThisType = ImmiscibleLocalResidualKRS<TypeTag>;
    using ParentType = DiscretizationDefaultLocalOperator<TypeTag>;
    using Scalar = GetPropType<TypeTag, Properties::Scalar>;
    using Problem = GetPropType<TypeTag, Properties::Problem>;
    using NumEqVector = Dumux::NumEqVector<GetPropType<TypeTag, Properties::PrimaryVariables>>;
    using VolumeVariables = GetPropType<TypeTag, Properties::VolumeVariables>;
    using ElementVolumeVariables = typename GetPropType<TypeTag, Properties::GridVolumeVariables>::LocalView;
    using FluxVariables = GetPropType<TypeTag, Properties::FluxVariables>;
    using ElementFluxVariablesCache = typename GetPropType<TypeTag, Properties::GridFluxVariablesCache>::LocalView;
    using GridGeometry = GetPropType<TypeTag, Properties::GridGeometry>;
    using FVElementGeometry = typename GridGeometry::LocalView;
    using SubControlVolume = typename FVElementGeometry::SubControlVolume;
    using SubControlVolumeFace = typename FVElementGeometry::SubControlVolumeFace;
    using GridView = typename GridGeometry::GridView;
    using Element = typename GridView::template Codim<0>::Entity;
    using EnergyLocalResidual = GetPropType<TypeTag, Properties::EnergyLocalResidual>;
    using Extrusion = Extrusion_t<GridGeometry>;
    
    using ModelTraits = GetPropType<TypeTag, Properties::ModelTraits>;
    static constexpr int numPhases = ModelTraits::numFluidPhases();
    static constexpr int conti0EqIdx = ModelTraits::Indices::conti0EqIdx; //!< first index for the mass balance

    using FluidSystem = GetPropType<TypeTag, Properties::FluidSystem>;
    static constexpr int wettingPhaseIdx = FluidSystem::phase0Idx;
    static constexpr int nonWettingPhaseIdx = FluidSystem::phase1Idx;

public:
    using ParentType::ParentType;
    using ParentType::evalStorage;
    using ElementResidualVector = ParentType::ElementResidualVector; 
    
    void evalStorage(ElementResidualVector& residual,
                     const Problem& problem,
                     const Element& element,
                     const FVElementGeometry& fvGeometry,
                     const ElementVolumeVariables& prevElemVolVars,
                     const ElementVolumeVariables& curElemVolVars,
                     const SubControlVolume& scv) const
    {
        const auto& curVolVars = curElemVolVars[scv];
        const auto& prevVolVars = prevElemVolVars[scv];

        // mass balance within the element. this is the
        // \f$\frac{m}{\partial t}\f$ term if using implicit or explicit
        // euler as time discretization.
        //
        // TODO: We might need a more explicit way for
        // doing the time discretization...

        //! Compute storage with the model specific storage residual
        NumEqVector prevStorage = this->computeStorage(problem, scv, prevVolVars);
        NumEqVector storage = this->computeStorage(problem, scv, curVolVars);

        prevStorage *= prevVolVars.extrusionFactor();
        storage *= curVolVars.extrusionFactor();

        const Scalar volume = Extrusion::volume(fvGeometry, scv);

        // find bubble volumes
        const auto eIdx = problem.gridGeometry().elementMapper().index(element);
        const auto localDofIdx = scv.localDofIndex();
        const Scalar curDisplacedLiquidMass = curVolVars.density(wettingPhaseIdx) *problem.bubbleVolumeInSCV(eIdx, localDofIdx);
        const Scalar prevDisplacedLiquidMass = prevVolVars.density(wettingPhaseIdx) *problem.prevBubbleVolumeInSCV(eIdx, localDofIdx);

        NumEqVector storageResidual(0.0);

        // Liquid occupies Sw*volume - bubbleVolume; the bubble correction is independent of Sw.
        storageResidual[wettingPhaseIdx] = (storage[wettingPhaseIdx] - prevStorage[wettingPhaseIdx])*volume
            - (curDisplacedLiquidMass - prevDisplacedLiquidMass);
        storageResidual[nonWettingPhaseIdx] = storage[nonWettingPhaseIdx]*volume - prevStorage[nonWettingPhaseIdx]*volume;

        storageResidual /= this->timeLoop().timeStepSize();
        residual[scv.localDofIndex()] += storageResidual;
    }

        /*!
     * \brief Evaluate the mass flux over a face of a sub control volume.
     *
     * \param problem The problem
     * \param element The element
     * \param fvGeometry The finite volume geometry context
     * \param elemVolVars The volume variables for all flux stencil elements
     * \param scvf The sub control volume face to compute the flux on
     * \param elemFluxVarsCache The cache related to flux computation
     */
    NumEqVector computeFlux(const Problem& problem,
                            const Element& element,
                            const FVElementGeometry& fvGeometry,
                            const ElementVolumeVariables& elemVolVars,
                            const SubControlVolumeFace& scvf,
                            const ElementFluxVariablesCache& elemFluxVarsCache) const
    {
        FluxVariables fluxVars;
        fluxVars.init(problem, element, fvGeometry, elemVolVars, scvf, elemFluxVarsCache);

        NumEqVector flux;
        for (int phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx)
        {
            // the physical quantities for which we perform upwinding
            auto upwindTerm = [phaseIdx](const auto& volVars)
                              { return volVars.density(phaseIdx)*volVars.mobility(phaseIdx); };

            auto eqIdx = conti0EqIdx + phaseIdx;
            flux[eqIdx] = fluxVars.advectiveFlux(phaseIdx, upwindTerm);

            //! Add advective phase energy fluxes. For isothermal model the contribution is zero.
            EnergyLocalResidual::heatConvectionFlux(flux, fluxVars, phaseIdx);
        }

        //! Add diffusive energy fluxes. For isothermal model the contribution is zero.
        EnergyLocalResidual::heatConductionFlux(flux, fluxVars);

        return flux;
    }

        /*!
     * \brief Evaluate the rate of change of all conservation
     *        quantites (e.g. phase mass) within a sub-control
     *        volume of a finite volume element for the immiscible models.
     *
     * \param problem the problem
     * \param scv The sub control volume
     * \param volVars The current or previous volVars
     */
    NumEqVector computeStorage(const Problem& problem,
                               const SubControlVolume& scv,
                               const VolumeVariables& volVars) const
    {
        // partial time derivative of the phase mass
        NumEqVector storage;
        for (int phaseIdx = 0; phaseIdx < numPhases; ++phaseIdx)
        {
            auto eqIdx = conti0EqIdx + phaseIdx;
            storage[eqIdx] = volVars.porosity()
                             * volVars.density(phaseIdx)
                             * volVars.saturation(phaseIdx);

            //! The energy storage in the fluid phase with index phaseIdx
            EnergyLocalResidual::fluidPhaseStorage(storage, problem, scv, volVars, phaseIdx);
        }

        //! The energy storage in the solid matrix
        EnergyLocalResidual::solidPhaseStorage(storage, scv, volVars);

        return storage;
    }
};

} // end namespace Dumux

#endif
